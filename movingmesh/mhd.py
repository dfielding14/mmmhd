"""Moving 2D and 3D ideal MHD with three velocity and field components.

The state is a Field and cell integrals U = (m, px, py, pz, E[, V Bz][, tag]).
Only planar CT stores V Bz in U. Spatial CT carries all three fluxes.
E includes the magnetic energy in units with mu_0 = 1.
"""

import warnings

import jax
import jax.numpy as jnp
import numpy as np

from . import gravity
from .adapt import adapt as adapt_mesh
from .ct import Field
from .ct3d import Field as Field3D
from .ct3d import Geometry as Geometry3D
from .hlld import dot, hlld
from .hydro import (_check_state, _face_speeds, _gradients, _planar_limit, _plm,
                    _volume_rate, batch_size)
from .mesh import build
from .transport import conductances, planar_flux


def magnetize(mesh, U, magnetic_field):
    """Add a uniform field to periodic Euler integrals without changing the gas."""
    B = np.asarray(magnetic_field, dtype=float)
    if B.shape != (3,) or not np.isfinite(B).all():
        raise ValueError("Expected a finite background field (Bx, By, Bz)")
    if mesh.points.shape[1] == 3:
        if U.shape not in ((len(mesh.points),5), (len(mesh.points),6)):
            raise ValueError("Expected one 3D Euler state per cell with optional tagged mass")
        field = Field3D(mesh, np.zeros_like(mesh.points), B)
        state = np.array(U, dtype=float, copy=True)
    elif mesh.points.shape[1] != 2 or U.shape not in ((len(mesh.points), 4), (len(mesh.points), 5)):
        raise ValueError("Expected one planar Euler state per cell with optional tagged mass")
    else:
        field = Field(mesh, np.zeros(len(U)), B[:2])
        state = np.column_stack((U[:, :3], np.zeros(len(U)), U[:, 3], B[2]*mesh.volume, U[:, 4:]))
    state[:, 4] += magnetic_energy(field, state)
    return field, state


def magnetic_energy(field, U, volume=None):
    """Integrated magnetic energy per cell."""
    V = field.mesh.volume if volume is None else volume
    if isinstance(field, Field3D):
        return .5*V*(field.B**2).sum(axis=1)
    return .5*(V*(field.B**2).sum(axis=1) + U[:, 5]**2/V)


def gas(field, U, volume=None):
    """Euler integrals with the same three momenta and optional tagged mass."""
    result = U.copy() if isinstance(field, Field3D) else np.column_stack((U[:, :5], U[:, 6:]))
    result[:, 4] -= magnetic_energy(field, U, volume)
    return result


def apply_source(source, field, U, *args, **kwargs):
    """The thermal and driving operators change gas integrals only."""
    before = gas(field, U)
    after, *budget = source(field.mesh, before, *args, **kwargs)
    result = U.copy()
    result[:, :4] = after[:, :4]
    result[:, 4] += after[:, 4] - before[:, 4]
    if after.shape[1] == 6:
        result[:, -1] = after[:, -1]
    return result, *budget


def accept_remap(field, U, proposal):
    """Rebuild CT after an overlap remap, vetoing an inadmissible mesh change."""
    mesh, remapped, *counts = proposal
    if mesh is field.mesh:
        return field, U, *counts
    changed = field.remap(mesh)
    try:
        _check_state(gas(changed, remapped), 3)
    except FloatingPointError:
        warnings.warn("MHD remesh rejected because its gas state was inadmissible", RuntimeWarning)
        return field, U, *(0 for _ in counts)
    return changed, remapped, *counts


def adapt(field, U, criterion, target, **kwargs):
    fluid = gas(field, U)
    # Custom wind criteria need the tracer. Standard measures expect energy last.
    state = fluid if callable(criterion) else fluid[:, :5]
    proposed = adapt_mesh(field.mesh, U, criterion, target, criterion_state=state, **kwargs)
    return accept_remap(field, U, proposed)


HISTORY = "pz Bz_integral magnetic divB_max divB_relative".split()


def diagnostics(field, U):
    div, relative = field.divergence()
    bz = field.mesh.volume @ field.B[:, 2] if isinstance(field, Field3D) else U[:, 5].sum()
    return (U[:, 3].sum(), bz, magnetic_energy(field, U).sum(),
            np.max(abs(div)), relative.max())


def snapshot(field, U):
    """Keep both the conserved MHD state and the exact face graph for audits."""
    bz = field.B[:, 2] if isinstance(field, Field3D) else U[:, 5]/field.mesh.volume
    return dict(**field.snapshot(), mhd_U=U, Bz=bz)


def restore_field(mesh, data):
    """Reconstruct CT with the original stencil, including pre-scaling snapshots."""
    args = (mesh, data["potential"], data["mean_field"])
    if mesh.points.shape[1] == 3:
        return Field3D(*args, stencil_scale=data.get("stencil_scale", np.ones(3)))
    return Field(*args)


def conserved(field, q, gamma):
    """Initialize from (rho, vx, vy, vz, p), appending Bz only in 2D."""
    q = np.asarray(q, dtype=float)
    V = field.mesh.volume
    count = 5 if isinstance(field, Field3D) else 6
    if q.shape != (len(V), count) or not 1 < gamma < np.inf:
        raise ValueError(f"Expected {count} primitive columns per cell and finite gamma > 1")
    if np.any(q[:, [0, 4]] <= 0) or not np.isfinite(q).all():
        raise ValueError("Expected finite primitives with positive density and pressure")
    U = q * V[:, None]
    U[:, 1:4] *= q[:, :1]
    U[:, 4] = U[:, 4]/(gamma-1) + .5*(U[:, 1:4]*q[:, 1:4]).sum(axis=1)
    U[:, 4] += magnetic_energy(field, U)
    return U


def primitive(field, U, gamma, volume=None):
    """Recover (rho, vx, vy, vz, p, Bx, By, Bz), checking gas positivity."""
    V = field.mesh.volume if volume is None else volume
    count = 5 if isinstance(field, Field3D) else 6
    if U.shape not in ((len(V), count), (len(V), count+1)) or not 1 < gamma < np.inf:
        raise ValueError("Expected integrated MHD state per cell and finite gamma > 1")
    velocity, thermal = _check_state(gas(field, U, V), 3)
    B = field.B if count == 5 else np.column_stack((field.B, U[:, 5]/V))
    return np.column_stack((U[:, 0]/V, velocity, (gamma-1)*thermal/V, B))


def _motion(field, q, gamma):
    m = field.mesh
    # An upper bound for the fast speed in every normal direction.
    fast = np.sqrt((gamma*q[:, 4] + (q[:, 5:]**2).sum(axis=1))/q[:, 0])
    dim = m.points.shape[1]
    h = np.sqrt(m.volume) if dim == 2 else np.cbrt(m.volume)
    w = q[:, 1:dim+1] + (fast/h)[:, None] * (m.centroid-m.points)
    return w, fast


def _transport(field, U, volume, gamma, conductivity, viscosity, parallel_conductivity):
    if all(np.isscalar(x) and x == 0 for x in (conductivity, viscosity, parallel_conductivity)):
        return None, 0.
    return conductances(field.mesh, gas(field, U, volume), volume, gamma,
                        conductivity, viscosity, velocity_dim=3, parallel_conductivity=parallel_conductivity)


def timestep(field, U, gamma, cfl=.3, *, conductivity=0., viscosity=0., parallel_conductivity=0.,
             potential=None):
    """Fast-wave ALE, generator strain and explicit diffusion timestep."""
    if not 0 < cfl <= 1:
        raise ValueError("Require 0 < cfl <= 1")
    q = primitive(field, U, gamma)
    w, fast = _motion(field, q, gamma)
    m = field.mesh
    _, diffusion = _transport(field, U, m.volume, gamma, conductivity, viscosity, parallel_conductivity)
    dt = _planar_limit(m, w, q[:, 1:1+w.shape[1]], fast, cfl, diffusion)
    return min(dt, gravity.timestep(m, potential, cfl))


def _vector_rate(q, w, sites, i, j, di, dj, normal, area, emf, field, fast):
    """Weyl gauge in a frame translating with the mean flow."""
    offset, a, volume = sites[:, :3], sites[:, 3:6], sites[:, 6]
    surface = jnp.zeros(len(q)).at[i].add(area).at[j].add(area)
    bulk = jnp.average(q[:, 1:4], axis=0, weights=jnp.where(surface > 0, volume, 0.))
    electric = area[:, None]*(emf-jnp.cross(bulk, field))
    zeros = jnp.zeros_like(a)
    rate = zeros.at[i].add(electric).at[j].add(electric)
    rate /= jnp.where(surface > 0, surface, 1.)[:, None]

    # Advect the potential along the generator trajectories in this frame.
    # Site slopes reproduce a linear potential at each moving face.
    ri, rj = di-offset[i], dj-offset[j]
    grad = _gradients(a, i, j, ri, rj, area)
    left = a[i]+jnp.einsum("ni,nij->nj", ri, grad[i])
    right = a[j]+jnp.einsum("ni,nij->nj", rj, grad[j])
    wi = (area*dot(w[i]-bulk, normal))[:, None]
    wj = (area*dot(w[j]-bulk, normal))[:, None]
    from_i = wi*(jnp.where(wi > 0, right, left)-a[i])
    from_j = wj*(jnp.where(wj > 0, right, left)-a[j])
    # Damp unresolved alternating potentials. The residual vanishes for
    # quadratic A when the two endpoint gradients are exact.
    jump = a[j]-a[i]-.5*jnp.einsum("ni,nij->nj", ri-rj, grad[i]+grad[j])
    alfven = jnp.sqrt(dot(q[:, 5:], q[:, 5:])/q[:, 0])
    signal = jnp.minimum(fast, jnp.maximum(alfven[i], alfven[j]))
    damping = (.25*area*signal)[:, None]*jump
    return rate + zeros.at[i].add(from_i+damping).at[j].add(-from_j-damping)/volume[:, None]


@jax.jit
def _rate(q, w, gamma, mean, sites, i, j, di, dj, normal, area, speed, bn, fraction, transport,
          fallback, heat_capacity, source):
    fields = q if transport is None else jnp.column_stack((q, q[:, 4]/q[:, 0]))
    grad = _gradients(fields, i, j, di, dj, area)
    left, right = _plm(q, i, j, di, dj, area, grad[:, :, :8])
    if fallback is not None:
        left = jnp.where(fallback[:, None], q[i], left)
        right = jnp.where(fallback[:, None], q[j], right)
    flux, emf, bt, pv, fast = hlld(left, right, normal, speed, bn, gamma, force_hlle=fallback)
    flux *= area[:, None]
    if transport is not None:
        gas_grad = jnp.concatenate((grad[:, :, :5], grad[:, :, -1:]), axis=2)
        magnetic = None if heat_capacity is None else (q[:, 5:],bn,heat_capacity)
        visc = planar_flux(q[:, :5], gas_grad, i, j, di, dj, normal, transport, magnetic=magnetic)
        flux = flux.at[:, 1:5].add(-visc)
    power = 0.
    if fraction is not None:
        power = jnp.sum(area*pv*(fraction[i]-fraction[j]))
        tag_flux = flux[:, 0]*jnp.where(flux[:, 0] >= 0, fraction[i], fraction[j])
        flux = jnp.column_stack((flux, tag_flux))
    change = jnp.zeros((len(q), flux.shape[1])).at[i].add(-flux).at[j].add(flux)
    change = gravity.add_planar(change, source, i, j, flux[:, 0], 4)
    if normal.shape[1] == 3:
        rate = _vector_rate(q, w, sites, i, j, di, dj, normal, area, emf, bt, fast)
        return change, rate, power

    # Convert the tangential induction flux to -E_z in each generator frame.
    # The mean-field contribution restores the periodic gauge under a boost.
    tangent = jnp.stack((-normal[:, 1], normal[:, 0]), axis=1)

    def moving_emf(k):
        return emf + (speed-dot(w[k], normal))*bt + dot(w[k], tangent)*bn

    zeros = jnp.zeros(len(q))
    perimeter = zeros.at[i].add(area).at[j].add(area)
    rate = zeros.at[i].add(area*moving_emf(i)).at[j].add(area*moving_emf(j))
    rate = rate/jnp.where(perimeter > 0, perimeter, 1.) + w[:, 0]*mean[1] - w[:, 1]*mean[0]

    # Alternating site potentials can vanish at every corner. Dissipate just
    # the residual of the trapezoidal line integral along a generator link.
    offset, a, volume = sites[:, :2], sites[:, 2], sites[:, 3]
    d = dot(di-dj+offset[j]-offset[i], normal)
    b = q[:, 5:7] - mean + jnp.einsum("nd,ndk->nk", offset, grad[:, :, 5:7])
    jump = a[j]-a[i] + .5*d*dot(b[i]+b[j], tangent)
    alfven = jnp.sqrt(dot(q[:, 5:], q[:, 5:])/q[:, 0])
    slip = jnp.linalg.norm(q[:, 1:3]-w, axis=1)
    signal = jnp.minimum(fast, jnp.maximum(alfven[i]+slip[i], alfven[j]+slip[j]))
    smoothing = .25*area*signal*jump
    rate += zeros.at[i].add(smoothing).at[j].add(-smoothing)/volume
    return change, rate, power


def _rhs(field, U, q, w, gamma, speed, transport, troubled, dt, potential=None):
    mesh = field.mesh
    n = len(U)
    capacity = batch_size(n)

    def pad_cell(x):
        return np.pad(x, ((0, capacity-n), (0, 0)), mode="edge")

    def pad_face(x):
        count = (batch_size(len(x)) if isinstance(field, Field3D) else 3*capacity)-len(x)
        return np.concatenate((x, np.zeros((count, *x.shape[1:]), dtype=x.dtype)))

    fraction = None
    if U.shape[1] == (6 if isinstance(field, Field3D) else 7):
        fraction = np.pad(np.clip(U[:, -1]/U[:, 0], 0., 1.), (0, capacity-n))
    bn = np.divide(field.flux, mesh.area, out=np.zeros_like(mesh.area), where=mesh.area > 0)
    faces = (mesh.i, mesh.j, *mesh.face_vectors(), mesh.normal, mesh.area, speed, bn)
    heat_capacity = None
    if transport is not None:
        if transport.shape[1] == 3:
            heat_capacity = np.pad(U[:,0]/((gamma-1)*dt), (0,capacity-n))
        transport = pad_face(transport)
    fallback = None if troubled is None else pad_face(troubled[mesh.i] | troubled[mesh.j])
    sites = np.column_stack((mesh.points-mesh.centroid, field.a, mesh.volume))
    source = gravity.planar_source(mesh, potential, U[:, 0], capacity, pad_face)
    du, da, power = _rate(pad_cell(q), pad_cell(w), gamma, field.mean, pad_cell(sites),
                          *map(pad_face, faces), fraction, transport, fallback, heat_capacity, source)
    return np.asarray(du)[:n], np.asarray(da)[:n], float(power)


def step(field, U, dt, gamma, *, pressure_work=False, conductivity=0., viscosity=0.,
         parallel_conductivity=0., potential=None):
    """Heun RK2 for generator potentials and volume-integrated MHD variables."""
    if not 0 < dt < np.inf:
        raise ValueError("Require a positive finite timestep")
    mesh = field.mesh
    q = primitive(field, U, gamma)
    w, _ = _motion(field, q, gamma)

    def transport(f, state, volume):
        face, rate = _transport(f, state, volume, gamma, conductivity, viscosity, parallel_conductivity)
        if dt*rate > 1.:
            raise FloatingPointError("Explicit diffusion limit exceeded. Reduce the timestep")
        return face

    first = transport(field, U, mesh.volume)
    new = build(mesh.points + dt*w, mesh.box)
    if potential is not None:
        dphi = gravity.displacement(mesh, new, potential)
    s0, s1 = _face_speeds(mesh, new, w, dt)
    volume = mesh.volume + dt*_volume_rate(mesh, s0)
    if np.any(volume <= 0):
        raise FloatingPointError("Nonpositive predicted volume. Reduce the timestep")
    # An adiabatic parcel cannot lose entropy. A large drop below the
    # one-ring minimum flags a bad energy subtraction before pressure vanishes.
    # Heat conduction can genuinely lower local entropy, so only test positivity there.
    adiabatic = all(np.isscalar(x) and x == 0 for x in (conductivity, parallel_conductivity))
    if adiabatic:
        entropy = q[:, 4]/q[:, 0]**gamma
        low = entropy.copy()
        np.minimum.at(low, mesh.i, entropy[mesh.j])
        np.minimum.at(low, mesh.j, entropy[mesh.i])

    def flag(stage, state, V):
        mass = state[:, 0]
        energy = state[:, 4] - magnetic_energy(stage, state, V)
        if adiabatic:
            energy -= .9*low*(np.maximum(mass, 0.)/V)**gamma * V/(gamma-1)
        return (mass <= 0) | (2*mass*energy <= (state[:, 1:4]**2).sum(axis=1))

    troubled = None
    geometry = Geometry3D(new, field.geometry.scale) if isinstance(field, Field3D) else None
    for attempt in range(2):
        if attempt:
            # Recompute both stages. Each neighbor sees the same corrected
            # face flux and CT receives the corresponding induction flux.
            warnings.warn("Retrying MHD step with local first-order HLLE fluxes", RuntimeWarning)
        k1, a1, work1 = _rhs(field, U, q, w, gamma, s0, first, troubled, dt, potential)
        predicted = U + dt*k1
        if potential is not None:
            gravity.move_energy(predicted, 4, dphi)
        predictor = type(field)(new, field.a+dt*a1, field.mean, geometry=geometry)
        geometry = predictor.geometry
        if not attempt and (bad := flag(predictor, predicted, volume)).any():
            troubled = bad
            continue
        q1 = primitive(predictor, predicted, gamma, volume)
        second = transport(predictor, predicted, volume)
        k2, a2, work2 = _rhs(predictor, predicted, q1, w, gamma, s1, second, troubled, dt, potential)
        result = U + .5*dt*(k1+k2)
        if potential is not None:
            gravity.move_energy(result, 4, dphi, U, predicted)
        updated = type(field)(new, field.a+.5*dt*(a1+a2), field.mean, geometry=geometry)
        if not attempt and (bad := flag(updated, result, new.volume)).any():
            troubled = bad
            continue
        primitive(updated, result, gamma)
        break
    if pressure_work:
        return updated, result, .5*dt*(work1+work2)
    return updated, result
