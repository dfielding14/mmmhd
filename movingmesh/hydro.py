"""ALE finite volumes with limited linear reconstruction and Heun time integration."""

import jax
import jax.numpy as jnp
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import laplacian
from scipy.sparse.linalg import cg, spsolve

from . import gravity
from .mesh import build
from .radial import Shells, stages
from .riemann import hllc, primitive
from .transport import conductances, planar_flux


def _gradients(q, i, j, di, dj, area):
    """Face-weighted least squares at the volume centroids."""
    cell = jnp.concatenate((i, j))
    neighbor = jnp.concatenate((j, i))
    delta = di - dj
    dx = jnp.concatenate((delta, -delta))
    weight = area / jnp.where(area > 0, (delta**2).sum(axis=1), 1)
    weighted = dx * jnp.tile(weight, 2)[:, None]

    def moments(values):
        products = weighted[:, :, None] * values[:, None, :]
        return jax.ops.segment_sum(products, cell, len(q))

    matrix = moments(dx)
    # The unused cells in each JIT batch have no neighbors.
    matrix = jnp.where(matrix[:, :1, :1] > 0, matrix, jnp.eye(dx.shape[1]))
    return jnp.linalg.solve(matrix, moments(q[neighbor] - q[cell]))


def _plm(q, i, j, di, dj, area, grad=None, *, taper=0.):
    """Componentwise Barth-Jespersen limiter for the hyperbolic fluxes."""
    if grad is None:
        grad = _gradients(q, i, j, di, dj, area)
    cell = jnp.concatenate((i, j))
    neighbor = jnp.concatenate((j, i))
    dr = jnp.concatenate((di, dj))
    change = jnp.einsum('fd,fdq->fq', dr, grad[cell])
    sample = q[neighbor]
    if taper:
        # As a Voronoi edge vanishes, fade both its contribution to the
        # extrema and its constraint on the slopes at *other* faces.
        a = jnp.tile(area, 2)
        width = taper*jnp.zeros(len(q), dtype=a.dtype).at[cell].max(a)[cell]
        weight = jnp.where(a < width, a/jnp.where(width > 0, width, 1.), 1.)[:, None]
        sample = jnp.where(weight < 1., q[cell]+weight*(sample-q[cell]), sample)
    low = q.at[cell].min(sample)
    high = q.at[cell].max(sample)
    bound = jnp.where(change > 0, high[cell] - q[cell], low[cell] - q[cell])
    ratio = jnp.where(change == 0, 1., bound / jnp.where(change == 0, 1., change))
    if taper:
        ratio = jnp.where(weight < 1., 1.-weight*(1.-ratio), ratio)
    limiter = jnp.ones_like(q).at[cell].min(ratio)
    trace = q[cell] + limiter[cell] * change
    if taper:
        trace = jnp.clip(trace, low[cell], high[cell])
    return jnp.split(trace, 2)


@jax.jit
def _rate(u, gamma, i, j, di, dj, normal, area, speed, transport=None, source=None):
    gas_count = normal.shape[1] + 2
    q = primitive(u[:, :gas_count], gamma)
    fields = q if transport is None else jnp.column_stack((q, q[:, -1] / q[:, 0]))
    grad = _gradients(fields, i, j, di, dj, area)
    left, right = _plm(q, i, j, di, dj, area, grad[:, :, :gas_count])
    power = 0.
    if u.shape[1] > gas_count:
        flux, pv = hllc(left, right, normal, speed, gamma, pressure_work=True)
        flux = area[:, None] * flux
        fraction = jnp.clip(u[:, -1] / u[:, 0], 0., 1.)
        power = jnp.sum(area * pv * (fraction[i] - fraction[j]))
        tag_flux = flux[:, 0] * jnp.where(flux[:, 0] >= 0, fraction[i], fraction[j])
        flux = jnp.column_stack((flux, tag_flux))
    else:
        flux = area[:, None] * hllc(left, right, normal, speed, gamma)
    if transport is not None:
        flux = flux.at[:, 1:gas_count].add(-planar_flux(q, grad, i, j, di, dj, normal, transport))
    rate = jnp.zeros_like(u).at[i].add(-flux).at[j].add(flux)
    return gravity.add_planar(rate, source, i, j, flux[:, 0], gas_count-1), power


def batch_size(n):
    # Leave 25% headroom above powers of two to avoid recompiling on every split.
    size = 40
    while size < n:
        size *= 2
    return size


def _rhs(mesh, u, speed, gamma, transport=None, potential=None, mass=None):
    n = len(u)
    capacity = batch_size(n)
    # 3D face counts vary through flips. Bucket them for JIT reuse.
    extra = (3*capacity if mesh.points.shape[1] == 2 else batch_size(len(mesh.i))) - len(mesh.i)

    def pad(x):
        return np.concatenate((x, np.zeros((extra, *x.shape[1:]), dtype=x.dtype)))

    padded = np.pad(u, ((0, capacity - n), (0, 0)), mode='edge')
    data = (mesh.i, mesh.j, *mesh.face_vectors(), mesh.normal, mesh.area, speed)
    source = gravity.planar_source(mesh, potential, mass, capacity, pad)
    change, power = _rate(padded, gamma, *map(pad, data),
                          None if transport is None else pad(transport), source)
    return np.asarray(change)[:n], float(power)


def _check_state(U, dim):
    mass = U[:, 0]
    if not np.isfinite(U).all() or np.any(mass <= 0):
        raise FloatingPointError("Nonfinite state or nonpositive mass. Reduce the timestep")
    if U.shape[1] == dim + 3:
        tolerance = 32 * np.finfo(np.result_type(U, float)).eps * mass
        if np.any(U[:, -1] < -tolerance) or np.any(U[:, -1] > mass + tolerance):
            raise FloatingPointError("Tagged mass outside [0, mass]. Reduce the timestep")
    momentum = U[:, 1:dim + 1]
    velocity = momentum / mass[:, None]
    thermal = U[:, dim + 1] - 0.5 * (velocity * momentum).sum(axis=1)
    if not np.all(thermal > 0):
        raise FloatingPointError("Nonpositive thermal energy. Reduce the timestep")
    return velocity, thermal


def _motion(mesh, U, gamma):
    n, dim = mesh.points.shape
    if U.shape not in ((n, dim + 2), (n, dim + 3)) or not 1 < gamma < np.inf:
        raise ValueError("Require one Euler state per generator and finite gamma > 1")
    velocity, thermal = _check_state(U, dim)
    sound = np.sqrt(gamma * (gamma - 1) * thermal / U[:, 0])
    # Use the radial midpoint for regularization so a uniform grid stays still.
    if isinstance(mesh, Shells):
        h = np.diff(mesh.edges)
        center = .5 * (mesh.edges[1:] + mesh.edges[:-1])[:, None]
    else:
        h = mesh.volume ** (1 / velocity.shape[1])
        center = mesh.centroid
    w = velocity + (sound / h)[:, None] * (center - mesh.points)
    return w, velocity, sound


def timestep(mesh, U, gamma, cfl=0.35, *, conductivity=0., viscosity=0., potential=None):
    """Global moving-face CFL limit including explicit heat and momentum diffusion."""
    if not 0 < cfl <= 1:
        raise ValueError("Require 0 < cfl <= 1")
    U = np.asarray(U)
    w, velocity, sound = _motion(mesh, U, gamma)
    _, diffusion = conductances(mesh, U, mesh.volume, gamma, conductivity, viscosity)
    if isinstance(mesh, Shells):
        dt = mesh.timestep(w[:, 0], velocity[:, 0], sound, cfl, diffusion)
    else:
        dt = _planar_limit(mesh, w, velocity, sound, cfl, diffusion)
    return min(dt, gravity.timestep(mesh, potential, cfl))


def _planar_limit(mesh, w, velocity, sound, cfl, diffusion):
    speed = mesh.speed(w)
    i, j = mesh.i, mesh.j

    def signal(k):
        return sound[k] + abs((velocity[k] * mesh.normal).sum(axis=1) - speed)

    rate = mesh.area * np.maximum(signal(i), signal(j))
    total = np.bincount(i, rate, len(w)) + np.bincount(j, rate, len(w))
    strain = np.linalg.norm(w[i] - w[j], axis=1) / mesh.distance
    return float(cfl / (max(np.max(total / (2 * mesh.volume)), strain.max()) + diffusion))


def _volume_rate(mesh, speed):
    swept = mesh.area * speed
    n = len(mesh.points)
    return np.bincount(mesh.i, swept, n) - np.bincount(mesh.j, swept, n)


def _face_speeds(old, new, w, dt):
    """Enforce the discrete geometric conservation law across topology changes."""
    a, b = old.speed(w), new.speed(w)
    error = (2 * (new.volume - old.volume) / dt
             - _volume_rate(old, a) - _volume_rate(new, b))
    # Spread box-volume roundoff across the mesh before pinning one potential.
    error -= error.sum() * new.volume / new.box_volume
    # Minimum area-weighted correction to the two sets of normal speeds.
    i, j = np.r_[old.i, new.i], np.r_[old.j, new.j]
    graph = coo_matrix((np.r_[old.area, new.area], (i, j)), shape=(len(w), len(w)))
    L = laplacian(graph + graph.T).tocsr()
    pinned = L[1:, 1:]
    direct = w.shape[1] == 2 or len(w) == 1
    if not direct:
        # Avoid 3D factorization fill-in. Check the actual volume defect
        # including the pinned cell before accepting the iterative solve.
        preconditioner = diags(1./pinned.diagonal(), format="csr")
        x, info = cg(pinned, error[1:], M=preconditioner, rtol=2.e-14, maxiter=512)
        phi = np.r_[0., x]
        direct = info != 0 or not np.all(abs(L@phi-error)*dt <= 5.e-14*new.volume)
    if direct:
        phi = np.r_[0., spsolve(pinned, error[1:])]
    return a + (phi[old.i] - phi[old.j]), b + (phi[new.i] - phi[new.j])


def step(mesh, U, dt, gamma, *, pressure_work=False, conductivity=0., viscosity=0., potential=None):
    """Advance integrals with transport and optional static Phi(r) or periodic Phi(x,y)."""
    if not 0 < dt < np.inf:
        raise ValueError("Require a positive finite timestep")
    U = np.asarray(U)
    w, _, _ = _motion(mesh, U, gamma)

    def transport(grid, state, volume):
        face, rate = conductances(grid, state, volume, gamma, conductivity, viscosity)
        if dt * rate > 1.:
            raise FloatingPointError("Explicit diffusion limit exceeded. Reduce the timestep")
        return face

    first = transport(mesh, U, mesh.volume)
    radial = isinstance(mesh, Shells)
    if radial:
        new, rhs = stages(mesh, w, dt, batch_size(len(U)), potential)
        k1, power1 = rhs(mesh, U, gamma, first)
        volume = new.volume
    else:
        new = build(mesh.points + dt * w, mesh.box)
        a, b = _face_speeds(mesh, new, w, dt)
        k1, power1 = _rhs(mesh, U / mesh.volume[:, None], a, gamma, first, potential, U[:, 0])
        volume = mesh.volume + dt * _volume_rate(mesh, a)
    # Use the same Euler predictor for the volume as for the conserved integrals.
    predicted = U + dt * k1
    if potential is not None:
        dphi = gravity.displacement(mesh, new, potential)
        gravity.move_energy(predicted, w.shape[1]+1, dphi)
    if np.any(volume <= 0):
        raise FloatingPointError("Nonpositive predicted volume. Reduce the timestep")
    _check_state(predicted, w.shape[1])
    second = transport(new, predicted, volume)
    if radial:
        k2, power2 = rhs(new, predicted, gamma, second)
    else:
        k2, power2 = _rhs(new, predicted / volume[:, None], b, gamma, second, potential, predicted[:, 0])
    result = U + (dt / 2) * (k1 + k2)
    if potential is not None:
        gravity.move_energy(result, w.shape[1]+1, dphi, U, predicted)
    _check_state(result, w.shape[1])
    if pressure_work:
        return new, result, .5 * dt * (power1 + power2)
    return new, result
