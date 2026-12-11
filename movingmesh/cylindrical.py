"""Moving-mesh hydro and constrained-transport MHD in R-z and R-phi.

The state is a Mesh (hydro) or Field (MHD) plus integrals (m, p_R, L_z,
p_z, E). MHD appends 2 pi integral B_phi dR dz or integral B_z R dR dphi.
User-facing primitive variables always follow the physical order R, phi, z.
"""

from functools import partial
import warnings

import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial import cKDTree

from . import cyltransport, gravity
from .adapt import adapt as adapt_mesh
from .cylct import Field
from .cylmesh import INNER, LOWER, OUTER, SPHERE, UPPER, Mesh
from .hlld import hlld
from .hydro import _face_speeds, _plm, _volume_rate, batch_size
from .riemann import hllc

__all__ = ["Mesh", "Field", "conserved", "primitive", "timestep", "step", "adapt"]


def _mesh(grid):
    return grid.mesh if isinstance(grid, Field) else grid


def conserved(grid, q, gamma):
    """Input (rho,vR,vphi,vz,p), plus Bphi in R-z MHD or Bz in R-phi MHD."""
    m = _mesh(grid)
    magnetic = isinstance(grid, Field)
    q = np.asarray(q, dtype=float)
    if q.shape != (len(m.points), 5+magnetic) or not 1 < gamma < np.inf:
        raise ValueError("Expected one cylindrical state per cell and finite gamma > 1")
    if not np.isfinite(q).all() or np.any(q[:, [0, 4]] <= 0):
        raise ValueError("Require finite primitives with positive density and pressure")
    U = m.volume[:, None]*q
    U[:, 1:4] *= q[:, :1]
    U[:, 4] = U[:, 4]/(gamma-1) + .5*(U[:, 1:4]*q[:, 1:4]).sum(axis=1)
    U[:, 2] *= m.radius
    if magnetic:
        U[:, 4] += .5*m.volume*((grid.B**2).sum(axis=1)+q[:, 5]**2)
        if m.axisymmetric:
            U[:, 5] /= m.radius
    return U


def primitive(grid, U, gamma, volume=None):
    """Recover (rho,vR,vphi,vz,p[,BR,Bphi,Bz]) without imposing floors."""
    m = _mesh(grid)
    V = m.volume if volume is None else volume
    magnetic = isinstance(grid, Field)
    if U.shape != (len(V), 5+magnetic) or not 1 < gamma < np.inf:
        raise ValueError("Expected cylindrical integrals and finite gamma > 1")
    if not np.isfinite(U).all() or np.any(U[:, 0] <= 0):
        raise FloatingPointError("Nonfinite integrals or nonpositive mass")
    v = U[:, 1:4]/U[:, :1]
    v[:, 1] /= m.radius
    internal = U[:, 4] - .5*U[:, 0]*(v*v).sum(axis=1)
    if magnetic:
        br, by = grid.B.T
        out = U[:, 5]/V
        B = np.column_stack((br, out*m.radius, by) if m.axisymmetric else (br, by, out))
        internal -= .5*V*(B*B).sum(axis=1)
    if not np.all(internal > 0):
        raise FloatingPointError("Nonpositive gas pressure, reduce the timestep")
    q = np.column_stack((U[:, 0]/V, v, (gamma-1)*internal/V))
    return np.column_stack((q, B)) if magnetic else q


def _share_heat(mesh, U, *, reject=None, max_layers=6, active=None):
    """Move thermal energy, preserving each ring's mass and all its momenta.

    Changes to a ring's R or Phi can exhaust the internal energy of cold
    orbiting gas. Divide each donor's heat among its needy face neighbors by
    area. If this fails, defer the local remesh or, for hydro only, try a
    larger connected stencil. Return total heat moved and the subset using
    more than one ring. Never add an energy floor.
    """
    mass = U[:, 0]
    if np.any(mass <= 0):
        raise FloatingPointError("Nonpositive mass")
    heat = U[:, 4]-.5*(U[:, 1]**2+(U[:, 2]/mesh.radius)**2+U[:, 3]**2)/mass
    bad = heat <= 0
    if active is not None:
        bad &= active
    if not bad.any():
        return 0., 0.
    i, j = mesh.i, mesh.j
    faces = bad[i] != bad[j]
    if active is not None:
        faces &= active[i] & active[j]
    a, b = i[faces], j[faces]
    donor = np.where(bad[a], b, a)
    receiver = np.where(bad[a], a, b)
    area = mesh.area[faces]
    weight = area/np.bincount(donor, area)[donor]
    share = weight*heat[donor]
    available = np.bincount(receiver, share, len(mass))
    insufficient = (heat+available) <= 0
    if active is not None:
        insufficient &= active
    if not insufficient.any():
        pooled_mass = mass+np.bincount(receiver, weight*mass[donor], len(mass))
        # Leave the recipient a tenth of the mixed specific thermal energy.
        target = .1*mass*(heat+available)/pooled_mass
        amount = np.divide(target-heat, available, out=np.zeros_like(heat), where=bad)
        transfer = share*amount[receiver]
        np.add.at(U[:, 4], donor, -transfer)
        np.add.at(U[:, 4], receiver, transfer)
        return transfer.sum(), 0.
    if reject is not None:
        reject[:] = insufficient
        return 0., 0.

    # Grow one face layer at a time, accounting for earlier withdrawals.
    moved = extended = 0.
    for cell in np.flatnonzero(bad):
        patch = np.arange(len(U)) == cell
        for depth in range(1, max_layers+1):
            faces = patch[i] | patch[j]
            patch[i[faces]] = True
            patch[j[faces]] = True
            if active is not None:
                patch &= active
            donors = patch & ~bad
            pool = heat[donors].sum()
            surplus = pool+heat[cell]
            if surplus > 1.e-12*abs(U[cell, 4]):
                target = .1*surplus*mass[cell]/(mass[cell]+mass[donors].sum())
                need = target-heat[cell]
                take = (need/pool)*heat[donors]
                U[donors, 4] -= take
                heat[donors] -= take
                U[cell, 4] += need
                moved += need
                if depth > 1:
                    extended += need
                break
        else:
            raise FloatingPointError("Insufficient nearby thermal energy, reduce timestep")
    return moved, extended


def adapt(grid, U, criterion, target, *, potential=None, remap_order=1, corrections=None, **kwargs):
    """Split or merge by mass, thermal energy, or a function of gas integrals.

    The criterion sees (m, m vR, m vphi, m vz, Egas). Overlaps transfer the
    actual angular momentum and full energy, including potential when supplied.
    """
    m = _mesh(grid)
    gas = U[:, :5].copy()
    gas[:, 2] /= m.radius
    if isinstance(grid, Field):
        out = U[:, 5]/m.volume
        if m.axisymmetric:
            out *= m.radius
        gas[:, 4] -= .5*m.volume*((grid.B**2).sum(axis=1)+out**2)
    exclude = np.zeros(len(U), bool)
    for _ in range(3):
        new, V, split, merge = adapt_mesh(m, U, criterion, target, criterion_state=gas,
                                         potential=potential, remap_order=remap_order,
                                         exclude=exclude, **kwargs)
        if new is m:
            return grid, U, 0, 0
        if not m.segments or isinstance(grid, Field):
            break
        reject = np.zeros(len(V), bool)
        moved, _ = _share_heat(new, V, reject=reject)
        if not reject.any():
            if corrections is not None:
                corrections["remap"] += moved
            break
        # An unresolved cold orbit may have insufficient internal energy
        # for a split. Defer this local change without blocking the halo.
        affected = cKDTree(m.points).query_ball_point(new.center[reject], 2*new.h[reject])
        exclude[np.concatenate(affected).astype(int)] = True
        if corrections is not None:
            corrections["deferred"] += reject.sum()
    else:
        return grid, U, 0, 0
    changed = grid.remap(new) if isinstance(grid, Field) else new
    try:
        # Only the sign of the thermal energy matters for admissibility.
        primitive(changed, V, 5/3)
    except FloatingPointError:
        warnings.warn("Rejected cylindrical remesh with inadmissible gas state", RuntimeWarning)
        return grid, U, 0, 0
    return changed, V, split, merge


def _motion(m, q, gamma):
    fast = np.sqrt((gamma*q[:, 4]+(q[:, 5:]**2).sum(axis=1))/q[:, 0])
    v = q[:, [1, 3 if m.axisymmetric else 2]]
    w = v.copy()
    correction = (fast/np.sqrt(m.cross_section))[:, None]*(m.area_center-m.sites)
    if not m.axisymmetric:
        w[:, 1] *= m.scale/m.radius
        # A nearly rectangular orbiting lattice can reorganize into staggered
        # rows from infinitesimal noise alone. Leave well-centered rings alone.
        offset = np.linalg.norm(m.area_center-m.sites, axis=1)/np.sqrt(m.cross_section)
        correction *= np.clip((offset-.02)/.04, 0., 1.)[:, None]
    w += correction
    # Keep the first row of generators on each boundary at fixed normal distance.
    radial = (m.kind == INNER) | (m.kind == OUTER)
    axial = (m.kind == LOWER) | (m.kind == UPPER)
    w[m.i[radial], 0] = 0.
    w[m.i[axial], 1] = 0.
    if m.segments:
        # A spherical inflow converges towards the axis. Extrapolate v_R/R
        # to the generators there, rather than pinning a cylindrical column.
        w = v.copy()
        w[:, 0] *= m.sites[:, 0]/m.radius
        # Keep sites from piling up at a radiative shock. The gas still
        # crosses each face at the full Riemann speed relative to the mesh.
        speed = np.linalg.norm(w, axis=1)
        w *= (fast/np.maximum(fast, speed))[:, None]
        w += (np.maximum(fast, speed)/m.h)[:, None]*(m.area_center-m.sites)
        r = np.linalg.norm(m.sites, axis=1)
        w /= (1+(2*m.h/r)**2)[:, None]
        # A converging pair can have finite cell areas as the two sites
        # coalesce. The face rotation rate then diverges as 1/separation.
        # Give such sites common drift and a small normal separation speed.
        # Only the mesh velocity changes. The Riemann states are untouched.
        wall = m.i[m.kind == SPHERE]
        close = m.inside & (m.distance < .005*np.minimum(m.h[m.i], m.h[m.j]))
        for f in np.flatnonzero(close):
            i, j = m.i[f], m.j[f]
            mean = 0. if i in wall or j in wall else .5*(w[i]+w[j])
            drift = .1*min(fast[i], fast[j])*m.bisector[f]
            w[i], w[j] = mean-drift, mean+drift
        w[wall] = 0.
    return w, v, fast


def _force(m, potential):
    h = np.repeat(np.sqrt(m.cross_section)[:, None], 2, axis=1)/m.units
    return gravity.force(potential, m.centroid, h)


def timestep(grid, U, gamma, cfl=.3, *, potential=None, conductivity=0., viscosity=0.,
             parallel_conductivity=0.):
    """ALE wave, mesh distortion, rotational and external acceleration limits."""
    if not 0 < cfl <= 1:
        raise ValueError("Require 0 < cfl <= 1")
    m = _mesh(grid)
    q = primitive(grid, U, gamma)
    w, velocity, fast = _motion(m, q, gamma)
    speed = m.speed(w)

    def signal(k):
        return fast[k]+abs((velocity[k]*m.normal).sum(axis=1)-speed)

    rate = m.area*np.maximum(signal(m.i), signal(m.j))
    mask = m.inside
    total = np.bincount(m.i, rate, len(q)) + np.bincount(m.j[mask], rate[mask], len(q))
    strain = np.linalg.norm(w[m.i]-w[m.j], axis=1)/m.distance
    omega = abs(q[:, 2])/m.radius
    _, diffusion = cyltransport.coefficients(m, q, U[:, 0], gamma, conductivity, viscosity,
                                             parallel_conductivity)
    dt = cfl/(max(np.max(total/(2*m.volume)), strain.max(), omega.max()) + diffusion)
    accel = np.zeros_like(w) if potential is None else _force(m, potential)
    if not m.axisymmetric:
        accel[:, 1] /= m.radius
    accel[:, 0] += q[:, 2]**2/m.radius
    if q.shape[1] == 8:
        accel[:, 0] -= q[:, 6]**2/(m.radius*q[:, 0])
    return min(dt, gravity.limit(accel, m.h, cfl))


def _variables(q, radius, rz, pinch):
    """Use regular variables on the axis and current-free fields in a disk."""
    u = q.copy()
    u[:, 2] /= radius
    if rz:
        u[:, 1] /= radius
    if q.shape[1] == 8:
        # Bphi/R is regular at the axis and constant for a linear pinch.
        # In a gravitating annulus, R Bphi is constant for a current-free field.
        if rz or pinch:
            u[:, 6] /= radius
        else:
            u[:, 6] *= radius
        if rz:
            u[:, 5] /= radius
    if pinch:
        u[:, 4] -= .5*q[:, 0]*q[:, 2]**2
        if q.shape[1] == 8:
            u[:, 4] += q[:, 6]**2
    return u


@partial(jax.jit, static_argnames=("rz", "pinch", "taper"))
def _flux(u, q, gamma, i, j, di, dj, normal, area, speed, rf, rotation, bn, inside, reference, *,
          rz, pinch, fallback=None, taper=0.):
    """PLM in the chart, then solve in a locally orthonormal physical frame."""
    magnetic = u.shape[1] == 8
    # A one-sided exterior face gives no new sample for the slope or limiter.
    left, right = _plm(u, i, j, di, dj, area*inside, taper=taper)

    def physical(side, cell):
        if reference is not None:
            side = side + reference
        if fallback is not None:
            # In a supersonic collapse use bounded physical velocities.
            # Limit density and pressure excursions relative to the donor:
            # a thin low-density cell cannot supply its dense neighbor's flux.
            base = q[cell]
            change = side-base
            ratio = jnp.maximum(abs(change[:, 0])/base[:, 0], abs(change[:, 4])/base[:, 4])
            side = base+change/jnp.maximum(1., 1.1*ratio[:, None])
            side = jnp.where(fallback[:, None], base, side)
        else:
            side = side.at[:, 2].multiply(rotation)
        if rz and fallback is None:
            side = side.at[:, 1].multiply(rf)
        if magnetic:
            side = side.at[:, 6].multiply(rf if (rz or pinch) else 1/rf)
            if rz:
                side = side.at[:, 5].multiply(rf)
        if pinch:
            side = side.at[:, 4].add(.5*side[:, 0]*side[:, 2]**2)
            if magnetic:
                side = side.at[:, 4].add(-side[:, 6]**2)
        good = (side[:, 0] > 0) & (side[:, 4] > 0)
        side = jnp.where(good[:, None], side, q[cell])
        if rz:
            # HLLD expects the in-plane components first.
            side = side[:, [0, 1, 3, 2, 4, 5, 7, 6] if magnetic else [0, 1, 3, 2, 4]]
        return side

    left, right = physical(left, i), physical(right, j)
    # Diode exterior. No gas enters through an open end. Axis area is zero.
    vn = (left[:, 1:3]*normal).sum(axis=1)
    left = left.at[:, 1:3].add(-jnp.where(inside, 0., jnp.minimum(vn, 0.))[:, None]*normal)
    right = jnp.where(inside[:, None], right, left)
    if magnetic:
        flux, emf, bt, _, _ = hlld(left, right, normal, speed, bn, gamma)
        if rz:
            flux = flux.at[:, 5].divide(jnp.where(rf > 0, rf, 1.))
    else:
        flux = hllc(left, right, jnp.pad(normal, ((0, 0), (0, 1))), speed, gamma,
                    force_hlle=fallback)
        emf = bt = None
    if rz:
        flux = flux[:, [0, 1, 3, 2, 4, 5] if magnetic else [0, 1, 3, 2, 4]]
    flux = flux.at[:, 2].multiply(rf)
    return flux*area[:, None], emf, bt


def _induction(field, q, w, speed, bn, emf, bt):
    """Transport the flux potential with a Riemann EMF in each generator frame."""
    m, a = field.mesh, field.a
    tangent = m.normal[:, ::-1]*[-1., 1.]
    mask = m.inside
    idx = np.r_[m.i, m.j[mask]]
    face = np.r_[np.arange(len(m.i)), np.flatnonzero(mask)]
    velocity = w[idx]
    if not m.axisymmetric:
        velocity[:, 1] *= m.mid[face, 0]/m.scale
    e = (emf[face] + (speed[face]-(velocity*m.normal[face]).sum(axis=1))*bt[face]
         + (velocity*tangent[face]).sum(axis=1)*bn[face])
    area = m.area[face]
    rate = np.bincount(idx, e*area, len(q))/np.bincount(idx, area, len(q))
    r = m.sites[:, 0]
    if m.axisymmetric:
        rate = -2*(rate + w[:, 0]*a)/r
        grad = (2/r)[:, None]*np.column_stack((field.B[:, 1]-a, -field.B[:, 0]))
    else:
        rate -= w[:, 1]*field.radial_flux/m.period
        grad = np.column_stack((-field.B[:, 1], r*field.B[:, 0]/m.scale-field.radial_flux/m.period))

    # Remove grid-scale oscillations invisible to a vertex average. Only the
    # residual of the trapezoidal integral between neighboring sites is damped.
    i, j = m.i, m.j
    jump = a[j]-a[i]-.5*((grad[i]+grad[j])*m.link).sum(axis=1)
    alfven = np.sqrt((q[:, 5:]**2).sum(axis=1)/q[:, 0])
    damping = .25*m.length*np.maximum(alfven[i], alfven[j])*jump*mask
    return rate + m.net(damping)/m.cross_section


def _reference(equilibrium, x, q):
    """A specified stationary rotating atmosphere (rho,vphi,p) in R-z."""
    rho, vphi, p = equilibrium(*x.T)
    base = np.zeros((len(x), q.shape[1]))
    base[:, 0], base[:, 2], base[:, 4] = rho, vphi, p
    if not np.isfinite(base).all() or np.any(base[:, [0, 4]] <= 0):
        raise ValueError("Equilibrium requires finite rotation, positive density and pressure")
    return base


def _rhs(grid, U, q, w, gamma, speed, potential, equilibrium, laws, dt, boundary=None, troubled=None,
         *, active=None, skip_cut=False, taper=0.):
    m = _mesh(grid)
    rz = m.axisymmetric
    magnetic = isinstance(grid, Field)
    i, j = m.i, m.j
    # R*^2 = integral R^3 dl / integral R dl on the straight meridional face.
    # This integrates rigid rotation and a linear toroidal pinch exactly.
    rf = np.hypot(m.mid[:, 0], .5*m.delta[:, 0]) if rz else m.mid[:, 0]
    pinch = potential is None and equilibrium is None
    u = _variables(q, m.radius, rz, pinch)
    if boundary is not None:
        if magnetic or not m.segments or equilibrium is not None:
            raise ValueError("A spherical reservoir requires a spherical hydro mesh without a reference")
        u, rf, pinch = q, m.face[:, 0], False
    acceleration = None if potential is None else _force(m, potential)
    rotation = rf
    if not rz and acceleration is not None and np.all(acceleration[:, 0] < 0):
        # In an attractive potential reconstruct Omega/Omega_circ. Differential
        # rotation across an oblique sliding face is then shared by both sides.
        # Preserve zero velocity and either sense of rotation.
        x = m.native(m.face)
        dr = 1.e-4*np.sqrt(m.cross_section[i])
        lo, hi = x.copy(), x.copy()
        lo[:, 0] = np.maximum(m.low[0], rf-dr)
        hi[:, 0] = np.minimum(m.high[0], rf+dr)
        slope = (gravity.values(potential, hi)-gravity.values(potential, lo))/(hi[:, 0]-lo[:, 0])
        if np.all(slope > 0):
            u[:, 2] /= np.sqrt(-acceleration[:, 0]/m.radius)
            rotation = np.sqrt(rf*slope)
    reference = None
    if equilibrium is not None:
        if not rz or potential is None:
            raise ValueError("A rotating reference atmosphere requires R-z and a potential")
        base = _reference(equilibrium, m.centroid, q)
        face = _reference(equilibrium, m.native(m.face), q)
        u -= _variables(base, m.radius, True, False)
        reference = _variables(face, np.where(rf > 0, m.face[:, 0], 1.), True, False)

    # Allow one extra edge per corner of the faceted spherical boundary.
    capacity = batch_size(len(q))
    count = 3*capacity+1+m.segments
    def pad(a, count=count):
        return np.pad(a, ((0, count-len(a)),) + ((0, 0),)*(a.ndim-1), mode="edge")

    di, dj = m.face_vectors()
    di[~m.inside] = dj[~m.inside] = 0.
    bn = None
    if magnetic:
        bn = np.divide(grid.flux, m.area, out=np.zeros_like(m.area), where=m.area > 0)
    # Padding repeats a real displacement but must give the limiter zero weight.
    faces = list(map(pad, (i, j, di, dj, m.normal, m.area)))
    for a in (faces[2], faces[3], faces[5]):
        a[len(i):] = 0.
    states = pad(q, capacity)
    flux, emf, bt = _flux(pad(u, capacity), states, gamma, *faces, pad(speed), pad(rf), pad(rotation),
                          None if bn is None else pad(bn), pad(m.inside),
                          None if reference is None else pad(reference), rz=rz, pinch=pinch,
                          fallback=None if troubled is None else pad(troubled[i] | troubled[j]), taper=taper)
    flux = np.asarray(flux)[:len(i)]
    if boundary is not None:
        # The characteristic state at the stationary boundary already solves
        # the boundary Riemann problem. Integrate its physical flux exactly once.
        k = m.kind == SPHERE
        if active is not None:
            k &= active[i]
        rho, vr, vp, vz, pressure = boundary(m, q, k).T
        nr, nz = m.normal[k].T
        flow = m.area[k]*rho*(vr*nr+vz*nz)
        force = m.area[k]*pressure
        h = gamma/(gamma-1)*pressure/rho + .5*(vr**2+vp**2+vz**2)
        flux = flux.copy()
        flux[k] = np.column_stack((flow, flow*vr+force*nr, flow*m.face[k, 0]*vp,
                                   flow*vz+force*nz, flow*h))
        if active is not None:
            # Keep the full PLM stencil. Only the fine side integrates a cut
            # face, contributing equal and opposite fluxes to both owners.
            keep = (active[i] & active[j]) if skip_cut else (active[i] | active[j])
            flux[~keep] = 0.
    transport, diffusion = cyltransport.coefficients(m, q, U[:, 0], gamma, *laws)
    hoop = 0.
    if transport is not None:
        if dt*diffusion > 1.:
            raise FloatingPointError("Explicit diffusion limit exceeded, reduce the timestep")
        face_k, mu = transport
        conduction = None
        if face_k.shape[1] == 3:
            B = states[:, [5, 7, 6]] if rz else states[:, 5:]
            heat_capacity = pad(U[:, 0]/((gamma-1)*dt), capacity)
            conduction = (B, pad(bn), heat_capacity)
        # Insulating, stress-free walls have no exterior gradient samples.
        area = faces[-1]*pad(m.inside)
        face_k = np.pad(face_k, ((0, count-len(i)), (0, 0)))
        transfer, stress = cyltransport.flux(states, pad(m.radius, capacity), m.scale, pad(mu, capacity),
                                            *faces[:-1], area, pad(rf), face_k, conduction, rz=rz)
        flux = flux.copy()
        flux[:, 1:5] -= np.asarray(transfer)[:len(i)]
        hoop = np.asarray(stress)[:len(q)]
    da = None
    if magnetic:
        da = _induction(grid, q, w, speed, bn, np.asarray(emf)[:len(i)], np.asarray(bt)[:len(i)])
    change = -np.column_stack([m.net(f) for f in flux.T])

    # Radial curvature source, integrated over dR ds without an extra R.
    measure = m.factor*m.cross_section
    r2 = (m.volume/measure)*m.radius
    omega2 = (q[:, 2]/m.radius)**2
    k2 = (q[:, 6]/m.radius)**2 if magnetic else 0.
    bp2 = q[:, 5]**2+q[:, 7]**2 if magnetic else 0.
    source = q[:, 4] + .5*bp2 + (q[:, 0]*omega2-.5*k2)*r2
    if active is not None:
        source[~active] = 0.
    if pinch:
        source += (.5*q[:, 0]*omega2-k2)*(r2-m.radius**2)
    change[:, 1] += measure*(source-hoop)

    torque = 0.
    out = flux[~m.inside].sum(axis=0)
    if potential is not None:
        force = U[:, :1]*acceleration
        if active is not None:
            force[~active] = 0.
        if equilibrium is not None:
            # Subtract analytic reference sources, then put back their common
            # pressure flux. A physical perturbation still feels full gravity.
            force -= (m.volume*base[:, 0])[:, None]*acceleration
            force[:, 0] -= measure*(base[:, 4]+base[:, 0]*(base[:, 2]/m.radius)**2*r2)
            for k in (0, 1):
                force[:, k] += m.net(m.area*m.normal[:, k]*face[:, 4])
        change[:, 1] += force[:, 0]
        change[:, 3 if rz else 2] += force[:, 1]
        if not rz:
            torque = force[:, 1].sum()
        phi = gravity.values(potential, m.centroid)
        pf = gravity.values(potential, m.native(m.face))
        into = m.inside
        mf = flux[:, 0]
        change[:, 4] -= np.bincount(i, mf*(pf-phi[i]), len(q))
        change[:, 4] += np.bincount(j[into], (mf*(pf-phi[j]))[into], len(q))
        out[4] += pf[~into] @ mf[~into]
    return change, da, np.array([out[0], out[2], out[4], torque])


def step(grid, U, dt, gamma, *, potential=None, equilibrium=None, budget=False, boundary=None,
         conductivity=0., viscosity=0., parallel_conductivity=0., _region=None):
    """Advance one moving PLM/Heun step with a static external potential.

    The optional return is the time integral of outward mass, angular momentum,
    energy including potential, and imposed gravitational torque.
    For spherical hydro, boundary(mesh, primitives, face_mask) supplies the
    primitive trace at the fixed outer surface at both stages.
    """
    if not 0 < dt < np.inf:
        raise ValueError("Require a positive finite timestep")
    m = _mesh(grid)
    q = primitive(grid, U, gamma)
    w, _, _ = _motion(m, q, gamma)
    active = None if _region is None else _region.active
    if _region is None:
        new = m.rebuild(m.points + dt*w/m.units)
        s0, s1 = _face_speeds(m, new, w, dt)
    else:
        new, s0, s1 = _region.move(m, w, dt)
    volume = m.volume + dt*_volume_rate(m, s0)
    if active is not None:
        # The slow predictor omits cut faces handled by the fast clock.
        volume += dt*_region.cut_rate
        volume[~active] = new.volume[~active]
    if np.any(volume <= 0):
        raise FloatingPointError("Nonpositive predicted volume, reduce the timestep")
    laws = conductivity, viscosity, parallel_conductivity
    if potential is not None:
        dphi = gravity.values(potential, new.centroid) - gravity.values(potential, m.centroid)
    troubled = np.zeros(len(U), bool) if boundary is not None else None

    def flag(state):
        mass = state[:, 0]
        twice_ke = state[:, 1]**2+(state[:, 2]/new.radius)**2+state[:, 3]**2
        heat = .25*mass*q[:, 4]/((gamma-1)*q[:, 0])
        bad = (mass < .25*U[:, 0]) | (2*mass*(state[:, 4]-heat) < twice_ke)
        return bad if active is None else bad & active

    def rhs(stage, state, gas, speed):
        if _region is not None:
            return _region.rhs(stage, state, gas, speed, boundary, troubled)
        return _rhs(stage, state, gas, w, gamma, speed, potential, equilibrium, laws, dt,
                    boundary, troubled)

    for attempt in range(3):
        k1, a1, b1 = rhs(grid, U, q, s0)
        predicted = U + dt*k1
        if potential is not None:
            gravity.move_energy(predicted, 4, dphi)
        if active is not None:
            predicted[~active] = _region.ghost
        if boundary is not None:
            # Recompute both stages with shared first-order HLLE fluxes only
            # around cells at risk of losing all their mass or thermal energy.
            if attempt < 2 and (bad := flag(predicted) & ~troubled).any():
                troubled |= bad
                continue
            predictor_heat, predictor_extended_heat = _share_heat(new, predicted, active=active)
        stage = new if a1 is None else Field(new, grid.a+dt*a1, radial_flux=grid.radial_flux)
        q1 = primitive(stage, predicted, gamma, volume)
        k2, a2, b2 = rhs(stage, predicted, q1, s1)
        updated = U + (.5*dt)*(k1+k2)
        if potential is not None:
            gravity.move_energy(updated, 4, dphi, U, predicted)
        if active is not None:
            updated[~active] = _region.ghost
        if boundary is not None:
            if attempt < 2 and (bad := flag(updated) & ~troubled).any():
                troubled |= bad
                continue
            shared_heat, extended_heat = _share_heat(new, updated, active=active)
        break
    result = new if a1 is None else Field(new, grid.a+(.5*dt)*(a1+a2), radial_flux=grid.radial_flux,
                                         stencil=stage.stencil)
    primitive(result, updated, gamma)
    if budget:
        totals = dict(zip(("mass_out", "angular_out", "energy_out", "torque"), .5*dt*(b1+b2)))
        if active is not None and _region.incoming is None:
            # Only the accepted pair of stages contributes to the register.
            _region.collect(m, new, k1, k2, dt)
        if boundary is not None:
            totals.update(predictor_heat=predictor_heat, shared_heat=shared_heat,
                          predictor_extended_heat=predictor_extended_heat, extended_heat=extended_heat,
                          hlle_cells=int(troubled.sum()))
        return result, updated, totals
    return result, updated
