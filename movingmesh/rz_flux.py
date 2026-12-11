"""Compact FP64 fluxes and local CFL limits for spherical R-z cooling flows."""

import numpy as np

from . import _rz_flux, gravity
from .cylmesh import SPHERE


def rhs(m, U, q, gamma, speed, potential, boundary, troubled, *, active=None,
        return_flux=False, skip_cut=False, taper=0.):
    """Evaluate one spherical hydro stage with the same conventions as cylindrical._rhs.

    Resolve every face touching an active cell and give both endpoints their
    signed contribution. Only active cells receive gravity and curvature
    sources. The optional face array includes potential energy, follows i to j
    and is zero on unresolved faces. Cell energy rates refer to gas alone.
    Set skip_cut to replace active/inactive interfaces with a fine-step register.
    """
    n = len(m.volume)
    if not m.segments or q.shape != (n, 5) or U.shape != q.shape or speed.shape != m.i.shape:
        raise ValueError("Expected a spherical hydro mesh, states and one speed per face")
    if active is None:
        active = np.ones(n, bool)
    if troubled is None:
        troubled = np.zeros(n, bool)
    if active.shape != (n,) or active.dtype != bool or troubled.shape != (n,):
        raise ValueError("Expected one active and troubled flag per cell")
    flux = _rz_flux.flux(q, gamma, m.i, m.j, m.inside, m.face, m.normal, m.area,
                         m.center, m.sites, m.link, speed, troubled, active, skip_cut, taper)
    # The characteristic trace solves the stationary boundary problem directly.
    wall = m.kind == SPHERE
    wall[wall] = active[m.i[wall]]
    if wall.any():
        rho, vr, vp, vz, p = boundary(m, q, wall).T
        nr, nz = m.normal[wall].T
        mass = m.area[wall]*rho*(vr*nr + vz*nz)
        force = m.area[wall]*p
        h = gamma/(gamma-1)*p/rho + .5*(vr**2 + vp**2 + vz**2)
        flux[wall] = np.column_stack((mass, mass*vr+force*nr, mass*m.face[wall, 0]*vp,
                                      mass*vz+force*nz, mass*h))

    if np.count_nonzero(active) < n//4:
        # In the ghost predictor only a thin band of cells needs a force.
        # Include both sides of every resolved face in its potential drop.
        faces = active[m.i] & active[m.j] if skip_cut else active[m.i] | active[m.j]
        cells = active.copy()
        cells[m.i[faces]] = cells[m.j[faces]] = True
        phi = np.zeros(n)
        pf = np.zeros(len(faces))
        phi[cells] = gravity.values(potential, m.centroid[cells])
        pf[faces] = gravity.values(potential, m.face[faces])
        a = np.flatnonzero(active)
    else:
        phi = gravity.values(potential, m.centroid)
        pf = gravity.values(potential, m.face)
        a = slice(None)
    change = _rz_flux.scatter(flux, m.i, m.j, m.inside, phi, pf)
    measure = m.factor*m.cross_section[a]
    r2 = (m.volume[a]/measure)*m.radius[a]
    source = q[a, 4] + q[a, 0]*(q[a, 2]/m.radius[a])**2*r2
    force = U[a, :1]*gravity.force(potential, m.centroid[a], m.h[a])
    change[a, 1] += active[a]*measure*source
    change[a, 1] += active[a]*force[:, 0]
    change[a, 3] += active[a]*force[:, 1]
    mf = flux[:, 0]
    out = flux[wall].sum(axis=0)
    out[4] += pf[wall] @ mf[wall]
    budget = np.array([out[0], out[2], out[4], 0.])
    if return_flux:
        flux[:, 4] += pf*mf
        return change, None, budget, flux
    return change, None, budget


def local_timestep(m, U, gamma, cfl=.3, *, potential, w=None):
    """Per-cell ALE, strain, rotation and acceleration limits, including fixed sites."""
    from .cylindrical import _motion, primitive

    if not m.segments or not 0 < cfl <= 1:
        raise ValueError("Expected a spherical hydro mesh and 0 < cfl <= 1")
    if np.shape(U) != (len(m.volume), 5):
        raise ValueError("Expected one five-component hydro state per cell")
    q = primitive(m, U, gamma)
    if w is None:
        w, _, sound = _motion(m, q, gamma)
    else:
        if w.shape != (len(q), 2):
            raise ValueError("Expected one meridional mesh velocity per cell")
        sound = np.sqrt(gamma*q[:, 4]/q[:, 0])
    accel = gravity.force(potential, m.centroid, m.h)
    swept = m.factor*m.mid[:, 0]*m.length
    return _rz_flux.limits(q, w, sound, m.i, m.j, m.inside, m.normal, m.area, m.bisector,
                           m.offset, m.distance, swept, m.volume, m.center, m.h, accel, cfl)
