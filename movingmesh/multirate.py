"""Conservative two-level PLM/Heun stepping on a moving R-z Voronoi mesh.

The fast side owns the interface Riemann problems. The slow side drifts
linearly and receives the same gas flux, swept volume and oriented area
integrals, indexed by generator rather than by a persistent Voronoi face.
"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, laplacian
from scipy.sparse.linalg import spsolve

from . import cylindrical as cyl, gcl, rz_flux
from .cgm import GAMMA, cool, potential
from .cylmesh import SPHERE

# Fraction of the cell's largest internal face below which a new neighbor
# enters the PLM bounds gradually. Use the same limiter on both clocks.
PLM_TAPER = 1/8


def _grow(m, cells, depth=1):
    """Add complete face-neighbor rings without introducing diagonal links."""
    selected = cells.copy()
    for _ in range(depth):
        f = selected[m.i] | selected[m.j]
        selected[m.i[f]] = True
        selected[m.j[f]] = True
    return selected


def _match(a, b, ia, ib):
    """Reject an insufficient ghost stencil at synchronization."""
    if (np.any(abs(a.volume[ia]-b.volume[ib]) > 2.e-11*a.volume[ia]) or
            np.any(abs(a.center[ia]-b.center[ib]) > 2.e-11*a.h[ia, None])):
        raise FloatingPointError("Inconsistent cells on the subcycle interface")


def _patch(m, fine):
    """Use one connected slow region so its prescribed sweep is compatible."""
    # Do not let two clocks partition the same physical boundary. A change
    # of wall owner mid-step would leave a net unpaired oriented area.
    wall = m.i[m.kind == SPHERE]
    if fine[wall].any():
        rim = np.zeros_like(fine)
        rim[wall] = True
        fine = fine | _grow(m, rim)
    if fine.all():
        return fine
    slow = m.inside & ~fine[m.i] & ~fine[m.j]
    i, j = m.i[slow], m.j[slow]
    graph = coo_matrix((np.ones(len(i), bool), (i, j)), shape=(len(fine), len(fine)))
    _, group = connected_components(graph, directed=False)
    return group != np.bincount(group[~fine]).argmax()


def _moments(m, speed, fine):
    """Outward (A_R, A_z, A w_n) on the coarse side of the current cut."""
    f = np.flatnonzero(fine[m.i] != fine[m.j])
    left = fine[m.i[f]]
    cell = np.where(left, m.j[f], m.i[f])
    area = np.where(left, -m.area[f], m.area[f])
    values = (m.normal[f, 0], m.normal[f, 1], speed[f])
    return np.column_stack([np.bincount(cell, area*x, len(fine)) for x in values])


def _area_flux(old, new, fine, defect, q):
    """Close the oriented surface of each coarse space-time cell.

    Replacing a coarse trapezoid by several fine ones changes the pressure
    and advection quadrature even with exact volume closure. Balance the
    radial pressure source locally. Route the axial residual in opposite
    pairs through the first ring of coarse neighbors, preserving all global
    budgets. The centered physical flux multiplies a small area difference.
    """
    change = np.zeros((len(q), 5))
    change[:, 1] = defect[:, 0]*q[:, 4]
    dz = defect[:, 1]
    if not dz.any():
        return change
    touched = dz != 0.
    edges = []
    for m in (old, new):
        i, j = m.i, m.j
        use = m.inside & ~fine[i] & ~fine[j] & (touched[i] | touched[j]) & (m.area > 0.)
        edges.append((i[use], j[use], m.area[use]))
    i, j, area = (np.concatenate(a) for a in zip(*edges))
    cells, index = np.unique(np.r_[i, j, np.flatnonzero(touched)], return_inverse=True)
    count = len(i)
    i, j = index[:count], index[count:2*count]
    graph = coo_matrix((area, (i, j)), shape=(len(cells), len(cells)))
    graph = (graph+graph.T).tocsr()
    _, group = connected_components(graph, directed=False)
    if np.max(abs(np.bincount(group, dz[cells]))) > 2.e-12*area.sum():
        raise FloatingPointError("Disconnected axial area correction")
    free = np.ones(len(cells), bool)
    free[np.unique(group, return_index=True)[1]] = False
    phi = np.zeros(len(cells))
    L = laplacian(graph).tocsr()
    phi[free] = spsolve(L[free][:, free], dz[cells[free]])
    weight = area*(phi[i]-phi[j])
    rho, vr, vp, vz, p = q[cells].T
    h = GAMMA/(GAMMA-1)*p/rho + .5*(vr**2+vp**2+vz**2) + potential(*old.centroid[cells].T)
    flux = (rho*vz)[:, None]*np.column_stack((np.ones_like(vr), vr, old.radius[cells]*vp, vz, h))
    flux[:, 3] += p
    pair = (.5*weight)[:, None]*(flux[i]+flux[j])
    np.add.at(change, cells[i], pair)
    np.add.at(change, cells[j], -pair)
    return change


@dataclass
class Region:
    """A global update or one side of a synchronization interval."""

    native: bool
    active: np.ndarray | None = None
    incoming = None
    cut_rate = 0.

    def move(self, m, w, dt):
        new = m.rebuild(m.points+dt*w)
        return new, *gcl.face_speeds(m, new, w, dt)

    def rhs(self, m, U, q, speed, boundary, troubled):
        """Use the ordinary PLM slopes on both sides of an interface."""
        coarse = self.incoming is not None
        if self.native:
            k, _, budget = rz_flux.rhs(m, U, q, GAMMA, speed, potential, boundary, troubled,
                                      active=self.active, skip_cut=coarse, taper=PLM_TAPER)
        else:
            k, _, budget = cyl._rhs(m, U, q, None, GAMMA, speed, potential, None, (0., 0., 0.),
                                    0., boundary, troubled, active=self.active, skip_cut=coarse,
                                    taper=PLM_TAPER)
        if coarse:
            rate = self.incoming[0] if m is self.start else self.incoming[1]
            ids = self.owners
            k[ids] += rate
            k[ids, 4] -= potential(*m.centroid[ids].T)*rate[:, 0]
        return k, None, budget


class Fine(Region):
    """Moving patch with a linearly predicted, co-moving ghost stencil."""

    def __init__(self, native, m, U, ids, fine, halo, w, rate, physical):
        super().__init__(native, fine[ids])
        self.artificial = not physical
        self.rim = ~(fine | halo)[ids]
        self.owners = ids[~self.active]
        self.drift = w[self.owners]
        self.base = m.points[self.owners]
        self.origin = U[self.owners]/m.volume[self.owners, None]
        self.origin[self.rim[~self.active], 2] /= m.radius[ids[self.rim]]
        self.phi = potential(*m.centroid[self.owners].T)
        self.rate = rate[self.owners]
        self.first = None
        self.exchange = np.zeros_like(self.origin)
        self.geometry = np.zeros((len(ids), 3))

    def move(self, m, w, dt):
        ghost = ~self.active
        w[ghost] = self.drift
        x = m.points+dt*w
        x[ghost] = self.base+self.elapsed*self.drift
        new = m.rebuild(x)
        self.stencil = _grow(new, self.active, 2)
        exposed = self.artificial and self.stencil[new.i[new.kind == SPHERE]].any()
        if exposed or self.stencil[self.rim].any():
            raise FloatingPointError("Moving patch exhausted its ghost stencil")
        self.ghost = self.origin+self.elapsed*self.rate
        self.ghost[:, 4] -= self.ghost[:, 0]*(potential(*new.centroid[ghost].T)-self.phi)
        # The artificial rim closes polygons only. Its centroid may be far
        # outside the real cell. Give it the original primitive state.
        rim = self.rim[ghost]
        self.ghost[rim] = self.origin[rim]
        self.ghost[rim, 2] *= new.radius[self.rim]
        self.ghost *= new.volume[ghost, None]
        a, b = gcl.face_speeds(m, new, w, dt, active=self.active, open_cut=True)
        self.before = _moments(m, a, self.active)
        self.after = _moments(new, b, self.active)
        return new, a, b

    def collect(self, old, new, k1, k2, dt):
        """Only accepted stages enter the integral of E + mass times Phi."""
        ids = ~self.active
        a, b = k1[ids], k2[ids]
        a[:, 4] += potential(*old.centroid[ids].T)*a[:, 0]
        b[:, 4] += potential(*new.centroid[ids].T)*b[:, 0]
        if self.first is None:
            self.first = a
            self.initial = self.before
        self.exchange += (.5*dt)*(a+b)
        self.geometry += (.5*dt)*(self.before+self.after)


class Coarse(Region):
    """Close the remaining volume change on slow-slow faces only."""

    def __init__(self, m, w, fine, part, small, V, area_flux):
        super().__init__(part.native, ~fine)
        self.start, self.drift = m, w
        self.ghost, self.positions = V[part.active], small.points[part.active]
        self.owners = part.owners
        self.swept = np.zeros(len(fine))
        self.swept[self.owners] = part.geometry[~part.active, 2]
        self.cut_rate = np.zeros(len(fine))
        self.cut_rate[self.owners] = part.initial[~part.active, 2]
        # The predictor sees the actual initial flux. The corrector gets
        # twice the time average minus this rate so Heun counts it once.
        average = part.exchange/part.elapsed + area_flux[~part.active]
        self.incoming = (part.first, 2*average-part.first)

    def move(self, m, w, dt):
        x = m.points+dt*self.drift
        x[~self.active] = self.positions
        new = m.rebuild(x)
        speed = gcl.face_speeds(m, new, self.drift, dt, active=self.active, cut_volume=self.swept)
        return new, *speed


def _ghost_prediction(m, U, q, w, mask, dt, boundary, native):
    """First derivative of conserved densities along the moving cells.

    Subtract U dV/V before extrapolating. A spatially uniform moving gas
    then remains uniform in the ghost cells, even on a deforming patch.
    The potential drop to the actual centroid is applied at each substep.
    """
    region = Region(native, active=mask)
    speed = m.speed(w)
    k, _, _ = region.rhs(m, U, q, speed, boundary, np.zeros(len(U), bool))
    predicted = U.copy()
    rate = cyl._volume_rate(m, speed)/m.volume
    predicted[mask] += dt*(k[mask]-U[mask]*rate[mask, None])
    predicted, _ = cool(m, predicted, dt, active=mask)
    return (predicted-U)/(dt*m.volume[:, None])


def cycle(m, U, limit, count, native, boundary, advance):
    """Advance through at most count fine steps, synchronizing before adaptation.

    The caller stores source terms, boundary fluxes and work counts
    tentatively until this entire interval has succeeded. A failed interval
    can therefore be retried from the original mesh and conserved arrays.
    """
    local = rz_flux.local_timestep(m, U, GAMMA, potential=potential)
    eps = 8*np.finfo(float).eps
    dt = local.min()
    if limit <= dt*(1+eps):
        dt = limit

    def single():
        new, V = advance(m, U, dt, Region(native))
        return new, V, dt, 1

    if count == 1 or limit <= dt:
        return single()

    # Keep the entire sink region and one ring around short-CFL cells fast.
    fine = _grow(m, (np.linalg.norm(m.centroid, axis=1) < 2.) | (local < count*dt))
    fine = _patch(m, fine)
    if fine.all():
        return single()
    cap = min(count*dt, limit)
    # PLM uses two rings. Predict a third in case a new face shortens a
    # path, then close those polygons with two sacrificial rings.
    halo = _grow(m, fine, 3) & ~fine
    ids = np.flatnonzero(_grow(m, fine | halo, 2))
    if len(ids) == len(U):
        return single()
    physical = (fine | halo)[m.i[m.kind == SPHERE]].any()
    if physical:
        small = m.rebuild(m.points[ids], old_index=ids)
    else:
        # A distant artificial wall with a face centered on the equator
        # avoids nearly zero arcs on reflection-symmetric extruded rim cells.
        sides = m.segments | 1
        radius = m.high[0]/np.cos(.5*np.pi/sides)
        small = cyl.Mesh.sphere(m.points[ids], radius, sides, incremental=m.incremental)
    keep = (fine | halo)[ids]
    _match(m, small, ids[keep], keep)
    q = cyl.primitive(m, U, GAMMA)
    w, _, _ = cyl._motion(m, q, GAMMA)
    V = U[ids].copy()
    V[~keep] = cyl.conserved(small, q[ids], GAMMA)[~keep]
    rate = _ghost_prediction(m, U, q, w, halo, cap, boundary, native)
    part = Fine(native, m, U, ids, fine, halo, w, rate, physical)
    start = small
    elapsed = 0.
    for step in range(1, count+1):
        if step == 1:
            h = dt
        else:
            velocity, _, _ = cyl._motion(small, cyl.primitive(small, V, GAMMA), GAMMA)
            velocity[~part.active] = part.drift
            limits = rz_flux.local_timestep(small, V, GAMMA, potential=potential, w=velocity)
            h = limits[part.active].min()
        remaining = cap-elapsed
        if remaining <= h + eps*cap:
            h, elapsed = remaining, cap
        else:
            elapsed += h
        part.elapsed = elapsed
        small, V = advance(small, V, h, part)
        if elapsed >= cap:
            break

    defect = part.geometry[:, :2]/elapsed - .5*(part.initial[:, :2]+part.after[:, :2])
    area_flux = _area_flux(start, small, part.active, defect, q[ids])
    outer = Coarse(m, w, fine, part, small, V, area_flux)
    new, W = advance(m, U, elapsed, outer)
    _match(new, small, ids[part.stencil], part.stencil)
    return new, W, elapsed, step
