"""Conservative two-level stepping for the rotating subsonic R-z experiment.

The inner mesh takes short steps. A fixed band of generators keeps the
coarse/fine faces stationary between synchronization points. Only the fine
side solves those faces. Its integrated flux replaces the corresponding
part of the coarse update, including the flux of potential energy.
"""

from dataclasses import dataclass

import numpy as np

from . import cylindrical as cyl, gcl, rz_flux
from .cgm import GAMMA, cool, potential
from .cylmesh import SPHERE


def _grow(m, cells, depth=1):
    """Add complete face-neighbor rings without introducing diagonal links."""
    selected = cells.copy()
    for _ in range(depth):
        f = selected[m.i] | selected[m.j]
        selected[m.i[f]] = True
        selected[m.j[f]] = True
    return selected


def _match(a, b, ia, ib):
    """Reject an insufficient ghost stencil or motion across a fixed cut."""
    if (np.any(abs(a.volume[ia]-b.volume[ib]) > 2.e-11*a.volume[ia]) or
            np.any(abs(a.center[ia]-b.center[ib]) > 2.e-11*a.h[ia, None])):
        raise FloatingPointError("Inconsistent cells on the subcycle interface")


def _cut(m, active, ids=None):
    """List common edges with a consistent owner, ordering and orientation."""
    faces = np.flatnonzero(active[m.i] != active[m.j])
    i, j = m.i[faces], m.j[faces]
    sign = np.where(i < j, 1., -1.)
    pairs = np.column_stack((np.minimum(i, j), np.maximum(i, j)))
    order = np.lexsort(pairs.T[::-1])
    if ids is not None:
        pairs = ids[pairs]
    edges = np.column_stack((m.mid[faces], m.delta[faces]*sign[:, None]))
    return pairs[order], edges[order]


def _check_cut(m, active, cut, ids=None):
    """Moment agreement alone would miss a different set of face neighbors."""
    owners, edges = _cut(m, active, ids)
    expected, original = cut
    if not np.array_equal(owners, expected):
        raise FloatingPointError("Changed connectivity on the subcycle interface")
    # Compare lengths to the scale of the cut, including vanishingly short edges.
    scale = np.maximum(1., np.max(abs(original[:, :2]), axis=1))
    if np.any(abs(edges-original) > 128*np.finfo(float).eps*scale[:, None]):
        raise FloatingPointError("Moving face on the subcycle interface")


@dataclass
class Region:
    """One Heun update. Inactive cells supply a time-dependent PLM stencil."""

    native: bool
    active: np.ndarray | None = None
    fixed: np.ndarray | None = None
    seam: np.ndarray | None = None
    ghost: np.ndarray | None = None
    positions: np.ndarray | None = None
    incoming: np.ndarray | None = None
    exchange: np.ndarray | None = None
    cut: tuple | None = None
    ids: np.ndarray | None = None

    def move(self, m, w, dt):
        if self.active is not None:
            w[self.fixed | ~self.active] = 0.
        x = m.points + dt*w
        if self.positions is not None:
            x[~self.active] = self.positions
        new = m.rebuild(x)
        if self.active is not None:
            _match(m, new, self.seam, self.seam)
            _check_cut(new, self.active, self.cut, self.ids)
        a, b = gcl.face_speeds(m, new, w, dt, active=self.active)
        return new, a, b

    def rhs(self, m, U, q, speed, boundary, troubled):
        """Use the ordinary PLM slopes on both sides of an interface."""
        coarse = self.incoming is not None
        if self.native:
            k, _, budget = rz_flux.rhs(m, U, q, GAMMA, speed, potential, boundary, troubled,
                                      active=self.active, skip_cut=coarse)
        else:
            k, _, budget = cyl._rhs(m, U, q, None, GAMMA, speed, potential, None, (0., 0., 0.),
                                    0., boundary, troubled, active=self.active, skip_cut=coarse)
        if coarse:
            k += self.incoming
            k[:, 4] -= potential(*m.centroid.T)*self.incoming[:, 0]
        return k, None, budget

    def collect(self, old, new, k1, k2, dt):
        """Store transfer into the inactive cells in total-energy variables."""
        ids = ~self.active
        a, b = k1[ids], k2[ids]
        a[:, 4] += potential(*old.centroid[ids].T)*a[:, 0]
        b[:, 4] += potential(*new.centroid[ids].T)*b[:, 0]
        self.exchange = (.5*dt)*(a+b)


def _ghost_prediction(m, U, q, mask, dt, boundary, native):
    """Euler endpoint, including cooling, for linear time interpolation.

    These two outer rings are stationary and outside the sink. The predictor
    is only used to reconstruct states. It never enters the gas budget.
    """
    region = Region(native, active=mask)
    k, _, _ = region.rhs(m, U, q, np.zeros_like(m.area), boundary, np.zeros(len(U), bool))
    predicted = U.copy()
    predicted[mask] += dt*k[mask]
    predicted, _ = cool(m, predicted, dt, active=mask)
    return predicted-U


def _limits(m, U, fixed):
    q = cyl.primitive(m, U, GAMMA)
    w, _, _ = cyl._motion(m, q, GAMMA)
    w[fixed] = 0.
    return rz_flux.local_timestep(m, U, GAMMA, potential=potential, w=w)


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

    # Keep the entire sink region on the fast clock. Enlarge it where
    # necessary, especially at startup when the halo CFL can be restrictive.
    fine = _grow(m, (np.linalg.norm(m.centroid, axis=1) < 2.) | (local < count*dt))
    if fine[m.i[m.kind == SPHERE]].any():
        return single()
    halo = _grow(m, fine, 2) & ~fine
    seam = _grow(m, fine) & _grow(m, ~fine)
    fixed = _grow(m, seam, 2)
    local = _limits(m, U, fixed)
    cap = min(local[~fine].min(), count*local[fine].min(), limit)
    if cap <= dt*(1+eps):
        return single()

    # Two ghost rings supply both endpoint gradients. The third ring closes
    # their polygons, keeping the artificial outer wall out of the stencil.
    ids = np.flatnonzero(_grow(m, fine, 3))
    if len(ids) == len(U):
        return single()
    small = m.rebuild(m.points[ids], old_index=ids)
    inside = fine[ids]
    keep = (fine | halo)[ids]
    _match(m, small, ids[keep], keep)
    cut = _cut(m, fine)
    _check_cut(small, inside, cut, ids)
    if inside[small.i[small.kind == SPHERE]].any():
        raise FloatingPointError("The cropped mesh exposes active gas at its wall")
    q = cyl.primitive(m, U, GAMMA)
    V = U[ids].copy()
    V[~keep] = cyl.conserved(small, q[ids], GAMMA)[~keep]
    ghosts = ids[~inside]
    origin = V[~inside]
    delta = _ghost_prediction(m, U, q, halo, cap, boundary, native)[ghosts]
    part = Region(native, inside, fixed[ids] | ~inside, seam[ids], cut=cut, ids=ids)
    register = np.zeros_like(origin)
    elapsed = 0.
    for step in range(1, count+1):
        h = local[fine].min() if step == 1 else _limits(small, V, part.fixed)[inside].min()
        remaining = cap-elapsed
        if remaining <= h + eps*cap:
            h, elapsed = remaining, cap
        else:
            elapsed += h
        part.ghost = origin+(elapsed/cap)*delta
        small, V = advance(small, V, h, part)
        register += part.exchange
        if elapsed >= cap:
            break

    # Use the same integrated exchange in both coarse RK stages. The Heun
    # average then adds it exactly once. Complete the full tessellation only
    # at synchronization and verify every independently advanced inner cell.
    incoming = np.zeros_like(U)
    incoming[ghosts] = register/elapsed
    outer = Region(native, ~fine, fixed, seam, ghost=V[inside],
                   positions=small.points[inside], incoming=incoming, cut=cut)
    new, W = advance(m, U, elapsed, outer)
    _match(new, small, fine, inside)
    return new, W, elapsed, step
