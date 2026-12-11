"""Shared normal velocities for a moving meridional Voronoi mesh."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, laplacian
from scipy.sparse.linalg import spsolve

try:
    from . import _gcl
except ImportError:
    _gcl = None


def _direct(old, new, w, dt, active, open_cut=False, cut_volume=None):
    """Minimum area-weighted correction with one gauge per moving component."""
    a, b = old.speed(w), new.speed(w)
    i, j = np.r_[old.i, new.i], np.r_[old.j, new.j]
    area, speed = np.r_[old.area, new.area], np.r_[a, b]
    keep = active[i] | active[j] if open_cut else active[i] & active[j]
    use = np.r_[old.inside, new.inside] & (i != j) & keep & (area > 0.)
    speed[~use] = 0.
    n = len(w)
    graph = coo_matrix((area[use], (i[use], j[use])), shape=(n, n))
    graph = (graph+graph.T).tocsr()
    _, group = connected_components(graph, directed=False)
    target = new.volume-old.volume
    if cut_volume is not None:
        target -= cut_volume
    defect = np.where(active, target, 0.)
    total = np.bincount(group, defect)
    volume = np.bincount(group, new.volume)
    # Inactive neighbors fix phi=0. Only closed components need a gauge.
    grounded = np.bincount(group, ~active) > 0
    total[grounded] = 0.
    if np.any(abs(total) > 5.e-14*volume):
        raise FloatingPointError("Unbalanced swept volume across a fixed mesh interface or register")
    defect -= (total/volume)[group]*new.volume
    swept = .5*dt*area*speed
    defect -= np.bincount(i, swept, n)-np.bincount(j, swept, n)

    # Give the gauge cell the smallest fractional roundoff error.
    order = np.lexsort((new.volume, group))
    pins = order[np.cumsum(np.bincount(group))-1]
    free = active.copy()
    free[pins[~grounded]] = False
    if free.any():
        matrix = laplacian(graph).tocsr()[free][:, free]
        phi = np.zeros(n)
        phi[free] = spsolve(matrix, defect[free])
        speed[use] += (phi[i[use]]-phi[j[use]])*(2./dt)
    swept = .5*dt*area*speed
    change = np.bincount(i, swept, n)-np.bincount(j, swept, n)
    error = abs(target-change)
    if not np.all(error[active] <= 1.e-13*new.volume[active]):
        raise FloatingPointError("Geometric conservation failed on the moving mesh")
    return speed[:len(a)], speed[len(a):]


def face_speeds(old, new, w, dt, *, active=None, open_cut=False, cut_volume=None):
    """Close both Heun stages' swept volumes, including disappearing faces.

    With open_cut, include faces crossing the mask and constrain only active
    cells. Otherwise solve on internal faces for the volume change remaining
    after the prescribed outward sweep cut_volume (zero for a fixed cut).
    """
    w = np.asarray(w, dtype=float)
    if w.shape != (len(old.volume), 2) or len(new.volume) != len(w) or not 0 < dt < np.inf:
        raise ValueError("Require the same generators and a positive finite timestep")
    active = np.ones(len(w), bool) if active is None else np.asarray(active, dtype=bool)
    if active.shape != (len(w),):
        raise ValueError("Require one activity flag per generator")
    if cut_volume is not None and (open_cut or np.shape(cut_volume) != active.shape):
        raise ValueError("Use one prescribed sweep per cell only on the receiving side")
    if _gcl is not None:
        answer = _gcl.face_speeds(old, new, w, dt, active, open_cut, cut_volume)
        if answer is not None:
            return answer
    return _direct(old, new, w, dt, active, open_cut, cut_volume)
