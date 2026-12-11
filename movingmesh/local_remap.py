"""Local split/merge remapping on an incremental spherical R-z mesh."""

import numpy as np

from . import _remap, gravity
from .remapping import rotating_parts


def _neighbors(mesh, cells):
    """Gather directed interior faces incident on just these cells."""
    start = mesh.polygon_offsets[cells]
    count = mesh.polygon_offsets[cells+1]-start
    row = np.repeat(np.arange(len(cells)), count)
    index = np.arange(len(row)) + (start+count-np.cumsum(count))[row]
    faces = mesh.polygon_faces[index]
    keep = mesh.inside[faces]
    i, f = cells[row[keep]], faces[keep]
    return i, mesh.i[f]+mesh.j[f]-i, mesh.area[f]


def remesh(old, U, removed, added, order, potential):
    """Rebuild and integrate only cells that can have gained or lost volume."""
    kept = np.delete(np.arange(len(U)), removed)
    old_index = np.r_[kept, np.full(len(added), -1)]
    new = old.rebuild(np.vstack((old.points[kept], added)), old_index=old_index)
    inserted = np.arange(len(kept), len(new.points))

    # Each retained Voronoi cell is cut out by the same retained bisectors.
    # Its shape can only change if it touched a removed site or now touches
    # an inserted one. Include both sets even when several edits interact.
    before = _neighbors(old, removed)[1]
    after = old_index[_neighbors(new, inserted)[1]]
    common = np.union1d(np.setdiff1d(before, removed), after[after >= 0])
    donors = np.r_[common, removed]
    receivers = np.r_[np.searchsorted(kept, common), inserted]
    src, dst, volume, xy = _remap.overlaps(
        donors, old.polygon_offsets, old.polygon_vertices,
        receivers, new.polygon_offsets, new.polygon_vertices, len(common))
    volume *= old.factor
    covered = np.bincount(src, volume, len(donors))
    filled = np.bincount(dst, volume, len(receivers))
    if not (np.allclose(covered, old.volume[donors], rtol=1.e-8, atol=0)
            and np.allclose(filled, new.volume[receivers], rtol=1.e-8, atol=0)):
        raise ValueError("Local overlaps failed to cover the old or new mesh")

    weights = volume/covered[src]
    if order == 2:
        cut = donors[np.bincount(src, minlength=len(donors)) > 1]
        i, j, area = _neighbors(old, cut)
        cells = np.union1d(donors, j)
        stencil = cells, np.searchsorted(cells, i), np.searchsorted(cells, j), area
        source = np.searchsorted(cells, donors[src])
        parts = rotating_parts(old, U[cells], source, weights, xy, potential, stencil=stencil)
    else:
        parts = weights[:, None]*U[donors[src]]
    if potential is not None:
        phi_old = gravity.values(potential, old.centroid[donors])
        phi_new = gravity.values(potential, new.centroid[receivers])
        parts[:, 4] += parts[:, 0]*(phi_old[src]-phi_new[dst])

    result = np.empty((len(new.points), 5), dtype=np.result_type(U, float))
    result[:len(kept)] = U[kept]
    result[receivers] = 0.
    np.add.at(result, receivers[dst], parts)
    return new, result
