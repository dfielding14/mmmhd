"""Compiled half-plane updates for an axisymmetric Voronoi sphere."""

import warnings

import numpy as np


def update(mesh, arc, previous, old_index):
    """Seed cells from their previous neighbors, then certify the new partition."""
    from . import _voronoi

    n = len(mesh.points)
    if not n:
        raise ValueError("Require at least one generator")
    offsets = neighbors = np.empty(0, dtype=np.int64)
    site_order = np.empty(0, dtype=np.int32)
    if previous is not None and hasattr(previous, "_neighbors"):
        offsets, neighbors = previous.polygon_offsets, previous._neighbors
    if old_index is None:
        # Equal counts normally mean motion. A missing/wrong guess costs extra
        # clipping but cannot exclude a new neighbor from the search.
        old_index = np.arange(n) if len(offsets) == n+1 else np.full(n, -1)
        if len(offsets) == n+1:
            site_order = previous._site_order
    else:
        old_index = np.asarray(old_index)
        if old_index.shape != (n,) or old_index.dtype.kind not in "iu":
            raise ValueError("old_index must have one integer per new site")
        if not len(offsets):
            old_index = np.full(n, -1)

    mesh.geometry_fallback = False
    try:
        data = _voronoi.build(mesh.sites, arc, offsets, neighbors, old_index, site_order)
        if abs(data["volume"].sum()-mesh.box_volume) > 1.e-10*mesh.box_volume:
            raise RuntimeError("Inconsistent total Voronoi volume")
    except RuntimeError as exc:
        # Use the independent reflected-site construction if roundoff prevents
        # two separately clipped cells from agreeing on a shared corner.
        mesh.geometry_fallback = True
        warnings.warn(f"Rebuilding the spherical mesh with Qhull: {exc}", RuntimeWarning)
        return False
    vars(mesh).update(data)
    mesh.centroid = mesh.center.copy()
    mesh.radius = mesh.center[:, 0]
    mesh.h = np.sqrt(mesh.cross_section)
    mesh.winding = np.zeros(len(mesh.i), dtype=np.int64)
    return True


def pack_reference(mesh):
    """Keep the same packed polygon API on the independent fallback path."""
    interior = mesh.inside
    face = np.r_[np.arange(len(mesh.i)), np.flatnonzero(interior)]
    cell = np.r_[mesh.i, mesh.j[interior]]
    xy = mesh.xy[np.r_[mesh.start, mesh.end[interior]]]
    delta = xy-mesh.sites[cell]
    order = np.lexsort((np.arctan2(delta[:, 1], delta[:, 0]), cell))
    mesh.polygon_offsets = np.r_[0, np.cumsum(np.bincount(cell))]
    mesh.polygon_vertices = xy[order]
    mesh.polygon_faces = face[order]
    mesh.reused_cells = 0
