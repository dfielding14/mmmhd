"""Refine and coarsen Voronoi cells by conservative overlap remapping."""

from itertools import product

import numpy as np
import shapely
from shapely import STRtree

from . import gravity
from .cylmesh import Mesh as CylMesh
from .mesh import build
from .radial import Shells
from .remapping import linear_parts, rotating_parts


def measure(U, criterion):
    """Evaluate an extensive refinement indicator from conserved cell integrals."""
    U = np.asarray(U)
    if callable(criterion):
        values = np.asarray(criterion(U))
    elif criterion == "mass":
        values = U[:, 0]
    elif criterion == "thermal":
        kinetic = np.sum(U[:, 1:-1] ** 2, axis=1) / (2 * U[:, 0])
        values = U[:, -1] - kinetic
    else:
        raise ValueError("criterion must be 'mass', 'thermal', or a callable")
    if values.shape != (len(U),) or not np.all(np.isfinite(values)):
        raise ValueError("criterion must give one finite value per cell")
    return values


def _polygons(cells):
    indices = np.repeat(np.arange(len(cells)), [len(cell) for cell in cells])
    return shapely.polygons(shapely.linearrings(np.concatenate(cells), indices=indices))


def _ring_centers(polygons, centers, *, archived=False):
    """Exact R-weighted centroids of the convex polygon intersections."""
    # Snapping a shared edge can leave a zero-area line beside the polygon.
    # Integrate each area component separately, without joining their endpoints.
    if not archived and np.any(shapely.get_type_id(polygons) != shapely.GeometryType.POLYGON):
        parts, parent = shapely.get_parts(polygons, return_index=True)
        area = shapely.area(parts)
        keep = area > 0
        polygons = parts[keep]
        if len(polygons) != len(centers):
            planar = shapely.get_coordinates(shapely.centroid(polygons))
            volume = area[keep]*planar[:, 0]
            moment = np.zeros_like(centers)
            np.add.at(moment, parent[keep], volume[:, None]*_ring_centers(polygons, planar))
            return moment/np.bincount(parent[keep], volume)[:, None]
    xy, owner = shapely.get_coordinates(polygons, return_index=True)
    edge = np.flatnonzero(owner[1:] == owner[:-1])
    j = owner[edge]
    a, b = xy[edge]-centers[j], xy[edge+1]-centers[j]
    area = .5*abs(a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0])
    r = centers[j, 0]
    # For the triangle (0, a, b), integrate (r+x) (x,y) in local coordinates.
    first = (area/12)[:, None]*((4*r+a[:, 0]+b[:, 0])[:, None]*(a+b)
                                + a[:, :1]*a+b[:, :1]*b)
    moment = np.zeros_like(centers)
    np.add.at(moment, j, first)
    return centers + moment/(shapely.area(polygons)*centers[:, 0])[:, None]


def remap(old, new, U, *, order=1, potential=None, archived_centroids=False):
    """Integrate constant or limited linear donor densities over intersections."""
    if order not in (1, 2):
        raise ValueError("Remap order must be 1 or 2")
    U = np.asarray(U)
    if type(old) is not type(new) or len(U) != len(old.points):
        raise ValueError("remapping requires matching boxes and old cell data")
    cylindrical = isinstance(old, CylMesh)
    if cylindrical:
        if (old.axisymmetric != new.axisymmetric or old.periodic != new.periodic
                or old.segments != new.segments
                or not np.array_equal([old.low, old.high], [new.low, new.high])):
            raise ValueError("remapping requires matching cylindrical domains")
    elif not np.array_equal(old.box, new.box):
        raise ValueError("remapping requires matching boxes and old cell data")
    if isinstance(old, Shells):
        return old.remap(new, U, order=order, potential=potential)
    if old.points.shape[1] == 3:
        if potential is not None:
            raise ValueError("External gravity is available in 1D and 2D")
        from .mesh3d import remap as polyhedron_remap
        return polyhedron_remap(old, new, U, order)
    old_poly = _polygons(old.polygons)
    new_poly = _polygons(new.polygons)
    result = np.zeros((len(new.points), U.shape[1]), dtype=np.result_type(U, float))

    # Unchanged cells can keep their integrals without testing intersections.
    old_index = {tuple(p): i for i, p in enumerate(old.points)}
    match = np.array([old_index.get(tuple(p), -1) for p in new.points])
    # Snap roundoff-separated shared edges to avoid false slivers in GEOS.
    grid = (max(old.high-old.low) if cylindrical else old.box) * 2.0**-46
    same = (match >= 0) & shapely.equals_exact(old_poly[match], new_poly, tolerance=grid)
    result[same] = U[match[same]]
    active = np.ones(len(U), dtype=bool)
    active[match[same]] = False
    src = np.flatnonzero(active)
    dst = np.flatnonzero(~same)
    if not len(dst):
        return result

    tree = STRtree(old_poly[src])
    source, dest, area, centers = [], [], [], []
    if cylindrical:
        shifts = [(0., 0.)]
        if old.periodic:
            shifts.extend([(0., -old.period), (0., old.period)])
    else:
        shifts = product((-old.box, 0.0, old.box), repeat=2)
    for shift in shifts:
        images = shapely.transform(new_poly[dst], lambda xy: xy + shift)
        j, i = tree.query(images)
        pieces = shapely.intersection(images[j], old_poly[src[i]], grid_size=grid)
        overlap = shapely.area(pieces)
        keep = overlap > 0
        if not keep.any():
            continue
        if order == 2 or cylindrical:
            center = shapely.get_coordinates(shapely.centroid(pieces[keep]))
            if cylindrical:
                overlap[keep] *= old.factor*center[:, 0]
            if order == 2:
                if cylindrical:
                    center = _ring_centers(pieces[keep], center, archived=archived_centroids)
                centers.append(center)
        source.append(src[i[keep]])
        dest.append(dst[j[keep]])
        area.append(overlap[keep])
    source, dest, area = map(np.concatenate, (source, dest, area))
    covered = np.bincount(source, weights=area, minlength=len(U))
    filled = np.bincount(dest, weights=area, minlength=len(new.points))
    if not (np.allclose(covered[src], old.volume[src], rtol=1e-8, atol=0)
            and np.allclose(filled[dst], new.volume[dst], rtol=1e-8, atol=0)):
        raise ValueError("Periodic overlaps failed to cover the old or new mesh")
    weights = area / covered[source]
    if cylindrical and old.segments and U.shape[1] == 5 and order == 2:
        parts = rotating_parts(old, U, source, weights, np.concatenate(centers), potential)
    else:
        parts = (linear_parts(old, U, source, weights, np.concatenate(centers))
                 if order == 2 else weights[:, None] * U[source])
    if potential is not None:
        energy = 4 if cylindrical or U.shape[1] >= 6 else 3
        a, b = old.centroid, new.centroid
        if not cylindrical:
            a, b = a % old.box, b % new.box
        parts[:, energy] += parts[:, 0]*(gravity.values(potential, a)[source]
                                         - gravity.values(potential, b)[dest])
    np.add.at(result, dest, parts)
    return result


def adapt(mesh, U, criterion, target, *, lower=0.5, upper=2.0, check_merged=False,
          protected=None, criterion_state=None, remap_order=1, potential=None, exclude=None,
          archived_centroids=False):
    """Return mesh, integrals, split count, merge count after one sweep.

    With check_merged, the summed state must also satisfy the upper threshold.
    A protected site may split but cannot be either member of a merge.
    Excluded sites cannot participate in either operation on this sweep.
    MHD scores the gas integrals while remapping the full conserved state.
    """
    if remap_order not in (1, 2):
        raise ValueError("Remap order must be 1 or 2")
    if not (np.isfinite(target) and target > 0 and 0 < lower < 1 < upper):
        raise ValueError("require positive finite target and 0 < lower < 1 < upper")
    U = np.asarray(U)
    state = U if criterion_state is None else np.asarray(criterion_state)
    values = measure(state, criterion)
    n = len(mesh.points)
    if len(values) != n:
        raise ValueError("cell data and mesh have different sizes")
    high = np.flatnonzero(values > upper * target)
    small = values < lower * target
    if protected is not None:
        small &= ~protected
    low = np.flatnonzero(small)
    if not len(high) and (not len(low) or n <= 4):
        return mesh, U, 0, 0
    radial = isinstance(mesh, Shells)
    cylindrical = isinstance(mesh, CylMesh)
    local = cylindrical and mesh.incremental and U.shape == (n, 5)
    if radial:
        def neighbors(i):
            return {j for j in (i-1, i+1) if 0 <= j < n}
    elif local:
        def neighbors(i):
            a, b = mesh.polygon_offsets[i:i+2]
            f = mesh.polygon_faces[a:b]
            return set(mesh.i[f]+mesh.j[f]-i) - {i}
    else:
        graph = [set() for _ in range(n)]
        for i, j in zip(mesh.i, mesh.j):
            if i != j:
                graph[i].add(j)
                graph[j].add(i)
        neighbors = graph.__getitem__
    blocked, removed, added = set(), set(), []
    if exclude is not None:
        blocked.update(np.flatnonzero(exclude))
    split = merge = 0
    if len(high) and mesh.points.shape[1] == 3:
        polygons = mesh.cell_vertices()
        radii = np.full(n, np.inf)
        di, dj = mesh.face_vectors()
        np.minimum.at(radii, mesh.i, (di*mesh.normal).sum(1))
        np.minimum.at(radii, mesh.j, -(dj*mesh.normal).sum(1))
    elif len(high) and not radial and not local:
        polygons = mesh.polygons
    for i in high[np.argsort(-values[high], kind="stable")]:
        if i in blocked:
            continue
        if radial:
            left, right = mesh.edges[i:i+2]
            center = np.array([.5 * (left + right)])
            offset = .25 * (right - left)
        else:
            if local:
                a, b = mesh.polygon_offsets[i:i+2]
                vertices = mesh.polygon_vertices[a:b]
            else:
                vertices = polygons[i]
            center = mesh.center[i] if cylindrical else mesh.centroid[i]
            if mesh.points.shape[1] == 3:
                radius = radii[i]
            else:
                edges = np.roll(vertices, -1, axis=0) - vertices
                delta = center - vertices
                radius = np.min(np.abs(edges[:, 0] * delta[:, 1] - edges[:, 1] * delta[:, 0])
                                / np.linalg.norm(edges, axis=1))
            _, axes = np.linalg.eigh(np.cov(vertices.T))
            offset = 0.5 * radius * axes[:, -1]
            if cylindrical:
                center, offset = center/mesh.units, offset/mesh.units
        added.extend([center - offset, center + offset])
        removed.add(i)
        blocked.update(neighbors(i), [i])
        split += 1

    for i in low[np.argsort(values[low], kind="stable")]:
        if n + split - merge <= 4:
            break
        if i in blocked:
            continue
        candidates = [j for j in neighbors(i) - blocked
                      if (protected is None or not protected[j])
                      and values[i] + values[j] <= upper * target]
        if check_merged and candidates:
            scores = measure(state[candidates] + state[i], criterion)
            candidates = [j for j, score in zip(candidates, scores) if score <= upper * target]
        if not candidates:
            continue
        j = min(candidates, key=lambda j: (values[j], j))
        delta = mesh.points[j] - mesh.points[i]
        if cylindrical:
            if mesh.periodic:
                period = mesh.period/mesh.scale
                delta[1] -= period*np.rint(delta[1]/period)
        elif not radial:
            delta -= mesh.box * np.rint(delta / mesh.box)
        added.append(mesh.points[i] + delta / 2)
        removed.update([i, j])
        blocked.update(neighbors(i), neighbors(j), [i, j])
        merge += 1
    if not removed:
        return mesh, U, 0, 0
    if local:
        from .local_remap import remesh
        new, V = remesh(mesh, U, np.array(sorted(removed)), added, remap_order, potential)
        return new, V, split, merge
    kept = np.delete(mesh.points, sorted(removed), axis=0)
    points = np.vstack((kept, added))
    if cylindrical:
        new = mesh.rebuild(points)
    else:
        new = Shells(np.sort(points, axis=0), mesh.box) if radial else build(points, box=mesh.box)
    V = remap(mesh, new, U, order=remap_order, potential=potential, archived_centroids=archived_centroids)
    return new, V, split, merge
