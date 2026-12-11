"""Periodic 3D Voronoi polyhedra with one shared orientation per face and edge."""

from dataclasses import dataclass
from itertools import chain, product

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import Voronoi

from .mesh import Mesh


def _unique(rows):
    # Integer tuple keys. Never join distinct, nearly coincident corners by rounding.
    a = np.ascontiguousarray(rows)
    key = a.view(np.dtype((np.void, a.dtype.itemsize * a.shape[1]))).ravel()
    return np.unique(key, return_index=True, return_inverse=True)[1:]


def _corners(vor, selected, owner, shift, box):
    """Periodic copies of a vertex touch the same translated set of sites."""
    used, inverse = np.unique(selected, return_inverse=True)
    lookup = np.full(len(vor.vertices) + 1, -1)
    lookup[used] = np.arange(len(used))
    regions = [vor.regions[k] for k in vor.point_region]
    vertex = lookup[np.fromiter(chain.from_iterable(regions), dtype=int)]
    cells = np.repeat(np.arange(len(owner)), list(map(len, regions)))
    keep = vertex >= 0
    vertex, cells = vertex[keep], cells[keep]
    # Anchor translations on the first periodic copy of the lowest numbered site.
    mult = np.array([1, 5, 25])
    order = np.lexsort((shift[cells] @ mult, owner[cells], vertex))
    counts = np.bincount(vertex)
    if counts.min() < 4:
        raise ValueError("Incomplete periodic Voronoi vertex")
    first = np.cumsum(counts) - counts
    anchor = shift[cells[order[first]]]
    key = owner[cells] + len(owner) * ((shift[cells] - anchor[vertex] + 2) @ mult)
    table = np.full((len(used), counts.max()), -1)
    table[vertex[order], np.arange(len(cells)) - first[vertex[order]]] = key[order]
    idx, canonical = _unique(table)
    xyz = vor.vertices[used[idx]] % box
    vertices = canonical[inverse]
    return xyz, vertices


@dataclass(frozen=True)
class Polyhedra(Mesh):
    vertex: np.ndarray
    face: np.ndarray
    edge: np.ndarray
    sign: np.ndarray
    start: np.ndarray
    end: np.ndarray
    winding: np.ndarray
    edge_vector: np.ndarray
    lift: np.ndarray  # Periodic image of each canonical edge start on this face.
    corners: np.ndarray  # Unwrapped start of every face segment in the chart of i.

    def cell_vertices(self):
        f = self.face
        i, j = self.i[f], self.j[f]
        shift = self.points[j] - self.points[i] - self.distance[f, None] * self.normal[f]
        x = np.vstack((self.corners, self.corners + shift))
        cells = np.r_[i, j]
        order = np.argsort(cells)
        return np.split(x[order], np.cumsum(np.bincount(cells))[:-1])

    def sphere_weights(self, radius):
        """Exact volume fractions of a sphere centered in the periodic box."""
        center = self.box / 2
        r = np.linalg.norm(self.points - center, axis=1)
        # A point inside the sphere is at most r.min()+radius from its nearest site.
        nearby = r <= r.min() + 2 * radius
        use = (nearby[self.i] | nearby[self.j])[self.face]
        f, e = self.face[use], self.edge[use]
        p = self.vertex[self.start[e]] + self.lift[use] * self.box - center
        # Scale to a unit sphere. The divergence of x/max(1,|x|)^3 is 3
        # inside and zero outside. Integrate its flux once per shared face.
        n, edge, sign = self.normal[f], self.edge_vector[e] / radius, self.sign[use]
        flux = sign * _sphere_flux(p / radius, edge, n)
        w = np.bincount(self.i[f], flux, len(r))
        shift = np.rint(
            (self.points[self.j[f]] - self.points[self.i[f]] - self.distance[f, None] * n) / self.box
        )
        wrap = (shift != 0).any(axis=1) & nearby[self.j[f]]
        if wrap.any():
            q = p[wrap] + shift[wrap] * self.box
            flux[wrap] = sign[wrap] * _sphere_flux(q / radius, edge[wrap], n[wrap])
        w = (w - np.bincount(self.j[f], flux, len(r))) / (4 * np.pi)
        w[~nearby] = 0.0
        w[abs(w) < 1.0e-13] = 0.0
        if np.any(w < 0.0) or abs(w.sum() - 1.0) > 1.0e-10:
            raise ValueError("Incomplete coverage of the source sphere")
        return w / w.sum()


def _sphere_flux(p, edge, normal):
    """Signed flux through face triangles with apex at the projected origin."""

    def dot(a, b):
        return np.einsum("ij,ij->i", a, b)

    h = dot(normal, p)
    # Split every edge at the sphere. Inside, integrate plane area. Outside,
    # integrate a solid angle, correcting the interior disk sector analytically.
    length2 = dot(edge, edge)
    t = -dot(p, edge) / length2
    closest = p + t[:, None] * edge
    half = np.sqrt(np.maximum(0.0, (1.0 - dot(closest, closest)) / length2))
    a = p + np.clip(t - half, 0.0, 1.0)[:, None] * edge
    b = p + np.clip(t + half, 0.0, 1.0)[:, None] * edge

    def outer(x, y):
        cross = dot(normal, np.cross(x, y))
        xy = dot(x, y)
        rx, ry = np.sqrt(dot(x, x)), np.sqrt(dot(y, y))
        omega = 2 * np.arctan2(np.sign(h) * cross, rx * ry + abs(h) * (rx + ry) + xy)
        theta = np.arctan2(cross, dot(x - h[:, None] * normal, y - h[:, None] * normal))
        return omega + np.where(abs(h) < 1.0, 0.5 * h * (3.0 - h * h) - np.sign(h), 0.0) * theta

    return outer(p, a) + 0.5 * h * dot(normal, np.cross(a, b)) + outer(b, p + edge)


def build(points, box):
    # Near a co-spherical configuration Qhull may merge different facets
    # on opposite periodic images. Move the cut through the torus once,
    # retaining identical physical sites and the same topology checks.
    for centered in (False, True):
        mesh = _tessellate(points, box, centered)
        if _closed(mesh):
            return mesh
    raise ValueError("Periodic mesh failed Euler or oriented cell closure checks")


def _closed(mesh):
    """Every cell must see each edge with net multiplicity zero."""
    n, nf, ne = len(mesh.points), len(mesh.i), len(mesh.start)
    if len(mesh.vertex) - ne + nf - n != 0:
        return False
    faces = np.arange(nf)
    boundary = csr_matrix(
        (np.repeat([1, -1], nf), (np.r_[mesh.i, mesh.j], np.tile(faces, 2))), shape=(n, nf)
    )
    edges = csr_matrix((mesh.sign, (mesh.face, mesh.edge)), shape=(nf, ne))
    return (boundary @ edges).nnz == 0


def _tessellate(points, box, centered):
    origin = -0.5 * box if centered else 0.0
    sites = np.where(points >= 0.5 * box, points - box, points) if centered else points
    n = len(points)
    shifts = np.array([s for s in product((-1, 0, 1), repeat=3) if any(s)])
    # The halo is complete when it contains every empty sphere of a central cell.
    longest = np.max(box)
    volume_box = np.prod(np.broadcast_to(box, 3))
    halo = min(longest, 2.6 * np.cbrt(volume_box) / n ** (1 / 3))
    while True:
        image = sites + shifts[:, None] * box
        copy, site = np.nonzero(((image >= origin - halo) & (image <= origin + box + halo)).all(axis=2))
        xyz = np.vstack((sites, image[copy, site]))
        owner = np.r_[np.arange(n), site]
        shift = np.vstack((np.zeros_like(points, dtype=int), shifts[copy]))
        vor = Voronoi(xyz)
        a, b = np.sort(vor.ridge_points, axis=1).T
        rows = np.flatnonzero(a < n)
        a, b = a[rows], b[rows]
        lengths = np.fromiter((len(vor.ridge_vertices[k]) for k in rows), dtype=int)
        selected = np.fromiter(chain.from_iterable(vor.ridge_vertices[k] for k in rows), dtype=int)
        face = np.repeat(np.arange(len(rows)), lengths)
        radius = np.linalg.norm(vor.vertices[selected] - sites[a[face]], axis=1).max()
        if selected.min() >= 0 and (halo == longest or 2 * radius < halo):
            break
        if halo == longest:
            raise ValueError("Unbounded central Voronoi cell")
        halo = min(longest, 2 * halo)

    # Retain one face of each physical pair, including self-image faces.
    keep = (a < owner[b]) | ((a == owner[b]) & (shift[b] @ [1, 3, 9] > 0))
    i, j = a[keep], owner[b[keep]]
    d = xyz[b[keep]] - sites[i]
    distance = np.linalg.norm(d, axis=1)
    normal = d / distance[:, None]
    selected = selected[keep[face]]
    lengths = lengths[keep]
    face = np.repeat(np.arange(len(i)), lengths)
    base = np.cumsum(lengths) - lengths
    following = np.roll(np.arange(len(selected)), -1)
    following[base + lengths - 1] = base
    vertex, p = _corners(vor, selected, owner, shift, box)
    q = p[following]
    raw = vor.vertices[selected]
    if centered:
        # Return face vertices to the original chart of their generator i.
        raw += (points - sites)[i[face]]
    wrap = np.rint((raw - vertex[p]) / box).astype(int)
    corners = vertex[p] + wrap * box
    delta = corners[following] - corners

    # Triangulate each convex face about the arithmetic mean of its corners.
    center = np.add.reduceat(corners, base, axis=0) / lengths[:, None]
    arm = corners - center[face]
    tri = 0.5 * np.einsum("ij,ij->i", np.cross(arm, delta), normal[face])
    signed = np.add.reduceat(tri, base)
    area = np.abs(signed)
    if np.any(area <= 0):
        raise ValueError("Degenerate Voronoi face")
    moment = tri[:, None] * (arm + arm[following]) / 3
    center += np.add.reduceat(moment, base, axis=0) / signed[:, None]
    offset = center - points[i] - 0.5 * d

    # Each incident face and generator define one pyramid.
    pyramid = area * distance / 6
    volume = np.bincount(i, pyramid, n) + np.bincount(j, pyramid, n)
    if np.any(volume <= 0) or abs(volume.sum() - volume_box) > 1.0e-10 * volume_box:
        raise ValueError("Invalid periodic polyhedron volumes")
    first = np.zeros_like(points)
    np.add.at(first, i, 0.75 * pyramid[:, None] * (offset + 0.5 * d))
    np.add.at(first, j, 0.75 * pyramid[:, None] * (offset - 0.5 * d))
    centroid = points + first / volume[:, None]

    # Edge keys must also distinguish multiple links between a periodic vertex pair.
    winding = wrap[following] - wrap
    forward = (p < q) | ((p == q) & (winding @ [1, 3, 9] > 0))
    sign = np.where(forward, 1, -1)
    keys = np.column_stack((np.minimum(p, q), np.maximum(p, q), winding * sign[:, None]))
    unique, edge = _unique(keys)
    start, end = keys[unique, :2].T
    winding = keys[unique, 2:]
    delta = (vertex[end] + np.minimum(winding, 0) * box) - (vertex[start] - np.maximum(winding, 0) * box)
    lift = np.where(forward[:, None], wrap, wrap[following])
    sign *= np.sign(signed[face]).astype(int)
    return Polyhedra(
        points,
        box,
        volume,
        centroid,
        i,
        j,
        normal,
        area,
        distance,
        offset,
        vertex,
        face,
        edge,
        sign,
        start,
        end,
        winding,
        delta,
        lift,
        corners,
    )


def _cells(mesh, active):
    """Edge segments and bounding half-spaces for just the changed cells."""
    f = mesh.face
    following = np.roll(np.arange(len(f)), -1)
    first = np.flatnonzero(np.r_[True, np.diff(f) != 0])
    following[np.r_[first[1:], len(f)] - 1] = first
    sides = np.r_[mesh.i, mesh.j]
    ids = np.argsort(sides)
    ends = np.r_[0, np.cumsum(np.bincount(sides))]
    segment_cells = np.r_[mesh.i[f], mesh.j[f]]
    segments = np.argsort(segment_cells)
    stop = np.r_[0, np.cumsum(np.bincount(segment_cells))]
    nfaces = len(mesh.i)
    groups = {}
    for i in active:
        face = ids[ends[i] : ends[i + 1]]
        normal = mesh.normal[face % nfaces] * np.where(face < nfaces, 1.0, -1.0)[:, None]
        plane = mesh.distance[face % nfaces] / 2
        seg = segments[stop[i] : stop[i + 1]]
        k = seg % len(f)
        a = mesh.corners[k] - mesh.points[mesh.i[f[k]]]
        a -= (seg >= len(f))[:, None] * mesh.normal[f[k]] * mesh.distance[f[k], None]
        b = a + (mesh.corners[following[k]] - mesh.corners[k])
        groups[i] = (a, b, normal, plane)
    return groups


def _clip(cell, other, offset, box):
    # Intersect each edge with the other cell's half-spaces. The endpoints of
    # the surviving intervals, from both directions, contain every new vertex.
    a, b = cell[:2]
    normal, plane = other[2:]
    x = (a - offset) @ normal.T - plane
    y = (b - offset) @ normal.T - plane
    # Vertices are computed in box coordinates before subtracting the site.
    # Their absolute rounding error does not shrink with the cell diameter.
    tol = 16 * np.finfo(float).eps * np.max(box)
    outside = ((x > tol) & (y > tol)).any(axis=1)
    t = np.divide(x, x - y, where=x != y, out=np.zeros_like(x))
    lo = np.where(x > tol, t, 0.0).max(axis=1)
    hi = np.where(y > tol, t, 1.0).min(axis=1)
    keep = ~outside & (lo <= hi)
    v = b[keep] - a[keep]
    return np.vstack((a[keep] + lo[keep, None] * v, a[keep] + hi[keep, None] * v))


def remap(old, new, U, order):
    """Conservative overlap in a periodic box, including multiple images."""
    from scipy.spatial import ConvexHull, QhullError, cKDTree

    from .remapping import linear_parts

    old_id = {tuple(p): i for i, p in enumerate(old.points)}
    match = np.array([old_id.get(tuple(p), -1) for p in new.points])
    added = match < 0
    removed = np.ones(len(U), dtype=bool)
    removed[match[~added]] = False

    def neighbors(mesh, mask):
        changed = mask.copy()
        changed[mesh.i[mask[mesh.j]]] = True
        changed[mesh.j[mask[mesh.i]]] = True
        return changed

    # Only neighbors of a removed or an added generator can have changed.
    dirty = neighbors(new, added) | neighbors(old, removed)[match]
    result = np.zeros((len(match), U.shape[1]), dtype=float)
    result[~dirty] = U[match[~dirty]]
    if not dirty.any():
        return result
    changed = removed.copy()
    changed[match[dirty & ~added]] = True
    src, dst = np.flatnonzero(changed), np.flatnonzero(dirty)
    a, b = _cells(old, src), _cells(new, dst)

    def bounds(cells):
        return np.array([(x.min(0), x.max(0)) for x, *_ in cells.values()]).transpose(1, 0, 2)

    lo, hi = bounds(a)
    low, high = bounds(b)
    radius = np.maximum(abs(lo), abs(hi)).max(1) + np.maximum(abs(low), abs(high)).max()
    tree = cKDTree(new.points[dst])
    pairs = []
    for shift in np.array(list(product((-1, 0, 1), repeat=3))) * old.box:
        x = old.points[src] - shift
        candidates = tree.query_ball_point(x, radius, p=np.inf)
        ii = np.repeat(np.arange(len(src)), list(map(len, candidates)))
        if not len(ii):
            continue
        jj = np.fromiter(chain.from_iterable(candidates), dtype=int)
        delta = new.points[dst[jj]] - x[ii]
        keep = ((low[jj] + delta < hi[ii]) & (high[jj] + delta > lo[ii])).all(1)
        # Two distinct sites present on both grids still have the same bisector.
        keep &= removed[src[ii]] | added[dst[jj]] | (src[ii] == match[dst[jj]])
        for i, j, d in zip(src[ii[keep]], dst[jj[keep]], delta[keep]):
            vertices = np.vstack((_clip(a[i], b[j], d, old.box), _clip(b[j], a[i], -d, old.box) + d))
            if len(vertices) < 4:
                continue
            try:
                hull = ConvexHull(vertices)
            except QhullError:
                # Faces and edges shared without a volumetric overlap.
                continue
            if hull.volume < 1.0e-14 * min(old.volume[i], new.volume[j]):
                continue
            center = None
            if order == 2:
                origin = vertices[hull.vertices].mean(0)
                u, v, w = (vertices[hull.simplices] - origin).transpose(1, 0, 2)
                det = abs(np.einsum("ij,ij->i", u, np.cross(v, w)))
                center = old.points[i] + origin + det @ (u + v + w) / (4 * det.sum())
            pairs.append((i, j, hull.volume, center))

    source, dest, vol, centers = map(np.asarray, zip(*pairs))
    covered = np.bincount(source, vol, len(U))
    filled = np.bincount(dest, vol, len(match))
    if not (
        np.allclose(covered[src], old.volume[src], rtol=1.0e-9, atol=0.0)
        and np.allclose(filled[dst], new.volume[dst], rtol=1.0e-9, atol=0.0)
    ):
        raise ValueError("Polyhedron intersections did not close both volumes")
    weights = vol / covered[source]
    parts = linear_parts(old, U, source, weights, centers) if order == 2 else weights[:, None] * U[source]
    np.add.at(result, dest, parts)
    return result
