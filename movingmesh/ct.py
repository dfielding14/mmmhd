"""Periodic 2D constrained transport. Each Voronoi corner has one potential."""

from itertools import product
from math import fsum

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def _corners(mesh):
    """Identify shared endpoints by following counterclockwise cell boundaries."""
    i, j = mesh.i, mesh.j
    m = len(i)
    # Half-edges f and f+m start at opposite ends of the same face.
    cell = np.r_[i, j]
    normal = np.vstack((mesh.normal, -mesh.normal))
    order = np.lexsort((np.arctan2(normal[:, 1], normal[:, 0]), cell))
    following = np.roll(order, -1)
    ends = np.cumsum(np.bincount(cell)) - 1
    following[ends] = order[np.r_[0, ends[:-1]+1]]
    adjacent = np.empty(2*m, dtype=int)
    adjacent[(order + m) % (2*m)] = following
    graph = csr_matrix((np.ones(2*m), adjacent, np.arange(2*m+1)), shape=(2*m, 2*m))
    count, vertex = connected_components(graph, directed=False)
    start, end = np.split(vertex, 2)

    tangent = mesh.normal[:, ::-1] * [-1, 1]
    edge = mesh.area[:, None] * tangent
    center = mesh.points[i] + .5 * mesh.distance[:, None] * mesh.normal + mesh.offset
    xy = np.empty((count, 2))
    xy[vertex] = np.vstack((center - .5*edge, center + .5*edge)) % mesh.box
    # Subtract the box from the larger endpoint first to retain accuracy at seams.
    a, b = xy[start], xy[end]
    winding = np.rint((edge - (b-a)) / mesh.box)
    delta = (b + np.minimum(winding, 0)*mesh.box) - (a - np.maximum(winding, 0)*mesh.box)
    if count != m-len(mesh.points) or np.max(abs(delta-edge)) > 1e-9*mesh.box:
        raise ValueError("Inconsistent periodic face endpoints")
    return xy, start, end, delta, winding


def _stencil(mesh, x):
    """Local quadratic fit with compact weights continuous at stencil changes."""
    n, box = len(mesh.points), mesh.box
    tree = cKDTree(mesh.points % box, boxsize=box)
    dist, index = tree.query(x, k=16)
    if np.any(dist[:, -1] >= .5*box):
        # Small or sparse meshes can see more than one image of the same site.
        shifts = np.array(list(product((-1, 0, 1), repeat=2))) * box
        sites = (mesh.points + shifts[:, None]).reshape(-1, 2)
        dist, index = cKDTree(sites).query(x, k=min(len(sites), 16))
        dx = sites[index] - x[:, None]
        index %= n
    else:
        dx = mesh.points[index] - x[:, None]
        dx -= box*np.rint(dx/box)
    radius = np.maximum(dist[:, -1:], 1.01*dist[:, :1])
    taper = (1-(dist/radius)**2)**2
    # Scale the polynomial in local grid units on stretched cells. A global
    # aspect ratio would change distant fields whenever the source adds sites.
    lengths = (mesh.area/mesh.distance)[:, None]*mesh.normal**2
    metric = np.column_stack([np.bincount(mesh.i, c, n) + np.bincount(mesh.j, c, n)
                              for c in lengths.T])
    g = np.einsum("ns,nsi->ni", taper, metric[index])
    scale = np.sqrt(g / np.sqrt(g[:, :1]*g[:, 1:]))
    X, Y = (dx * (scale/radius)[:, None]).transpose(2, 0, 1)
    w = taper / (.02 + X*X + Y*Y)
    w /= w.sum(axis=1, keepdims=True)
    p = np.stack((np.ones_like(X), X, Y, X*X, X*Y, Y*Y), axis=2)
    gram = np.swapaxes(p, 1, 2) @ (w[:, :, None]*p)
    # A nearly collinear stencil cannot determine all curvature components.
    gram += np.diag([0., 1e-12, 1e-12, 1e-5, 1e-5, 1e-5])
    return index, w, p, gram, scale/radius


def _fit(a, stencil):
    """Fit a and its gradient, limiting curvature at unresolved field jumps."""
    index, w, p, gram, scale = stencil
    values = a[index]
    center = (w*values).sum(axis=1)
    values -= center[:, None]
    rhs = np.einsum("nsi,ns->ni", p, w*values)
    fit = np.linalg.solve(gram, rhs[:, :, None])[:, :, 0]
    # The minimized, regularized squared residual as a fraction of local
    # variance vanishes in smooth regions. Penalize only the curvature terms.
    var = (w*values**2).sum(axis=1)
    loss = var - (rhs*fit).sum(axis=1)
    penalty = np.divide(loss, var, out=np.zeros_like(var), where=var > 0)
    limited = gram.copy()
    limited[:, 3:, 3:] += np.clip(penalty, 0., .01)[:, None, None]*np.eye(3)
    fit = np.linalg.solve(limited, rhs[:, :, None])[:, :3, 0]
    fit[:, 0] += center
    fit[:, 1:] *= scale
    return fit


class Geometry:
    """Geometry and interpolation weights shared by both states on an RK mesh."""

    def __init__(self, mesh):
        self.mesh = mesh
        self.xy, self.start, self.end, self.delta, self.winding = _corners(mesh)
        self.stencil = _stencil(mesh, self.xy)


class Field:
    """Store periodic A_z on generators and the two harmonic fluxes separately."""

    def __init__(self, mesh, potential, mean=(0., 0.), *, geometry=None):
        if mesh.points.shape[1] != 2:
            raise ValueError("CT requires a planar periodic mesh")
        if geometry is not None and geometry.mesh is not mesh:
            raise ValueError("CT geometry must belong to the same mesh")
        self.mesh = mesh
        self.mean = np.asarray(mean, dtype=float)
        a = np.asarray(potential, dtype=float)
        if (a.shape != (len(mesh.points),) or self.mean.shape != (2,)
                or not np.isfinite(a).all() or not np.isfinite(self.mean).all()):
            raise ValueError("Expected one finite potential per generator and two mean field components")
        self.a = a - a.mean()
        self.geometry = geometry if geometry is not None else Geometry(mesh)
        g = self.geometry
        fit = _fit(self.a, g.stencil)
        self.vertex_a = fit[:, 0]
        curl = self.vertex_a[g.end] - self.vertex_a[g.start]
        # Combine the potentials at the corners, before differencing. Adding
        # two separately rounded fluxes can lose relative closure at a null.
        gradient = np.array([-self.mean[1], self.mean[0]])
        total = self.vertex_a + g.xy @ gradient
        self.flux = total[g.end] - total[g.start]
        periods = mesh.box * gradient
        for f in np.flatnonzero(g.winding.any(axis=1)):
            self.flux[f] = fsum((total[g.end[f]], -total[g.start[f]], *(g.winding[f]*periods)))
        # The face-centroid moment assumes constant B_n. Include its linear
        # moment by integrating the cubic Hermite interpolant of a along each face.
        curve = ((fit[g.end, 1:] - fit[g.start, 1:])*g.delta).sum(axis=1)/12
        correction = g.delta * curve[:, None]
        di, dj = mesh.face_vectors()

        def moment(x, y, c):
            return np.bincount(mesh.i, x*curl+c, len(a)) - np.bincount(mesh.j, y*curl+c, len(a))

        integral = np.column_stack([moment(*cols) for cols in zip(di.T, dj.T, correction.T)])
        self.B = self.mean + integral / mesh.volume[:, None]

    def divergence(self):
        """Return signed flux imbalance per volume and unsigned relative imbalance."""
        m, f = self.mesh, self.flux
        n = len(m.points)
        net = np.bincount(m.i, f, n) - np.bincount(m.j, f, n)
        scale = np.bincount(m.i, abs(f), n) + np.bincount(m.j, abs(f), n)
        return net/m.volume, np.divide(abs(net), scale, out=np.zeros(n), where=scale > 0)

    def remap(self, new):
        """Retain surviving potentials exactly up to a gauge shift. Fit only new sites."""
        old = self.mesh
        if new.box != old.box or new.points.shape[1] != 2:
            raise ValueError("CT remapping requires the same periodic box")
        dist, idx = cKDTree(old.points % old.box, boxsize=old.box).query(new.points)
        a = self.a[idx]
        added = dist > 0.
        if np.any(added):
            a[added] = _fit(self.a, _stencil(old, new.points[added]))[:, 0]
        return Field(new, a, self.mean)

    def snapshot(self):
        g, m = self.geometry, self.mesh
        return dict(potential=self.a, mean_field=self.mean, Bxy=self.B, vertex=g.xy,
                    vertex_a=self.vertex_a, face_start=g.start, face_end=g.end,
                    face_i=m.i, face_j=m.j, face_flux=self.flux, face_winding=g.winding)
