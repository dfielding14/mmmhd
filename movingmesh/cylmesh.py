"""Bounded moving Voronoi cells in a meridional plane or an annular chart.

Public positions use (R,z) or (R,phi). Tessellate in (R,s) with s=z or
s=R_ref phi. All dynamics use physical areas, volumes and normal speeds.
"""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import Voronoi, cKDTree

INTERIOR, INNER, OUTER, LOWER, UPPER, SPHERE = range(6)


def _arc(radius, segments):
    theta = np.linspace(-np.pi/2, np.pi/2, segments+1)
    arc = radius*np.column_stack((np.cos(theta), np.sin(theta)))
    arc[[0, -1], 0] = 0.
    r, z = arc.T
    volume = np.pi/3 * np.diff(z) @ (r[:-1]**2+r[:-1]*r[1:]+r[1:]**2)
    return arc, volume


def _spherical_ridges(x, radius, segments):
    """Clip the meridional Voronoi diagram to an inscribed half-polygon.

    A reflected site never wins inside its wall. If a cell touches a segment
    it must be within d_nearest + length of its midpoint (triangle inequality).
    Subdivide the long axis only for this neighbor search.
    """
    arc, volume = _arc(radius, segments)
    bins = radius*np.geomspace(1.e-5, 1., 64)
    axis = np.column_stack((np.zeros(2*len(bins)+1), np.r_[bins[::-1], 0., -bins]))
    edges = np.vstack((arc, axis[1:]))
    mid = .5*(edges[1:]+edges[:-1])
    tangent = np.diff(edges, axis=0)
    length = np.linalg.norm(tangent, axis=1)
    normals = tangent[:, ::-1]*[1., -1.]/length[:, None]
    tree = cKDTree(x)
    near = tree.query_ball_point(mid, tree.query(mid)[0]+length)
    side = np.repeat(np.arange(segments), [len(a) for a in near[:segments]])
    owner = np.concatenate(near[:segments]).astype(int)
    axis_sites = np.unique(np.concatenate(near[segments:])).astype(int)
    side = np.r_[side, np.full(len(axis_sites), segments)]
    owner = np.r_[owner, axis_sites]
    direction = normals[side]
    distance = ((mid[side]-x[owner])*direction).sum(axis=1)
    if np.any(distance <= 0):
        raise ValueError("A generator lies outside the spherical boundary")
    sites = np.vstack((x, x[owner] + 2*distance[:, None]*direction))
    vor = Voronoi(sites)
    a, b = np.sort(vor.ridge_points, axis=1).T
    n = len(x)
    j = np.r_[np.arange(n), owner][b]
    keep = (b < n) | (a == j)
    kind = np.r_[np.full(n, INTERIOR), np.where(side == segments, INNER, SPHERE)]
    endpoints = np.asarray(vor.ridge_vertices)[keep]
    if endpoints.min() < 0:
        raise ValueError("Unbounded spherical Voronoi cell")
    return (a[keep], j[keep], sites[b[keep]]-x[a[keep]], kind[b[keep]],
            vor.vertices[endpoints]), volume


def _ridges(x, low, high, periodic):
    """Reflections close the two radial ends and any nonperiodic axial ends."""
    n = len(x)
    size = high - low
    halo = min(max(size), 4 * np.sqrt(np.prod(size) / n))
    while True:
        images = [x]
        owners = [np.arange(n)]
        kinds = [np.zeros(n, int)]
        for kind, k, wall, side in ((INNER, 0, low[0], -1), (OUTER, 0, high[0], 1),
                                    (LOWER, 1, low[1], -1), (UPPER, 1, high[1], 1)):
            wrap = periodic and k == 1
            dist = side * (wall - x[:, k])
            idx = np.flatnonzero(dist < halo)
            image = x[idx].copy()
            image[:, k] = image[:, k]-side*size[k] if wrap else 2*wall-image[:, k]
            images.append(image)
            owners.append(idx)
            kinds.append(np.full(len(idx), INTERIOR if wrap else kind))
        sites = np.vstack(images)
        vor = Voronoi(sites)
        a, b = np.sort(vor.ridge_points, axis=1).T
        keep = a < n
        a, b = a[keep], b[keep]
        edges = np.asarray(vor.ridge_vertices)[keep]
        vertices = vor.vertices[edges]
        if edges.min() >= 0 and (halo >= max(size) or
                np.max(((vertices - x[a, None])**2).sum(axis=2)) < (.5*halo)**2):
            break
        if halo >= max(size):
            raise ValueError("Unbounded cylindrical cell")
        halo = min(2*halo, max(size))
    j = np.concatenate(owners)[b]
    kind = np.concatenate(kinds)[b]
    d = sites[b] - x[a]
    # Each wall bounds its own generator. Keep only one copy of a periodic face.
    keep = np.where(kind != INTERIOR, a == j, (a < j) | ((a == j) & (d[:, 1] > 0)))
    return a[keep], j[keep], d[keep], kind[keep], vertices[keep]


def _corners(m, vertices):
    """Identify shared corners by joining successive half-edges around each cell."""
    nf = len(m.i)
    inside = m.inside
    half = np.r_[np.arange(nf), nf+np.flatnonzero(inside)]
    cell = np.r_[m.i, m.j[inside]]
    direction = np.vstack((m.bisector, -m.bisector[inside]))
    order = np.lexsort((np.arctan2(direction[:, 1], direction[:, 0]), cell))
    cycle = half[order]
    last = np.cumsum(np.bincount(cell))-1
    following = np.roll(cycle, -1)
    following[last] = cycle[np.r_[0, last[:-1]+1]]
    graph = coo_matrix((np.ones(len(cycle)), ((cycle+nf) % (2*nf), following)),
                       shape=(2*nf, 2*nf))
    count, index = connected_components(graph, directed=False)
    start, end = np.split(index, 2)
    tangent = m.bisector[:, ::-1] * [-1, 1]
    reverse = ((vertices[:, 1]-vertices[:, 0])*tangent).sum(axis=1) < 0
    vertices[reverse] = vertices[reverse, ::-1]
    xy = np.empty((count, 2))
    xy[index] = np.vstack((vertices[:, 0], vertices[:, 1]))
    for kind, k, wall in ((INNER, 0, m.low[0]), (OUTER, 0, m.high[0]),
                          (LOWER, 1, m.low[1]), (UPPER, 1, m.high[1])):
        boundary = m.kind == kind
        xy[start[boundary], k] = xy[end[boundary], k] = wall
    if m.periodic:
        xy[:, 1] = m.low[1]+(xy[:, 1]-m.low[1]) % m.period
    lifted = xy[np.column_stack((start, end))]
    winding = np.zeros(nf, int)
    if m.periodic:
        shifts = np.rint((vertices[:, :, 1]-lifted[:, :, 1])/m.period)
        lifted[:, :, 1] += shifts*m.period
        winding = (shifts[:, 1]-shifts[:, 0]).astype(int)
    euler = count - nf + len(m.points)
    if euler != int(not m.periodic) or np.max(abs(lifted-vertices)) > 1.e-8*max(m.high-m.low):
        raise ValueError("Inconsistent cylindrical face endpoints")
    return xy, start, end, lifted, winding


class Mesh:
    """Use Mesh.rz or Mesh.rphi for a regular start, rebuild for arbitrary sites."""

    @classmethod
    def rz(cls, nr, nz, *, rmax=1., zlim=(-.5, .5), periodic=False):
        """Full rings from the regular axis to rmax, with open or periodic z."""
        return cls._grid(nr, nz, (0., zlim[0]), (rmax, zlim[1]), True, periodic)

    @classmethod
    def sphere(cls, points, radius, segments=128, *, incremental=False):
        """A faceted sphere. Incremental meshes reuse their neighbors on rebuild."""
        if radius <= 0 or segments < 4:
            raise ValueError("Require a positive radius and at least four arc segments")
        return cls(points, np.array([0., -radius]), np.array([radius, radius]),
                   True, False, segments, incremental=incremental)

    @classmethod
    def rphi(cls, nr, nphi, *, rmin=.5, rmax=1.5):
        """A full periodic annulus of unit thickness with two open radial ends."""
        return cls._grid(nr, nphi, (rmin, 0.), (rmax, 2*np.pi), False, True)

    @classmethod
    def _grid(cls, nr, ns, low, high, rz, periodic):
        low, high = np.array(low), np.array(high)
        if (min(nr, ns) < 3 or np.any(high <= low) or not np.isfinite([low, high]).all()
                or (not rz and low[0] <= 0)):
            raise ValueError("Require at least 3 by 3 sites, ordered bounds and a positive annulus radius")
        pts = (np.indices((nr, ns)).reshape(2, -1).T+.5)/[nr, ns]
        return cls(low + pts*(high-low), low, high, rz, periodic)

    def __init__(self, points, low, high, rz, periodic, segments=0, *,
                 incremental=False, previous=None, old_index=None):
        self.axisymmetric, self.periodic = rz, periodic
        self.incremental = incremental
        self.segments = segments
        self.scale = 1. if rz else .5*(low[0]+high[0])
        self.factor = 2*np.pi if rz else 1./self.scale
        self.units = np.array([1., self.scale])
        self.low, self.high = low*self.units, high*self.units
        self.period = self.high[1] - self.low[1]
        self.points = np.array(points, dtype=float, copy=True)
        if periodic:
            self.points[:, 1] = low[1] + (self.points[:, 1]-low[1]) % (high[1]-low[1])
        if (not np.isfinite(self.points).all() or np.any(self.points[:, 0] <= low[0])
                or np.any(self.points[:, 0] >= high[0]) or (not periodic and
                np.any((self.points[:, 1] <= low[1]) | (self.points[:, 1] >= high[1])))):
            raise ValueError("Cylindrical generators must lie inside the domain")
        x = self.sites = self.points * self.units
        if incremental:
            from .incremental import update
            if not (segments and rz and not periodic):
                raise ValueError("Incremental geometry requires a spherical R-z mesh")
            arc, self.box_volume = _arc(high[0], segments)
            if update(self, arc, previous, old_index):
                return
        if segments:
            ridges, self.box_volume = _spherical_ridges(x, high[0], segments)
        else:
            ridges = _ridges(x, self.low, self.high, periodic)
            self.box_volume = .5*self.factor*(high[0]**2-low[0]**2)*self.period
        self.i, self.j, d, self.kind, vertices = ridges
        self.inside = self.kind == INTERIOR
        self.distance = np.linalg.norm(d, axis=1)
        self.bisector = d / self.distance[:, None]
        self.xy, self.start, self.end, endpoints, self.winding = _corners(self, vertices)
        mid = self.mid = endpoints.mean(axis=1)
        delta = self.delta = endpoints[:, 1] - endpoints[:, 0]
        self.length = np.linalg.norm(delta, axis=1)
        r = mid[:, 0]
        # Integrate the two components of the physical oriented area separately.
        area_vector = delta[:, ::-1] * [1., -1.] * (self.factor * r[:, None])
        if not rz:
            area_vector[:, 1] = -delta[:, 0]
        self.area = np.linalg.norm(area_vector, axis=1)
        self.normal = np.divide(area_vector, self.area[:, None], out=self.bisector.copy(),
                                where=self.area[:, None] > 0)
        # The swept volume uses the R-weighted center in both charts.
        swept_center = mid + delta*(delta[:, 0]/(12*np.where(r > 0, r, 1.)))[:, None]
        self.offset = swept_center - x[self.i] - .5*d
        self.face = swept_center if rz else mid
        self.link = d
        self._moments()
        if incremental:
            from .incremental import pack_reference
            pack_reference(self)

    def _moments(self):
        """Exact area and R-weighted moments of the triangles from each site."""
        k = self.inside
        cells = np.r_[self.i, self.j[k]]
        ci = self.mid - self.sites[self.i]
        c = np.vstack((ci, (ci-self.link)[k]))
        d = np.vstack((self.delta, -self.delta[k]))
        triangle = .5*(c[:, 0]*d[:, 1]-c[:, 1]*d[:, 0])
        r = self.sites[cells, 0]

        def total(weights):
            return np.bincount(cells, weights, len(self.points))

        self.cross_section = total(triangle)
        self.volume = self.factor*total(triangle*(r+2*c[:, 0]/3))
        if np.any(self.volume <= 0) or abs(self.volume.sum()-self.box_volume) > 1.e-10*self.box_volume:
            raise ValueError("Invalid cylindrical tessellation, check for coincident sites")
        area_moment = (2*triangle/3)[:, None]*c
        first = (triangle/12)[:, None]*((8*r+6*c[:, 0])[:, None]*c + .5*d[:, :1]*d)
        self.area_center = self.sites + np.column_stack(list(map(total, area_moment.T)))/self.cross_section[:, None]
        self.center = self.sites + self.factor*np.column_stack(list(map(total, first.T)))/self.volume[:, None]
        self.centroid = self.native(self.center)
        self.radius = self.center[:, 0]
        self.h = np.sqrt(self.cross_section if self.axisymmetric else self.volume)

    def native(self, x):
        p = x / self.units
        if self.periodic:
            p[:, 1] = (self.low[1]+(x[:, 1]-self.low[1]) % self.period)/self.scale
        return p

    def rebuild(self, points, *, old_index=None):
        """An optional old_index maps each new site to its predecessor (-1 for new)."""
        return Mesh(points, self.low/self.units, self.high/self.units, self.axisymmetric,
                    self.periodic, self.segments, incremental=self.incremental,
                    previous=self, old_index=old_index)

    @property
    def polygons(self):
        """Counterclockwise polygons unwrapped in each generator's (R,s) chart."""
        if self.incremental:
            return np.split(self.polygon_vertices, self.polygon_offsets[1:-1])
        k = self.inside
        left = self.mid-.5*self.delta
        shift = self.sites[self.j]-self.sites[self.i]-self.link
        right = self.mid+.5*self.delta+shift
        cell = np.r_[self.i, self.j[k]]
        corners = np.vstack((left, right[k]))
        rel = corners-self.sites[cell]
        order = np.lexsort((np.arctan2(rel[:, 1], rel[:, 0]), cell))
        return np.split(corners[order], np.cumsum(np.bincount(cell))[:-1])

    def face_vectors(self):
        left = self.face-self.center[self.i]
        right = left + (self.center-self.sites)[self.i] - (self.center-self.sites)[self.j] - self.link
        return left, right

    def speed(self, w):
        """Physical normal speed, with chart velocities w=(dR/dt,ds/dt)."""
        wi, wj = w[self.i], w[self.j]
        normal = .5*((wi+wj)*self.bisector).sum(axis=1)
        normal += ((wi-wj)*self.offset).sum(axis=1)/self.distance
        swept = self.factor*self.mid[:, 0]*self.length*normal
        return np.divide(swept, self.area, out=np.zeros_like(swept), where=self.inside & (self.area > 0))

    def net(self, flux):
        """Signed sum over each cell including its physical boundary faces."""
        n = len(self.points)
        return (np.bincount(self.i, flux, n)
                - np.bincount(self.j[self.inside], flux[self.inside], n))
