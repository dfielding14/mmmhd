"""Periodic Voronoi geometry. All face coordinates are local to site i."""

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.spatial import QhullError, Voronoi


@dataclass(frozen=True)
class Mesh:
    points: np.ndarray
    box: float | np.ndarray
    volume: np.ndarray
    centroid: np.ndarray
    i: np.ndarray
    j: np.ndarray
    normal: np.ndarray
    area: np.ndarray
    distance: np.ndarray
    offset: np.ndarray  # Face center minus midpoint of the pair of generators.

    @property
    def box_volume(self):
        return self.box**self.points.shape[1] if np.ndim(self.box) == 0 else np.prod(self.box)

    def face_vectors(self):
        """Displacements from the two cell centroids to each face, across seams."""
        dc = self.centroid - self.points
        half = 0.5 * self.distance[:, None] * self.normal
        return self.offset + half - dc[self.i], self.offset - half - dc[self.j]

    def speed(self, w):
        """Normal velocity of the moving bisector at the face center."""
        wi, wj = w[self.i], w[self.j]
        return (0.5 * ((wi + wj) * self.normal).sum(axis=1)
                + ((wi - wj) * self.offset).sum(axis=1) / self.distance)

    @property
    def polygons(self):
        """Unwrapped counterclockwise cells for remapping and plotting."""
        tangent = np.column_stack((-self.normal[:, 1], self.normal[:, 0]))
        corner = 0.5 * (self.distance[:, None] * self.normal - self.area[:, None] * tangent)
        cells = np.concatenate((self.i, self.j))
        v = np.vstack((self.offset + corner, self.offset - corner))
        order = np.lexsort((np.arctan2(v[:, 1], v[:, 0]), cells))
        return np.split((self.points[cells] + v)[order], np.cumsum(np.bincount(cells))[:-1])


def _ridges(points, box):
    # A halo wider than twice the largest cell radius excludes all missing images.
    n = len(points)
    shifts = np.array([s for s in product((-1, 0, 1), repeat=2) if s != (0, 0)]) * box
    halo = min(box, 3.5 * box / np.sqrt(n))
    images = points + shifts[:, None]
    while True:
        copy, owner = np.nonzero(((images >= -halo) & (images <= box + halo)).all(axis=2))
        sites = np.vstack((points, images[copy, owner]))
        try:
            vor = Voronoi(sites)
        except QhullError:
            # A partial halo can leave a line of generators collinear.
            if halo == box:
                raise
            halo = box
            continue
        a, b = vor.ridge_points.T
        central = (a < n) | (b < n)
        edges = np.asarray(vor.ridge_vertices)[central]
        a, b = np.minimum(a[central], b[central]), np.maximum(a[central], b[central])
        vertices = vor.vertices[edges]
        if halo == box or (edges.min() >= 0 and
                            np.max(np.sum((vertices - points[a, None])**2, axis=2)) < (halo/2)**2):
            break
        halo = min(box, 2 * halo)

    # Select just one copy, including for a cell that meets its own periodic image.
    j = np.concatenate((np.arange(n), owner))[b]
    d = sites[b] - points[a]
    forward = (d[:, 0] > 0) | ((d[:, 0] == 0) & (d[:, 1] > 0))
    keep = (a < j) | ((a == j) & forward)
    return a[keep], j[keep], d[keep], vertices[keep]


def build(points, box=1.0):
    """Tessellate periodic generators in a square or a 3D rectangular box."""
    points = np.asarray(points, dtype=float)
    if np.ndim(box):
        box = np.asarray(box, dtype=float)
        if box.shape != (3,) or points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("Three box lengths require 3D generators")
    if (points.ndim != 2 or points.shape[1] not in (2, 3) or not len(points)
            or not np.isfinite(points).all() or not np.isfinite(box).all() or np.any(box <= 0)):
        raise ValueError("Expected nonempty planar or 3D generators and a positive box length")
    points = points % box
    if points.shape[1] == 3:
        from .mesh3d import build as polyhedra
        return polyhedra(points, box)
    i, j, d, vertices = _ridges(points, box)
    distance = np.linalg.norm(d, axis=1)
    normal = d / distance[:, None]
    area = np.linalg.norm(vertices[:, 1] - vertices[:, 0], axis=1)
    offset = vertices.mean(axis=1) - points[i] - 0.5 * d

    # Triangles from each generator to each incident edge partition the cell.
    triangle = 0.25 * distance * area
    cells = np.concatenate((i, j))
    volume = np.bincount(cells, np.tile(triangle, 2), minlength=len(points))
    if np.any(volume <= 0) or not np.isclose(volume.sum(), box**2, rtol=1e-10, atol=0):
        raise ValueError("Invalid periodic tessellation. Check for coincident generators")
    moment = triangle[:, None] / 3 * (2 * offset + d)
    other = triangle[:, None] / 3 * (2 * offset - d)
    first = np.column_stack([np.bincount(cells, col) for col in np.vstack((moment, other)).T])
    return Mesh(points, box, volume, points + first / volume[:, None],
                i, j, normal, area, distance, offset)
