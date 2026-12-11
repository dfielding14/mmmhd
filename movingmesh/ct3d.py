"""Constrained transport on periodic Voronoi polyhedra via shared edge integrals."""

from itertools import product
from math import fsum

import numpy as np
from scipy.spatial import cKDTree

from .ct import Field as PlanarField
from .mesh import build
from .mesh3d import Polyhedra


def _stencil_scale(mesh):
    """Estimate the initial relative sampling frequency along each box axis."""
    # On a tensor grid sum_f (area / separation) n_k^2 = V_box / dx_k^2.
    # On a jittered grid, repeating the estimate in the rescaled coordinates
    # reduces the bias from tilted faces. Leave nearly isotropic meshes alone.
    scale = np.ones(3)
    for iteration in range(4):
        m = mesh if iteration == 0 else build(mesh.points * scale, mesh.box * scale)
        freq = np.sqrt((m.area / m.distance) @ (m.normal**2))
        if freq.max() <= (1.5 if iteration == 0 else 1.01) * freq.min():
            break
        scale *= freq
        scale /= scale.min()
    return scale


def _stencil(mesh, x, scale):
    """Fit a vector quadratic on a compact, continuously tapered stencil."""
    # Sample the same number of layers across long and short cell axes.
    # Keep this coordinate map fixed as the sites move. Re-estimating it
    # every step would change the curl even for unchanged potentials.
    box, sites, x = mesh.box * scale, mesh.points * scale, x * scale
    d, idx = cKDTree(sites, boxsize=box).query(x, k=40)
    if d[:, -1].max() >= 0.5 * np.min(box):
        shifts = np.array(list(product((-1, 0, 1), repeat=3))) * box
        copies = (sites + shifts[:, None]).reshape(-1, 3)
        d, idx = cKDTree(copies).query(x, k=min(40, len(copies)))
        dx = copies[idx] - x[:, None]
        idx %= len(sites)
    else:
        dx = sites[idx] - x[:, None]
        dx -= box * np.rint(dx / box)
    radius = np.maximum(d[:, -1:], 1.01 * d[:, :1])
    r2 = (d / radius) ** 2
    w = (1 - r2) ** 2 / (0.02 + r2)
    w /= w.sum(1, keepdims=True)
    x, y, z = (dx / radius[:, :, None]).transpose(2, 0, 1)
    p = np.stack((np.ones_like(x), x, y, z, x * x, y * y, z * z, x * y, y * z, z * x), axis=2)
    weighted = p.transpose(0, 2, 1) * w[:, None]
    gram = weighted @ p + np.diag([0.0, *([1.0e-12] * 3), *([1.0e-5] * 6)])
    # The derivative of a polynomial in scaled coordinates is needed in
    # physical units for Hermite integration on each physical edge.
    return idx, w, weighted, gram, radius / scale


def _fit(a, stencil):
    idx, w, weighted, gram, radius = stencil
    values = a[idx]
    center = w[:, None] @ values
    fit = np.linalg.solve(gram, weighted @ (values - center))[:, :4]
    fit[:, 1:] /= radius[:, :, None]
    return center[:, 0] + fit[:, 0], fit[:, 1:]


class Geometry:
    def __init__(self, mesh, scale):
        self.mesh = m = mesh
        self.scale = scale
        self.stencil = _stencil(m, m.vertex, scale)
        self.first = np.flatnonzero(np.r_[True, np.diff(m.face) != 0])
        # Moments for the linear variation of B_n across each polygon. Each
        # triangle joins the face centroid to an edge in its own periodic chart.
        center = m.points[m.i] + 0.5 * m.distance[:, None] * m.normal + m.offset
        edge = m.edge_vector[m.edge]
        # Subtract the period from the larger coordinate at a seam. Adding
        # it to a small one first loses digits in thin cells near the origin.
        a = (m.vertex[m.start[m.edge]] + m.box * np.minimum(m.lift, 0)) - (
            center[m.face] - m.box * np.maximum(m.lift, 0)
        )
        b = a + edge
        # The harmonic flux uses the same lifted edges as the circulation.
        # A face-local origin avoids subtracting box-scale terms on tiny faces.
        triangles = 0.5 * m.sign[:, None] * np.cross(a, edge)
        self.area_vector = np.add.reduceat(triangles, self.first, axis=0)
        area = np.einsum("ij,ij->i", triangles, m.normal[m.face])
        self.p = (2 * a + b) * (area / 12)[:, None]
        self.q = (a + 2 * b) * (area / 12)[:, None]


class Field(PlanarField):
    """Evolve periodic vector potential samples and retain the three mean fluxes."""

    def __init__(self, mesh, potential, mean=(0.0, 0.0, 0.0), *, geometry=None, stencil_scale=None):
        if not isinstance(mesh, Polyhedra) or (geometry is not None and geometry.mesh is not mesh):
            raise ValueError("Require matching 3D Voronoi geometry")
        self.mesh = m = mesh
        self.mean = np.asarray(mean, dtype=float)
        a = np.asarray(potential, dtype=float)
        if (
            a.shape != m.points.shape
            or self.mean.shape != (3,)
            or not np.isfinite(a).all()
            or not np.isfinite(self.mean).all()
        ):
            raise ValueError("Expected a finite vector potential at each site and three mean components")
        self.a = a - a.mean(axis=0)
        if geometry is None:
            scale = _stencil_scale(m) if stencil_scale is None else np.asarray(stencil_scale, dtype=float)
            if scale.shape != (3,) or not np.isfinite(scale).all() or np.any(scale <= 0):
                raise ValueError("Expected three positive finite sampling frequencies")
            geometry = Geometry(m, scale)
        self.geometry = g = geometry
        self.vertex_a, grad = _fit(self.a, g.stencil)
        p, q, d = m.start, m.end, m.edge_vector
        # Exact line integral of the Hermite interpolant. Compute this once per
        # physical edge, including its winding, and reuse it on every incident face.
        curve = np.einsum("ni,nij->nj", d, grad[p] - grad[q]) / 12
        self.circulation = np.einsum("ij,ij->i", 0.5 * (self.vertex_a[p] + self.vertex_a[q]) + curve, d)
        oriented = m.sign * self.circulation[m.edge]
        # Faithfully sum the terms of each small loop, including at magnetic nulls.
        stops = np.r_[g.first[1:], len(oriented)]
        flux = np.fromiter((fsum(oriented[i:j]) for i, j in zip(g.first, stops)), dtype=float)
        self.flux = flux + g.area_vector @ self.mean

        # Integral of B = surface integral of (x-xc) B.n, including the first
        # moment of B.n interpolated from the two vertices of each triangle.
        curl = np.column_stack(
            (grad[:, 1, 2] - grad[:, 2, 1], grad[:, 2, 0] - grad[:, 0, 2], grad[:, 0, 1] - grad[:, 1, 0])
        )

        def normal(idx):
            return np.einsum("ij,ij->i", curl[idx[m.edge]], m.normal[m.face])

        correction = np.add.reduceat(g.p * normal(p)[:, None] + g.q * normal(q)[:, None], g.first, axis=0)
        di, dj = m.face_vectors()
        integral = np.zeros_like(m.points)
        np.add.at(integral, m.i, flux[:, None] * di + correction)
        np.add.at(integral, m.j, -flux[:, None] * dj - correction)
        self.B = self.mean + integral / m.volume[:, None]

    def remap(self, new):
        if not isinstance(new, Polyhedra) or not np.array_equal(new.box, self.mesh.box):
            raise ValueError("Remapping requires the same 3D periodic box")
        dist, idx = cKDTree(self.mesh.points, boxsize=new.box).query(new.points)
        a = self.a[idx]
        added = dist > 0.0
        if added.any():
            a[added] = _fit(self.a, _stencil(self.mesh, new.points[added], self.geometry.scale))[0]
        return Field(new, a, self.mean, stencil_scale=self.geometry.scale)

    def snapshot(self):
        m = self.mesh
        return dict(
            potential=self.a,
            stencil_scale=self.geometry.scale,
            mean_field=self.mean,
            B=self.B,
            vertex=m.vertex,
            face_i=m.i,
            face_j=m.j,
            face_flux=self.flux,
            face_normal=m.normal,
            face_area=m.area,
            segment_face=m.face,
            segment_edge=m.edge,
            segment_sign=m.sign,
            segment_lift=m.lift,
            edge_start=m.start,
            edge_end=m.end,
            edge_winding=m.winding,
            edge_integral=self.circulation,
        )
