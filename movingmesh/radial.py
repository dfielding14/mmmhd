"""Spherical 1D Voronoi shells with reflecting boundaries at zero and R."""

import jax
import jax.numpy as jnp
import numpy as np

from . import gravity
from .riemann import hllc, primitive
from .remapping import linear_parts


def volumes(edges):
    a, b = edges[:-1], edges[1:]
    return (4 * np.pi / 3) * (b - a) * (a*a + a*b + b*b)


def centroids(edges):
    a, b = edges[:-1], edges[1:]
    return (.75 * (a+b) * (a*a + b*b) / (a*a + a*b + b*b))[:, None]


class Shells:
    """Ordered generators in (0, box). Each cell represents a full spherical shell."""

    def __init__(self, points, box=.5):
        self.points = np.asarray(points, dtype=float)
        self.box = box
        if (self.points.ndim != 2 or self.points.shape[1] != 1 or len(points) < 2
                or not 0 < box < np.inf):
            raise ValueError("Require (N, 1) radial generators and a positive radius")
        r = self.points[:, 0]
        if not (0 < r[0] and r[-1] < box and np.all(np.diff(r) > 0)):
            raise ValueError("Radial generators must be strictly ordered inside the domain")
        self.edges = np.r_[0., .5 * (r[1:] + r[:-1]), box]
        self.volume = volumes(self.edges)
        self.area = 4 * np.pi * self.edges**2
        self.centroid = centroids(self.edges)

    def remap(self, new, U, *, order=1, potential=None):
        # The union of the two sets of faces partitions all shell intersections.
        edges = np.union1d(self.edges, new.edges)
        src = np.searchsorted(self.edges, edges[:-1], side="right") - 1
        dst = np.searchsorted(new.edges, edges[:-1], side="right") - 1
        overlap = volumes(edges)
        weight = overlap / np.bincount(src, overlap)[src]
        if order not in (1, 2):
            raise ValueError("Remap order must be 1 or 2")
        parts = (linear_parts(self, U, src, weight, centroids(edges)) if order == 2
                 else weight[:, None]*U[src])
        if potential is not None:
            parts[:, 2] += parts[:, 0]*(gravity.values(potential, self.centroid)[src]
                                        - gravity.values(potential, new.centroid)[dst])
        return np.column_stack([np.bincount(dst, part) for part in parts.T])

    def timestep(self, w, v, sound, cfl, diffusion=0.):
        speed = np.r_[0., .5 * (w[:-1] + w[1:]), 0.]
        left = sound + abs(v - speed[:-1])
        right = sound + abs(v - speed[1:])
        rate = np.r_[left[0], np.maximum(right[:-1], left[1:]), right[-1]] * self.area
        r = self.points[:, 0]
        strain = max(np.max(abs(np.diff(w)) / np.diff(r)), -w[0]/r[0], w[-1]/(self.box-r[-1]))
        hydro = max(np.max((rate[:-1] + rate[1:]) / (2*self.volume)), strain)
        return float(cfl / (hydro + diffusion))


def _transport(q, edges, center, face):
    # For zero bulk viscosity, div(tau)_r = r^-3 d(r^3 tau_rr)/dr
    # and tau_rr = (4/3) mu r d(v/r)/dr. Homologous expansion has no shear.
    omega = q[:, 1] / center
    wall = edges == edges[-1]
    left = jnp.pad(omega, (1, 0), mode="edge")
    right = jnp.where(wall, 0., jnp.pad(omega, (0, 1), mode="edge"))
    stress = face[:, 1] * (right - left)
    work = jnp.where(wall, 0., .5 * (right + left) * stress)
    heat = face[:, 0] * jnp.pad(jnp.diff(q[:, 2] / q[:, 0]), 1)
    return jnp.diff(stress) / center, jnp.diff(work + heat)


def _equilibrium(q, potential, faces):
    """Local isothermal profile at each face and at each neighboring centroid."""
    dphi = jnp.stack((faces[:-1]-potential, faces[1:]-potential,
                      jnp.r_[0., -jnp.diff(potential)], jnp.r_[jnp.diff(potential), 0.]))
    depth = -dphi * (q[:, 0] / q[:, 2])
    # In a cold free fall a scale height can be much shorter than a shell.
    # There use ordinary PLM and the direct force instead of an exponential.
    resolved = jnp.max(abs(depth), axis=0) <= 1.
    offset = jnp.expm1(jnp.where(resolved, depth, 0.))
    return offset[:, :, None] * (q * jnp.array([1., 0., 1.])), resolved


@jax.jit
def _rate(u, edges, center, area, speed, gamma, transport=None, source=None):
    """Minmod PLM on shell centroids, with an exactly balanced pressure force."""
    q = primitive(u[:, :3], gamma)
    dx = jnp.diff(center)
    width = jnp.where(dx > 0, dx, 1.)[:, None]
    dq = jnp.diff(q, axis=0)
    if source is None:
        secant = dq / width
        a, b = secant[:-1], secant[1:]
    else:
        phi, faces, force = source
        (dl, dr, prev, nxt), resolved = _equilibrium(q, phi, faces)
        a = ((dq + prev[1:]) / width)[:-1]
        b = ((dq - nxt[:-1]) / width)[1:]
    slope = .5 * (jnp.sign(a) + jnp.sign(b)) * jnp.minimum(abs(a), abs(b))
    slope = jnp.pad(slope, ((1, 1), (0, 0)))
    lo = q + slope * (edges[:-1] - center)[:, None]
    hi = q + slope * (edges[1:] - center)[:, None]
    if source is not None:
        lo, hi = lo + dl, hi + dr
        good = jnp.all(jnp.minimum(lo, hi)[:, ::2] > 0., axis=1)
        lo, hi = jnp.where(good[:, None], lo, q), jnp.where(good[:, None], hi, q)
        slope = jnp.where(good[:, None], slope, 0.)
    mirror = jnp.array([1., -1., 1.])
    left = jnp.vstack((lo[0] * mirror, hi))
    right = jnp.vstack((lo, hi[-1] * mirror))
    # Repeated outer radii mark unused slots in the JIT batch.
    right = jnp.where((edges == edges[-1])[:, None], left * mirror, right)
    flux, pv = hllc(left, right, jnp.ones_like(left[:, :1]), speed, gamma, pressure_work=True)
    power = 0.
    if u.shape[1] == 4:
        f = jnp.clip(u[:, -1] / u[:, 0], 0., 1.)
        fl, fr = jnp.pad(f, (1, 0), mode="edge"), jnp.pad(f, (0, 1), mode="edge")
        power = jnp.sum(area * pv * (fl - fr))
        flux = jnp.column_stack((flux, flux[:, 0] * jnp.where(flux[:, 0] >= 0, fl, fr)))
    # Integrate 8 pi r P dr. Subtract the constant part from the two face fluxes
    # before differencing, leaving only the first moment of the pressure slope.
    pl = pr = jnp.zeros_like(u).at[:, 1].set(q[:, 2])
    if source is not None:
        # The equilibrium part integrates to [4 pi r^2 P_eq] on the shell.
        pl, pr = pl.at[:, 1].add(dl[:, 2]), pr.at[:, 1].add(dr[:, 2])
    rhs = area[:-1, None] * (flux[:-1] - pl) - area[1:, None] * (flux[1:] - pr)
    if source is not None:
        work = (area[:-1]*flux[:-1, 0]*(faces[:-1]-phi)
                - area[1:]*flux[1:, 0]*(faces[1:]-phi))
        rhs = rhs.at[:, 2].add(work).at[:, 1].add(jnp.where(resolved, 0., force))
    if transport is not None:
        force, energy = _transport(q, edges, center, transport)
        rhs = rhs.at[:, 1].add(force).at[:, 2].add(energy)
    moment = 2 * volumes(edges) - center * jnp.diff(4 * jnp.pi * edges**2)
    return rhs.at[:, 1].add(moment * slope[:, 2]), power


def stages(old, w, dt, capacity, potential=None):
    points = old.points + dt * w
    if points[0, 0] <= 0 or points[-1, 0] >= old.box or np.any(np.diff(points[:, 0]) <= 0):
        raise FloatingPointError("Crossed radial generators. Reduce the timestep")
    new = Shells(points, old.box)
    # Exact mean area of each linearly moving face for the two RK stages.
    a, b = old.edges, new.edges
    area = (4 * np.pi / 3) * (a*a + a*b + b*b)
    # Use the displacement actually represented after rounding the updated radii.
    speed = (b - a) / dt
    n = len(points)

    def pad(x):
        return np.pad(x, (0, capacity - n), mode="edge")

    area, speed = pad(area), pad(speed)

    def rhs(mesh, U, gamma, transport=None):
        u = np.pad(U / mesh.volume[:, None], ((0, capacity - n), (0, 0)), mode="edge")
        if transport is not None:
            transport = np.pad(transport, ((0, capacity - n), (0, 0)))
        source = None
        if potential is not None:
            accel = gravity.force(potential, mesh.centroid, np.diff(mesh.edges))[:, 0]
            source = (pad(gravity.values(potential, mesh.centroid)),
                      pad(gravity.values(potential, mesh.edges[:, None])), pad(U[:, 0]*accel))
        rate, work = _rate(u, pad(mesh.edges), pad(mesh.centroid[:, 0]), area, speed, gamma, transport, source)
        return np.asarray(rate)[:n], float(work)

    return new, rhs
