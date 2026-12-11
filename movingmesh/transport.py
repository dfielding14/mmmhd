"""Isotropic and field-aligned conduction and Newtonian shear viscosity."""

import jax.numpy as jnp
import numpy as np

from .radial import Shells


def _coefficient(law, rho, temperature, name):
    value = np.asarray(law(rho, temperature) if callable(law) else law)
    if value.ndim and (not callable(law) or value.shape != rho.shape):
        raise ValueError(f"{name} must be constant or a function returning one value per cell")
    if value.dtype.kind not in "iuf" or not np.all(np.isfinite(value) & (value >= 0)):
        raise ValueError(f"{name} must be finite and nonnegative")
    return np.broadcast_to(value, rho.shape)


def label(law):
    """Keep callable objects out of snapshots, which are read with pickle disabled."""
    return getattr(law, "__qualname__", type(law).__name__) if callable(law) else float(law)


def conductances(mesh, U, volume, gamma, conductivity, viscosity, *, velocity_dim=None,
                 parallel_conductivity=0.):
    """Return integrated face coefficients and the largest explicit diffusion rate."""
    aligned = not (np.isscalar(parallel_conductivity) and parallel_conductivity == 0)
    if not aligned and np.isscalar(conductivity) and np.isscalar(viscosity) and conductivity == viscosity == 0:
        return None, 0.
    dim = mesh.points.shape[1] if velocity_dim is None else velocity_dim
    mass = U[:, 0]
    rho = mass / volume
    kinetic = .5 * (U[:, 1:dim+1]**2).sum(axis=1) / mass
    temperature = (gamma-1) * (U[:, dim+1] - kinetic) / mass
    k = _coefficient(conductivity, rho, temperature, "conductivity")
    mu = _coefficient(viscosity, rho, temperature, "viscosity")
    laws = [k, mu]
    if aligned:
        if isinstance(mesh, Shells):
            raise ValueError("Parallel conduction requires a magnetic field")
        laws.append(_coefficient(parallel_conductivity, rho, temperature, "parallel conductivity"))
    # Two half-cell resistances in series. A zero coefficient blocks that face.
    with np.errstate(divide="ignore"):
        resistance = 1. / np.column_stack(laws)

    if isinstance(mesh, Shells):
        r = mesh.centroid[:, 0]
        edge = mesh.edges[1:-1]
        left = (edge - r[:-1])[:, None] * resistance[:-1]
        right = (r[1:] - edge)[:, None] * resistance[1:]
        face = np.zeros((len(r)+1, 2))
        face[1:-1] = mesh.area[1:-1, None] / (left + right)
        # The stationary outer wall is insulating and has zero normal velocity.
        face[-1, 1] = mesh.area[-1] * mu[-1] / (mesh.box - r[-1])
        face[:, 1] *= (4./3.) * mesh.edges**2
        total = face[:-1] + face[1:]
        rate = np.maximum((gamma-1)*total[:, 0], total[:, 1]/r**2)
    else:
        i, j = mesh.i, mesh.j
        di, dj = mesh.face_vectors()
        left = (di * mesh.normal).sum(axis=1)[:, None] * resistance[i]
        right = -(dj * mesh.normal).sum(axis=1)[:, None] * resistance[j]
        face = mesh.area[:, None] / (left + right)
        # Allow for the transverse gradient correction on nonorthogonal centroids.
        conduction = face[:, 0]+face[:, 2] if aligned else face[:, 0]
        bound = 2 * np.maximum((gamma-1)*conduction, (4./3.)*face[:, 1])
        rate = np.bincount(i, bound, len(U)) + np.bincount(j, bound, len(U))
    return face, np.max(rate / mass)


def _bounded_heat(T, i, j, low, correction, capacity):
    """Limit the oblique flux correction by both cells' explicit heat budgets."""
    cells, neighbors = jnp.r_[i,j], jnp.r_[j,i]
    minimum, maximum = T.at[cells].min(T[neighbors]), T.at[cells].max(T[neighbors])
    net = jnp.zeros_like(T).at[i].add(low).at[j].add(-low)
    change = jnp.r_[correction, -correction]

    def fraction(limit, sign):
        available = sign*((limit-T)*capacity-net)
        request = jnp.zeros_like(T).at[cells].add(jnp.maximum(sign*change,0.))
        return jnp.clip(available/jnp.where(request>0,request,1.),0.,1.)

    up, down = fraction(maximum,1.), fraction(minimum,-1.)
    factor = jnp.where(correction > 0, jnp.minimum(up[i],down[j]), jnp.minimum(down[i],up[j]))
    return low + factor*correction


def heat_flux(temperature, mean_gradient, i, j, delta, normal, face, magnetic):
    """Conductive energy into cell i using a local orthonormal face frame."""
    h = (delta * normal).sum(axis=1)
    # Correct the normal derivative for the tangential offset between centroids.
    jump = temperature[j] - temperature[i]
    skew = ((delta - h[:, None]*normal) * mean_gradient).sum(axis=1)
    heat = face[:, 0] * (jump - jnp.clip(skew, -abs(jump), abs(jump)))
    if magnetic is not None:
        B, bn, capacity = magnetic
        # Normalize with all three components even when d/dz vanishes.
        n = jnp.pad(normal, ((0,0),(0,3-normal.shape[1])))
        b = .5*(B[i]+B[j])
        b += n*(bn-(b*n).sum(1))[:,None]
        strength = jnp.linalg.norm(b, axis=1)
        inv = jnp.where(strength > 0, 1./jnp.where(strength>0,strength,1.), 0.)
        normal_b = bn*inv
        tangent_b = b[:, :normal.shape[1]]*inv[:,None]-normal*normal_b[:,None]
        low = heat+face[:, 2]*normal_b**2*jump
        oblique = h*(tangent_b*mean_gradient).sum(1)-normal_b*skew
        heat = _bounded_heat(temperature,i,j,low,face[:, 2]*normal_b*oblique,capacity)
    return heat


def planar_flux(q, grad, i, j, di, dj, normal, face, *, magnetic=None):
    """Area-integrated stress and energy transport into cell i from cell j."""
    v = q[:, 1:-1]
    temperature = q[:, -1] / q[:, 0]
    delta = di - dj
    h = (delta * normal).sum(axis=1)
    mean = .5 * (grad[i] + grad[j])
    heat = heat_flux(temperature, mean[:, :, -1], i, j, delta, normal, face, magnetic)
    g = mean[:, :, 1:-2]  # derivative direction, velocity component
    error = v[j] - v[i] - jnp.einsum("fd,fdv->fv", delta, g)
    g += normal[:, :, None] * (error / jnp.where(h > 0, h, 1.)[:, None])[:, None, :]
    if v.shape[1] == 3 and normal.shape[1] == 2:
        # In 2.5D, v_z varies in the plane but z derivatives vanish.
        g = jnp.pad(g, ((0, 0), (0, 1), (0, 0)))
        normal = jnp.pad(normal, ((0, 0), (0, 1)))
    strain = g + jnp.swapaxes(g, 1, 2)
    div = jnp.trace(g, axis1=1, axis2=2)
    traction = jnp.einsum("fd,fdv->fv", normal, strain) - (2./3.)*div[:, None]*normal
    force = (h * face[:, 1])[:, None] * traction
    work = (.5 * (v[i] + v[j]) * force).sum(axis=1)
    return jnp.column_stack((force, heat + work))
