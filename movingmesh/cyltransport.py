"""Physical heat flux and Newtonian shear stress in cylindrical coordinates."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from .hydro import _gradients
from .transport import _coefficient, heat_flux


def coefficients(m, q, mass, gamma, conductivity, viscosity, parallel_conductivity):
    """Harmonic conductances. No imposed stress or diffusive heat at open ends."""
    if all(np.isscalar(x) and x == 0 for x in (conductivity, viscosity, parallel_conductivity)):
        return None, 0.
    rho, T = q[:, 0], q[:, 4]/q[:, 0]
    mu = _coefficient(viscosity, rho, T, "viscosity")
    laws = [_coefficient(conductivity, rho, T, "conductivity"), mu]
    if not (np.isscalar(parallel_conductivity) and parallel_conductivity == 0):
        if q.shape[1] != 8:
            raise ValueError("Parallel conduction requires a magnetic field")
        laws.append(_coefficient(parallel_conductivity, rho, T, "parallel conductivity"))

    di, dj = m.face_vectors()
    if not m.axisymmetric:
        di[:, 1] *= m.mid[:, 0]/m.scale
        dj[:, 1] *= m.mid[:, 0]/m.scale
    dl = (di*m.normal).sum(axis=1)
    dr = -(dj*m.normal).sum(axis=1)
    face = np.zeros((len(m.i), len(laws)))
    for k, law in enumerate(laws):
        a, b = law[m.i], law[m.j]
        ok = m.inside & (a > 0) & (b > 0)
        np.divide(m.area, dl/np.where(a > 0, a, 1.) + dr/np.where(b > 0, b, 1.),
                  out=face[:, k], where=ok)
    heat = face[:, 0] + (face[:, 2] if len(laws)==3 else 0.)
    bound = 2*np.maximum((gamma-1)*heat, (4./3.)*face[:, 1])
    rate = np.bincount(m.i, bound, len(mass))+np.bincount(m.j, bound, len(mass))
    # The azimuthal normal stress also enters the radial volume source.
    return (face, mu), np.max(rate/mass+4*mu/(rho*m.radius**2))


def _strain(u, grad, r, rz):
    """Twice the traceless strain in the (R,phi,z) orthonormal frame.

    The samples are (vR/R, Omega, vz). Forming the off-diagonal terms
    directly cancels the rigid rotation terms before differencing.
    """
    dr, ds = grad[:, 0], grad[:, 1]
    rr = u+r*dr[:, 0]
    if rz:
        pp, zz = u, ds[:, 2]
        rp, rz_shear, pz = r*dr[:, 1], dr[:, 2]+r*ds[:, 0], r*ds[:, 1]
    else:
        pp, zz = u+r*ds[:, 1], jnp.zeros_like(u)
        rp, rz_shear, pz = r*(dr[:, 1]+ds[:, 0]), dr[:, 2], ds[:, 2]
    mean = (rr+pp+zz)/3.
    return 2*(rr-mean), 2*(pp-mean), 2*(zz-mean), rp, rz_shear, pz


@partial(jax.jit, static_argnames=("rz",))
def flux(q, radius, scale, mu, i, j, di, dj, normal, area, rf, face, magnetic, *, rz):
    """Return transport into i and the cylindrical hoop stress in each cell."""
    v = q[:, 1:4].at[:, :2].divide(radius[:, None])
    T = q[:, 4]/q[:, 0]
    grad = _gradients(jnp.column_stack((v, T)), i, j, di, dj, area)
    mean = .5*(grad[i]+grad[j])
    delta = di-dj
    if not rz:
        # In the annular chart a coordinate distance ds spans (R/Rref) ds.
        delta = delta.at[:, 1].multiply(rf/scale)
        mean = mean.at[:, 1].multiply((scale/rf)[:, None])
        grad = grad.at[:, 1].multiply((scale/radius)[:, None])
    heat = heat_flux(T, mean[:, :, 3], i, j, delta, normal, face, magnetic)
    h = (delta*normal).sum(axis=1)
    g = mean[:, :, :3]
    error = v[j]-v[i]-jnp.einsum("fd,fdv->fv", delta, g)
    g += normal[:, :, None]*(error/jnp.where(h > 0, h, 1.)[:, None])[:, None, :]
    avg = .5*(v[i]+v[j])
    rr, pp, zz, rp, xz, pz = _strain(avg[:, 0], g, rf, rz)
    nr, ns = normal.T
    if rz:
        stress = jnp.column_stack((rr*nr+xz*ns, rp*nr+pz*ns, xz*nr+zz*ns))
    else:
        stress = jnp.column_stack((rr*nr+rp*ns, rp*nr+pp*ns, xz*nr+pz*ns))
    force = (h*face[:, 1])[:, None]*stress
    energy = heat+(force*avg.at[:, :2].multiply(rf[:, None])).sum(axis=1)
    hoop = mu*_strain(v[:, 0], grad, radius, rz)[1]
    return jnp.column_stack((force.at[:, 1].multiply(rf), energy)), hoop
