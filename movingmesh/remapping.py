"""Conservative, limited reconstruction over donor intersections."""

import numpy as np

from . import gravity
from .cylmesh import Mesh as CylMesh


def rotating_parts(old, U, source, weights, xy, potential, *, stencil=None):
    """Conservative spherical hydro reconstruction with physical velocities."""
    # Reconstruct v_phi, then use the lever arm of each intersection.
    # Copying j_z into a daughter at half the radius would quadruple its
    # rotational kinetic energy. A common velocity offset conserves Lz.
    physical = U.copy()
    physical[:, 2] /= old.radius if stencil is None else old.radius[stencil[0]]
    parts = linear_parts(old, physical, source, weights, xy, physical_momenta=True, stencil=stencil)
    parts[:, 2] *= xy[:, 0]
    lever = parts[:, 0]*xy[:, 0]
    moment = np.bincount(source, lever, len(U))
    residual = U[:, 2]-np.bincount(source, parts[:, 2], len(U))
    parts[:, 2] += lever*residual[source]/moment[source]
    if potential is not None:
        # Recenter the potential at the same intersections so that the
        # subsequent conservative potential drop is a quadrature residual.
        phi = gravity.values(potential, xy)
        mean = np.bincount(source, parts[:, 0]*phi, len(U))/U[:, 0]
        parts[:, 4] += parts[:, 0]*(phi-mean[source])
    return parts


def linear_parts(mesh, U, src, weights, centers, *, physical_momenta=False, stencil=None):
    """Return the conserved integrals in each overlap, in the donor's chart."""
    n, dim = len(U), mesh.points.shape[1]
    cylindrical = isinstance(mesh, CylMesh)
    angular = cylindrical and not physical_momenta
    result = U[src] * weights[:, None]
    # A whole donor goes into exactly one receiver unchanged.
    cut = np.bincount(src, minlength=n) > 1
    active = cut[src]
    if not active.any():
        return result
    donors = np.flatnonzero(cut)
    local = np.cumsum(cut) - 1
    k = local[src[active]]
    volume = mesh.volume
    center = mesh.center if cylindrical else mesh.centroid
    if stencil is not None:
        # U contains only the changed donors and their slope neighbors.
        cells, i, j, area = stencil
        volume = volume[cells]
        center = center[cells]
    q = U / volume[:, None]
    base = q[donors]
    if stencil is not None:
        dx = center[j] - center[i]
    elif dim == 1:
        i = np.repeat(donors, 2)
        j = i + np.tile([-1, 1], len(donors))
        valid = (j >= 0) & (j < n)
        i, j = i[valid], j[valid]
        dx = mesh.centroid[j] - mesh.centroid[i]
        area = 1.0
    else:
        i, j = np.r_[mesh.i, mesh.j], np.r_[mesh.j, mesh.i]
        di, dj = mesh.face_vectors()
        use = cut[i] & (i != j) if cylindrical else cut[i]
        dx = np.vstack((di - dj, dj - di))[use]
        area = np.tile(mesh.area, 2)[use]
        i, j = i[use], j[use]

    # Fit energy in the donor's rest frame. Fit velocities and mass fractions
    # directly so a dense neighbor cannot steepen the slope in a dilute cell.
    dq = q[j] - q[i]
    mhd2 = dim == 2 and U.shape[1] in (6, 7)
    energy = 4 if mhd2 or cylindrical else dim + 1
    fluid = U.shape[1] > energy
    tagged = U.shape[1] == energy + 2 + int(mhd2)
    row = local[i]
    if fluid:
        v = base[:, 1:energy] / base[:, :1]
        # With L_z as the second momentum, v holds specific angular momentum
        # and d(kinetic energy)/dL_z is the donor's angular velocity.
        derivative = v
        if angular:
            derivative = v.copy()
            derivative[:, 1] /= mesh.radius[donors]**2
        dq[:, energy] -= ((dq[:, 1:energy] - 0.5 * dq[:, :1] * v[row]) * derivative[row]).sum(1)
        specific = np.r_[1:energy, -1] if tagged else slice(1, energy)
        values = U[:, specific] / U[:, :1]
        dq[:, specific] = values[j] - values[i]

    a = dx * (area / (dx * dx).sum(1))[:, None]

    def accumulate(values):
        out = np.zeros((len(donors), dim, values.shape[1]))
        np.add.at(out, row, a[:, :, None] * values[:, None, :])
        return out

    if dim == 1:
        grad = accumulate(dq) / np.bincount(row)[:, None, None]
    else:
        gram = accumulate(dx)
        good = np.linalg.det(gram) > 1.0e-12 * np.trace(gram, axis1=1, axis2=2) ** dim
        grad = np.zeros((len(donors), dim, q.shape[1]))
        grad[good] = np.linalg.solve(gram[good], accumulate(dq)[good])

    # Remove the residual dipole from rounded intersection coordinates.
    offset = centers[active] - center[src[active]]
    mean = np.zeros((len(donors), dim))
    np.add.at(mean, k, weights[active, None] * offset)
    change = np.einsum("nd,ndk->nk", offset - mean[k], grad[k])
    low, high = np.zeros_like(base), np.zeros_like(base)
    np.minimum.at(low, row, dq)
    np.maximum.at(high, row, dq)

    def limit(columns):
        delta = change[:, columns]
        bound = np.where(delta > 0, high[:, columns][k], low[:, columns][k])
        factor = np.ones_like(base[:, columns])
        np.minimum.at(factor, k, np.divide(bound, delta, out=np.ones_like(delta), where=delta != 0))
        delta *= factor[k]

    limit(0)
    if fluid:
        rho = base[k, 0] + change[:, 0]
        # Recenter the specific quantities on the mass of each overlap. One
        # common slope factor per donor then preserves every extensive sum.
        mean = np.zeros_like(base[:, specific])
        mass_fraction = weights[active] * rho / base[k, 0]
        np.add.at(mean, k, mass_fraction[:, None] * change[:, specific])
        change[:, specific] -= mean[k]
    limit(slice(1, None))
    if fluid:
        change[:, specific] *= rho[:, None]
        if tagged:
            change[:, -1] += values[src[active], -1] * change[:, 0]
        # If one overlap would have nonpositive internal energy, revert the
        # whole donor. The CT field is checked separately on the receiving mesh.
        internal = base[:, energy] - 0.5 * (derivative * base[:, 1:energy]).sum(1)
        square = change[:, 1:energy] ** 2
        if angular:
            square[:, 1] /= mesh.radius[donors[k]]**2
        bad = 2 * rho * (internal[k] + change[:, energy]) <= square.sum(1)
        change[:, energy] += ((change[:, 1:energy] + 0.5 * change[:, :1] * v[k]) * derivative[k]).sum(1)
        change[:, 1:energy] += change[:, :1] * v[k]
        if bad.any():
            change[np.isin(k, k[bad])] = 0.0
    result[active] += (weights[active] * volume[src[active]])[:, None] * change
    return result
