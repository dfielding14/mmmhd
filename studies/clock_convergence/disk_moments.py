"""Axisymmetric cold-gas moments on actual finite-volume cells.

Use oriented polygon edges to integrate z^0, z^1 and z^2 on a stack of
cylindrical annuli, including all partial cells. No centroid-in-aperture
selection, rasterization or temperature interpolation enters the integrals.
"""

import numpy as np

from movingmesh.cgm import TCUT
from movingmesh.incremental import pack_reference


RADII = np.linspace(.2, 1., 9)


def annuli(m, radii=RADII, height=1.):
    """Return contributing cell ids and three arrays indexed by annulus and cell."""
    if not hasattr(m, 'polygon_vertices'):
        pack_reference(m)  # First frame of a branch from a Qhull archive.
    v = m.polygon_vertices
    starts = m.polygon_offsets
    lo = np.minimum.reduceat(v, starts[:-1])
    hi = np.maximum.reduceat(v, starts[:-1])
    cells = np.flatnonzero((hi[:, 0] > radii[0]) & (lo[:, 0] < radii[-1])
                           & (hi[:, 1] > -height) & (lo[:, 1] < height))
    count = np.diff(starts)[cells]
    begin = np.cumsum(count)-count
    edge = np.arange(count.sum()) + np.repeat(starts[cells]-begin, count)
    end = edge+1
    end[begin+count-1] = starts[cells]
    r, z = v[edge].T
    dr, dz = (v[end]-v[edge]).T
    # The horizontal edges have zero dz and hence zero contribution.
    zin = np.divide(1., dz, out=np.zeros_like(dz), where=dz != 0.)
    lower = np.clip((-height-z)*zin, 0., 1.)
    upper = np.clip((height-z)*zin, 0., 1.)
    left, right = np.minimum(lower, upper), np.maximum(lower, upper)
    rin = np.divide(1., dr, out=np.zeros_like(dr), where=dr != 0.)

    def exterior(a):
        # Green's theorem on R > a. The primitive pi*(R^2-a^2)*z^k
        # vanishes at R=a. The horizontal clipping edges contribute zero.
        t = np.clip((a-r)*rin, 0., 1.)
        s0 = np.where(dr > 0., np.maximum(left, t), left)
        s1 = np.where(dr < 0., np.minimum(right, t), right)
        length = np.maximum(0., s1-s0)
        length[(dr == 0.) & (r < a)] = 0.
        mid = .5*(s0+s1)
        x, y = r+mid*dr, z+mid*dz
        u, w = dr*length, dz*length
        # Exact polynomial moments of one straight, clipped edge.
        b = (x-a)*(x+a)
        f0 = b+u**2/12
        f1 = y*f0+x*u*w/6
        f2 = y*y*f0+y*x*u*w/3+w*w*(b/12+u**2/80)
        return np.array([np.add.reduceat(np.pi*w*f, begin) for f in (f0, f1, f2)])

    moments = np.stack([exterior(a) for a in radii])
    volume, zm, z2m = (moments[:-1]-moments[1:]).transpose(1, 0, 2)
    # Avoid cancellation where the two exterior integrals have identical support.
    outside = (lo[cells, 0] >= radii[1:, None]) | (hi[cells, 0] <= radii[:-1, None])
    for x in (volume, zm, z2m):
        x[outside] = 0.
    exact = 2*np.pi*height*np.diff(radii**2)
    np.testing.assert_allclose(volume.sum(axis=1), exact, rtol=5.e-12)
    np.testing.assert_allclose(zm.sum(axis=1), 0., atol=5.e-13)
    np.testing.assert_allclose(z2m.sum(axis=1), exact*height**2/3, rtol=5.e-12)
    if np.min(volume) < -2.e-13 or np.min(z2m) < -2.e-13:
        raise ArithmeticError("Negative clipped volume or second moment")
    return cells, volume, zm, z2m


def ratio(num, den):
    return np.divide(num, den, out=np.zeros_like(num), where=den > 1.e-15)


def decomposition(m, q, radii=RADII):
    """Mass-weighted vertical translation and linear expansion in each annulus."""
    cells, dv, dz, dz2 = annuli(m, radii)
    rho, vr, vp, vz, p = q[cells].T
    cold = p < 2*TCUT*rho
    rotating = cold & (vp > .8) & (abs(vr) < .25)
    weight = np.where(cold, rho, 0.)
    mass = dv @ weight
    z = dz @ weight
    z2 = dz2 @ weight
    momentum = dv @ (weight*vz)
    zv = dz @ (weight*vz)
    thermal = dv @ (p*cold)
    ram = dv @ (weight*vz**2)
    displacement = ratio(z**2, mass)
    centered = z2-displacement
    bulk = ratio(momentum**2, mass)
    covariance = zv-ratio(z*momentum, mass)
    linear = ratio(covariance**2, centered)
    residual = ram-bulk-linear
    if min(centered.min(), residual.min()) < -1.e-12:
        raise ArithmeticError("Negative variance in the cold layer")
    part = dict(mass=mass, thermal=thermal, ram=ram, z2=z2, bulk=bulk, linear=linear,
                residual=residual, contraction=np.where(covariance < 0., linear, 0.),
                displacement=displacement, centered=centered, zv=zv,
                rot_mass=dv @ (rho*rotating), rot_z2=dz2 @ (rho*rotating),
                rot_ram=dv @ (rho*rotating*vz**2), rot_thermal=dv @ (p*rotating),
                shift=z, momentum=momentum)
    return part


def metrics(d):
    """Take ratios only after summing the desired time and radial intervals."""
    total = {k: np.sum(v) for k, v in d.items()}
    m, p = total["mass"], total["thermal"]
    return dict(H=np.sqrt(total["z2"]/m), Q=total["ram"]/p, T=p/m,
                H_centered=np.sqrt(total["centered"]/m),
                H_shift=np.sqrt(total["displacement"]/m),
                Q_bulk=total["bulk"]/p, Q_linear=total["linear"]/p,
                Q_residual=total["residual"]/p, Q_contraction=total["contraction"]/p,
                rotating=total["rot_mass"]/m, H_rot=np.sqrt(total["rot_z2"]/total["rot_mass"]),
                Q_rot=total["rot_ram"]/total["rot_thermal"],
                other_Z2=1-total["rot_z2"]/total["z2"], other_ram=1-total["rot_ram"]/total["ram"])
