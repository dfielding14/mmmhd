"""Constrained transport in a meridional section and in the disk plane."""

from math import fsum

import numpy as np
from scipy.spatial import cKDTree

from .ct import _fit


def _stencil(m, points):
    """Quadratic vertex fit, even across R=0 and one-sided at open boundaries."""
    x = m.sites
    if m.axisymmetric:
        x = np.vstack((x, x*[-1., 1.]))
    if m.periodic:
        x = np.vstack((x, x+[0., m.period], x-[0., m.period]))
    # Normalize both coordinate directions for long cylinders and thin annuli.
    proj = m.length[:, None] * abs(m.bisector)
    span = np.column_stack([np.bincount(m.i, a, len(m.points))
                            + np.bincount(m.j[m.inside], a[m.inside], len(m.points)) for a in proj.T])
    unit = np.median(2*m.cross_section[:, None]/span, axis=0)
    d, j = cKDTree(x/unit).query(points/unit, k=min(20, len(x)))
    radius = np.maximum(d[:, -1:], 1.01*d[:, :1])
    X, Y = ((x[j]-points[:, None]) / (radius*unit)[:, None]).transpose(2, 0, 1)
    w = (1-(d/radius)**2)**2 / (.02 + X*X + Y*Y)
    w /= w.sum(axis=1, keepdims=True)
    p = np.stack((np.ones_like(X), X, Y, X*X, X*Y, Y*Y), axis=2)
    gram = np.swapaxes(p, 1, 2) @ (w[:, :, None]*p)
    gram += np.diag([0., 1.e-14, 1.e-14, 1.e-12, 1.e-12, 1.e-12])
    return j % len(m.points), w, p, gram, 1./(radius*unit)


class Field:
    """Store 2 A_phi/R on R-z sites, or periodic A_z on R-phi sites.

    An annulus can carry a net outward flux through a circle. Its harmonic
    potential is radial_flux * phi/(2 pi), separate from the periodic part.
    """

    def __init__(self, mesh, a, *, radial_flux=0., stencil=None):
        m = self.mesh = mesh
        a = np.asarray(a, dtype=float)
        if a.shape != (len(m.points),) or not np.isfinite(a).all() or not np.isfinite(radial_flux):
            raise ValueError("Expected a finite potential per site and finite net radial flux")
        if m.axisymmetric and radial_flux != 0:
            raise ValueError("The regular axis excludes net radial flux")
        self.radial_flux = radial_flux
        self.a = a if m.axisymmetric else a - a.mean()
        self.stencil = _stencil(m, m.xy) if stencil is None else stencil
        fit = _fit(self.a, self.stencil)
        if m.axisymmetric:
            # Oriented flux is d(-2 pi R A_phi). Its value at the axis is zero.
            r = m.xy[:, 0]
            grad = -np.pi*r[:, None]**2*fit[:, 1:]
            grad[:, 0] -= 2*np.pi*r*fit[:, 0]
            self.vertex_a = -np.pi*r*r*fit[:, 0]
        else:
            grad = fit[:, 1:]
            self.vertex_a = fit[:, 0] + (radial_flux/m.period)*m.xy[:, 1]
        v = self.vertex_a
        self.flux = v[m.end]-v[m.start]
        if radial_flux:
            for k in np.flatnonzero(m.winding):
                self.flux[k] = fsum((v[m.end[k]], -v[m.start[k]], m.winding[k]*radial_flux))

        # Integrate the flux moment using the cubic Hermite interpolant along
        # the edge. The derivative jump supplies its first nonconstant moment.
        curve = ((grad[m.end]-grad[m.start])*m.delta).sum(axis=1)/12
        left = m.mid-m.center[m.i]
        right = m.mid-m.sites[m.i]-m.link-(m.center-m.sites)[m.j]
        inside = m.inside

        def moment(k):
            corr = m.delta[:, k]*curve
            pos = left[:, k]*self.flux+corr
            neg = right[:, k]*self.flux+corr
            return (np.bincount(m.i, pos, len(a))
                    - np.bincount(m.j[inside], neg[inside], len(a)))

        # In the annular chart the divergence-free density is (R BR/Rref, Bphi).
        by = moment(1) / (m.volume if m.axisymmetric else m.cross_section)
        self.B = np.column_stack((moment(0)/m.volume, by))

    def divergence(self):
        m = self.mesh
        net = m.net(self.flux)
        scale = (np.bincount(m.i, abs(self.flux), len(net))
                 + np.bincount(m.j[m.inside], abs(self.flux[m.inside]), len(net)))
        return net/m.volume, np.divide(abs(net), scale, out=np.zeros_like(net), where=scale > 0)

    def remap(self, new):
        """Keep surviving potential samples and fit only newly created sites."""
        old = self.mesh
        if (old.axisymmetric != new.axisymmetric or old.periodic != new.periodic
                or not np.array_equal([old.low, old.high], [new.low, new.high])):
            raise ValueError("CT remapping requires the same cylindrical domain")
        distance, nearest = cKDTree(old.sites).query(new.sites)
        a = self.a[nearest]
        added = distance > 1.e-14*max(old.high-old.low)
        if np.any(added):
            a[added] = _fit(self.a, _stencil(old, new.sites[added]))[:, 0]
        return Field(new, a, radial_flux=self.radial_flux)

    def snapshot(self):
        """Save the full oriented graph, including the one-sided exterior faces."""
        m = self.mesh
        return dict(a=self.a, radial_flux=self.radial_flux, vertex=m.xy/m.units, vertex_a=self.vertex_a,
                    face_start=m.start, face_end=m.end, face_i=m.i, face_j=m.j, face_kind=m.kind,
                    winding=m.winding, face_flux=self.flux, in_plane=self.B)
