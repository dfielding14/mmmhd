"""Checks for the disk integrals, including partial cells and archived geometry."""
from itertools import product

import numpy as np
import pytest
from shapely import Polygon, box

from disk_moments import RADII, annuli, decomposition, metrics
from movingmesh.cgm import TCUT
from movingmesh.cylmesh import Mesh


def irregular(native):
    rng = np.random.default_rng(5947)
    z = rng.uniform(-1.45, 1.45, (440, 2))
    z[:, 0] = abs(z[:, 0])
    return Mesh.sphere(z, 2.2, incremental=native)


@pytest.mark.parametrize("native", [True, False])
def test_polynomial_with_partial_cells(native):
    """Independently clip polygons and use Gauss integration on triangles."""
    mesh = irregular(native)
    bounds = np.array([.2, .47, 1.])
    ids, volume, first, second = annuli(mesh, bounds, height=.96)
    cells = mesh.polygons
    x, w = np.polynomial.legendre.leggauss(3)
    x, w = (x+1)/2, w/2
    for k in range(2):
        aperture = box(bounds[k], -.96, bounds[k+1], .96)
        for j, cell in enumerate(ids):
            part = Polygon(cells[cell]).intersection(aperture)
            if part.area == 0.:
                np.testing.assert_allclose(volume[k, j], 0., atol=1.e-13)
                continue
            p = np.asarray(part.exterior.coords)
            a = np.asarray(part.centroid.coords)[0]
            b, c = p[:-1]-a, p[1:]-a
            det = abs(b[:, 0]*c[:, 1]-b[:, 1]*c[:, 0])
            expected = np.zeros(3)
            for u, h in product(range(3), repeat=2):
                r, z = (a+x[u]*b+(1-x[u])*x[h]*c).T
                mass = w[u]*w[h]*(1-x[u])*det*2*np.pi*r
                expected += [mass.sum(), mass @ z, mass @ (z*z)]
            np.testing.assert_allclose([volume[k, j], first[k, j], second[k, j]],
                                       expected, rtol=2.e-12, atol=2.e-14)


def test_translation_and_variance():
    m = irregular(True)
    gas = np.tile([1., 0., 1., .12, TCUT], (len(m.points), 1))
    fields = decomposition(m, gas)
    measured = metrics(fields)
    np.testing.assert_allclose(fields["mass"], 2*np.pi*np.diff(RADII**2))
    np.testing.assert_allclose([measured["H"], measured["Q"], measured["Q_bulk"]],
                               [1/np.sqrt(3), .12**2/TCUT, .12**2/TCUT], rtol=1.e-13)
    for k in ("Q_linear", "Q_residual", "H_shift"):
        assert abs(measured[k]) < 1.e-13
    gas[:, 3] = -.17*m.centroid[:, 1]+.025
    x = metrics(decomposition(m, gas))
    assert x["Q_contraction"] > .9*x["Q"]
    np.testing.assert_allclose(x["Q"], x["Q_bulk"]+x["Q_linear"]+x["Q_residual"])
    np.testing.assert_allclose(x["H"]**2, x["H_shift"]**2+x["H_centered"]**2)
