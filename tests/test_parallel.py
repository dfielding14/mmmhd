import numpy as np
import pytest

from movingmesh import mhd
from movingmesh.mesh import build
from movingmesh.transport import conductances

GAMMA = 5 / 3


def rates(mesh, T, B, parallel):
    gas = np.zeros((len(T), mesh.points.shape[1] + 2))
    gas[:, 0] = 1.0
    gas[:, -1] = T / (GAMMA - 1)
    f, U = mhd.magnetize(mesh, gas * mesh.volume[:, None], B)
    q = mhd.primitive(f, U, GAMMA)
    w = np.zeros_like(mesh.points)
    face, rate = conductances(
        mesh, mhd.gas(f, U), mesh.volume, GAMMA, 0.0, 0.0, velocity_dim=3, parallel_conductivity=parallel
    )
    dt = 0.8 / rate
    args = (f, U, q, w, GAMMA, mesh.speed(w))
    full = mhd._rhs(*args, face, None, dt)[0]
    base = mhd._rhs(*args, None, None, dt)[0]
    return full[:, 4] - base[:, 4], dt


@pytest.mark.parametrize("dim", [2, 3])
def test_parallel_conduction_projects_flux_and_conserves(dim):
    n = 6
    m = build((np.indices((n,) * dim).reshape(dim, -1).T + 0.5) / n)
    T = 2.0 + np.sin(2 * np.pi * m.centroid[:, 0])
    expected = -4 * n**2 * np.sin(np.pi / n) ** 2 * (T - 2) * m.volume
    for B, factor in [
        ([1.0, 0.0, 0.0], 1.0),
        ([0.0, 1.0, 0.0], 0.0),
        ([1.0, 0.0, 1.0], 0.5),
        ([0.0, 0.0, 0.0], 0.0),
    ]:
        heat, dt = rates(m, T, B, lambda d, t: np.ones_like(t))
        np.testing.assert_allclose(heat, factor * expected, atol=2.0e-13)
        np.testing.assert_allclose(heat.sum(), 0.0, atol=1.0e-13)


@pytest.mark.parametrize("dim", [2, 3])
def test_no_new_temperature_extrema_on_skewed_mesh(dim):
    m = build(np.random.default_rng(145).random((85, dim)))
    T = np.where(m.centroid[:, 0] < 0.5, 1.0, 1000.0)
    heat, dt = rates(m, T, [0.1, 0.7, 0.4], 0.05)
    after = T + dt * (GAMMA - 1) * heat / m.volume
    assert after.min() >= 1.0 - 1.0e-11 and after.max() <= 1000.0 + 1.0e-11
    assert heat[T == 1.0].sum() > 0
    np.testing.assert_allclose(heat.sum(), 0.0, atol=1.0e-11)
