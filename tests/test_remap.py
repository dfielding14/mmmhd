import numpy as np
import pytest

from movingmesh import mhd, superbubble
from movingmesh.adapt import remap
from movingmesh.mesh import build
from movingmesh.radial import Shells


def grids(n, dim):
    if dim == 1:
        r = np.arange(n) + 0.5
        return Shells((r / n)[:, None], 1.0), Shells(((r + 0.31) / n)[:, None], 1.0)
    ij = np.indices((n, n)).reshape(2, -1).T
    rng = np.random.default_rng(472)
    return tuple(build((ij + shift + rng.uniform(-0.2, 0.2, ij.shape)) / n) for shift in (0.05, 0.44))


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_splitting_a_dilute_layer_cannot_generate_velocity_extrema(dim):
    x = np.array([0.1, 0.3, 0.5, 0.7, 0.9])

    def grid(axis):
        if dim == 1:
            return Shells(axis[:, None], 1.0)
        coords = np.meshgrid(axis, *([x] * (dim - 1)), indexing="ij")
        return build(np.stack(coords, axis=-1).reshape(-1, dim))

    old, new = grid(x), grid(np.array([0.1, 0.3, 0.45, 0.55, 0.7, 0.9]))
    idx = np.searchsorted(x, old.points[:, 0])
    rho = np.array([1.0, 10.0, 1.0, 10.0, 1.0])[idx]
    velocity = np.array([0.0, 0.0, 1.0, 2.0, 2.0])[idx]
    U = old.volume[:, None] * np.column_stack(
        (
            rho,
            rho * velocity,
            np.zeros((len(idx), dim - 1)),
            1000 + 0.5 * rho * velocity**2,
            rho * velocity / 2,
        )
    )
    V = remap(old, new, U, order=2)
    v = V[:, 1] / V[:, 0]
    assert v.min() >= -1.0e-13 and v.max() <= 2.0 + 1.0e-13
    np.testing.assert_allclose(V.sum(0), U.sum(0), rtol=1.0e-13, atol=1.0e-13)
    np.testing.assert_allclose(V[:, -1] / V[:, 0], v / 2.0, atol=1.0e-13)


@pytest.mark.parametrize("dim", [1, 2])
def test_remap_accuracy_and_conservation(dim):
    error = []
    for n in (12, 24, 48):
        old, new = grids(n, dim)

        def exact(m):
            x = m.centroid
            return 2.0 + np.cos(2 * np.pi * x).sum(axis=1) / dim

        U = (exact(old) * old.volume)[:, None]
        original = remap(old, new, U)
        np.testing.assert_array_equal(original, remap(old, new, U, order=1))
        V = remap(old, new, U, order=2)
        np.testing.assert_allclose(V.sum(), U.sum(), atol=1.0e-14, rtol=0.0)
        error.append(np.sum(abs(V[:, 0] - new.volume * exact(new))))
    assert min(np.log2(np.array(error[:-1]) / error[1:])) > 1.8


@pytest.mark.parametrize("dim", [1, 2])
def test_linear_remap_is_bounded_conservative_and_galilean(dim):
    old, new = grids(20, dim)
    rng = np.random.default_rng(55)
    mass = old.volume * np.exp(rng.uniform(-4, 4, len(old.volume)))
    velocity = rng.normal(size=(len(mass), dim))
    tag = mass * rng.choice([0.0, 0.1, 0.6, 1.0], size=len(mass))
    thermal = old.volume * np.exp(rng.uniform(-7, 2, len(mass)))

    def calculate(shift):
        v = velocity + shift
        U = np.column_stack((mass, mass[:, None] * v, thermal + 0.5 * mass * (v * v).sum(1), tag))
        V = remap(old, new, U, order=2)
        np.testing.assert_allclose(V.sum(0), U.sum(0), rtol=2.0e-13, atol=2.0e-14)
        assert np.all(V[:, 0] > 0) and np.all(V[:, -1] >= -1.0e-15)
        assert np.all(V[:, -1] <= V[:, 0] + 1.0e-15)
        heat = V[:, -2] - 0.5 * (V[:, 1:-2] ** 2).sum(1) / V[:, 0]
        assert heat.min() > 0
        return np.column_stack((V[:, 0], V[:, 1:-2] - shift * V[:, :1], heat, V[:, -1]))

    np.testing.assert_allclose(calculate(0.0), calculate(3.4), rtol=1.0e-11, atol=1.0e-13)


def test_remap_order_insertion_and_uniform_magnetic_state():
    mesh, gas = superbubble.initial(48)
    f, U = mhd.magnetize(mesh, gas, [0.2, -0.1, 0.07])
    changed, V, n = mhd.accept_remap(f, U, superbubble.insert_generators(mesh, U, 48, remap_order=2))
    assert n > 0
    np.testing.assert_allclose(V.sum(0), U.sum(0), atol=1.0e-13)
    np.testing.assert_allclose(mhd.primitive(changed, V, 5 / 3)[:, 4], 1.0, atol=1.0e-11)
    assert changed.divergence()[1].max() < 64 * np.finfo(float).eps
    with pytest.raises(ValueError, match="order"):
        remap(mesh, mesh, U, order=0)
