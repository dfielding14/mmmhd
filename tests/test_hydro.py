import numpy as np
import pytest
import shapely

from movingmesh.hydro import _volume_rate, step, timestep
from movingmesh.mesh import build
from movingmesh.riemann import conserved


def test_periodic_geometry_and_normal_speed():
    rng = np.random.default_rng(42)
    points = rng.uniform(0, 3, (100, 2))
    points[0] = 0
    mesh = build(points, 3.)
    polygons = np.array([shapely.Polygon(p) for p in mesh.polygons])
    np.testing.assert_allclose(shapely.area(polygons), mesh.volume, atol=1e-14)
    np.testing.assert_allclose(shapely.get_coordinates(shapely.centroid(polygons)),
                               mesh.centroid, atol=1e-14)
    assert np.isclose(mesh.volume.sum(), 9.)
    w = rng.normal(size=points.shape)
    h = 1e-7
    derivative = (build(points + w*h, 3.).volume - build(points - w*h, 3.).volume) / (2*h)
    np.testing.assert_allclose(_volume_rate(mesh, mesh.speed(w)), derivative, atol=2e-8)


def test_uniform_flow_on_deforming_mesh_with_flips():
    rng = np.random.default_rng(34)
    p = (np.indices((6, 6)).reshape(2, -1).T + rng.uniform(-.4, .4, (36, 2))) / 6
    mesh = build(p)
    edges = set(zip(mesh.i, mesh.j))
    u = np.array([1., 1., 1., 3.])
    U = mesh.volume[:, None] * u
    for _ in range(4):
        mesh, U = step(mesh, U, timestep(mesh, U, 1.4), 1.4)
    assert edges != set(zip(mesh.i, mesh.j))
    np.testing.assert_allclose(U / mesh.volume[:, None], np.tile(u, (36, 1)),
                               atol=1e-12, rtol=0)


def test_advected_contact_crossing_seam():
    mesh = build(np.indices((6, 6)).reshape(2, -1).T / 6)
    q = np.tile([1., -3., 1., 1.], (36, 1))
    q[mesh.points[:, 0] < .5, 0] = 10.
    U = np.asarray(conserved(q, 1.4)) * mesh.volume[:, None]
    dt = timestep(mesh, U, 1.4)
    new, result = step(mesh, U, dt, 1.4)
    np.testing.assert_allclose(new.points, (mesh.points + dt * q[:, 1:3]) % 1, atol=1e-14)
    np.testing.assert_allclose(result, U, atol=1e-14, rtol=0)


def test_invalid_state_is_rejected():
    mesh = build(np.indices((4, 4)).reshape(2, -1).T / 4)
    with pytest.raises(FloatingPointError):
        step(mesh, np.tile([1., 2., 0., 1.], (16, 1)), 1e-3, 1.4)


def test_collinear_sites_with_empty_initial_halo():
    x = np.linspace(.45, .55, 100)
    mesh = build(np.column_stack((x, np.full_like(x, .5))))
    np.testing.assert_allclose(mesh.volume[1:-1], x[1] - x[0], atol=1e-13)
    np.testing.assert_allclose(mesh.volume.sum(), 1.)


@pytest.mark.parametrize("constant", [True, False])
def test_conservative_passive_mass(constant):
    rng = np.random.default_rng(11)
    points = (np.indices((6, 6)).reshape(2, -1).T + rng.uniform(-.2, .2, (36, 2))) / 6
    mesh = build(points)
    q = np.column_stack((rng.uniform(.5, 1.5, 36), rng.normal(0, .3, (36, 2)),
                         rng.uniform(.5, 1.5, 36)))
    gas = np.asarray(conserved(q, 1.4)) * mesh.volume[:, None]
    fraction = .37 if constant else rng.choice([0., .23, .82, 1.], 36)
    U = np.column_stack((gas, fraction * gas[:, 0]))
    dt = timestep(mesh, U, 1.4)
    assert dt == timestep(mesh, gas, 1.4)
    _, expected = step(mesh, gas, dt, 1.4)
    _, result = step(mesh, U, dt, 1.4)
    np.testing.assert_allclose(result[:, :-1], expected, rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(result[:, -1].sum(), U[:, -1].sum(), rtol=1e-14)
    f = result[:, -1] / result[:, 0]
    assert f.min() >= -1e-14 and f.max() <= 1 + 1e-14
    if constant:
        np.testing.assert_allclose(f, fraction, atol=1e-14)
    else:
        assert np.max(abs(f - fraction)) > 1e-4


@pytest.mark.parametrize("tag", [-0.01, 1.01])
def test_nonphysical_tag_rejected(tag):
    mesh = build(np.indices((4, 4)).reshape(2, -1).T / 4)
    with pytest.raises(FloatingPointError, match="Tagged mass"):
        timestep(mesh, np.tile([1., 0., 0., 2., tag], (16, 1)), 1.4)


def test_pressure_work_positive_outward_and_integrated_at_both_stages(monkeypatch):
    from movingmesh import hydro

    mesh = build((np.indices((8, 8)).reshape(2, -1).T + .5) / 8)
    x = mesh.points[:, 0] - .5
    q = np.column_stack((np.ones_like(x), np.sin(2 * np.pi * x), np.zeros_like(x), np.ones_like(x)))
    gas = np.asarray(conserved(q, 1.4)) * mesh.volume[:, None]
    tagged = np.column_stack((gas, gas[:, 0] * (abs(x) < .25)))
    dt = timestep(mesh, tagged, 1.4)
    powers = []
    rhs = hydro._rhs

    def record(*args):
        change, power = rhs(*args)
        powers.append(power)
        return change, power

    monkeypatch.setattr(hydro, "_rhs", record)
    _, _, work = step(mesh, tagged, dt, 1.4, pressure_work=True)
    assert len(powers) == 2 and min(powers) > 0
    assert not np.isclose(*powers)
    np.testing.assert_allclose(work, dt * np.mean(powers), atol=1e-14)
    complement = tagged.copy()
    complement[:, -1] = gas[:, 0] - tagged[:, -1]
    _, _, other_work = step(mesh, complement, dt, 1.4, pressure_work=True)
    np.testing.assert_allclose(other_work, -work, atol=1e-14)
