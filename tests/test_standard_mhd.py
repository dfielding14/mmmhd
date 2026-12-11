import numpy as np
import pytest

from movingmesh.benchmarks import validate_3d as spatial
from movingmesh import mhd
from movingmesh.mesh import build
from movingmesh.benchmarks.standard_mhd import AXIS, initial, loop_radius, rj_solution, run, tube_states
from movingmesh.benchmarks.validate_3d import EPS, GAMMA, OBLIQUE, audit, oblique_mode


@pytest.mark.parametrize("case", OBLIQUE)
def test_diagonal_wave_is_an_mhd_eigenmode(case):
    # Evaluate the normal flux at opposite crests. Its variation must
    # be the phase speed times the variation in the conserved density.
    normal = np.ones(3) / np.sqrt(3)
    x = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
    q, _, mean, period = oblique_mode(case, x)
    rho, v, p, b = q[:, 0], q[:, 1:4], q[:, 4], q[:, 5:]
    vn, bn = v @ normal, b @ normal
    e = p / (GAMMA - 1) + 0.5 * (rho * (v**2).sum(1) + (b**2).sum(1))
    pt = p + 0.5 * (b**2).sum(1)
    U = np.column_stack((rho, rho[:, None] * v, e, b))
    flux = np.column_stack(
        (
            rho * vn,
            (rho * vn)[:, None] * v + pt[:, None] * normal - bn[:, None] * b,
            (e + pt) * vn - bn * (v * b).sum(1),
            vn[:, None] * b - bn[:, None] * v,
        )
    )
    assert np.linalg.norm(q[0] - q[1]) > 1.0e-5
    np.testing.assert_allclose(
        flux[0] - flux[1], (U[0] - U[1]) / (period * np.sqrt(3)), atol=2.0e-14, rtol=0.0
    )
    dx = 1.0e-5
    grad = (oblique_mode(case, x + dx * normal)[1] - oblique_mode(case, x - dx * normal)[1]) / (2 * dx)
    np.testing.assert_allclose(np.cross(normal, grad), b - mean, atol=3.0e-14, rtol=0.0)


@pytest.mark.parametrize("case", OBLIQUE)
def test_diagonal_wave_propagates_forward(case):
    # A full-period return alone would also pass for a stationary pattern
    # or a wave traveling backwards. Measure a 30-degree advance instead.
    field, U, period = spatial.initial(case, 8)

    def coefficient():
        q = mhd.primitive(field, U, GAMMA)
        return spatial.mode_coefficient(case, field.mesh.centroid, q, field.mesh.volume)

    start = coefficient()
    t = 0.0
    while t < period / 12:
        dt = min(mhd.timestep(field, U, GAMMA), period / 12 - t)
        field, U = mhd.step(field, U, dt, GAMMA)
        t += dt
    ratio = coefficient() / start
    assert 0.7 < abs(ratio) < 1.05
    assert abs(np.angle(ratio, deg=True) - 30.0) < 8.0


def test_ryu_jones_two_shock_pairs_rotations_and_contact():
    q, speeds = rj_solution()
    ends, gamma, _, _ = tube_states("rj2a")
    np.testing.assert_array_equal(q[[0, -1]], ends)
    np.testing.assert_allclose(
        speeds, [-0.957840, 0.143728, 0.259691, 0.575383, 0.902124, 1.027452, 2.263788], atol=1.0e-6
    )
    entropy = q[:, 4] / q[:, 0] ** gamma
    assert np.all(np.diff(entropy)[[0, 2]] > 0) and np.all(np.diff(entropy)[[4, 6]] < 0)
    np.testing.assert_allclose(q[3, 1:], q[4, 1:], atol=1.0e-12)
    assert q[3, 0] != q[4, 0]
    for i in (1, 5):
        np.testing.assert_allclose(q[i, [0, 1, 4]], q[i + 1, [0, 1, 4]], atol=1.0e-12)
        np.testing.assert_allclose(np.linalg.norm(q[i, 6:]), np.linalg.norm(q[i + 1, 6:]), atol=1.0e-12)
        assert np.linalg.norm(q[i, 6:] - q[i + 1, 6:]) > 0.1


def test_tilted_loop_winds_through_periodic_seams():
    x = np.random.default_rng(4).random((30, 3))
    np.testing.assert_allclose(loop_radius(x + AXIS), loop_radius(x), atol=5.0e-16)
    np.testing.assert_allclose(loop_radius(x + [1, 1, 2]), loop_radius(x), atol=5.0e-16)
    np.testing.assert_allclose(loop_radius(np.array([[0.5, 0.5, 0.5], [0.25, 0.5, 0.75]])), 0.0)


def test_periodic_tube_constant_flow_and_remap():
    field, _, _, _ = initial("brio", 16)
    m = field.mesh
    np.testing.assert_allclose(m.box, [1, 0.25, 0.25])
    q = np.tile([1.0, 2.0, -3.0, 0.33, 1.0], (len(m.points), 1))
    field = mhd.Field3D(m, np.zeros_like(m.points), [0.1, 0.5, 0.3])
    U = mhd.conserved(field, q, GAMMA)
    total = U.sum(0)
    for _ in range(3):
        field, U = mhd.step(field, U, mhd.timestep(field, U, GAMMA), GAMMA)
    assert np.any(abs(field.mesh.points - m.points) > 0.5 * m.box)
    field, U, split, _ = mhd.adapt(field, U, "mass", 0.25 * m.box_volume / len(U), remap_order=2)
    assert split > 0
    np.testing.assert_allclose(U.sum(0), total, atol=1.0e-14, rtol=0.0)
    np.testing.assert_allclose(
        mhd.primitive(field, U, GAMMA),
        np.tile(np.r_[q[0], field.mean], (len(U), 1)),
        atol=2.0e-12,
        rtol=0.0,
    )
    assert audit(dict(**mhd.snapshot(field, U), volume=field.mesh.volume, box=m.box)) < 64 * EPS
    with pytest.raises(ValueError):
        build(m.points, [1, 1])
    with pytest.raises(ValueError):
        build(m.points, [1, 1, 0])


def test_stretched_field_reversal(tmp_path):
    field, _, _, _ = initial("brio", 16, stretched=True)
    assert abs(field.B[:, 1]).max() < 1.15
    row = run("brio", 16, tmp_path, stretched=True)
    assert row["min_pressure"] > 0 and row["time"] == 0.05
    assert row["independent"] < 64 * EPS
    with np.load(tmp_path / "brio_16.npz") as z:
        f = mhd.restore_field(build(z["points"]), z)
        np.testing.assert_array_equal(f.geometry.scale, field.geometry.scale)
        np.testing.assert_allclose(f.B, z["B"], atol=2.0e-14, rtol=0.0)
        remeshed = f.remap(build(np.vstack([f.mesh.points, [0.25, 0.25, 0.25]])))
        np.testing.assert_array_equal(remeshed.geometry.scale, f.geometry.scale)
        assert remeshed.divergence()[1].max() < 64 * EPS


def test_uniform_flux_closes_in_a_long_periodic_tube():
    f, _, _, _ = initial("rj2a", 128)
    uniform = mhd.Field3D(f.mesh, np.zeros_like(f.a), [2.0, 3.8, 2.0], geometry=f.geometry)
    assert uniform.divergence()[1].max() < 3 * EPS
