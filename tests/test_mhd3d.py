import jax
import numpy as np
import pytest

from movingmesh import mhd
from movingmesh.hlld import hlld
from movingmesh.benchmarks.validate_3d import GAMMA, audit, gauge, initial


def test_3d_hlld_frame_flux_and_emf():
    rng = np.random.default_rng(82)
    n = rng.normal(size=(120, 3))
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    n[:3] = np.eye(3)
    speed = rng.uniform(-3, 3, len(n))
    q = rng.normal(size=(len(n), 8))
    q[:, [0, 4]] = np.exp(q[:, [0, 4]])
    rho, v, p, B = q[:, 0], q[:, 1:4], q[:, 4], q[:, 5:]
    bn, vn = (B * n).sum(1), (v * n).sum(1)
    flux, emf, field, work, _ = jax.jit(hlld)(q, q, n, speed, bn, GAMMA)
    pm = 0.5 * (B * B).sum(1)
    E = p / (GAMMA - 1) + pm + 0.5 * rho * (v * v).sum(1)
    mass = rho * (vn - speed)
    expected = np.column_stack(
        (
            mass,
            mass[:, None] * v + (p + pm)[:, None] * n - bn[:, None] * B,
            E * (vn - speed) + (p + pm) * vn - bn * (v * B).sum(1),
        )
    )
    np.testing.assert_allclose(flux, expected, rtol=1.0e-12, atol=1.0e-13)
    np.testing.assert_allclose(emf, np.cross(v, B), atol=2.0e-14)
    np.testing.assert_allclose(field, B, atol=2.0e-14)
    np.testing.assert_allclose(work, p * vn, atol=2.0e-14)


def test_edge_curl_winding_and_detect_bad_incidence():
    f, U, _ = initial("alfven", 4)
    rng = np.random.default_rng(39)
    f = mhd.Field3D(f.mesh, rng.normal(size=f.a.shape), [0.3, -2.0, 0.5])
    data = dict(**mhd.snapshot(f, U), volume=f.mesh.volume, box=f.mesh.box)
    assert audit(data) < 64 * np.finfo(float).eps
    shifted = mhd.Field3D(f.mesh, f.a + [1.0, -2.0, 3.0], f.mean)
    np.testing.assert_allclose(shifted.flux, f.flux, atol=1.0e-14)
    data["segment_sign"] = f.mesh.sign.copy()
    data["segment_sign"][0] *= -1
    with pytest.raises(AssertionError):
        audit(data)


def test_vector_potential_curl_accuracy():
    errors = []
    for n in (4, 8):
        mesh = initial("fast", n)[0].mesh
        a = np.sin(2 * np.pi * mesh.points[:, [2, 0, 1]]) / (2 * np.pi)
        field = mhd.Field3D(mesh, a)
        exact = np.cos(2 * np.pi * mesh.centroid[:, [1, 2, 0]])
        errors.append(mesh.volume @ np.linalg.norm(field.B - exact, axis=1))
    assert errors[1] / errors[0] < 0.3


def test_spurious_field_from_a_pure_gradient_decreases_with_resolution():
    assert gauge(8)["rms_B"] < 0.35 * gauge(4)["rms_B"]


def test_3d_uniform_flow_with_flips_and_adaptive_changes():
    m = initial("fast", 4)[0].mesh
    q = np.tile([1.0, 1.7, -2.0, 0.33, 5.0, 0.37], (len(m.points), 1))
    f, U = mhd.magnetize(m, m.volume[:, None] * q, [1.0, 0.2, 0.4])
    initial_q = mhd.primitive(f, U, GAMMA)[0]
    total = U.sum(0)
    for _ in range(4):
        dt = mhd.timestep(f, U, GAMMA)
        f, U = mhd.step(f, U, dt, GAMMA)
        assert f.divergence()[1].max() < 64 * np.finfo(float).eps
    assert set(zip(m.i, m.j)) != set(zip(f.mesh.i, f.mesh.j))
    assert abs(m.points - f.mesh.points).max() > 0.5
    for target in (0.25, 5.0):
        f, U, s, b = mhd.adapt(f, U, "mass", target / len(q), remap_order=2)
        assert (s if target < 1 else b) > 0
        audit(dict(**mhd.snapshot(f, U), volume=f.mesh.volume, box=f.mesh.box))
        np.testing.assert_allclose(
            mhd.primitive(f, U, GAMMA), np.tile(initial_q, (len(U), 1)), atol=1.0e-12
        )
        np.testing.assert_allclose(U.sum(0), total, atol=1.0e-13, rtol=0.0)


def test_boost_and_nonlinear_induction():
    f, U, _ = initial("alfven", 5)
    q = mhd.primitive(f, U, GAMMA)[:, :5]
    shift = np.array([1.1, -2.0, 3.0])
    q[:, 1:4] += shift
    other, W = f, mhd.conserved(f, q, GAMMA)
    p = f.a.copy()
    for _ in range(4):
        f, U = mhd.step(f, U, 0.003, GAMMA)
        other, W = mhd.step(other, W, 0.003, GAMMA)
    assert np.max(abs(f.a - p)) > 1.0e-4
    q = mhd.primitive(other, W, GAMMA)
    q[:, 1:4] -= shift
    np.testing.assert_allclose(q, mhd.primitive(f, U, GAMMA), rtol=0.0, atol=2.0e-12)
    np.testing.assert_allclose(other.a, f.a, rtol=0.0, atol=2.0e-14)
