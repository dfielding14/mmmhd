import numpy as np
import pytest
from scipy.sparse import coo_matrix
from scipy.spatial import ConvexHull

from movingmesh import hydro, mesh3d
from movingmesh.adapt import adapt, remap
from movingmesh.mesh import build
from movingmesh.mesh3d import _clip


def cube(n, jitter=0.25, seed=71, box=1.0):
    ijk = np.indices((n, n, n)).reshape(3, -1).T
    p = (ijk + 0.5 + np.random.default_rng(seed).uniform(-jitter, jitter, ijk.shape)) / n
    return build(p * box, box)


def test_clip_keeps_shared_edge_at_box_roundoff_but_rejects_a_real_gap():
    other = (None, None, np.eye(3), np.full(3, 0.03))
    edge = np.array([[0.03, 0.03, 0.02], [0.03, 0.01, 0.01]])
    for gap in (4 * np.finfo(float).eps, 1.0e-10):
        a, b = (edge + [gap, 0.0, 0.0])[:, None, :]
        kept = _clip((a, b), other, np.zeros(3), 1.0)
        if gap < 1.0e-14:
            np.testing.assert_allclose(kept, edge, atol=1.0e-15, rtol=0.0)
        else:
            assert len(kept) == 0


def check_chain(m):
    link = np.arange(len(m.i))
    d = coo_matrix((np.repeat([1, -1], len(link)), (np.r_[m.i, m.j], np.tile(link, 2)))).tocsr()
    c = coo_matrix((m.sign, (m.face, m.edge))).tocsr()
    assert (d @ c).nnz == 0
    np.testing.assert_allclose(c @ m.edge_vector, 0.0, atol=2e-15)
    np.testing.assert_allclose(d @ (m.area[:, None] * m.normal), 0.0, atol=2e-14)
    np.testing.assert_allclose(m.volume.sum(), m.box_volume, rtol=1.0e-13)


def test_near_cospherical_sites_across_three_periodic_seams():
    # Qhull can merge different subsets of the eight corners on opposite
    # images of the box. The physical generators must stay fixed.
    grid = np.indices((4, 4, 4)).reshape(3, -1).T
    jitter = np.random.default_rng(1).uniform(-0.2, 0.2, grid.shape)
    jitter[((grid == 0) | (grid == 3)).all(1)] *= 1.0e-11
    points = (grid + 0.5 + jitter) / 4
    m = build(points)
    np.testing.assert_array_equal(m.points, points)
    check_chain(m)
    np.testing.assert_allclose([ConvexHull(x).volume for x in m.cell_vertices()], m.volume, atol=1.0e-14)


def test_orientation_error_with_correct_euler_count(monkeypatch):
    box = np.array([1.0, 0.5, 0.25])
    points = np.random.default_rng(71).uniform(size=(96, 3)) * box
    original = build(points, box)
    tessellate = mesh3d._tessellate
    attempts = []

    def corrupt(p, lengths, centered):
        mesh = tessellate(p, lengths, centered)
        attempts.append(centered)
        if not centered or len(attempts) > 2:
            mesh.sign[0] *= -1
        return mesh

    monkeypatch.setattr(mesh3d, "_tessellate", corrupt)
    recovered = build(points, box)
    assert attempts == [False, True]
    check_chain(recovered)
    np.testing.assert_array_equal(recovered.points, points)
    np.testing.assert_allclose(recovered.volume, original.volume, atol=1.0e-15, rtol=0)
    np.testing.assert_allclose(recovered.centroid, original.centroid, atol=1.0e-15, rtol=0)
    with pytest.raises(ValueError, match="closure"):
        build(points, box)
    assert attempts == [False, True, False, True]


@pytest.mark.parametrize("n,jitter", [(1, 0.0), (2, 0.3), (4, 0.0), (4, 1.0e-6), (6, 0.45)])
def test_closed_oriented_periodic_polyhedra(n, jitter):
    m = cube(n, jitter, box=1.7)
    check_chain(m)
    vols = [ConvexHull(vertices).volume for vertices in m.cell_vertices()]
    np.testing.assert_allclose(vols, m.volume, atol=1.0e-14, rtol=1.0e-12)
    if n == 6:
        w = np.random.default_rng(5).normal(size=m.points.shape)
        h = 1.0e-7
        measured = (build(m.points + h * w, m.box).volume - build(m.points - h * w, m.box).volume) / (2 * h)
        np.testing.assert_allclose(hydro._volume_rate(m, m.speed(w)), measured, atol=1.0e-8)


def test_uniform_hydro_moves_across_seam_and_changes_neighbors():
    mesh = cube(4, 0.44, box=1.7)
    initial = mesh
    state = np.array([1.0, 3.0, -2.0, 0.5, 10.0, 0.1])
    U = mesh.volume[:, None] * state
    transport = dict(conductivity=0.001, viscosity=0.002)
    for _ in range(6):
        dt = hydro.timestep(mesh, U, 5 / 3, **transport)
        mesh, U = hydro.step(mesh, U, dt, 5 / 3, **transport)
        check_chain(mesh)
    assert set(zip(mesh.i, mesh.j)) != set(zip(initial.i, initial.j))
    assert np.max(abs(mesh.points - initial.points)) > 0.5
    np.testing.assert_allclose(
        U / mesh.volume[:, None], np.tile(state, (len(U), 1)), rtol=0.0, atol=5.0e-13
    )


def test_iterative_swept_volumes_and_fallback(monkeypatch):
    old = cube(5, 0.4, box=1.7)
    w = np.random.default_rng(17).normal(size=old.points.shape)
    dt = 0.02
    new = build(old.points + dt * w, old.box)
    direct = hydro.spsolve
    calls = []

    def record(L, b):
        calls.append(len(b))
        return direct(L, b)

    monkeypatch.setattr(hydro, "spsolve", record)
    a, b = hydro._face_speeds(old, new, w, dt)
    assert not calls
    change = 0.5 * dt * (hydro._volume_rate(old, a) + hydro._volume_rate(new, b))
    np.testing.assert_allclose(change, new.volume - old.volume, rtol=0.0, atol=3.0e-15)
    # Even a false convergence report must fail the per-cell volume check.
    monkeypatch.setattr(hydro, "cg", lambda L, rhs, **kwargs: (np.zeros_like(rhs), 0))
    c, d = hydro._face_speeds(old, new, w, dt)
    assert calls == [len(w) - 1]
    np.testing.assert_allclose(np.r_[a, b], np.r_[c, d], rtol=0.0, atol=3.0e-13)


def test_smooth_remap_across_all_three_seams():
    errors = []
    for n in (4, 8):
        old = cube(n, 0.0)
        new = build(old.points + np.array([0.31, 0.27, 0.41]) / n)

        def exact(m):
            return (2.0 + np.sinc(1 / n) * np.cos(2 * np.pi * m.centroid).mean(1)) * m.volume

        moved = remap(old, new, exact(old)[:, None], order=2)[:, 0]
        np.testing.assert_allclose(moved.sum(), 2.0, rtol=0.0, atol=2.0e-14)
        errors.append(abs(moved - exact(new)).sum())
    assert errors[1] < 0.25 * errors[0]


@pytest.mark.parametrize("order", [1, 2])
def test_polyhedron_overlap_and_adaptation(order):
    a, b = cube(3, 0.36, 7), cube(3, 0.36, 99)
    b = build(b.points + 0.24)
    q = np.array([1.0, 0.3, -0.2, 0.5, 2.0, 0.25])
    U = a.volume[:, None] * q
    V = remap(a, b, U, order=order)
    np.testing.assert_allclose(V, b.volume[:, None] * q, atol=1.0e-13, rtol=0.0)
    U *= np.linspace(0.1, 8.0, len(U))[:, None]
    changed, V, splits, merges = adapt(a, U, "mass", 0.1, remap_order=order)
    assert splits
    np.testing.assert_allclose(V.sum(0), U.sum(0), atol=2.0e-13, rtol=0.0)
    np.testing.assert_allclose(V[:, 5], 0.25 * V[:, 0], atol=1e-14)
    check_chain(changed)
    coarsened, W, _, merges = adapt(changed, V, "mass", 1.0, remap_order=order)
    assert merges
    np.testing.assert_allclose(W.sum(0), U.sum(0), atol=2.0e-13, rtol=0.0)
    check_chain(coarsened)
