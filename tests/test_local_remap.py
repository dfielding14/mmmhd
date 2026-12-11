"""Conservative spherical overlap remap, including the axis and outer wall."""

import numpy as np
import pytest

from movingmesh import cylindrical as cyl
from movingmesh.adapt import adapt
from movingmesh.cgm import GAMMA
from movingmesh.cylmesh import INNER, SPHERE, Mesh

remap = pytest.importorskip("movingmesh._remap")
voronoi = pytest.importorskip("movingmesh._voronoi")


def sphere():
    points = np.random.default_rng(42).uniform([0., -.97], [.97, .97], (1200, 2))
    return Mesh.sphere(points[np.linalg.norm(points, axis=1) < .97], 1., 64, incremental=True)


def phi(r, z):
    return 3*(r**2+z**2)


def totals(mesh, U):
    energy = U[:, 4] + U[:, 0]*phi(*mesh.centroid.T)
    return np.r_[U[:, :4].sum(0), energy.sum()]


def test_clipped_ring_volume_and_first_moments():
    # [0,2]^2 minus the upper triangle R+z > 3. Integrals of R, R^2,
    # and R*z are respectively 19/6, 47/12 and 21/8 before the 2*pi factor.
    square = np.array([[0., 0.], [2., 0.], [2., 2.], [0., 2.]])
    triangle = np.array([[0., 0.], [3., 0.], [0., 3.]])
    ids = np.array([0])
    _, _, volume, center = remap.overlaps(ids, np.array([0, 4]), square,
                                          ids, np.array([0, 3]), triangle, 0)
    np.testing.assert_allclose(volume, [19/6], rtol=2.e-15)
    np.testing.assert_allclose(volume[:, None]*center, [[47/12, 21/8]], rtol=2.e-15)


@pytest.mark.parametrize("order", [1, 2])
def test_local_sweep_matches_reference_and_uses_only_local_potential(order):
    m = sphere()
    reference = Mesh.sphere(m.points, 1., 64)
    r, z = m.centroid.T
    q = np.column_stack((1+r+.15*z, .35+np.sin(1.7*r), .8+.1*z, np.cos(.5*z)-.2, 2+r))
    U = cyl.conserved(m, q, GAMMA)
    score = np.ones(len(U))
    score[np.argmin(np.linalg.norm(m.points-[.5, .1], axis=1))] = 3.
    score[m.i[m.kind == SPHERE][0]] = 4.
    score[m.i[m.kind == INNER][-1]] = .25
    score[2], score[15] = 3., .25
    calls = []

    def local_phi(R, z):
        calls.append(len(R))
        return phi(R, z)

    new, V, ns, nm = cyl.adapt(m, U, lambda _: score, 1., potential=local_phi, remap_order=order)
    expected, W, s, t = cyl.adapt(reference, U, lambda _: score, 1., potential=phi, remap_order=order)
    assert (ns, nm) == (s, t) and ns > 0 and nm > 0
    assert 0 < max(calls) < len(U)//3
    np.testing.assert_allclose(new.points, expected.points, atol=2.e-13, rtol=0.)
    np.testing.assert_allclose(V, W, rtol=2.e-10, atol=2.e-13)
    np.testing.assert_allclose(totals(new, V), totals(m, U), rtol=2.e-14)
    assert (cyl.primitive(new, V, GAMMA)[:, 4] > 0).all()


def test_interior_split_reproduces_a_linear_density_and_preserves_distant_cells():
    m = sphere()
    q = np.tile([1., .35, .8, -.2, 2.], (len(m.points), 1))
    q[:, 0] = 1 + m.radius + .15*m.centroid[:, 1]
    U = cyl.conserved(m, q, GAMMA)
    k = np.argmin(np.linalg.norm(m.points-[.5, .1], axis=1))
    score = np.ones(len(U))
    score[k] = 3.
    new, V, ns, nm = cyl.adapt(m, U, lambda _: score, 1., remap_order=2)
    assert (ns, nm) == (1, 0)
    expected = 1 + new.radius + .15*new.centroid[:, 1]
    np.testing.assert_allclose(V[:, 0]/new.volume, expected, rtol=1.e-13)
    far = np.linalg.norm(new.points-m.points[k], axis=1) > .3
    assert far.sum() > len(U)//2
    np.testing.assert_array_equal(V[far], np.delete(U, k, axis=0)[far[:-2]])


@pytest.mark.parametrize("jitter", [0., 1.e-10])
def test_repeated_ring_edits_keep_cold_rotation_uniform(jitter):
    theta = (np.arange(24)+.5)*np.pi/24-np.pi/2
    directions = np.column_stack((np.cos(theta), np.sin(theta)))
    rings = np.geomspace(.01, .95, 24)[:, None, None]*directions
    points = rings.reshape(-1, 2)
    points[::5, 0] += jitter
    m = Mesh.sphere(points, 1., 96, incremental=True)
    if jitter:
        assert np.min(m.length[m.inside]) < 1.e-10
    state = np.array([1.2, .1, .7, -.2, .001])
    U = cyl.conserved(m, np.tile(state, (len(m.points), 1)), GAMMA)
    initial = U.sum(0)
    for _ in range(4):
        scores = np.ones(len(U))
        scores[::7], scores[3::13] = 2.5, .2
        m, U, ns, nm = cyl.adapt(m, U, lambda _: scores, 1., remap_order=2)
        assert ns and nm
        np.testing.assert_allclose(U.sum(0), initial, rtol=3.e-14)
        np.testing.assert_allclose(cyl.primitive(m, U, GAMMA), np.tile(state, (len(U), 1)),
                                   rtol=0., atol=3.e-13)


def test_split_without_retained_neighbors_on_qhull_fallback(monkeypatch):
    def fallback(*args):
        raise RuntimeError("exercise the independent tessellation")

    monkeypatch.setattr(voronoi, "build", fallback)
    q = np.array([[1.2, .1, .7, -.2, .001]])
    with pytest.warns(RuntimeWarning, match="Qhull"):
        m = Mesh.sphere([[.6, 0.]], 1., 64, incremental=True)
        U = cyl.conserved(m, q, GAMMA)
        new, V, ns, nm = cyl.adapt(m, U, "mass", U[0, 0]/3, remap_order=2)
    assert m.geometry_fallback and new.geometry_fallback and (ns, nm) == (1, 0)
    np.testing.assert_allclose(cyl.primitive(new, V, GAMMA), np.repeat(q, 2, axis=0), atol=3.e-14)


def test_inadmissible_split_deferred_without_mutating_input():
    m = sphere()
    q = np.tile([1., .35, .8, -.2, 1.e-6], (len(m.points), 1))
    U = cyl.conserved(m, q, GAMMA)
    before = U.copy()
    score = np.ones(len(U))
    score[np.argmin(np.linalg.norm(m.points-[.5, .1], axis=1))] = 3.
    corrections = dict(remap=0., deferred=0)
    new, V, ns, nm = cyl.adapt(m, U, lambda _: score, 1., potential=phi, remap_order=2,
                               corrections=corrections)
    assert new is m and V is U and ns == nm == 0
    assert corrections["deferred"] > 0 and corrections["remap"] == 0.
    np.testing.assert_array_equal(U, before)


def test_excluded_split_and_protected_merge_partner():
    m = sphere()
    q = np.tile([1., .2, .7, .1, 1.], (len(m.points), 1))
    U = cyl.conserved(m, q, GAMMA)
    score = np.ones(len(U))
    score[0], score[1] = .25, 3.
    protected = np.arange(len(U)) != 0
    blocked = np.arange(len(U)) == 1
    new, V, ns, nm = adapt(m, U, lambda _: score, 1., protected=protected, exclude=blocked,
                           remap_order=2)
    assert new is m and V is U and ns == nm == 0
    # Protection only applies to merges.
    _, _, ns, nm = adapt(m, U, lambda _: score, 1., protected=protected, remap_order=2)
    assert (ns, nm) == (1, 0)
