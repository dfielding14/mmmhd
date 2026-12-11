import numpy as np
import pytest
import shapely

from movingmesh.adapt import _ring_centers, adapt, measure, remap
from movingmesh.mesh import build


def grid(n=5):
    indices = np.indices((n, n)).reshape(2, -1).T
    return build((indices + [0.1, 0.3]) / n)


def test_criterion_and_adaptation():
    mesh = grid()
    U = np.tile([1., 3., 4., 13.5], (len(mesh.points), 1))
    U[0, -1] += 3
    np.testing.assert_array_equal(measure(U, "thermal"), np.r_[4., np.ones(24)])
    assert adapt(mesh, U, "mass", 1)[0] is mesh
    refined, V, split, merge = adapt(mesh, U, "thermal", 1)
    assert (split, merge) == (1, 0)
    assert len(refined.points) == 26
    np.testing.assert_allclose(V.sum(axis=0), U.sum(axis=0))
    assert np.all(measure(V, "thermal") > 0)
    np.testing.assert_allclose(V[:, 0], refined.volume * 25, atol=1e-12)


def test_periodic_remap_uniform_and_nonuniform():
    rng = np.random.default_rng(241)
    old = build(rng.uniform(0, 2, (36, 2)), box=2.)
    new = build(rng.uniform(0, 2, (29, 2)), box=2.)
    density = np.array([2., -3., 0.5, 8.])
    U = old.volume[:, None] * density
    np.testing.assert_allclose(remap(old, new, U), new.volume[:, None] * density,
                               rtol=1e-11, atol=1e-13)
    U *= rng.uniform(.5, 4., len(U))[:, None]
    V = remap(old, new, U)
    np.testing.assert_allclose(V.sum(axis=0), U.sum(axis=0), rtol=1e-13)
    assert np.all(measure(V, "thermal") > 0)


def test_repeated_merges_stop_and_preserve_constant_state():
    mesh = grid()
    density = np.array([1., 0., 0., 4.])
    U = mesh.volume[:, None] * density
    for _ in range(len(U)):
        mesh, U, split, merge = adapt(mesh, U, lambda u: u[:, 0], 1.)
        assert split == 0
        np.testing.assert_allclose(U, mesh.volume[:, None] * density, atol=1e-13)
        if not merge:
            break
    assert len(U) == 4


def test_reject_invalid_indicator():
    with pytest.raises(ValueError, match="one finite value"):
        measure(np.ones((5, 4)), lambda u: 0.)


def test_source_merge_protection_applies_to_both_members():
    mesh = grid()
    U = np.ones((25, 1))
    U[0, 0] = .1
    assert adapt(mesh, U, "mass", 1.)[3] == 1
    for mask in (np.arange(25) == 0, np.arange(25) != 0):
        assert adapt(mesh, U, "mass", 1., protected=mask)[3] == 0
    U[0, 0] = 3.
    assert adapt(mesh, U, "mass", 1., protected=np.ones(25, bool))[2] == 1


def test_tracer_crosses_periodic_seam_only_into_overlapping_cells():
    old = grid()
    new = build((old.points + [0.1, 0.]) % old.box)
    tracer = np.zeros((25, 1))
    tracer[0] = 1.
    expected = np.zeros_like(tracer)
    expected[[0, 20]] = .5
    np.testing.assert_allclose(remap(old, new, tracer), expected, atol=1e-13)


def test_remap_with_nearly_coincident_shared_edges():
    # Removing one generator previously made GEOS count a neighbor twice.
    p = np.random.default_rng(96).random((13, 2))
    old, new = build(p), build(p[1:])
    V = remap(old, new, old.volume[:, None])
    np.testing.assert_allclose(V[:, 0], new.volume, rtol=1e-11)


def test_equal_pressure_cold_cells_can_be_massive():
    mesh = grid(6)
    rho = np.where(mesh.points[:, 0] < .5, 4., .25)
    U = np.column_stack((rho, 0*rho, 0*rho, np.full(len(rho), 1.5))) * mesh.volume[:, None]
    assert adapt(mesh, U, "thermal", 1.5/36)[0] is mesh
    _, result, splits, merges = adapt(mesh, U, "mass", 1/36)
    assert splits and merges
    np.testing.assert_allclose(result.sum(axis=0), U.sum(axis=0), atol=1e-13)


def test_merged_indicator_includes_relative_kinetic_energy_and_tracer():
    mesh = grid()
    U = np.tile([1., 4., 0., 9., 0.25], (len(mesh.points), 1))
    U[0] = [1., -4., 0., 8.125, 0.125]

    def indicator(u):
        return measure(u[:, :4], "thermal") + u[:, 4]

    _, merged, _, count = adapt(mesh, U, indicator, 1.)
    assert count == 1
    np.testing.assert_allclose(merged.sum(axis=0), U.sum(axis=0))
    assert adapt(mesh, U, indicator, 1., check_merged=True)[0] is mesh
    U[0, 1] *= -1
    _, merged, _, count = adapt(mesh, U, indicator, 1., check_merged=True)
    assert count == 1
    np.testing.assert_allclose(merged.sum(axis=0), U.sum(axis=0))


def test_ring_centroid_ignores_zero_area_line_fragment():
    # GEOS can leave a tiny line when two shared edges round differently.
    # It contributes no ring volume and must not form a triangle with the polygon.
    box = shapely.box(1., -1., 3., 1.)
    spur = shapely.LineString([(3., .25), (3.+1.e-13, .25)])
    pieces = np.array([box, shapely.GeometryCollection([box, spur])])
    centers = shapely.get_coordinates(shapely.centroid(pieces))
    # The R-weighted mean of R on [1, 3] is (26/3)/4.
    np.testing.assert_allclose(_ring_centers(pieces, centers), [[13/6, 0.]]*2, atol=1.e-15, rtol=0.)


def test_separate_ring_components_use_their_own_centroids():
    # Ring volumes of the two boxes are proportional to their mean radii 2 and 5.
    boxes = [shapely.box(1., -1., 3., 1.), shapely.box(4., -1., 6., 1.)]
    pieces = np.array([shapely.MultiPolygon(boxes)])
    centers = shapely.get_coordinates(shapely.centroid(pieces))
    np.testing.assert_allclose(_ring_centers(pieces, centers), [[89/21, 0.]], atol=1.e-15, rtol=0.)
