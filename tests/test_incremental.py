"""Independent geometry and topology checks for the compiled R-z sphere."""

import numpy as np
import pytest
from scipy.spatial import cKDTree

from movingmesh.cylmesh import INNER, SPHERE, Mesh

_voronoi = pytest.importorskip("movingmesh._voronoi")


def sites(rng, n):
    r = .94*np.sqrt(rng.random(n))
    t = rng.uniform(-np.pi/2, np.pi/2, n)
    return r[:, None]*np.column_stack((np.cos(t), np.sin(t)))


def check_geometry(m):
    assert not m.geometry_fallback
    assert len(m.xy)-len(m.i)+len(m.points) == 1
    assert np.all(m.volume > 0) and np.all(m.length > 0)
    np.testing.assert_allclose(m.volume.sum(), m.box_volume, rtol=2.e-15)
    np.testing.assert_allclose(m.net(m.normal[:, 0]*m.area), 2*np.pi*m.cross_section,
                               atol=2.e-14)
    np.testing.assert_allclose(m.net(m.normal[:, 1]*m.area), 0., atol=2.e-14)
    np.testing.assert_array_equal(m.area[m.kind == INNER], 0.)
    np.testing.assert_array_equal(m.delta, m.xy[m.end]-m.xy[m.start])
    # Every half-edge has its owner's CCW orientation and closes exactly.
    f = m.polygon_faces
    cell = np.repeat(np.arange(len(m.points)), np.diff(m.polygon_offsets))
    forward = m.i[f] == cell
    np.testing.assert_array_equal(np.where(forward, m.i[f], m.j[f]), cell)
    np.testing.assert_array_equal(np.bincount(f), 1+m.inside)
    p = m.polygon_vertices
    np.testing.assert_array_equal(p, m.xy[np.where(forward, m.start[f], m.end[f])])
    following = np.arange(1, len(p)+1)
    following[m.polygon_offsets[1:]-1] = m.polygon_offsets[:-1]
    np.testing.assert_array_equal(p[following], m.xy[np.where(forward, m.end[f], m.start[f])])
    # The difference of two squared distances is affine, so this checks
    # *every* omitted generator on the whole polygon, independently of Qhull.
    distance = np.linalg.norm(p-m.points[cell], axis=1)
    nearest = np.linalg.norm(p[:, None]-m.points, axis=2).min(axis=1)
    np.testing.assert_allclose(distance, nearest, rtol=1.e-12, atol=2.e-14)
    reference = Mesh.sphere(m.points, m.high[0], m.segments)
    for name in ("volume", "cross_section", "center", "area_center"):
        np.testing.assert_allclose(getattr(m, name), getattr(reference, name),
                                   rtol=1.e-12, atol=1.e-14)


def test_moving_geometry_and_swept_volumes():
    rng = np.random.default_rng(204)
    m = Mesh.sphere(sites(rng, 140), 1., incremental=True)
    check_geometry(m)
    velocity = rng.normal(size=m.points.shape)*m.h[:, None]
    velocity[m.i[m.kind == SPHERE]] = 0.
    velocity[m.i[m.kind == INNER], 0] = 0.
    dt = 1.e-6
    lo, hi = (m.rebuild(m.points+s*dt*velocity) for s in (-1, 1))
    np.testing.assert_allclose((hi.volume-lo.volume)/(2*dt),
                               m.net(m.speed(velocity)*m.area), rtol=2.e-7, atol=1.e-10)
    assert hi.incremental and hi.reused_cells == len(m.points)
    check_geometry(hi)
    # Compare faces by position since independent Qhull ridge order varies.
    reference = Mesh.sphere(hi.points, 1.)
    distance, order = cKDTree(reference.mid).query(hi.mid)
    assert len(np.unique(order)) == len(reference.i) == len(hi.i)
    assert np.max(distance) < 1.e-12
    for key in ("i", "j", "kind", "area", "length", "face", "link", "offset", "bisector"):
        np.testing.assert_allclose(getattr(hi, key), getattr(reference, key)[order],
                                   rtol=1.e-11, atol=2.e-13)


def test_cocircular_flip_and_restart():
    points = np.array([[.2, -.2], [.6, -.2], [.6, .2], [.2, .2]])
    base = Mesh.sphere(points, 1., 32, incremental=True)
    check_geometry(base)
    assert base.inside.sum() == 4
    for sign, diagonal in ((1, (1, 3)), (-1, (0, 2))):
        x = points.copy()
        x[2, 1] += sign*1.e-5
        base = base.rebuild(x)
        check_geometry(base)
        assert base.inside.sum() == 5
        assert diagonal in set(zip(base.i, base.j))
        restart = Mesh.sphere(x, 1., 32, incremental=True)
        for name in ("polygon_faces", "polygon_vertices", "volume", "center"):
            np.testing.assert_array_equal(getattr(base, name), getattr(restart, name))


def test_adaptation_permutation_and_distant_jump():
    rng = np.random.default_rng(401)
    x = sites(rng, 90)
    m = Mesh.sphere(x, 1., incremental=True)
    kept = rng.permutation(len(x))[8:]
    new = np.vstack((x[kept], sites(rng, 5)))
    moved = m.rebuild(new, old_index=np.r_[kept, np.full(5, -1)])
    check_geometry(moved)
    assert 0 < moved.reused_cells < len(new)
    # An old interior site acquires an axis face far from its former neighbors.
    new[np.argmax(new[:, 0])] = [1.e-5, -.1]
    moved = moved.rebuild(new)
    check_geometry(moved)
    # A count change without provenance must also produce the full new mesh.
    check_geometry(moved.rebuild(new[::2]))


def test_new_axis_edge_and_nearly_coincident_generators():
    r, z = np.meshgrid(np.arange(1, 8)*.1, np.arange(-3, 4)*.1)
    x = np.column_stack((r.ravel(), z.ravel()))
    m = Mesh.sphere(np.vstack((x, x[len(x)//2]+[1.e-5, 0.])), 1., 32, incremental=True)
    check_geometry(m)
    for p in ([.4, 1.e-5], [.01, 0.]):
        x = m.points.copy()
        x[-1] = p
        m = m.rebuild(x)
        check_geometry(m)
    assert np.any((m.kind == INNER) & (m.i == len(x)-1))


def test_cropped_patch_keeps_the_original_distant_wall():
    rng = np.random.default_rng(300)
    inner = .02*sites(rng, 80)
    outer = sites(rng, 160)
    m = Mesh.sphere(np.vstack((inner, outer[np.linalg.norm(outer, axis=1) > .05])),
                    1., incremental=True)
    patch = m.rebuild(inner, old_index=np.arange(len(inner)))
    check_geometry(patch)
    core = np.linalg.norm(inner, axis=1) < .01
    np.testing.assert_array_equal(patch.volume[core], m.volume[:len(inner)][core])
    np.testing.assert_array_equal(patch.center[core], m.center[:len(inner)][core])
    moved = inner.copy()
    moved[core] += .02*rng.normal(size=moved[core].shape)*patch.h[core, None]
    check_geometry(patch.rebuild(moved))


def test_two_owners_agree_on_roundoff_length_diagonals():
    # The first diagonal lies between 128 eps times the two site radii.
    # A per-cell cutoff leaves a face on just one side.
    points = np.array([[40., -1.], [42., -1.], [42., 1.+1.65e-12], [40., 1.]])
    m = Mesh.sphere(points, 100., incremental=True)
    assert not m.geometry_fallback and m.inside.sum() == 4
    points[2, 1] = 1.+1.e-10
    new = m.rebuild(points)
    assert not new.geometry_fallback and new.inside.sum() == 5
    np.testing.assert_allclose(new.volume.sum(), m.box_volume, rtol=2.e-15)


def test_marginal_diagonals_from_moving_shock():
    # Minimal four-site replays of failed joins. The two owners used to round
    # the common diagonal onto opposite sides of the same 128-eps cutoff.
    for points, count in [
        ([[3.0859375000000004, .5859375000039465], [3.085937499999997, .6640625001648834],
          [3.1640625000000004, .5859375000039503], [3.1640624999999973, .6640625001650157]], 5),
        ([[1.1328124999999991, -.5859374999999993], [1.1328125000000548, -.5078125000000008],
          [1.2109375, -.5859375000000011], [1.2109375000000002, -.5078125000000009]], 4),
        # Long, thin triangles between two disjoint cropped regions.
        ([[.05859374999999505, 2.1679687504098157], [.05859375, 4.78515625],
          [.09765624999999384, 2.1679687504098246], [.09765625, 4.78515625]], 4),
    ]:
        m = Mesh.sphere(points, 5., incremental=True)
        assert not m.geometry_fallback and m.inside.sum() == count
        np.testing.assert_array_equal(np.bincount(m.polygon_faces), 1+m.inside)
        np.testing.assert_allclose(m.volume.sum(), m.box_volume, rtol=2.e-15)


def test_sites_strictly_inside_facets_and_valid_predecessors():
    m = Mesh.sphere([[.6, 0.]], 1., 32, incremental=True)
    check_geometry(m)
    check_geometry(m.rebuild([[.5, -.1], [.5, .1]], old_index=[-1, -1]))
    with pytest.raises(ValueError, match="old_index"):
        m.rebuild([[.4, 0.], [.5, 0.]], old_index=[0, 0])
    with pytest.raises(ValueError, match="Coincident"):
        m.rebuild([[.4, 0.], [.4, 0.]])
    angle = np.pi/64
    with pytest.raises(ValueError, match="outside"):
        m.rebuild(.9999*np.array([[np.cos(angle), np.sin(angle)]]))


def test_independent_rebuild_if_corner_verification_fails(monkeypatch):
    x = sites(np.random.default_rng(9), 50)
    old = Mesh.sphere(x, 1., incremental=True)

    def mismatch(*args):
        raise RuntimeError("Missing reciprocal face")

    with monkeypatch.context() as patch:
        patch.setattr(_voronoi, "build", mismatch)
        with pytest.warns(RuntimeWarning, match="Qhull"):
            m = old.rebuild(x)
    assert m.geometry_fallback
    assert len(m.polygon_faces) == len(m.polygon_vertices) == m.polygon_offsets[-1]
    np.testing.assert_allclose(m.volume, old.volume, rtol=1.e-12)
    check_geometry(m.rebuild(x))
