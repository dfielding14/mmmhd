import numpy as np
import pytest

from movingmesh.ct import Field
from movingmesh.mesh import build
from movingmesh.benchmarks.validate_mhd import audit


def mesh_at(n, jitter):
    grid = np.indices((n, n)).reshape(2, -1).T
    noise = np.random.default_rng(472).uniform(-jitter, jitter, grid.shape)
    return build((grid+.5+noise)/n)


def check_flux(field):
    """Sum the actual face fluxes independently of Field.divergence."""
    m = field.mesh
    signed = np.zeros(len(m.points))
    scale = np.zeros_like(signed)
    for ids, sign in ((m.i, 1), (m.j, -1)):
        np.add.at(signed, ids, sign*field.flux)
        np.add.at(scale, ids, abs(field.flux))
    assert np.all(abs(signed) <= 64*np.finfo(float).eps*scale)
    assert field.divergence()[1].max() < 64*np.finfo(float).eps
    np.testing.assert_allclose(m.volume @ field.B, m.box**2*field.mean, atol=1e-13)


@pytest.mark.parametrize("n,jitter", [(1, 0.), (2, .15), (8, 0.), (12, 1e-8), (16, .45)])
def test_shared_corners_and_periodic_winding(n, jitter):
    mesh = mesh_at(n, jitter)
    f = Field(mesh, np.random.default_rng(3).normal(size=n*n), [.7, -.25])
    g = f.geometry
    check_flux(f)
    np.testing.assert_allclose(g.delta, mesh.area[:, None]*mesh.normal[:, ::-1]*[-1, 1], atol=1e-14)
    np.testing.assert_allclose(f.flux, f.vertex_a[g.end]-f.vertex_a[g.start]
                               + (mesh.normal @ f.mean)*mesh.area, atol=1e-14)
    assert np.any(g.winding)
    uniform = Field(mesh, np.zeros(n*n), f.mean, geometry=g)
    np.testing.assert_array_equal(uniform.B, np.tile(f.mean, (n*n, 1)))
    np.testing.assert_allclose(uniform.flux, mesh.area*(mesh.normal @ f.mean), atol=1e-14)


def test_field_convergence_and_closure_at_magnetic_nulls():
    errors = []
    for n in (16, 32, 64):
        m = mesh_at(n, .45)
        a = np.sin(2*np.pi*m.points[:, 1])/(2*np.pi)
        f = Field(m, a, [1., 0.])
        check_flux(f)
        exact = np.column_stack((1+np.cos(2*np.pi*m.centroid[:, 1]), 0*a))
        errors.append(m.volume @ np.linalg.norm(f.B-exact, axis=1))
    assert max(np.diff(np.log2(errors))) < -1.8


def test_remap_and_gauge():
    old = mesh_at(16, .25)
    a = np.sin(2*np.pi*old.points[:, 0])*.1
    f = Field(old, a, [-.3, .5])
    new = build(np.vstack((old.points[:-3], [.01, .98], [.51, .49])))
    changed = f.remap(new)
    check_flux(changed)
    np.testing.assert_allclose(np.diff(changed.a[:-2]), np.diff(f.a[:-3]), atol=1e-15)
    other = Field(old, a+3.5, f.mean).remap(new)
    np.testing.assert_allclose(other.flux, changed.flux, atol=2e-15)


def test_insertion_leaves_distant_cells_unchanged():
    mesh = mesh_at(24, .2)
    x, y = mesh.points.T
    field = Field(mesh, .08*np.cos(2*np.pi*(x+y)), [.3, -.2])
    added = [[.51, .50], [.48, .50], [.50, .48]]
    new = field.remap(build(np.vstack((mesh.points, added))))
    far = np.linalg.norm(mesh.points-.5, axis=1) > .35
    np.testing.assert_allclose(new.B[:len(x)][far], field.B[far], atol=1.e-13, rtol=0.)


def test_field_rejects_stale_geometry_and_different_period():
    m = mesh_at(8, .1)
    f = Field(m, np.zeros(64))
    moved = build(m.points+.03)
    with pytest.raises(ValueError, match="geometry"):
        Field(moved, f.a, geometry=f.geometry)
    with pytest.raises(ValueError, match="box"):
        f.remap(build(m.points*2., box=2.))
    with pytest.raises(ValueError, match="finite"):
        Field(m, f.a, mean=[0., np.nan])


def test_disk_audit_promotes_mixed_width_cell_indices():
    # Reproduce the 192² int32 overflow on a small mesh using int16.
    mesh = mesh_at(16, .18)
    data = Field(mesh, np.zeros(len(mesh.points))).snapshot()
    data["face_i"] = data["face_i"].astype(np.int16)
    data["face_j"] = data["face_j"].astype(np.int64)
    assert int(data["face_i"].max())*len(data["vertex"]) > np.iinfo(np.int16).max
    assert audit(dict(**data, volume=mesh.volume)) == (0., 0.)


def test_disk_audit_detects_corrupted_flux_and_even_zero_field_connectivity():
    m = build(mesh_at(8, .25).points*3.7, box=3.7)
    f = Field(m, np.zeros(len(m.points)))
    data = dict(**f.snapshot(), volume=m.volume, box=m.box)
    assert audit(data) == (0., 0.)
    data["face_flux"] = f.flux.copy()
    data["face_flux"][0] = 1.e-6
    with pytest.raises(AssertionError):
        audit(data)
    data["face_flux"] = f.flux
    data["face_start"] = f.geometry.start.copy()
    data["face_start"][0] = data["face_end"][0]
    with pytest.raises(AssertionError):
        audit(data)
