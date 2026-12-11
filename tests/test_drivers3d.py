import numpy as np
import pytest

from movingmesh import box, mhd
from movingmesh import superbubble as wind
from movingmesh.mesh import build
from movingmesh.sources import MODES3D, TRANSVERSE3D
from movingmesh.problems.prepare_ism import prepare
from movingmesh.benchmarks.validate_3d import audit


def test_3d_isotropic_solenoidal_forcing():
    assert len(MODES3D) == 32
    np.testing.assert_allclose((MODES3D * TRANSVERSE3D).sum(1), 0.0, atol=1.0e-15)
    np.testing.assert_allclose(TRANSVERSE3D.T @ TRANSVERSE3D, np.eye(3) * 32 / 3, atol=1.0e-14)


def test_3d_source_weights_cube_and_spherical_cap():
    lattice = (np.indices((4,) * 3).reshape(3, -1).T + 0.5) / 4
    for offset in [0.0, 0.5, 1.0, 1.2]:
        m = build(lattice + [wind.RADIUS * offset, 0.0, 0.0])
        w = wind.weights(m)
        cap = max(1.0 - offset, 0.0) ** 2 * (2.0 + offset) / 4
        np.testing.assert_allclose(w[m.points[:, 0] > 0.5].sum(), cap, atol=2.0e-14)
        np.testing.assert_allclose(w.sum(), 1.0, atol=2.0e-14)
        if offset == 0.0:
            np.testing.assert_allclose(w[w > 0], np.full(8, 0.125), atol=2.0e-14)
    # A larger sphere encloses whole cubes and cuts across several face rings.
    grid = (np.indices((8,) * 3).reshape(3, -1).T + 0.5) / 8
    m = build(grid)
    radius = 0.23
    w = m.sphere_weights(radius)
    inside = np.linalg.norm(grid - 0.5, axis=1) < 0.12
    np.testing.assert_allclose(w[inside] * (4 * np.pi / 3) * radius**3, m.volume[inside], atol=3.0e-16)


@pytest.mark.parametrize("magnetic", [False, True])
def test_3d_box_and_wind_sources(tmp_path, magnetic):
    options = dict(magnetic_field=(0.25, 0.07, 0.1), parallel_conductivity=0.0001) if magnetic else {}
    box.run(n=4, dim=3, end=0.004, output=tmp_path, remap_order=2, **options)
    h = np.genfromtxt(tmp_path / "history.csv", names=True, delimiter=",")
    for key in ("px", "py", "pz", "energy_residual"):
        np.testing.assert_allclose(h[key], 0.0, atol=1.0e-13)
    with np.load(tmp_path / "final.npz") as z:
        assert z["dim"] == 3 and np.std(z["U"][:, 3]) > 0.0
        grid, U = wind.ism_state(z)
        if magnetic:
            audit(z)
            np.testing.assert_allclose(mhd.gas(grid, U)[:, :5], z["U"], atol=1.0e-14)
        assert z["parallel_conductivity"] == (0.0001 if magnetic else 0.0)
    m = grid.mesh if magnetic else grid
    proposal = wind.insert_generators(m, U, 16, remap_order=2)
    g, V, added = mhd.accept_remap(grid, U, proposal) if magnetic else proposal
    assert added > 0
    np.testing.assert_allclose(V.sum(0), U.sum(0), rtol=0.0, atol=1.0e-13)
    m = g.mesh if magnetic else g
    shares = wind.weights(m)
    args = (shares, 0.001, wind.POWER, 0.0)
    after, loss, gain = (
        mhd.apply_source(wind.source_budget, g, V, *args) if magnetic else wind.source_budget(g, V, *args)
    )
    assert loss == gain == 0.0
    dm = 0.01 * (wind.GAMMA - 1) / wind.WIND_T
    np.testing.assert_allclose((after - V).sum(0), [dm, 0.0, 0.0, 0.0, 0.01, dm], atol=1.0e-15)


def test_parallel_requires_magnetic_field():
    with pytest.raises(ValueError, match="magnetic field"):
        box.run(n=4, dim=3, parallel_conductivity=0.001)
    with pytest.raises(ValueError, match="magnetic field"):
        wind.run("mass", n=16, radial=True, parallel_conductivity=0.001)


def test_keep_mesh_preserves_exterior_integrals(tmp_path):
    box.run(n=5, dim=3, end=0.003, output=tmp_path, magnetic_field=[0.25, 0.07, 0.1])
    path = tmp_path / "final.npz"
    with pytest.raises(ValueError, match="resolution"):
        prepare(path, tmp_path, n=6, keep_mesh=True)
    prepare(path, tmp_path, keep_mesh=True, remap_order=2)
    with np.load(path) as old, np.load(tmp_path / "initial.npz") as new:
        np.testing.assert_array_equal(old["points"], new["points"])
        outside = np.linalg.norm(old["centroid"] - 0.5, axis=1) >= wind.CAVITY
        assert not outside.all() and new["keep_mesh"]
        np.testing.assert_array_equal(old["mhd_U"][outside], new["mhd_U"][outside])
        np.testing.assert_allclose(new["U"][~outside, 0] / new["volume"][~outside], 1.0 / wind.CONTRAST)
        audit(new)
