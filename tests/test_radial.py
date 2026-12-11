import numpy as np
import pytest

from movingmesh.adapt import adapt, remap
from movingmesh.hydro import step, timestep
from movingmesh.radial import Shells
from movingmesh.superbubble import (GAMMA, POWER, RADIUS, ambient_response, initial,
                                   insert_generators, run, weights)


def test_shell_geometry_and_swept_volumes_preserve_a_static_gas():
    r = np.sort(np.random.default_rng(1).uniform(0, .5, (71, 1)), axis=0)
    mesh = Shells(r)
    np.testing.assert_allclose(mesh.volume.sum(), 4*np.pi/3 * .5**3)
    np.testing.assert_allclose(mesh.volume @ mesh.centroid[:, 0], np.pi * .5**4)
    state = np.array([1., 0., 1.5, .4])
    U = mesh.volume[:, None] * state
    for _ in range(5):
        mesh, U = step(mesh, U, timestep(mesh, U, GAMMA), GAMMA)
    assert not np.array_equal(r, mesh.points)
    np.testing.assert_allclose(U / mesh.volume[:, None], np.tile(state, (len(U), 1)), atol=1e-12, rtol=0)
    with pytest.raises(ValueError, match="ordered"):
        Shells(r[::-1])


def test_remap_split_merge_and_wind_overlap_use_spherical_volumes():
    mesh, U = initial(64, radial=True)
    w = weights(mesh)
    np.testing.assert_allclose(np.cumsum(w), np.minimum(mesh.edges[1:]/RADIUS, 1.)**3)
    U[:, 1] = .1 * mesh.points[:, 0] * U[:, 0]
    U[:, -1] = U[:, 0] * (mesh.centroid[:, 0] < RADIUS)
    other = Shells(np.linspace(.001, .49, 40)[:, None])
    V = remap(mesh, other, U)
    np.testing.assert_allclose(V[:, 0], other.volume)
    np.testing.assert_allclose(V.sum(axis=0), U.sum(axis=0))
    new, V, ns, nm = adapt(mesh, U, "mass", U[:, 0].mean(), check_merged=True)
    assert ns and nm and len(V) == len(U) + ns - nm
    np.testing.assert_allclose(V.sum(axis=0), U.sum(axis=0))
    finer, gas, added = insert_generators(new, V, 64)
    assert added > 0 and insert_generators(finer, gas, 64)[2] == 0
    np.testing.assert_allclose(gas.sum(axis=0), U.sum(axis=0))
    np.testing.assert_allclose(gas[:, 0], finer.volume)
    assert np.all((gas[:, -1] >= 0) & (gas[:, -1] <= gas[:, 0]))


def test_radial_pressure_force_and_tagged_ambient_momentum():
    mesh, U = initial(96, radial=True)
    # A pressure jump of 2 at one stationary face gives d(sum p_r)/dt = 2 A.
    U[:24, 2] *= 3
    dt = 1.e-8
    _, gas = step(mesh, U, dt, GAMMA)
    np.testing.assert_allclose(gas[:, 1].sum()/dt, 2*mesh.area[24], rtol=1.e-5)
    np.testing.assert_allclose(gas.sum(axis=0)[[0, 2, 3]], U.sum(axis=0)[[0, 2, 3]])
    gas[:, -1] = .2 * gas[:, 0]
    pr, _, _ = ambient_response(mesh.centroid, gas)
    np.testing.assert_allclose(pr, .8 * gas[:, 1].sum())


@pytest.mark.parametrize("control", [False, True])
def test_spherical_superbubble_history_and_budget(tmp_path, control):
    run("mass", n=64, end=.004, control=control, output=tmp_path, radial=True, source_mesh="insert")
    path = tmp_path / "insert" / "mass" / ("control" if control else "driven")
    h = np.genfromtxt(path / "history.csv", names=True, delimiter=",")
    assert h["inserted"][0] > 0
    np.testing.assert_array_equal(h["cells"], 64 + h["inserted"] + h["splits"] - h["merges"])
    np.testing.assert_allclose(h["mass"] - h["mass"][0], h["tag"], atol=1e-13)
    np.testing.assert_allclose(h["residual"], 0., atol=1e-13)
    assert h["injected"][-1] == (0. if control else POWER*.004)
    if control:
        np.testing.assert_allclose(h["momentum_r"], 0., atol=1e-13)
    else:
        assert h["momentum_r"][-1] > 0 and h["inserted"][-1] > h["inserted"][0]
