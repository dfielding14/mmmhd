import numpy as np

from movingmesh.adapt import measure
from movingmesh.box import GAMMA, initial, run
from movingmesh.sources import MODES, TRANSVERSE, kick


def test_kick_keeps_thermal_energy_and_momentum():
    rng = np.random.default_rng(68)
    mesh, U = initial(7, rng)
    np.testing.assert_allclose((MODES * TRANSVERSE).sum(axis=1), 0)
    coeff = rng.normal(size=(2, len(MODES)))
    after, work, heat = kick(mesh, U, coeff, .1, GAMMA, 2., np.inf)
    assert work > 0 and heat == 0
    np.testing.assert_allclose(after[:, 1:3].sum(axis=0), 0, atol=1e-15)
    np.testing.assert_allclose(measure(after, "thermal"), measure(U, "thermal"))
    np.testing.assert_allclose((after - U)[:, -1].sum(), work)


def test_isobaric_perturbations_and_stable_branches():
    mesh, U = initial(4, np.random.default_rng(0))
    rho = np.tile([.25, .95, 1.05, 4.], 4)
    U[:, 0] = rho * mesh.volume
    new, _, heat = kick(mesh, U, np.zeros((2, len(MODES))), .1, GAMMA, 0., .1)
    delta = new[:, -1] - U[:, -1]
    np.testing.assert_allclose(delta[(rho == .25) | (rho == 4)], 0, atol=1e-15)
    assert np.all(delta[rho == .95] > 0) and np.all(delta[rho == 1.05] < 0)
    np.testing.assert_allclose(delta.sum(), heat, atol=1e-15)


def test_driven_adaptive_budget(tmp_path):
    mesh, U = run(n=8, end=.08, target=.012, output=tmp_path)
    history = np.genfromtxt(tmp_path / "history.csv", names=True, delimiter=",")
    assert history[-1]["splits"] > 0
    assert history[-1]["time"] == .08
    assert np.max(abs(history["energy_residual"])) < 1e-12
    np.testing.assert_allclose(U.sum(axis=0)[:3], [1., 0., 0.], atol=1e-12)
    with np.load(tmp_path / "final.npz") as state:
        np.testing.assert_array_equal(state["U"], U)
        np.testing.assert_array_equal(state["points"], mesh.points)


def test_unforced_gas_separates_into_two_phases(tmp_path):
    _, U = run(n=8, end=.35, drive=0., output=tmp_path)
    temperature = (GAMMA - 1) * measure(U, "thermal") / U[:, 0]
    assert np.any(temperature < .5) and np.any(temperature > 2.)


def test_custom_box_criterion(tmp_path):
    run(n=4, end=.04, criterion=lambda U: 3 * U[:, 0], output=tmp_path)
    with np.load(tmp_path / "final.npz") as state:
        assert state["criterion"] == "custom"
        np.testing.assert_allclose(state["target"], 3 / 16)
