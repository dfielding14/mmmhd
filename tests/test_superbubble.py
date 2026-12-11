import numpy as np
import pytest

from movingmesh.adapt import adapt, measure
from movingmesh.superbubble import (CAVITY, COLD, CONTRAST, COOLING, DISK, F_CRIT, GAMMA, POWER, SCHEMES,
                                   T_STAR, WIND_T, ambient_response, initial, insert_generators, run, score,
                                   source, source_budget, weights)
from movingmesh.problems.prepare_ism import prepare


def test_normalization_changes_adaptation_only(tmp_path):
    with pytest.raises(ValueError,match="Target scale"):
        run("mass",n=32,radial=True,target_scale=0.)
    results = []
    for scale in (.5,2.):
        run("mass",n=32,radial=True,control=True,end=.025,target_scale=scale,output=tmp_path)
        folder = tmp_path/f"scale{scale:g}"/"mass"/"control"
        with np.load(folder/"final.npz") as z:
            assert z["target_scale"]==scale and z["initial_cells"]==32
            results.append((z["initial_id"],len(z["points"])))
    assert results[0][0] == results[1][0] and results[0][1] > results[1][1]


def test_synchronized_control_replays_wind_times_without_replacing_control(tmp_path):
    args = dict(n=64, radial=True, end=.005, output=tmp_path)
    with pytest.raises(ValueError, match="Only a control"):
        run("mass", match_clock=True, **args)
    run("mass", **args)
    run("mass", control=True, **args)
    base = tmp_path / "mass"
    original = (base / "control/history.csv").read_bytes()
    run("mass", control=True, match_clock=True, **args)
    assert (base / "control/history.csv").read_bytes() == original
    a, b = [np.genfromtxt(base / kind / "history.csv", delimiter=",", names=True)
            for kind in ("driven", "synchronized")]
    np.testing.assert_array_equal(a["time"], b["time"])
    assert len(b) > 5 and b["injected"][-1] == 0. and np.max(abs(b["residual"])) < 1.e-13
    with pytest.raises(ValueError, match="initial state"):
        run("mass", n=65, radial=True, end=.005, output=tmp_path, control=True, match_clock=True)
    for option in (dict(remap_order=2), dict(conductivity=.001)):
        with pytest.raises(ValueError, match="settings"):
            run("mass", control=True, match_clock=True, **args, **option)


def test_control_subcycles_without_extra_adaptations(tmp_path, monkeypatch):
    from movingmesh import superbubble as wind

    args = dict(n=64, radial=True, end=.005, output=tmp_path)
    run("mass", **args)
    original = wind.timestep
    monkeypatch.setattr(wind, "timestep", lambda *a, **kw: min(.00012, original(*a, **kw)))
    run("mass", control=True, match_clock=True, **args)
    a, b = [np.genfromtxt(tmp_path / "mass" / kind / "history.csv", delimiter=",", names=True)
            for kind in ("driven", "synchronized")]
    assert len(b) > len(a) and np.max(np.diff(b["time"])) <= .00012 + 1.e-16
    ids = np.searchsorted(b["time"], a["time"])
    np.testing.assert_array_equal(b["time"][ids], a["time"])
    assert b["updates"][-1] == b["cells"][:-1].sum()
    merges = np.flatnonzero(np.diff(b["merges"])) + 1
    assert len(merges) and np.isin(merges, ids[::5]).all()


def test_source_insertion_conserves_all_integrals_and_only_fills_gaps():
    mesh, U = initial(48)
    U[:, 1:3] = U[:, :1] * (mesh.points - .5)
    U[:, -1] = U[:, 0] * mesh.points[:, 0]
    new, V, added = insert_generators(mesh, U, 48)
    assert added == len(V) - len(U) > 0
    np.testing.assert_array_equal(new.points[:len(U)], mesh.points)
    np.testing.assert_allclose(V.sum(axis=0), U.sum(axis=0), atol=2e-14)
    assert np.all((V[:, -1] >= 0) & (V[:, -1] <= V[:, 0]))
    assert np.sum(weights(new)**2) < np.sum(weights(mesh)**2)
    assert insert_generators(new, V, 48)[2] == 0
    for grid, state in ((mesh, U), (new, V)):
        after, _ = source(grid, state, weights(grid), .001, POWER, cooling=0.)
        dm = .001 * POWER * (GAMMA - 1) / WIND_T
        np.testing.assert_allclose((after-state).sum(axis=0), [dm, 0., 0., .001*POWER, dm], atol=1e-14)


def test_injection_and_tag_budget():
    mesh, U = initial(96)
    w = weights(mesh)
    np.testing.assert_allclose(w.sum(), 1.)
    np.testing.assert_allclose(U[w>0, 0] / mesh.volume[w>0], 1 / CONTRAST)
    dt = .0002
    result, loss = source(mesh, U, w, dt, POWER)
    dm = dt * POWER * (GAMMA - 1) / WIND_T
    np.testing.assert_allclose((result - U).sum(axis=0),
                               [dm, 0., 0., POWER*dt - loss, dm], atol=1e-14)
    np.testing.assert_allclose(result[:, 4], w * dm, atol=1e-16)
    assert np.all(result[:, 4] <= result[:, 0])


def test_no_wind_control_measures_loss_inside_the_same_disk(tmp_path):
    end = 1.e-7
    run("mass", n=64, end=end, control=True, source_mesh="insert", output=tmp_path)
    path = tmp_path / "insert" / "mass" / "control" / "history.csv"
    h = np.genfromtxt(path, names=True, delimiter=",")
    assert h["injected"][-1] == 0 and h["source_neff"][-1] == 0
    np.testing.assert_allclose(h["source_net_loss"][-1], end * DISK.area * COOLING / CONTRAST**2,
                               rtol=1.e-6, atol=0)


def test_density_squared_cooling_and_cutoff():
    mesh, U = initial(16)
    rho = np.resize([.1, .2, 1., 1.], len(U))
    T = np.resize([3., 3., 1.1, .8], len(U))
    U[:, 0] = rho * mesh.volume
    U[:, 1] = 2 * U[:, 0]
    U[:, 3] = U[:, 0] * (T / (GAMMA - 1) + 2.)
    result, loss = source(mesh, U, np.zeros(len(U)), .1, 0., cooling=2.)
    np.testing.assert_allclose((U[:, 3] - result[:, 3]) / mesh.volume,
                               np.resize([.002, .008, .1*COLD/(GAMMA-1), 0.], len(U)))
    np.testing.assert_array_equal(result[:, :3], U[:, :3])
    np.testing.assert_allclose(loss, (U[:, 3]-result[:, 3]).sum())


def test_ism_thermal_branches_and_crossing():
    mesh, U = initial(16)
    rho = np.resize([4., .25, 1., 1., 1., 1.], len(U))
    T = np.resize([.25, 4., .5, 2., 5., 10.], len(U))
    U[:, 0] = rho * mesh.volume
    U[:, 3] = T * U[:, 0] / (GAMMA-1)
    new, loss, heat = source_budget(mesh, U, np.zeros(len(U)), .2, 0.,
                                    cooling=15., ambient_time=.1)
    # At rho=1 the high-temperature law removes 10 temperature units per time.
    expected = [.25, 4., 1.-.5*np.exp(-2.), 1.+np.exp(-2.), 1.+3*np.exp(-1.), 8.]
    np.testing.assert_allclose((GAMMA-1)*new[:, 3]/new[:, 0], np.resize(expected, len(U)))
    assert loss > 0 and heat > 0
    np.testing.assert_allclose(new[:, 3].sum() - U[:, 3].sum(), heat-loss, atol=1e-14)


def test_ism_keeps_ambient_flow_and_matches_control(tmp_path):
    mesh, U = initial(40)
    U[:, 0] = np.where(mesh.centroid[:, 0] < .5, 4., .25) * mesh.volume
    U[:, 1] = .3 * U[:, 0]
    U[:, 3] += .5 * .3**2 * U[:, 0]
    path = tmp_path / "box.npz"
    np.savez(path, points=mesh.points, U=U[:, :4], gamma=GAMMA, box=1., n=40,
             time=1.2, cooling_time=.025, seed=7, criterion="thermal")
    prepare(path, tmp_path)
    ism = tmp_path / "initial.npz"
    ambient = np.linalg.norm(mesh.centroid-.5, axis=1) >= CAVITY
    state = np.load(ism)["U"]
    np.testing.assert_allclose(state[ambient], U[ambient, :4])
    np.testing.assert_array_equal(state[~ambient], initial(40)[1][~ambient, :4])
    for control in (True, False):
        run("hybrid", n=40, end=.002, control=control, ism=ism)
        kind = "control" if control else "driven"
        h = np.genfromtxt(tmp_path / "hybrid" / kind / "history.csv", names=True, delimiter=",")
        np.testing.assert_allclose(h["px"], state[:, 1].sum(), rtol=0, atol=1e-12)
        np.testing.assert_allclose(h["energy"]-h["energy"][0],
                                   h["injected"]+h["heating"]-h["radiated"], atol=1e-12)
        np.testing.assert_allclose(h["thermal"][0], measure(state, "thermal").sum())


def test_hybrid_threshold_and_dilution():
    m0, e0 = 1., 1.5
    U = np.array([[1., 3., 4., 12.5 + 4*T_STAR/(GAMMA-1), f]
                  for f in (0., .5*F_CRIT, F_CRIT, 1.)])
    np.testing.assert_allclose(score(U, "mass", m0, e0), 1.)
    np.testing.assert_allclose(score(U, "thermal", m0, e0), 4*T_STAR)
    np.testing.assert_allclose(score(U, "hybrid", m0, e0), 4.)
    np.testing.assert_allclose(score(U, "tracer", m0, e0), [1., 2., 4., 4.])
    np.testing.assert_allclose(score(U, "hybrid", m0, e0, 5.), 8.)
    np.testing.assert_allclose(score(U, "tracer", m0, e0, 20.), [1., 1., 2., 2.])
    mesh, state = initial(24)
    state[:, 4] = state[:, 0] * np.linspace(0, 1, len(state))
    state[0, 3] *= 100
    _, after, splits, merges = adapt(mesh, state, lambda u: score(
        u, "hybrid", 1/24**2, 1.5/24**2), 1., check_merged=True)
    assert splits and merges
    np.testing.assert_allclose(after.sum(axis=0), state.sum(axis=0), atol=1e-13)
    assert np.all((after[:, 4] >= 0) & (after[:, 4] <= after[:, 0]))


def test_ambient_momentum_is_signed_and_excludes_ejecta():
    centroid = np.array([[.6, .5], [.5, .3], [.5, .5], [.95, .5], [.3, .5]])
    U = np.array([[2., 4., 0., 6., .5], [1., 0., 2., 3., 0.],
                  [1., 3., 0., 5., 0.], [1., 1., 0., 1., 0.], [2., -6., 0., 12., 2.]])
    # Ambient outward 3, inward -2. Center and exterior only contribute to box K.
    np.testing.assert_allclose(ambient_response(centroid, U), [1., 3., 10.])


def test_alternative_target_has_separate_output(tmp_path):
    with pytest.raises(ValueError, match="T_star"):
        run("hybrid", n=24, end=.001, output=tmp_path, t_star=0.)
    run("hybrid", n=24, end=.001, output=tmp_path, t_star=5.)
    path = tmp_path / "T5/hybrid/driven"
    with np.load(path / "final.npz") as saved:
        assert saved["T_star"] == 5.
        hist = np.genfromtxt(path / "history.csv", names=True, delimiter=",")
        assert hist["pressure_work"][-1] == saved["pressure_work"]
        np.testing.assert_allclose(ambient_response(saved["centroid"],
                                   np.column_stack((saved["U"], saved["tag"]))),
                                   [hist[k][-1] for k in ("ambient_pr", "ambient_pout", "ambient_kinetic")])


@pytest.mark.parametrize("scheme", SCHEMES)
def test_matched_histories(tmp_path, scheme):
    for control in (True, False):
        run(scheme, n=24, end=.003, control=control, output=tmp_path)
    def history(kind):
        return np.genfromtxt(tmp_path / scheme / kind / "history.csv", delimiter=",", names=True)
    experiment, base = history("driven"), history("control")
    for h in (experiment, base):
        assert np.max(abs(h["residual"])) < 1e-12
        np.testing.assert_allclose(h["mass"] - h["mass"][0], h["tag"], atol=1e-13)
        assert h["updates"][-1] == h["cells"][:-1].sum()
    assert base["injected"][-1] == base["tag"][-1] == 0
    assert np.all(base["pressure_work"] == 0.)
    assert np.all(base["source_neff"] == 0)
    assert np.all((experiment["source_neff"] >= 1) &
                  (experiment["source_neff"] <= experiment["cells"]))
    assert experiment["injected"][-1] == POWER * .003
    saved = np.load(tmp_path / scheme / "driven" / "final.npz")
    np.testing.assert_allclose(measure(saved["U"], "thermal").sum(), experiment["thermal"][-1])
    np.testing.assert_allclose(experiment["energy"][-1] - base["energy"][-1],
                               POWER*.003-experiment["radiated"][-1]+base["radiated"][-1])
