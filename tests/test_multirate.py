"""Coupling, rollback and restart checks for subsonic R-z subcycling."""

from collections import defaultdict

import numpy as np
import pytest

from movingmesh.problems import rotating_flow as driver
from movingmesh import cylindrical as cyl
from movingmesh.cgm import GAMMA, TCIRC, TCUT, Flow, potential, totals

for name in ("_voronoi", "_remap", "_gcl", "_rz_flux"):
    pytest.importorskip(f"movingmesh.{name}")
from movingmesh import multirate as mr  # noqa: E402


@pytest.fixture(scope="module")
def start():
    flow = Flow(.1)
    m, U = driver.initial(flow, 32, 384, "rotating", incremental=True)
    # Include actual cold, star-forming cells already in the first substep.
    q = cyl.primitive(m, U, GAMMA)
    inner = np.linalg.norm(m.centroid, axis=1) < .5
    q[inner, 0] = 12*flow.rho_ref
    q[inner, 4] = TCUT*q[inner, 0]
    return flow, m, cyl.conserved(m, q, GAMMA)


@pytest.mark.parametrize("vz", [0., .4])
def test_constant_state_on_moving_subdomains(start, monkeypatch, vz):
    _, m, _ = start
    x = m.points.copy()
    gas = np.array([1., 0., 0., vz, 1.])
    U = cyl.conserved(m, np.broadcast_to(gas, (len(x), 5)), GAMMA)

    def phi(r, z):
        return np.zeros_like(r)

    def boundary(mesh, q, mask):
        return np.broadcast_to(gas, (mask.sum(), 5))

    def take(mesh, u, h, region):
        return cyl.step(mesh, u, h, GAMMA, potential=phi, boundary=boundary,
                        budget=True, _region=region)[:2]

    monkeypatch.setattr(mr, "potential", phi)
    monkeypatch.setattr(mr, "cool", lambda mesh, u, h, active: (u, 0.))
    for _ in range(5):
        m, U, dt, n = mr.cycle(m, U, 1., 4, True, boundary, take)
        assert n == 4 and dt > 0.
    r = np.linalg.norm(x, axis=1)
    for zone in (r < 1., r > 10.):
        assert abs(m.points[zone]-x[zone]).max() > 1.e-4
    np.testing.assert_allclose(cyl.primitive(m, U, GAMMA), np.tile(gas, (len(x), 1)), atol=3.e-13, rtol=0.)


def test_budget_and_jax_agreement(start):
    flow, m, U = start
    result = []
    for solver in ("fast", "fast-jax"):
        new, V, dt, n, work, rejects, flux, stars, loss, bins = driver.interval(
            flow, m, U, 1., 0, defaultdict(float), solver, 5)
        assert 1 < n <= 5 and len(U) < work < n*len(U)
        assert rejects == 0 and 0. < dt <= TCIRC/128
        assert stars[0] > 0 and loss > 0 and flux[0] < 0
        assert bins.sum() == pytest.approx(stars[0], rel=2.e-14)
        error = totals(new, V)-totals(m, U)+flux+stars+[0., 0., loss]
        assert abs(error).max() < 3.e-12
        result.append(V)
    np.testing.assert_allclose(*result, rtol=5.e-13, atol=3.e-14)


def test_failed_join_discards_all_fine_steps(start, monkeypatch):
    flow, m, U = start
    counts, expected_counts = defaultdict(float), defaultdict(float)
    formed = np.linspace(.2, .9, len(driver.R_EDGES)-1)
    expected = driver.interval(flow, m, U, 1., 0, expected_counts, "fast", 1, formed)
    advance = driver.advance
    attempts = []

    def fail_on_coarse(*args, region, **kwargs):
        attempts.append(region.active is not None)
        if region.incoming is not None:
            raise FloatingPointError("Reject after the last fine step")
        return advance(*args, region=region, **kwargs)

    monkeypatch.setattr(driver, "advance", fail_on_coarse)
    actual = driver.interval(flow, m, U, 1., 0, counts, "fast", 5, formed)
    assert sum(attempts) >= 3 and not attempts[-1]
    assert actual[5] == 1 and counts == expected_counts
    np.testing.assert_array_equal(actual[0].points, expected[0].points)
    for k in (1, 2, 3, 4, 6, 7, 8, 9):
        np.testing.assert_array_equal(actual[k], expected[k])


def test_end_time_and_refinement_phase(start):
    flow, mesh, U = start
    dt = mr.rz_flux.local_timestep(mesh, U, GAMMA, potential=potential).min()
    cap = np.nextafter(dt, np.inf)
    for limit, step, expected in ((cap, 0, cap), (1., 4, dt)):
        new, V, h, n, work, *_ = driver.interval(
            flow, mesh, U, limit, step, defaultdict(float), "fast", 5)
        assert h == expected and n == 1 and work == len(U)
        assert len(new.volume) == len(V)


def test_heat_cannot_cross_the_cut(start):
    _, mesh, U = start
    u = U.copy()
    active = np.arange(len(U)) == 0
    u[0, 4] = -1.e-6
    with pytest.raises(FloatingPointError):
        cyl._share_heat(mesh, u, active=active)
    np.testing.assert_array_equal(u[~active], U[~active])


def test_fast_restart(tmp_path):
    opts = dict(sonic=.1, resolution=8, shell_cap=96, thermal_weight=1/16, ic="rotating",
                solver="fast", subcycles=5, end=.57*TCIRC)
    directory = "n8_cap96/rs0.1"
    first, second = tmp_path/"run", tmp_path/"restart"
    result = driver.run(**opts, output=first)
    assert result["subcycled_steps"] > 0 and result["syncs"] < result["step"]
    driver.run(**opts, output=second, restart=first/directory/"half_orbit_1.npz")
    for file in ("rates.npz", "final.npz"):
        with np.load(first/directory/file) as a, np.load(second/directory/file) as b:
            for key in a:
                np.testing.assert_array_equal(a[key], b[key])
    a, b = (np.genfromtxt(p/directory/"history.csv", delimiter=",", names=True) for p in (first, second))
    for key in a.dtype.names:
        if key != "seconds":
            np.testing.assert_array_equal(a[key], b[key])
