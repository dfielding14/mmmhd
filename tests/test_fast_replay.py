"""Operator budgets for saved, subsonic rotating-flow trajectories."""

import numpy as np
import pytest

from movingmesh.problems import rotating_flow as driver
from movingmesh.cgm import TCIRC

pytest.importorskip("dbfplot")
from movingmesh.analysis.flow_phase_budget import replay  # noqa: E402


@pytest.mark.parametrize("solver,subcycles", [
    ("reference", 1), ("fast", 1), ("fast", 5), ("fast-jax", 5),
])
def test_checkpoint_phase_budget(tmp_path, solver, subcycles):
    if solver != "reference":
        for name in ("_voronoi", "_remap", "_gcl", "_rz_flux"):
            pytest.importorskip(f"movingmesh.{name}")
    row = driver.run(.1, 8, 96, .18*TCIRC, tmp_path, ic="rotating", thermal_weight=1/16,
                     solver=solver, subcycles=subcycles)
    if subcycles > 1:
        assert row["subcycled_steps"] > 0 and row["syncs"] < row["step"]
    folder = tmp_path/"n8_cap96/rs0.1"
    result = replay(folder, 0)
    with np.load(folder/"final.npz") as saved:
        norm = float(saved["mdot"])*row["time"]
    assert result["matched"] and result["steps"] == row["step"]
    assert result["probe_count"] > 0 and result["first_loss_delta"] != 0.
    assert 0. < result["R16"] <= result["R50"] <= result["R84"] < 2.
    assert result["sink"] == pytest.approx(row["mass_star"]/norm, rel=2.e-12)
    assert result["radiated"] == pytest.approx(row["radiated"]/norm, rel=2.e-12)
    assert abs(result["phase_error"]) < 1.e-12 and result["budget_error"] < 1.e-10


def test_replay_rejects_completed_fine_steps(tmp_path, monkeypatch):
    for name in ("_voronoi", "_remap", "_gcl", "_rz_flux"):
        pytest.importorskip(f"movingmesh.{name}")
    advance = driver.advance
    rejected = False
    has_sink = False

    def reject_join(*args, region, **kwargs):
        nonlocal has_sink, rejected
        result = advance(*args, region=region, **kwargs)
        if region.active is not None and result[3][0] > 0.:
            has_sink = True
        if region.incoming is not None and has_sink and not rejected:
            rejected = True
            raise FloatingPointError("Discard the fine and coarse updates")
        return result

    monkeypatch.setattr(driver, "advance", reject_join)
    row = driver.run(.1, 8, 96, .53*TCIRC, tmp_path, ic="rotating", thermal_weight=1/16,
                     solver="fast", subcycles=5)
    assert rejected and row["retries"] == 1
    rejected = has_sink = False
    folder = tmp_path/"n8_cap96/rs0.1"
    first = replay(folder, 0)
    assert rejected and first["sink"] > 0.
    last = replay(folder, 1)
    assert first["stop"] == last["start"]
    assert first["steps"]+last["steps"] == row["step"]


def test_movie_replay_uses_saved_clocks(tmp_path):
    for name in ("_voronoi", "_remap", "_gcl", "_rz_flux"):
        pytest.importorskip(f"movingmesh.{name}")
    from movingmesh.visualization.animate_rotating_flow import replay as movie_replay

    driver.run(.1, 8, 96, .55*TCIRC, tmp_path, ic="rotating", thermal_weight=1/16,
               solver="fast", subcycles=5)
    root = tmp_path/"n8_cap96"
    movie_replay((root, .1, 0))
    with np.load(root/"movies/frames/rs0.1/0128.npz") as a, np.load(root/"rs0.1/half_orbit_1.npz") as b:
        for field in ("points", "centroid", "q", "time", "solver"):
            np.testing.assert_array_equal(a[field], b[field])


def test_reference_remap_version():
    assert driver.archived_remap({})
    assert not driver.archived_remap({"solver": "fast"})
    assert not driver.archived_remap({"remap_version": 2})
