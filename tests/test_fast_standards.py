"""Source-free shock, geometry and timestep checks on the R-z sphere."""

import numpy as np
import pytest

from movingmesh import cylindrical as cyl

for name in ("_voronoi", "_remap", "_gcl", "_rz_flux"):
    pytest.importorskip(f"movingmesh.{name}")
from movingmesh.benchmarks.validate_fast_rz import END, run, sod_average  # noqa: E402


def test_sod_integral_on_irregular_rings():
    m = cyl.Mesh.rz(7, 19, zlim=(0., 3.5))
    m = m.rebuild(m.points + np.random.default_rng(9).uniform(-.04, .04, m.points.shape))
    rho = sod_average(m, END["sod"])
    # Neither wave has reached an end, so the integral remains the initial mass.
    np.testing.assert_allclose(m.volume@rho, np.pi*(1.25+.125*(3.5-1.25)), rtol=2.e-13)
    assert np.all((rho >= .125-1.e-12) & (rho <= 1.+1.e-12))


def test_sod_crosses_a_real_timestep_interface(tmp_path):
    plain, sub = [run("sod", 16, mode, tmp_path, None) for mode in ("global", "five")]
    assert sub["full_groups"] > 0 and sub["grouped"] > .5
    assert 1.25 < sub["cut_r"] < 1.25+1.75215573203*END["sod"]
    # Check that the analytic shock also straddles an active neighbor pair.
    assert plain["shock_pairs"] == 0 and sub["shock_pairs"] > 0
    assert sub["updates"] < plain["updates"]
    for row in (plain, sub):
        assert row["error"] < .04 and row["budget"] < 1.e-12 and row["min_p"] > 0.
    with np.load(tmp_path/"sod_16_global.npz") as a, np.load(tmp_path/"sod_16_five.npz") as b:
        for key in ("initial_sites", "initial_U"):
            np.testing.assert_array_equal(a[key], b[key])
    other = run("sod", 16, "jax-five", tmp_path, None)
    assert other["shock_pairs"] > 0 and other["budget"] < 1.e-12
    with np.load(tmp_path/"sod_16_five.npz") as a, np.load(tmp_path/"sod_16_jax-five.npz") as b:
        np.testing.assert_array_equal(a["clocks"], b["clocks"])
        for key in ("points", "U", "transfer"):
            np.testing.assert_allclose(a[key], b[key], rtol=1.e-9, atol=1.e-10)


def test_ct_blast_uses_one_clock_and_preserves_poloidal_symmetry(tmp_path):
    with pytest.raises(ValueError, match="single clock"):
        run("magblast", 16, "five", tmp_path, None)
    row = run("magblast", 16, "jax", tmp_path, None)
    assert row["steps"] == row["syncs"]
    assert row["compression"] > .05 and row["magnetic_ratio"] > 1.
    assert row["error"] < 1.e-12
    assert max(row["divB"], row["independent"]) < 64*np.finfo(float).eps


def test_dense_contact_pressure_balance_on_moving_clocks(tmp_path):
    row = run("contact", 16, "five", tmp_path, None)
    assert row["contact_pairs"] > 0 and row["grouped"] > .5
    assert row["pressure_error"] < 1.e-12 and row["velocity_error"] < 1.e-12
    assert row["hlle_cells"] == row["retries"] == 0 and row["heat"] == 0.
    assert row["budget"] < 1.e-12
