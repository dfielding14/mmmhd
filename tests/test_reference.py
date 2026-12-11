import numpy as np

from movingmesh.benchmarks.radial_convergence import GAMMA, reference


def test_fixed_grid_spherical_hydrostatic_balance():
    data = reference(64, power=0.0, end=0.01)
    np.testing.assert_allclose(
        data["U"] / data["volume"][:, None], np.tile([1.0, 0.0, 1.0 / (GAMMA - 1)], (64, 1)), atol=2.0e-14
    )
    assert abs(data["ambient_pr"]) < 1.0e-14


def test_fixed_grid_wind_accounts_for_radiation_and_motion():
    data = reference(128, end=0.005)
    assert 0.0 < data["retained"] < 0.05 and data["ambient_pr"] > 0.0
    np.testing.assert_allclose(
        data["retained"] + sum(data["radiated"] - data["heating"]), 0.05, rtol=0.0, atol=2.0e-14
    )
