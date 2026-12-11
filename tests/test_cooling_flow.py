"""The rotating atmosphere must balance physically, and only cooling removes heat."""

import numpy as np
import pytest

from movingmesh.problems import cooling_flow as flow
from movingmesh import cylindrical as cyl


def test_equilibrium_force_balance():
    R = np.array([.001, .02, .5, .95])
    z = np.array([.4, .01, -.25, .7])
    d = 1.e-6
    rho, vphi, _ = flow.atmosphere(R, z)
    for dr, dz in ((d, 0.), (0., d)):
        dp = (flow.atmosphere(R+dr, z+dz)[2]-flow.atmosphere(R-dr, z-dz)[2])/(2*d)
        gravity = -(R if dr else z)/(flow.CORE**2+R*R+z*z)
        centrifugal = vphi*vphi/R if dr else 0.
        np.testing.assert_allclose(dp/rho, gravity+centrifugal, atol=1.e-9)


def test_isochoric_loss_and_temperature_cutoff():
    grid, U = flow.initial(6, .6, .1)
    q = cyl.primitive(grid, U, flow.GAMMA)
    q[0, 4] = .5*flow.TMIN*q[0, 0]
    U = cyl.conserved(grid, q[:, [0, 1, 2, 3, 4, 6]], flow.GAMMA)
    V, loss = flow.cool(grid, U, .2, .8)
    W, _ = flow.cool(grid, V, .2, .8)
    full, _ = flow.cool(grid, U, .4, .8)
    np.testing.assert_allclose(W, full, atol=1.e-15)
    np.testing.assert_array_equal(U[:, [0, 1, 2, 3, 5]], V[:, [0, 1, 2, 3, 5]])
    np.testing.assert_allclose(loss, (U[:, 4]-V[:, 4]).sum(), rtol=2.e-14)
    assert loss > 0
    cold, _ = flow.cool(grid, U, 1.e5, .8)
    np.testing.assert_array_equal(cold[0], U[0])
    q = cyl.primitive(grid, cold, flow.GAMMA)
    np.testing.assert_allclose(q[1:, 4]/q[1:, 0], flow.TMIN, atol=1.e-15)


@pytest.mark.parametrize("bz", [0., .05])
def test_matched_rotating_flow_and_control(tmp_path, bz):
    def run(case):
        return flow.run(8, case, end=.15, bz=bz, output=tmp_path)

    # At this deliberately coarse resolution the unbalanced atmosphere drifts.
    # Compare each cooling run to its own no-cooling baseline.
    for prefix in ("", "free_"):
        control, case = run(prefix+"control"), run(prefix+"cooling")
        if not prefix:
            assert control["max_meridional"] < 1.e-13
        assert control["radiated"] == 0.
        assert case["radiated"] > 0.
        assert case["core_temperature"] < control["core_temperature"]
        assert case["core_vr"] < min(0., control["core_vr"])
        assert case["core_density"] > control["core_density"]
        for key in ("mass_error", "angular_error", "energy_error", "relative_divB"):
            assert abs(case[key]) < 1.e-13
    paths = list(tmp_path.glob("*/*/*/final.npz"))
    assert len(paths) == 4
    for path in paths:
        with np.load(path) as data:
            np.testing.assert_array_equal(data["U0"], flow.initial(8, .6, bz)[1])
            assert float(data["time"]) == .15


@pytest.mark.parametrize("criterion", ["mass", "thermal"])
def test_adaptive_magnetized_flow_with_transport(tmp_path, criterion):
    n = 10
    row = flow.run(n, "cooling", end=.26, bz=.05, criterion=criterion, output=tmp_path,
                   conductivity=1.e-5, viscosity=lambda rho, T: 1.e-5*rho, parallel_conductivity=1.e-5)
    assert row["splits"] > 0 and row["merges"] > 0
    assert row["cells"] == 2*n*n + row["splits"]-row["merges"]
    assert row["radiated"] > 0.
    for key in ("mass_error", "angular_error", "energy_error", "relative_divB"):
        assert abs(row[key]) < 1.e-13
    with np.load(tmp_path/f"{criterion}_bz0.05"/str(n)/"cooling"/"final.npz") as data:
        target = data["U0"][:, 0].mean()
        if criterion == "thermal":
            target *= flow.T0/(flow.GAMMA-1)
        assert data["target"] == target
        assert data["criterion"] == criterion
        assert len(data["q"]) == row["cells"]
        assert "<lambda>" in str(data["viscosity"])


def test_target_requires_refinement(tmp_path):
    with pytest.raises(ValueError, match="target"):
        flow.run(8, "control", target=.5, output=tmp_path)
