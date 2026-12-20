"""Reproduce the 128-cell radiative shell benchmarks from wind launch."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from movingmesh.history import read_history
from movingmesh.physics import Cooling
from movingmesh.wind import simulate


def validate(name, end, frames, since, expected, **physics):
    with TemporaryDirectory() as directory:
        path = Path(directory)/"wind.hst"
        run = simulate(n=128, cfl=.175, field_cells=1, cooling_cells=4,
                       end=end, frames=frames, history=path, **physics)
        history = read_history(path)
        steps = history[history["level"] == 0]  # Includes all fine-step losses.
        del history

    late = steps[steps["t"] > since]
    power = np.array([late[key].sum() for key in ("dE_cd", "dE_fs")])/late["dt"].sum()
    print(name, "mean contact and shock power", power)
    np.testing.assert_allclose(power, expected, rtol=.02)
    np.testing.assert_allclose(steps["dE_rad"].sum(), run["radiated"][-1], rtol=1.e-10)
    assert run["thermal_peak"].max() <= .05 and abs(run["residual"]).max() < 1.e-9
    if "k" in run:
        energy = (run["U"][:, :, 0]*run["k"]).sum(1)
        gain = run["driven"]+run["buoyant"]+run["turbulent_work"]-run["dissipated"]
        np.testing.assert_allclose(energy+run["turbulent_outward"], gain, rtol=0., atol=1.e-10)
        np.testing.assert_allclose(steps["E_turb"][-1], energy[-1])
        assert run["k"].min() >= 0 and run["driven"][-1] > 0 and run["dissipated"][-1] > 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--turbulence", action="store_true", help="Check the instability-driven shell model")
    model = {}
    uniform, inflow = [.14261, .30787], [.18368, .26665]
    if parser.parse_args().turbulence:
        model = dict(shock_fraction=.01, shell_seed=.01)
        uniform, inflow = [.17469, .29977], [.19736, .25761]
    validate("Uniform", .7, 700, .5, uniform, conductivity=1.e-5, **model)
    # Weak cooling at the initial halo temperature, strong cooling behind the shock.
    curve = Cooling(*np.loadtxt(Path(__file__).with_name("inflow.dat"), unpack=True))
    validate("Inflow", .3, 150, .2, inflow, inflow=.005, vc=.3,
             cooling=curve, conductivity=1.e-4, **model)
