"""Restart at 3 t_circ and withhold only splits at r>85 for four orbits.

A causal probe of the inward pulse in the fast-inflow run. This overlay is
never used for a production simulation. Use PYTHONPATH=. from the project root.
"""
import argparse
from unittest.mock import patch

import numpy as np

from movingmesh.problems import rotating_flow as driver
from movingmesh.analysis.compare_rotating_flow import check
from movingmesh.analysis.flow_interface import case_folder
from movingmesh.analysis.flow_waves import ROOT, shell_series, write_table
from movingmesh.cgm import Flow, TCIRC
from movingmesh.cylmesh import Mesh, SPHERE
from movingmesh.visualization.plotting import db, save

SOURCE = case_folder(ROOT, "original", 10.)
PATH = ROOT/"tests/outer_no_split"
OUT = ROOT/"diagnostics"


def run():
    original_score = driver.refinement_score

    def capped(gas, r, targets, weight, thermal_radius=1.):
        score = original_score(gas, r, targets, weight, thermal_radius)
        # Split only when score > 2. A score of 2 is still ineligible for
        # any merge with positive mass. Leave the Riemann boundary alone.
        return np.where(r > 85., np.minimum(score, 2.), score)

    with patch.object(driver, "refinement_score", capped):
        driver.run(10., 128, 1536, end=7*TCIRC, output=PATH, frames=True,
                   restart=SOURCE/"half_orbit_6.npz")


def measure():
    trial = case_folder(ROOT, "tests/outer_no_split", 10.)
    _, h, _, errors = check(trial)
    print("Maximum conservation errors", errors)
    expected = np.genfromtxt(SOURCE/"history.csv", names=True, delimiter=",")
    np.testing.assert_array_equal(h[:385], expected[:385])
    with np.load(SOURCE/"half_orbit_6.npz") as a, np.load(trial/"half_orbit_6.npz") as b:
        for k in ("U", "points", "time"):
            np.testing.assert_array_equal(a[k], b[k])
    flow = Flow(10.)
    fig, axes = db.subplots(2, 2, sharex=True, layout="constrained", figsize=(8.8, 5.7))
    rows, timeseries = [], []
    for case, label, color in ((SOURCE, "Normal splits", "C0"), (trial, "No splits above 85", "C1")):
        mesh_rows = []
        for path in driver.checkpoints(case)[4:15]:
            with np.load(path) as z:
                m = Mesh.sphere(z["points"], 100., int(z["segments"]))
                score = driver.cell_scores(flow, m.center, z["U"], 128, 1536, 0.)
                time = float(z["time"])/TCIRC
            wall = np.zeros(len(m.points), bool)
            wall[m.i[m.kind == SPHERE]] = True
            near = np.unique(np.where(wall[m.i], m.j, m.i)[wall[m.i] != wall[m.j]])
            mesh_rows.append(dict(case=label, time=time, next_score=np.median(score[near]),
                                  next_radius=np.median(np.linalg.norm(m.points[near], axis=1)),
                                  wall_score=np.median(score[wall]), wall_h=np.median(m.h[wall])))
        rows.extend(mesh_rows)
        for ax, key in zip(axes[0], ("next_score", "next_radius")):
            ax.plot([v["time"] for v in mesh_rows], [v[key] for v in mesh_rows],
                    color=color, marker="o", ms=3, label=label)
        data = shell_series(case, np.array([80., 90.]), stride=2, limit=897)
        t = data["time"]/TCIRC
        log = np.genfromtxt(case/"history.csv", names=True, delimiter=",")[:897]
        half = .5*(log["time"][1:]+log["time"][:-1])/TCIRC
        net = -np.diff(log["mass_out"])/np.diff(log["time"])/flow.mdot
        axes[1, 0].plot(t, data["minus"][:, 0], color=color, label=label)
        axes[1, 1].plot(half, net, color=color)
        timeseries.extend(dict(case=label, time=a, A80=b, A90=c, inflow=d) for a, (b, c), d in
                          zip(t, data["minus"], np.interp(t, half, net)))
        print(label, "peak at r=80", data["minus"][:, 0].max(), "time", t[data["minus"][:, 0].argmax()],
              "boundary range", net.min(), net.max())
    axes[0, 0].axhline(2., color=".5", lw=.9, ls=":")
    axes[0, 0].set_ylabel(r"Inner neighbor $m/m_t$")
    axes[0, 1].set_ylabel(r"Inner neighbor $r/R_{\rm circ}$")
    axes[1, 0].set_ylabel(r"Mean $A_-(80)/v_c$")
    axes[1, 1].set_ylabel(r"Boundary $\dot M_{\rm in}/\dot M_0$")
    axes[1, 0].legend(loc="upper left", fontsize=8)
    for ax in axes.ravel():
        ax.set_xlim(2., 7.)
        ax.axvline(3., lw=.8, ls=":", color=".45")
    for ax in axes[1]:
        ax.set_xlabel(r"$t/t_{\rm circ}$")
    write_table(OUT/"outer_mesh.csv", rows)
    write_table(OUT/"outer_control_series.csv", timeseries)
    save(fig, OUT/"outer_control")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    if parser.parse_args().run:
        run()
    with db.style_context(font="helvetica"):
        measure()

