"""Compare disk motion after a matched switch of mesh adaptation at 15.5 orbits."""

import csv

import numpy as np

from movingmesh.analysis.flow_interface import LABEL
from movingmesh.analysis.flow_waves import ROOT, write_table
from movingmesh.visualization.plotting import db, save

OUT = ROOT/"diagnostics"


def compare():
    names = ["original", "rotating", "mix0625", "mix25"]
    fig, axes = db.subplots(2, 2, layout="constrained", figsize=(8.9, 5.6), sharex=True, sharey="col")
    rows = []
    for k, name in enumerate(names):
        for j, (prefix, label) in enumerate((("phase", "Normal adaptation"),
                                            ("no_adapt", "Splits and merges off"))):
            filename = f"{prefix}_{name}_rs0.1_31.csv"
            with (OUT/filename).open(newline="") as stream:
                phase = next(csv.DictReader(stream))
            track = np.genfromtxt(OUT/("columns_"+filename), delimiter=",", names=True)
            assert phase["matched"] == ("True" if j == 0 else "False")
            assert len(track) == 33 and track["orbit"][-1] == 16.
            np.testing.assert_allclose(track["orbit"], 15.5+np.arange(33)/64, atol=.002)
            if j == 0:
                start = track[0]
            else:
                np.testing.assert_equal(track[0], start)
            for i, key in enumerate(("cold_z_rms", "cold_vz2_over_T")):
                axes[j, i].plot(track["orbit"], track[key], color=f"C{k}", label=LABEL[name])
            # Last quarter orbit for the disk. The replay luminosity is
            # measured over the whole half orbit in both branches.
            row = dict(run=name, mode=prefix, disk_radiated=float(phase["disk_radiated"]),
                       sink=float(phase["sink"]), steps=int(phase["steps"]))
            for key in ("cold_z_rms", "cold_vz2_over_T", "cold_surface_density", "cold_T", "P_hot",
                        "stress_hot", "n_cold", "h_hot", "h_cold", "direct", "coverage"):
                row[key] = np.median(track[key][16:])
            rows.append(row)
    write_table(OUT/"vertical_response.csv", rows)
    for i, ax in enumerate(axes[1]):
        ax.set_xlabel(r"$t/t_{\rm circ}$")
        ax.set(xlim=(15.5, 16.), ylim=(0., 1.2*ax.get_ylim()[1]))
    for j, label in enumerate(("Normal adaptation", "Splits and merges off")):
        axes[j, 0].set_ylabel(r"Cold $z_{\rm rms}/R_{\rm circ}$")
        axes[j, 1].set_ylabel(r"Cold $\int \rho v_z^2\,dV/\int P\,dV$")
        db.context(axes[j, 0], label, loc="upper right")
    axes[0, 1].legend(loc="upper right", ncol=2, fontsize=8, columnspacing=.8)
    save(fig, OUT/"vertical_response")


if __name__ == "__main__":
    with db.style_context(font="helvetica"):
        compare()
