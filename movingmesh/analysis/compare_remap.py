"""Paired 2D MHD wind replays. Change only the order of the overlap integration."""

import argparse
import csv
from pathlib import Path
from unittest.mock import patch

import numpy as np

from movingmesh.analysis.compare_feedback import compare_pair
from movingmesh.analysis.compare_superbubble import LABELS
from movingmesh import mhd
from movingmesh import superbubble as wind
from movingmesh.adapt import remap
from movingmesh.visualization.plotting import db, save

BASE = Path("output/mhd_validation/ism48")
ROOT = Path("output/remap_comparison")


def replay(scheme, order, sync=False):
    output = ROOT / f"order{order}"
    output.mkdir(parents=True, exist_ok=True)
    accept = mhd.accept_remap
    events = []

    def record(field, U, proposal):
        new, state, *counts = accept(field, U, proposal)
        if new is not field:
            other = remap(field.mesh, new.mesh, U, order=3 - order)
            for A in (state, other):
                np.testing.assert_allclose(A.sum(0), U.sum(0), atol=1.0e-13, rtol=0.0)

            def kinetic(u):
                return 0.5 * ((u[:, 1:4] ** 2).sum(1) / u[:, 0]).sum()

            K = kinetic(U)
            a, b = (state, other) if order == 1 else (other, state)
            events.append(dict(kind=kind, source=len(counts) == 1, dK1=kinetic(a) - K, dK2=kinetic(b) - K))
        return new, state, *counts

    with patch.object(mhd, "accept_remap", record):
        for kind in ("synchronized",) if sync else ("driven", "control"):
            wind.run(
                scheme,
                n=48,
                ism=BASE / "initial.npz",
                output=output,
                control=kind != "driven",
                match_clock=sync,
                source_mesh="insert",
                remap_order=order,
                conductivity=1.0e-4,
                viscosity=1.0e-4,
            )
            if order == 1 and not sync:
                suffix = Path("insert") / scheme / kind / "final.npz"
                with np.load(BASE / suffix) as old, np.load(output / suffix) as new:
                    for key in old.files:
                        np.testing.assert_array_equal(new[key], old[key])
    name = "synchronized" if sync else "events"
    with (output / f"{scheme}_{name}.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=("kind", "source", "dK1", "dK2"))
        writer.writeheader()
        writer.writerows(events)


def collect(sync=False):
    control = "synchronized" if sync else "control"
    with np.load(BASE / "initial.npz") as data:
        digest = wind.initial_id(*wind.ism_state(data))
    rows = []
    for scheme in wind.SCHEMES:
        for order in (1, 2):
            root = ROOT / f"order{order}"
            run_dir = root / "insert"
            result, _ = compare_pair(run_dir, run_dir, scheme, wind.T_STAR, digest, control)
            dk = np.zeros(2)
            db = peak = 0.0
            for kind, sign in (("driven", 1.0), (control, -1.0)):
                name = "synchronized" if kind == "synchronized" else "events"
                changes = np.genfromtxt(
                    root / f"{scheme}_{name}.csv",
                    delimiter=",",
                    names=True,
                    dtype=None,
                    encoding="utf-8",
                    ndmin=1,
                )
                run = root / "insert" / scheme / kind
                with np.load(run / "final.npz") as state:
                    assert state["remap_order"] == order
                h = np.genfromtxt(run / "history.csv", delimiter=",", names=True)
                peak = max(peak, h["divB_relative"].max())
                part = changes[changes["kind"] == kind]
                sums = np.array([part[key].sum() for key in ("dK1", "dK2")])
                np.testing.assert_allclose(
                    sums[order - 1], h["insert_dK"][-1] + h["adapt_dK"][-1], atol=1.0e-14, rtol=0.0
                )
                dk += sign * sums
                db += sign * (h["insert_dB"][-1] + h["adapt_dB"][-1])
            Ein = result["injected"]
            rows.append(
                dict(
                    scheme=scheme,
                    order=order,
                    retention=result["retention"],
                    ambient_pr=result["ambient_pr"],
                    updates=result["updates"],
                    ambient_pr_R04=result["ambient_pr_R04"],
                    ambient_delta_K=result["ambient_delta_K"],
                    delta_cooling=result["delta_cooling"],
                    delta_heating=result["delta_heating"],
                    actual_dK=dk[order - 1] / Ein,
                    actual_dB=db / Ein,
                    same_mesh_dK1=dk[0] / Ein,
                    same_mesh_dK2=dk[1] / Ein,
                    peak_relative_divB=peak,
                    residual=result["max_abs_residual"],
                )
            )
    output = ROOT / "synchronized" if sync else ROOT
    output.mkdir(exist_ok=True)
    with (output / "summary.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return rows, output


def draw(rows, output):
    fig, axes = db.subplots(2, 2, figsize=(10.8, 6.5), layout="constrained")
    y = np.arange(len(LABELS))
    panels = [
        ("Kinetic energy lost  (% of input)", "same_mesh_dK", -100.0, ".2f"),
        ("Energy retained  (% of input)", "retention", 100.0, ".1f"),
        ("Signed ambient radial momentum", "ambient_pr", 1.0, ".4f"),
        ("Wind cell updates  (millions)", "updates", 1.0e-6, ".2f"),
    ]
    green, _, purple = db.colors("dark2", 3)
    for ax, (quantity, key, factor, fmt) in zip(axes.flat, panels):
        for order, offset, label, color in [
            (1, -0.17, "Piecewise constant", purple),
            (2, 0.17, "Limited linear", green),
        ]:
            if key == "same_mesh_dK":
                values = [factor * row[key + str(order)] for row in rows if row["order"] == 1]
            else:
                values = [factor * row[key] for row in rows if row["order"] == order]
            bars = ax.barh(y + offset, values, height=0.27, label=label, color=color)
            for bar, v in zip(bars, values):
                ax.annotate(
                    format(v, fmt),
                    (max(v, 0), bar.get_y() + 0.135),
                    xytext=(4, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=8.5,
                    color=color,
                )
        left, right = ax.get_xlim()
        ax.set_xlim(left if ax.dataLim.xmin < 0 else 0, right * 1.14)
        ax.set_yticks(y, LABELS, fontsize=9)
        ax.invert_yaxis()
        ax.set(xlabel=quantity, ylabel="Refinement criterion")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", frameon=False, ncol=2)
    clock = "synchronized" if output.name == "synchronized" else "independent"
    fig.supxlabel(
        f"Upper left holds states and meshes fixed at each remap. Wind and control use {clock} timesteps.",
        fontsize=9,
    )
    save(fig, output / "remap")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", choices=wind.SCHEMES, nargs="+")
    parser.add_argument("--sync-controls", action="store_true")
    args = parser.parse_args()
    if args.run:
        for scheme in args.run:
            for order in (1, 2):
                replay(scheme, order, args.sync_controls)
    else:
        draw(*collect(args.sync_controls))
