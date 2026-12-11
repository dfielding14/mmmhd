"""Audit matched superbubble runs and plot the effect of source refinement."""

import csv
from pathlib import Path

import cmasher as cmr
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.colors import LogNorm
from matplotlib.patches import Circle
from matplotlib.ticker import ScalarFormatter

from movingmesh.analysis.compare_feedback import response
from movingmesh.analysis.compare_superbubble import LABELS, load
from movingmesh.adapt import measure
from movingmesh.mesh import build
from movingmesh.radial import Shells
from movingmesh.superbubble import (
    RADIUS,
    SCHEMES,
    SOURCE_MESHES,
    initial,
    initial_id,
    ism_state,
    weights,
)
from movingmesh.visualization.plotting import db, map_label, save

ROOT = Path("output/injection")
CASES = ("ism96", "radial4096", "radial8192")
POLICIES = ("Original", "Protect only", "Protect + insert")
COLORS = db.colors("dark2", 3)


def temperature(s):
    return (s["gamma"] - 1) * measure(s["U"], "thermal") / s["U"][:, 0]


def radial_kinetic(s):
    """Ambient kinetic energy in radial motion and its outward component at r < 0.3."""
    x, U = s["centroid"], s["U"]
    if x.shape[1] == 2:
        x = x % 1 - .5
    r = np.linalg.norm(x, axis=1)
    select = (r > 0) & (r < .3)
    vr = (U[select, 1:1+x.shape[1]] * x[select]).sum(axis=1) / (U[select, 0] * r[select])
    kr = .5 * (U[select, 0] - s["tag"][select]) * vr**2
    return np.array([kr.sum(), kr[vr > 0].sum()])


def collect(root, case):
    folder = root / case
    radial = case.startswith("radial")
    if radial:
        n = int(case.removeprefix("radial"))
        digest = initial_id(*initial(n, radial=True))
    else:
        with np.load(folder / "initial.npz") as data:
            n = int(data["n"])
            digest = initial_id(*ism_state(data))
    rows, snapshots = {}, {}
    for scheme in SCHEMES:
        for policy in SOURCE_MESHES:
            path = folder if policy == "standard" else folder / policy
            h, wind = load(path, scheme, "driven")
            c, base = load(path, scheme, "control")
            if not rows:
                ref = wind
            for key in ("n", "gamma", "time", "cavity", "contrast", "radius", "wind_T",
                        "cooling", "ambient_time", "m0", "e0", "T_star", "f_crit",
                        "conductivity", "viscosity"):
                assert wind[key] == base[key] == ref[key], key
            assert wind["power"] == ref["power"] and wind["n"] == n
            assert wind["initial_id"] == base["initial_id"] == digest
            assert wind["source_mesh"] == base["source_mesh"] == policy
            for hist, snap, kind in ((h, wind, "driven"), (c, base, "control")):
                assert np.all(np.diff(hist["inserted"]) >= 0)
                assert (snap["inserted"] > 0) == (policy == "insert")
                assert hist["inserted"][-1] == snap["inserted"]
                assert np.all(np.diff(hist["heating"]) >= 0)
                np.testing.assert_allclose(response(snap, .3),
                    [hist[k][-1] for k in ("ambient_pr", "ambient_pout", "ambient_kinetic")], atol=1e-13)
                if (not radial and policy == "standard" and "mhd_U" not in wind
                        and wind["conductivity"] == wind["viscosity"] == 0.):
                    old, _ = load(Path("output/superbubble_ism96_work"), scheme, kind)
                    for key in old.dtype.names:
                        if key not in ("wall_s", "cpu_s"):
                            np.testing.assert_array_equal(hist[key], old[key])
            mesh = Shells(wind["points"], wind["box"]) if radial else build(wind["points"])
            np.testing.assert_allclose(mesh.volume, wind["volume"], rtol=1e-11, atol=0)
            w = weights(mesh)
            np.testing.assert_allclose(1/(w @ w), h["source_neff"][-1])
            T = temperature(wind)
            assert T.min() > 0 and np.all(c["source_neff"] == 0) and np.all(c["tag"] == 0)
            r = mesh.centroid[:, 0] if radial else np.linalg.norm(mesh.centroid % 1 - .5, axis=1)
            if radial:
                # The outer boundary and the momentum aperture must enclose the entire disturbance.
                far = r > .3
                np.testing.assert_allclose(wind["U"][far]/mesh.volume[far, None],
                    np.tile([1., 0., 1./(wind["gamma"]-1)], (far.sum(), 1)), atol=1e-7, rtol=0)
            t = h["time"]

            def delta(key):
                return h[key] - np.interp(t, c["time"], c[key])

            net = delta("radiated") - delta("heating")
            retained = delta("energy")
            np.testing.assert_allclose(retained + net, h["injected"], rtol=0, atol=1e-12)
            ein = h["injected"][-1]
            inside = delta("source_net_loss")[-1]
            radial_K, outward_K = radial_kinetic(wind) - radial_kinetic(base)
            row = dict(case=case, n=n, scheme=scheme, source_mesh=policy, time=t[-1],
                       conductivity=wind["conductivity"], viscosity=wind["viscosity"],
                       injected=ein, retention=retained[-1]/ein, ambient_pr=delta("ambient_pr")[-1],
                       ambient_pout=delta("ambient_pout")[-1], ambient_delta_K=delta("ambient_kinetic")[-1],
                       ambient_delta_radial_K=radial_K, ambient_delta_outward_K=outward_K,
                       ambient_pr_R04=(response(wind, .4)-response(base, .4))[0],
                       net_loss_inside=inside/ein, net_loss_outside=(net[-1]-inside)/ein,
                       delta_radiated=delta("radiated")[-1], delta_heating=delta("heating")[-1],
                       source_neff_initial=h["source_neff"][0], source_neff_final=h["source_neff"][-1],
                       source_neff_mean=h["source_neff"][:-1] @ np.diff(t) / t[-1],
                       mean_ejecta_fraction=h["tagged_input"][-1]/ein,
                       hot_cells_outside=int(np.sum((T > 10) & (r > RADIUS))),
                       density_peak_radius=r[np.argmax(wind["U"][:, 0]/mesh.volume)] if radial else "",
                       **{k: int(h[k][-1]) for k in ("cells", "step", "inserted", "splits", "merges",
                                                      "retries", "updates")},
                       wall_s=h["wall_s"][-1], cpu_s=h["cpu_s"][-1],
                       max_residual=max(abs(h["residual"]).max(), abs(c["residual"]).max()))
            original = rows.get((scheme, "standard"), row)
            row.update(retention_change_pp=100*(row["retention"]-original["retention"]),
                       momentum_change_pct=100*(row["ambient_pr"]/original["ambient_pr"]-1),
                       updates_ratio=row["updates"]/original["updates"],
                       wall_ratio=row["wall_s"]/original["wall_s"])
            rows[scheme, policy] = row
            snapshots[scheme, policy] = wind
    return rows, snapshots


def comparison(root, results):
    fig, axes = db.subplots(2, 3, figsize=(13.2, 6.9), sharey=True, layout="constrained")
    metrics = (("retention", 100, "Energy retained (%)"), ("ambient_pr", 1, r"Ambient $\Delta p_r$"),
               ("updates", 1e-6, "Cell updates (millions, log scale)"))
    for i, case in enumerate(("ism96", "radial8192")):
        for ax, (key, scale, title) in zip(axes[i], metrics):
            for j, scheme in enumerate(SCHEMES):
                values = [results[case][scheme, mode][key]*scale for mode in SOURCE_MESHES]
                ax.plot([values[0], values[-1]], [j, j], lw=2, color="#cad2d9", zorder=1)
                if key == "updates":
                    ax.annotate(f"{values[-1]/values[0]:.2f}×", (np.sqrt(values[0]*values[-1]), j),
                                xytext=(0, 6), textcoords="offset points", ha="center", va="bottom",
                                fontsize=9, color="#334d62")
                for x, name, color, marker, size in zip(values, POLICIES, COLORS, ("o", "|", "o"), (9, 12, 5)):
                    ax.plot(x, j, marker=marker, color=color, mfc="white" if size == 9 else color,
                            ms=size, mew=1.8, ls="none", label=name if j == 0 else None)
            ax.set_yticks(range(4), LABELS)
            ax.set_ylim(3.55, -.55)
            ax.margins(x=.10)
            if key == "updates":
                ax.set_xscale("log")
                ax.set_xticks([2, 5, 10, 20] if not i else [50, 100, 200, 500, 1000])
                ax.xaxis.set_major_formatter(ScalarFormatter())
                ax.minorticks_off()
            ax.set_xlabel(title)
        axes[i, 0].set_ylabel(("Multiphase ISM, $96^2$", "Uniform gas, 8,192 shells")[i])
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=3, frameon=False)
    fig.supxlabel(r"At $t=0.05$, momentum uses $r<0.3$. Cost ratios compare insertion with the original run.", fontsize=9)
    save(fig, root / "comparison")


def maps(root, data):
    fig, axes = db.subplots(2, 4, figsize=(13.5, 7), layout="constrained")
    for i, policy in enumerate(("standard", "insert")):
        for ax, scheme, label in zip(axes[i], SCHEMES, LABELS):
            wind = data[scheme, policy]
            grid = build(wind["points"])
            cells = PolyCollection(grid.polygons, array=temperature(wind), cmap=cmr.ember,
                                   norm=LogNorm(.25, 1000), edgecolors="#92a7b866", linewidth=.27)
            ax.add_collection(cells)
            ax.add_patch(Circle((.5, .5), RADIUS, fill=False, ls="--", ec="#06384c", lw=1.35))
            ax.set(aspect="equal", xticks=[], yticks=[], xlim=(.3, .7), ylim=(.3, .7))
            db.naked(ax, fill_canvas=False)
            map_label(ax, f"{label}\n{POLICIES[2*i]}")
    db.shared_colorbar([ax.collections[0] for ax in axes.flat], label=r"Temperature at $t=0.05$")
    save(fig, root / "temperature")


def profiles(root, data):
    fig, axes = db.subplots(2, 4, figsize=(13.3, 6.2), sharex="row", sharey="row", layout="constrained")
    for j, (scheme, label) in enumerate(zip(SCHEMES, LABELS)):
        for i in (0, 2):
            wind = data[scheme, SOURCE_MESHES[i]]
            mesh = Shells(wind["points"], wind["box"])
            p = wind["U"][:, 1] * (1 - wind["tag"]/wind["U"][:, 0])
            style = dict(color=COLORS[i], ls="--" if i == 2 else "-", lw=1.65)
            axes[0, j].stairs(temperature(wind), mesh.edges, baseline=None, label=POLICIES[i], **style)
            axes[1, j].plot(mesh.edges, np.r_[0., np.cumsum(p)], **style)
        db.context(axes[0, j], label, loc="lower left")
        axes[0, j].set_xlabel("Radius")
        axes[1, j].set_xlabel("Radius near shell")
    for ax in axes[0]:
        ax.set_xlim(0, .235)
        db.reference_band(ax, 0, RADIUS, axis="x", color="#e3ebef", alpha=1, zorder=-1)
    for ax in axes[1]:
        ax.set_xlim(.175, .235)
        ax.set_xticks([.18, .20, .22])
    axes[0, 0].set_yscale("log")
    axes[0, 0].set_ylabel("Temperature")
    axes[1, 0].set_ylabel(r"Ambient $p_r(<r)$")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=2, frameon=False)
    fig.supxlabel(f"{int(wind['n']):,} initial shells at t = {float(wind['time']):g}     ·     Shading marks the wind source", fontsize=10)
    save(fig, root / "radial_profiles")


def main():
    results = {}
    for case in CASES:
        results[case], data = collect(ROOT, case)
        if case == "ism96":
            maps(ROOT, data)
        else:
            profiles(ROOT if case == "radial8192" else ROOT / case, data)
    rows = [row for group in results.values() for row in group.values()]
    with (ROOT / "results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    comparison(ROOT, results)


if __name__ == "__main__":
    main()
