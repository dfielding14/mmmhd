"""Compare the matched 96² and 192² ISM runs, including both hybrid target sweeps."""

import csv
from pathlib import Path

import numpy as np

from movingmesh.analysis.compare_superbubble import COLORS, LABELS, load
from movingmesh.superbubble import (
    SCHEMES,
    T_STAR,
    ambient_response,
    initial_id,
    ism_state,
)
from movingmesh.visualization.plotting import db, save

ROOTS = {96: Path("output/superbubble_ism96_work"), 192: Path("output/superbubble_ism192")}
OUTPUT = Path("output/ism_resolution")
TARGETS = (5., T_STAR, 20.)


def response(snapshot, radius):
    U = np.column_stack((snapshot["U"], snapshot["tag"]))
    return np.array(ambient_response(snapshot["centroid"], U, radius))


def pair(root, scheme, target, initial_id):
    folder = root if target == T_STAR else root / f"T{target:g}"
    # Without injection f=0, so every tracer threshold has the same mass-only control.
    control_dir = folder
    if scheme == "tracer" and not (control_dir / scheme / "control" / "final.npz").is_file():
        control_dir = root
    return compare_pair(folder, control_dir, scheme, target, initial_id)


def compare_pair(folder, control_dir, scheme, target, initial_id, control_kind="control"):
    h, wind = load(folder, scheme, "driven")
    c, base = load(control_dir, scheme, control_kind)
    if control_kind == "synchronized":
        ids = np.searchsorted(c["time"], h["time"])
        np.testing.assert_array_equal(h["time"], c["time"][ids])
        for key in ("splits", "merges", "inserted"):
            events = np.flatnonzero(np.diff(c[key])) + 1
            assert np.isin(events, ids[::5]).all()
    assert wind["initial_id"] == base["initial_id"] == initial_id
    assert wind["T_star"] == target and (scheme == "tracer" or base["T_star"] == target)
    assert wind.get("source_mesh", "standard") == base.get("source_mesh", "standard")
    for key in ("n", "gamma", "time", "radius", "cavity", "wind_T", "cooling", "ambient_time",
                "m0", "e0", "f_crit", "conductivity", "viscosity", "parallel_conductivity", "remap_order",
                "initial_cells", "target_scale"):
        assert wind[key] == base[key], key
    assert np.all(c["pressure_work"] == 0.) and np.all(base["tag"] == 0.)
    for hist, snapshot in ((h, wind), (c, base)):
        assert np.all(np.diff(hist["heating"]) >= 0.)
        assert hist["pressure_work"][-1] == snapshot["pressure_work"]
        np.testing.assert_allclose(response(snapshot, .3),
                                   [hist[k][-1] for k in ("ambient_pr", "ambient_pout", "ambient_kinetic")],
                                   rtol=0, atol=1e-13)
    t = h["time"]

    def delta(key):
        return h[key] - np.interp(t, c["time"], c[key])

    retained = delta("energy")
    magnetic = delta("magnetic")[-1] if "mhd_U" in wind else 0.
    np.testing.assert_allclose(retained + delta("radiated") - delta("heating"),
                               h["injected"], rtol=0, atol=1e-12)
    injected = h["injected"][-1]
    pr, pout, kinetic = delta("ambient_pr"), delta("ambient_pout"), delta("ambient_kinetic")
    row = dict(n=int(wind["n"]), scheme=scheme,
               conductivity=wind["conductivity"], viscosity=wind["viscosity"],
               T_star=target if scheme in ("hybrid", "tracer") else "",
               time=t[-1], injected=injected, retention=retained[-1]/injected,
               ambient_pr=pr[-1], ambient_pout=pout[-1],
               ambient_pr_R04=(response(wind, .4)-response(base, .4))[0],
               wind_pr=h["ambient_pr"][-1], control_pr=c["ambient_pr"][-1],
               pressure_work=h["pressure_work"][-1], work_fraction=h["pressure_work"][-1]/injected,
               ambient_delta_K=kinetic[-1], ambient_K_fraction=kinetic[-1]/injected,
               total_delta_K=retained[-1]-delta("thermal")[-1]-magnetic,
               delta_thermal=delta("thermal")[-1], delta_cooling=delta("radiated")[-1],
               delta_heating=delta("heating")[-1], steps=int(h["step"][-1]),
               updates=int(h["updates"][-1]), cells=int(h["cells"][-1]),
               wall_s=h["wall_s"][-1], cpu_s=h["cpu_s"][-1], control_wall_s=c["wall_s"][-1],
               max_abs_residual=max(abs(h["residual"]).max(), abs(c["residual"]).max()))
    if "mhd_U" in wind:
        row["delta_magnetic"] = magnetic
    if (row["n"] == 96 and target == T_STAR and "mhd_U" not in wind
            and wind["conductivity"] == wind["viscosity"] == 0.):
        original = Path("output/superbubble_ism96")
        for kind, hist in (("driven", h), ("control", c)):
            old, _ = load(original, scheme, kind)
            for key in old.dtype.names:
                if key not in ("wall_s", "cpu_s"):
                    np.testing.assert_array_equal(old[key], hist[key])
            if kind == "driven":
                row["original_wall_s"] = old["wall_s"][-1]
    return row, (t, pr, h["pressure_work"], kinetic, retained)


def collect():
    results = {}
    histories = {}
    for n, root in ROOTS.items():
        with np.load(root / "initial.npz") as init:
            assert init["n"] == n
            digest = initial_id(*ism_state(init))
        for scheme in SCHEMES:
            for target in TARGETS if scheme in ("hybrid", "tracer") else (T_STAR,):
                row, history = pair(root, scheme, target, digest)
                assert row["n"] == n
                results[n, scheme, target] = row
                if target == T_STAR:
                    histories[n, scheme] = history
                row["updates_vs_mass"] = row["updates"] / results[n, "mass", T_STAR]["updates"]
                row["updates_vs_96"] = row["updates"] / results[96, scheme, target]["updates"]
                row["wall_vs_96"] = row["wall_s"] / results[96, scheme, target]["wall_s"]
    for key in ("time", "injected", "conductivity", "viscosity"):
        assert len({r[key] for r in results.values()}) == 1, key
    return results, histories


def plot(results, histories):
    time_fig, time_axes = db.subplots(2, 4, figsize=(14, 6.4), sharex=True, sharey="col", layout="constrained")
    sweep_fig, sweep_axes = db.subplots(2, 4, figsize=(14, 6.4), sharex=True, sharey="col", layout="constrained")
    time_titles = (r"Ambient $\Delta p_r$  ($r<0.3$)", r"Pressure work $W$",
                   r"Ambient kinetic gain $\Delta K$", r"Retained energy $\Delta E$")
    sweep_titles = ("Ambient radial momentum", "Work / input (%)", "Energy retained (%)", "Cell updates / mass run")
    for i, n in enumerate(ROOTS):
        for scheme, label, color in zip(SCHEMES, LABELS, COLORS):
            time, *curves = histories[n, scheme]
            style = dict(color=color, label=label, lw=1.9)
            ls = {"mass": "-", "thermal": "-", "hybrid": "--", "tracer": "-."}[scheme]
            for ax, y in zip(time_axes[i], curves):
                ax.plot(time, y, ls=ls, **style)
            for ax, key in zip(sweep_axes[i], ("ambient_pr", "work_fraction", "retention", "updates_vs_mass")):
                scale = 100 if key in ("work_fraction", "retention") else 1
                if scheme in ("hybrid", "tracer"):
                    y = [results[n, scheme, target][key] * scale for target in TARGETS]
                    ax.plot(TARGETS, y, marker="o" if scheme == "hybrid" else "s", ms=5, **style)
                else:
                    ax.axhline(results[n, scheme, T_STAR][key] * scale, ls="--", **style)
    for ax in sweep_axes.flat:
        ax.set_xscale("log", base=2)
        ax.set_xticks(TARGETS, ["5", "10", "20"])
        ax.set_xlim(4.5, 22.)
    for ax in time_axes.flat:
        ax.set_xlim(0, time[-1])
    for fig, axes, name, titles, xlabel in (
            (time_fig, time_axes, "coupling", time_titles, "Time"),
            (sweep_fig, sweep_axes, "targets", sweep_titles, r"Hybrid crossover $T_\star$")):
        for row, n in zip(axes, ROOTS):
            for ax, text in zip(row, titles):
                ax.set_ylabel(text)
            db.context(row[0], rf"${n}^2$", loc="upper left")
        for ax in axes[-1]:
            ax.set_xlabel(xlabel)
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=4, frameon=False)
        save(fig, OUTPUT / name)


if __name__ == "__main__":
    results, histories = collect()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=next(iter(results.values())).keys())
        writer.writeheader()
        writer.writerows(results.values())
    plot(results, histories)
