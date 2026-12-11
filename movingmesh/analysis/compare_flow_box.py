"""Close the budgets and compare the matched full-box rotating-flow experiments.

Rates use the imposed spherical normalization. The measured boundary inflow
appears separately because an outgoing wave can temporarily change its sign.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid

from movingmesh.analysis.compare_rotating_flow import check
from movingmesh.analysis.flow_interface import LABEL, case_folder
from movingmesh.analysis.flow_waves import ROOT, write_table
from movingmesh.cgm import TCIRC
from movingmesh.visualization.plotting import db, save


def averages(h, rates, first, last):
    """Align the integration limits to the saved half-orbit states."""
    i, j = np.searchsorted(h["time"], np.array([first, last])*TCIRC)
    a, b = h[i], h[j]
    dt = b["time"]-a["time"]
    mdot = float(rates["mdot"])
    m0, j0 = dt*mdot, 2/3*dt*mdot

    def change(key):
        return b[key]-a[key]

    def integrated(key):
        return trapezoid(h[key][i:j+1], x=h["time"][i:j+1])

    dm, dj = rates["enclosed"][j]-rates["enclosed"][i]
    assert np.isfinite(dm+dj)
    # A second, independently measured r=2 flux uses the exact clipped
    # contents plus the removed material. No reference boundary rate enters.
    required = (dm+change("mass_star"))/m0
    required_j = (dj+change("angular_star"))/j0
    bins = rates["formed_R"][j]-rates["formed_R"][i]
    cdf = np.r_[0., np.cumsum(bins)]
    r16, r50, r84 = np.exp(np.interp([.16, .5, .84], cdf/cdf[-1], np.log(rates["R_edges"])))
    gross = integrated("inward_r2")
    return dict(first=first, last=last, actual_t0=a["time"]/TCIRC, actual_t1=b["time"]/TCIRC,
                boundary=-change("mass_out")/m0, boundary_j=-change("angular_out")/j0,
                r2_net=integrated("net_r2")/m0, r2_budget=required, r2_gross=gross/m0,
                r2_cold=integrated("cold_r2")/gross, r2_spin=integrated("angular_r2")/j0,
                r2_spin_budget=required_j, sink=change("mass_star")/m0,
                sink_spin=change("angular_star")/j0,
                mean_jstar=change("angular_star")/change("mass_star"),
                mass_growth=dm/m0, spin_growth=dj/j0, R16=r16, R50=r50, R84=r84,
                cold_disk=integrated("cold_mass")/m0/TCIRC, losses=change("radiated")/m0,
                hydro_shared=change("shared_heat")/change("radiated"),
                remap_shared=change("remap")/change("radiated"),
                predictor=change("predictor_heat")/change("radiated"),
                deferred=int(change("deferred")), hlle=change("hlle_cells")/change("updates"),
                updates=int(change("updates")), steps=int(change("step")), wall_s=change("seconds"),
                cells=change("updates")/change("step"), retries=int(change("retries")))


def audit(root, out, name, sonic):
    folder = case_folder(root, name, sonic)
    data, h, rates, errors = check(folder)
    assert h["time"][-1] == 16*TCIRC
    run = dict(run=name, sonic=sonic, ic=str(data.get("ic", "legacy")), n=int(data["resolution"]),
               cap=int(data["shell_cap"]), beta=float(data.get("thermal_weight", 0.)),
               thermal_radius=float(data.get("thermal_radius", 1.)))
    with np.load(folder/"initial.npz") as z:
        if run["n"] == 128:
            with np.load(case_folder(root, "original", sonic)/"initial.npz") as original:
                np.testing.assert_array_equal(z["points"], original["points"])
        if run["n"] in (64, 128, 256) and run["ic"] == "rotating":
            mass = {64: "mass64", 128: "rotating", 256: "fine"}[run["n"]]
            with np.load(case_folder(root, mass, sonic)/"initial.npz") as base:
                np.testing.assert_array_equal(z["points"], base["points"])
                np.testing.assert_array_equal(z["U"], base["U"])
    rows = []
    for width in (1, 4, 16):
        for start in range(0, 16, width):
            rows.append(dict(**run, **averages(h, rates, start, start+width)))
    write_table(out/f"budget_{name}_rs{sonic:g}.csv", rows)
    total = rows[-1]
    result = dict(**rows[-2], mass_error=errors[0], angular_error=errors[1], energy_error=errors[2],
                  initial_M2=rates["enclosed"][0, 0]/float(rates["mdot"]),
                  initial_J2=rates["enclosed"][0, 1]/float(rates["mdot"]),
                  all_sink=total["sink"], all_boundary=total["boundary"],
                  all_losses=total["losses"], all_steps=total["steps"],
                  all_updates=total["updates"], all_wall_s=total["wall_s"], all_retries=total["retries"],
                  all_shared=total["hydro_shared"]+total["remap_shared"])
    write_table(out/f"late_{name}_rs{sonic:g}.csv", [result])
    print(f"{name} rs={sonic:g}  closed to {max(errors):.2g}, late sink={result['sink']:.4f}, "
          f"budget inflow={result['r2_budget']:.4f}, boundary={result['boundary']:.4f}, "
          f"R50={result['R50']:.3f}", flush=True)
    return result


def rates_plot(root, out, names):
    fig, axes = db.subplots(3, 2, figsize=(9., 7.), sharex=True, layout="constrained")
    for j, sonic in enumerate((.1, 10.)):
        for k, name in enumerate(names):
            path = out/f"budget_{name}_rs{sonic:g}.csv"
            tab = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding=None)[:16]
            style = dict(color=f"C{k}", label=LABEL[name], ls="--" if name == "fine" else "-")
            for ax, key in zip(axes[:, j], ("boundary", "r2_budget", "sink")):
                ax.stairs(tab[key], np.arange(17), baseline=None, **style)
            if k == 0:
                for ax in axes[:, j]:
                    ax.axhline(1., color=".55", lw=.8, ls=":")
                    ax.set(xlim=(0., 16.), xticks=[0, 4, 8, 12, 16])
        db.context(axes[0, j], rf"$R_{{\rm sonic}}/R_{{\rm circ}}={sonic:g}$", loc="upper left")
        axes[2, j].set_xlabel(r"$t/t_{\rm circ}$")
    for ax, ylabel in zip(axes[:, 0], (r"Boundary $\dot M_{\rm in}/\dot M_0$",
                                      r"Net $\dot M(2)/\dot M_0$", r"Sink $\dot M_\star/\dot M_0$")):
        ax.set_ylabel(ylabel)
    for ax in axes[2]:
        ax.set_ylim(0., max(1.2, ax.get_ylim()[1]))
    axes[2, 1].legend(loc="lower right", ncol=2, fontsize=7.6, columnspacing=.8)
    save(fig, out/"box_rates")


def disk_plot(root, out, names):
    fig, axes = db.subplots(2, 2, figsize=(8.9, 5.9), layout="constrained", sharex="col")
    for j, sonic in enumerate((.1, 10.)):
        for k, name in enumerate(names):
            tab = np.genfromtxt(out/f"budget_{name}_rs{sonic:g}.csv", delimiter=",", names=True,
                                dtype=None, encoding=None)[:16]
            x = np.arange(16)+.5
            style = dict(color=f"C{k}", label=LABEL[name], ls="--" if name == "fine" else "-")
            axes[0, j].plot(x, tab["mean_jstar"], **style)
            axes[1, j].plot(x, tab["R50"], **style)
        for ax in axes[:, j]:
            ax.set(xlim=(0., 16.), xticks=[0, 4, 8, 12, 16])
        axes[0, j].axhline(2/3, color=".5", ls=":", lw=1.)
        axes[1, j].set_xlabel(r"$t/t_{\rm circ}$")
        db.context(axes[0, j], rf"$R_{{\rm sonic}}/R_{{\rm circ}}={sonic:g}$", loc="lower right")
        axes[0, j].set_ylim(bottom=0.)
        axes[1, j].set_ylim(bottom=0.)
    axes[0, 0].set_ylabel(r"Sink $\langle j_z\rangle/(R_{\rm circ}v_c)$")
    axes[1, 0].set_ylabel(r"Median removal radius $R_{50}/R_{\rm circ}$")
    axes[1, 1].legend(loc="lower right", ncol=2, fontsize=7.6, columnspacing=.8)
    save(fig, out/"disk_history")


def tradeoff(out):
    """Compare the resolution and refinement series for the hot rotating model."""
    series = [("Mass", ["mass64", "rotating", "fine"]),
              (r"$\beta=1/16$", ["mix0625_64", "mix0625", "mix0625_fine"]),
              (r"$\beta=1/4$", ["mix25_64", "mix25"])]
    timing = np.genfromtxt(out/"timing.csv", delimiter=",", names=True, dtype=None, encoding=None)

    def read(prefix, name, suffix=""):
        with (out/f"{prefix}_{name}_rs0.1{suffix}.csv").open(newline="") as stream:
            return next(csv.DictReader(stream))

    rows = {}
    cuts = {}
    for _, sequence in series:
        for name in sequence:
            layer, rates = read("layer", name), read("late", name)
            normal = read("phase", name, "_24")
            fixed = read("no_adapt", name, "_24")
            cpu = timing["cpu_per_orbit"][timing["run"] == name]
            assert len(cpu) == 2 and normal["matched"] == "True" and fixed["matched"] == "False"
            sample = np.genfromtxt(out/f"cuts_{name}_rs0.1.csv", names=True, delimiter=",")
            cuts[name] = sample[sample["orbit"] >= 12.]
            assert len(cuts[name]) == 9*128
            row = {k: float(rates[k]) for k in ("n", "beta", "all_updates", "sink", "mean_jstar",
                                                "R50", "losses", "r2_budget")}
            row.update({k: float(layer[k]) for k in ("coverage", "h_cold", "h_hot", "direct",
                                                     "direct_area", "z_cold", "face_jump", "n_cold",
                                                     "n_mid", "cold_surface_density", "cold_z_rms",
                                                     "cold_T", "cold_vz2_over_T", "P_hot", "stress_hot")})
            row.update({k: float(normal[k]) for k in ("remap", "cooling", "disk_radiated", "disk_cold",
                                                      "disk_mid", "disk_hot", "mid_subcell", "mid_three_plus",
                                                      "first_loss_delta", "disk_first_delta", "disk_first_mid",
                                                      "disk_first_hot")})
            rows[name] = dict(run=name, **row, replay_R50=float(normal["R50"]),
                              disk_no_adapt=float(fixed["disk_radiated"]),
                              mid_no_adapt=float(fixed["disk_mid"]),
                              cpu_per_orbit=cpu.mean(), cpu_min=cpu.min(), cpu_max=cpu.max())

    # Compare exactly the same radii, sides and half-orbit times where all
    # flows have both a cold midplane and hot halo above it.
    common = np.all([np.isfinite(c["h_hot"]) for c in cuts.values()], axis=0)
    for name, row in rows.items():
        c = cuts[name]
        for key in ("R", "side"):
            np.testing.assert_array_equal(c[key], cuts["rotating"][key])
        np.testing.assert_array_equal(np.round(2*c["orbit"]), np.repeat(np.arange(24, 33), 128))
        row.update(common_fraction=common.mean(), common_h_hot=np.median(c["h_hot"][common]),
                   common_h_cold=np.median(c["h_cold"][common]),
                   cost=row["all_updates"]/rows["rotating"]["all_updates"],
                   cpu_cost=row["cpu_per_orbit"]/rows["rotating"]["cpu_per_orbit"])
    write_table(out/"tradeoff.csv", list(rows.values()))

    fig, axes = db.subplots(2, 3, figsize=(10.7, 6.3), sharex=True, layout="constrained")
    panels = (("h_hot", r"Hot side  $h/R_{\rm circ}$"), ("h_cold", r"Cold side  $h/R_{\rm circ}$"),
              ("z_cold", r"Cold surface  $|z|/R_{\rm circ}$"), ("R50", r"Sink  $R_{50}/R_{\rm circ}$"),
              ("remap", r"Remap  $\Delta M_{\rm cold}/(\dot M_0 \Delta t)$"),
              ("disk_radiated", r"Disk aperture  $L/(\dot M_0 v_c^2)$"))
    for ax, (key, ylabel) in zip(axes.ravel(), panels):
        for k, (label, sequence) in enumerate(series):
            x = [rows[n]["cost"] for n in sequence]
            y = [rows[n][key] for n in sequence]
            ax.plot(x, y, color=f"C{k}", label=label, marker="os^"[k], markersize=5)
        ax.set(xscale="log", ylabel=ylabel)
        ax.axvline(1., color=".6", lw=.7, ls=":", zorder=0)
        if key in ("h_hot", "h_cold"):
            ax.set_yscale("log")
        db.format_axis(ax.xaxis, "decimal", ticks=[.3, .5, 1., 2., 3., 5.])
    axes[0, 0].legend(loc="best", fontsize=8)
    for ax in axes[1]:
        ax.set_xlabel("Cell updates / mass run at $N=128$")
    save(fig, out/"target_tradeoff")
    cooling_plot(out, list(rows.values()))


def cooling_plot(out, rows):
    """Radiation in a common aperture and resolution during the cooling step."""
    fig, axes = db.subplots(1, 3, figsize=(10.7, 4.0), sharey=True, layout="constrained")
    y = np.arange(len(rows))[::-1]
    labels = []
    for row in rows:
        target = {0.: "Mass", .0625: r"$\beta=1/16$", .25: r"$\beta=1/4$"}[row["beta"]]
        labels.append(target+rf", $N={row['n']:.0f}$")
    a, b, c = axes
    actual = np.array([r["disk_radiated"] for r in rows])
    control = np.array([r["disk_no_adapt"] for r in rows])
    a.hlines(y, control, actual, color=".7", lw=1.)
    a.scatter(actual, y, s=26, c="C0", label="Normal", zorder=3)
    a.scatter(control, y, s=26, marker="s", facecolor="white", edgecolor="C1",
              label="No splits or merges", zorder=3)
    a.set(yticks=y, yticklabels=labels, xlabel=r"Aperture $L/(\dot M_0 v_c^2)$")
    b.axvline(0., color=".7", lw=1.)
    b.scatter(100*np.array([r["disk_first_delta"] for r in rows])/actual, y, s=26,
              c="C2", label="Next half-step")
    b.scatter(100*(actual-control)/actual, y, s=26, marker="s", facecolor="white",
              edgecolor="C1", label="Half orbit")
    b.set_xlabel(r"Change relative to normal $L$ (%)")
    mid = np.array([r["disk_mid"] for r in rows])
    low = np.array([r["mid_subcell"] for r in rows])
    high = np.array([r["mid_three_plus"] for r in rows])
    left = np.zeros_like(mid)
    for width, color, label in ((low, "C1", r"$<1$"), (mid-low-high, "C2", r"$1$–$3$"),
                                (high, "C0", r"$\geq 3$")):
        c.barh(y, width, height=.54, left=left, color=color, label=label)
        left += width
    c.set_xlabel(r"Intermediate $L/(\dot M_0 v_c^2)$")
    for ax in axes:
        ax.set_ylim(-.6, len(y)-.4)
        ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.), fontsize=8, ncol=3, columnspacing=.7,
                  handlelength=1.1, handletextpad=.4,
                  title=r"$c_s t_{\rm cool}/h$" if ax is c else None)
    save(fig, out/"cooling_resolution")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--audit", nargs="+")
    parser.add_argument("--sonic", type=float, nargs="+", default=[.1, 10.])
    parser.add_argument("--plots", action="store_true")
    parser.add_argument("--tradeoff", action="store_true", help="Combine hot-flow timing and replay data")
    args = parser.parse_args()
    out = args.root/"diagnostics"
    out.mkdir(exist_ok=True, parents=True)
    for name in args.audit or []:
        for s in args.sonic:
            audit(args.root, out, name, s)
    if args.tradeoff:
        with db.style_context(font="helvetica"):
            tradeoff(out)
    if args.plots:
        rows = []
        for name in LABEL:
            for s in (.1, 10.):
                with (out/f"late_{name}_rs{s:g}.csv").open(newline="") as stream:
                    rows.append(next(csv.DictReader(stream)))
        write_table(out/"late.csv", rows)
        with db.style_context(font="helvetica"):
            rates_plot(args.root, out, list(LABEL))
            disk_plot(args.root, out, list(LABEL))
