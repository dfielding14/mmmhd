"""Audit continuous or resumed subsonic runs. The timings use separate matched trials."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid

from movingmesh.analysis.compare_flow_box import averages
from movingmesh.analysis.compare_rotating_flow import check
from movingmesh.analysis.compare_subsonic import disk_columns, disk_samples
from movingmesh.analysis.flow_waves import pulse_metrics, shell_series, window, write_table
from movingmesh.cgm import TCIRC
from movingmesh.visualization.plotting import db, save
from movingmesh.problems.rotating_flow import checkpoints

ROOT = Path("output/fast_rz")
MODES = dict(reference="Original JAX", mesh="Mesh and remap", jax1="JAX, global",
             jax5="JAX, two levels", cpu1="C++, global", cpu5="C++, two levels")


def performance(path, out):
    """Show each repeat's elapsed time relative to the median reference time."""
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    summary = []
    sizes = sorted({int(row["n"]) for row in rows})
    fig, ax = db.subplots(figsize=(7.6, 3.9), layout="constrained")
    for k, n in enumerate(sizes):
        cases = [row for row in rows if int(row["n"]) == n]
        assert len({(x["checkpoint"], x["orbits"]) for x in cases}) == 1
        groups = [[x for x in cases if x["mode"] == mode] for mode in MODES]
        assert len({len(g) for g in groups}) == 1
        times = np.array([[float(x["sec_per_orbit"]) for x in g] for g in groups])
        speed = np.median(times[0])/times
        median = np.median(times[0])/np.median(times, axis=1)
        y = np.arange(len(groups))+.29*(k-(len(sizes)-1)/2)
        ax.barh(y, median, height=.26, label=rf"$N={n}$", color=f"C{k}")
        ax.hlines(y, speed.min(axis=1), speed.max(axis=1), lw=1.3, color="0.15")
        for j, group in enumerate(groups):
            ax.text(speed[j].max()+.12, y[j], f"{median[j]:.2f}", va="center", fontsize=9)
            for key in ("steps", "updates", "syncs", "retries"):
                assert len({x[key] for x in group}) == 1
            row = group[0]
            summary.append(dict(n=n, mode=row["mode"], trials=len(group), speedup=median[j],
                                seconds_per_orbit=np.median(times[j]), minimum=times[j].min(),
                                maximum=times[j].max(), steps=row["steps"], syncs=row["syncs"],
                                updates=row["updates"], retries=row["retries"],
                                work_fraction=int(row["updates"])/int(groups[0][0]["updates"])))
    ax.set_yticks(np.arange(len(MODES)), list(MODES.values()))
    ax.set(ylabel="Solver configuration", xlabel="Speedup over the original solver",
           xlim=(0, ax.get_xlim()[1]+.8))
    ax.invert_yaxis()
    ax.legend(loc="upper right")
    save(fig, out/"speed")
    write_table(out/"speed.csv", summary)


def measure(folder, out):
    """Rebuild the snapshots and use the physical time of each accepted state."""
    name = folder.parents[1].name
    state, h, rates, error = check(folder)
    n, beta = int(state["resolution"]), float(state["thermal_weight"])
    assert state["sonic"] == .1 and state["ic"] == "rotating" and state["shell_cap"] == 12*n
    method = str(state.get("solver", "reference"))
    count = int(state.get("subcycles", 1))
    meta = dict(run=name, n=n, beta=beta, solver=method, subcycles=count,
                mass_error=error[0], angular_error=error[1], energy_error=error[2])
    # A restart copies earlier frames. Never credit a new solver with its
    # predecessor's startup wave, nor mix methods in the four-orbit mean.
    start = 0
    for i, path in enumerate(checkpoints(folder)):
        with np.load(path) as z:
            if str(z.get("solver", "reference")) != method or z.get("subcycles", 1) != count:
                start = i/2
    end = h["time"][-1]/TCIRC
    if end == 2.5:  # Global-step control through the complete r=8 arrival window.
        assert start == 0
        waves = shell_series(folder, np.array([8.]))
        np.savez_compressed(out/f"{name}_waves.npz", **waves)
        launch, = pulse_metrics(waves, name, [8.])
        write_table(out/f"{name}_launch.csv", [{**meta, **launch}])
        print(f"{name}  max budget {error.max():.3g}  E8 {launch['energy_plus']:.5f}", flush=True)
        return
    assert end >= 16 and end == round(end)
    end = round(end)
    first = end-4
    assert start <= first
    last = averages(h, rates, first, end)
    last["updates_per_inner_step"] = last.pop("cells")
    i = first*128
    last["mean_cells"] = trapezoid(h["cells"][i:], h["time"][i:])/(h["time"][-1]-h["time"][i])
    last["halo_steps"] = int(h["syncs"][-1]-h["syncs"][i]) if "syncs" in h.dtype.names else last["steps"]
    disk = disk_columns(disk_samples(folder, first, end))
    # Include a closely spaced set of radii spanning the clock transition.
    radii = np.r_[np.arange(1.5, 3.51, .125), 4., 6., 8., 12., 16., 32., 64.]
    waves = shell_series(folder, radii)
    np.savez_compressed(out/f"{name}_waves.npz", **waves)
    launch, = pulse_metrics(waves, name, [8.])
    acoustic = []
    for j, r in enumerate(radii):
        t, y = window(waves["time"]/TCIRC, waves["plus"][:, j], first, end)
        mean = trapezoid(y, t)/4
        rms = np.sqrt(trapezoid((y-mean)**2, t)/4)
        acoustic.append(dict(r=r, plus_mean=mean, plus_rms=rms))
    write_table(out/f"{name}_acoustics.csv", acoustic)
    row = dict(**meta, method_start=start,
               E8=launch["energy_plus"] if not start else np.nan,
               peak8=launch["peak"] if not start else np.nan, trough8=launch["trough"] if not start else np.nan,
               **last, **disk)
    write_table(out/f"{name}_summary.csv", [row])
    print(f"{name}  max budget {error.max():.3g}  "
          f"sink {last['sink']:.5f}  z_rms {disk['cold_z_rms']:.5f}  E8 {row['E8']:.5f}", flush=True)


def comparison(out):
    """Compare the original and accelerated integrators on the same mesh targets."""
    rows = []
    for path in sorted(out.glob("*_summary.csv")):
        with path.open(newline="") as stream:
            rows.extend(csv.DictReader(stream))
    if not rows:
        return
    write_table(out/"flows.csv", rows)
    launches = [r for r in rows if not float(r["method_start"])]
    for path in sorted(out.glob("*_launch.csv")):
        with path.open(newline="") as stream:
            launches.extend(csv.DictReader(stream))
    fig, axes = db.subplots(2, 2, figsize=(8.6, 6.), layout="constrained")
    groups = [(0., 0), (1/16, 0), (1/16, 12)]
    colors = {("reference", 1): "C0", ("fast", 1): "C2", ("fast", 5): "C1", ("fast-jax", 5): "C3"}
    styles = {("reference", 1): "Original", ("fast", 1): "C++, global",
              ("fast", 5): "C++, two levels", ("fast-jax", 5): "JAX, two levels"}
    for k, (method, label) in enumerate(styles.items()):
        color = colors[method]
        for r in launches:
            if ((r["solver"], int(r["subcycles"])) == method and int(r["n"]) == 128
                    and float(r["beta"]) == 1/16):
                with np.load(out/(r["run"]+"_waves.npz")) as w:
                    j, = np.flatnonzero(w["r"] == 8.)
                    axes[0, 0].plot(w["time"]/TCIRC, w["plus"][:, j], color=color,
                                    ls=("-", ":", "--", "-.")[k], lw=1.4, label=label)
        selected = {(float(r["beta"]), float(r["method_start"])): r for r in rows
                    if int(r["n"]) == 128 and int(r["last"]) == 16
                    and (r["solver"], int(r["subcycles"])) == method}
        if not selected:
            continue
        # The original trajectory also supplies the state at orbit 12.
        if method == ("reference", 1) and groups[1] in selected:
            selected[groups[2]] = selected[groups[1]]
        for ax, key in zip(axes[1], ("sink", "cold_z_rms")):
            x = [j+.13*(k-1) for j, g in enumerate(groups) if g in selected]
            values = [float(selected[g][key]) for g in groups if g in selected]
            ax.plot(x, values, marker=("o", "s", "^", "D")[k], ls="none",
                    ms=5, color=color, label=label)
        if groups[2] in selected:
            name = selected[groups[2]]["run"]
            a = np.genfromtxt(out/f"{name}_acoustics.csv", delimiter=",", names=True)
            a = a[a["r"] <= 4.]
            axes[0, 1].plot(a["r"], a["plus_rms"], color=color, marker=("o", "s", "^", "D")[k],
                            lw=1., ms=3.5, label=label)
    axes[0, 0].set(xlabel=r"$t/t_{\rm circ}$", ylabel=r"$\langle A_+(8)\rangle/v_c$", xlim=(0., 2.5))
    axes[0, 1].set(xlabel=r"$r/R_{\rm circ}$", ylabel=r"Late RMS of $\langle A_+\rangle/v_c$",
                   xlim=(1.47, 4.03), ylim=(0., None))
    db.context(axes[0, 0], r"Blend, $N=128$", loc="lower left")
    db.context(axes[0, 1], r"Blend, orbits 12–16", loc="lower left")
    axes[1, 0].axhline(1., lw=.8, ls=":", color="0.5", zorder=0)
    axes[1, 0].set_ylabel(r"$\langle\dot M_\star\rangle/\dot M_0$")
    axes[1, 1].set_ylabel(r"Cold $z_{\rm rms}/R_{\rm circ}$")
    for ax in axes[1]:
        ax.set_xlabel(r"Refinement and start time ($t_{\rm circ}$)")
        ax.set_xticks(range(3), ["Mass\n0", "Blend\n0", "Blend\n12"])
        ax.set_xlim(-.48, 2.48)
    axes[0, 0].legend(fontsize=8, loc="upper left")
    save(fig, out/"flow_checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="*", type=Path, help="Individual rs0.1 directories with movie frames")
    parser.add_argument("--timings", type=Path, help="CSV from benchmark_fast_rz.py")
    parser.add_argument("--output", type=Path, default=ROOT/"diagnostics")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    if args.timings:
        performance(args.timings, args.output)
    for folder in args.folders:
        measure(folder, args.output)
    comparison(args.output)
