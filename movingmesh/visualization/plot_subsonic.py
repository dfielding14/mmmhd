"""Figures and matched movie for the first-order subsonic experiment."""
import argparse
from pathlib import Path

import numpy as np
from matplotlib.colors import SymLogNorm
from scipy.integrate import trapezoid

from movingmesh.analysis.compare_subsonic import disk_samples
from movingmesh.analysis.flow_interface import case_folder, mesh_figure, vertical_cuts
from movingmesh.analysis.flow_waves import characteristics, window, write_table
from movingmesh.cgm import Flow, TCIRC
from movingmesh.visualization.plotting import db, save


def table(out, name, field):
    return np.atleast_1d(np.genfromtxt(out/f"{name}_{field}.csv", names=True,
                                       delimiter=",", dtype=None, encoding=None))


def transit(out, name):
    """Overlay spherical travel times on the measured angular means."""
    with np.load(out/f"{name}_waves.npz") as z:
        t, r, plus, minus = (z[k] for k in ("time", "r", "plus", "minus"))
    track = np.linspace(1., 100., 4097)
    outward, inward = characteristics(Flow(.1), track)
    # Use the spherical characteristic only to select the time windows.
    # An arriving fluctuation can also include disturbances from the outer mesh.
    arrivals = []
    for radius in (8., 16., 32., 64., 80., 90.):
        j = np.flatnonzero(r == radius)[0]
        tau = (outward[-1]+np.interp(radius, track, inward))/TCIRC
        ts, baseline = window(t/TCIRC, minus[:, j], tau-6, tau-2)
        background = trapezoid(baseline, ts)/4
        ts, y = window(t/TCIRC, minus[:, j], tau-2, tau+3)
        arrivals.append(dict(run=name, r=radius, predicted=tau, background=background,
                             max_change=y.max()-background, min_change=y.min()-background,
                             peak_time=ts[y.argmax()]))
    write_table(out/f"{name}_arrival.csv", arrivals)
    fig, axes = db.subplots(3, 1, sharex=True, figsize=(8., 7.4), layout="constrained",
                            gridspec_kw={"height_ratios": [1., 1., .72]})
    images = []
    for ax, y, text, path in zip(axes[:2], (plus, minus), (r"Outgoing $A_+$", r"Incoming $A_-$"),
                                 (outward, outward[-1]+inward)):
        images.append(ax.pcolormesh(t/TCIRC, r, y.T, shading="nearest", rasterized=True,
                                     cmap=db.cmap("signed-velocity"),
                                     norm=SymLogNorm(.0005, vmin=-.02, vmax=.02)))
        ax.plot(path/TCIRC, track, lw=.9, ls=(0, (4, 4)), color=".15")
        ax.set(ylabel=r"$r/R_{\rm circ}$", ylim=(1, 99))
        db.context(ax, text, loc="lower right" if ax is axes[0] else "upper right")
    cb = db.shared_colorbar(images, label=r"Shell mean  $\langle A_\pm\rangle/v_c$",
                            location="top", layout_axes=axes[:2], extend="both", aspect=45)
    db.format_axis(cb, "decimal", ticks=[-.02, -.005, -.001, 0., .001, .005, .02])
    ax = axes[-1]
    rates = table(out, name, "rates")
    rates = rates[rates["last"]-rates["first"] == 1]
    ax.axhline(1., lw=.8, color=".5", ls=":")
    for k, label in (("boundary", "Outer inflow"), ("r2_budget", r"Net inflow at $r=2$"),
                     ("sink", "Sink")):
        ax.stairs(rates[k], np.r_[rates["first"], rates["last"][-1]], label=label, baseline=None)
    ax.set(ylabel=r"Orbit mean  $\dot M/\dot M_0$", xlabel=r"$t/t_{\rm circ}$",
           xlim=(0, t[-1]/TCIRC), xticks=np.arange(0, 37, 4))
    ax.legend(loc="lower right", ncol=3, fontsize=8)
    save(fig, out/f"{name}_transit")


def comparison(out):
    rules = [("Mass", ["return64", "rotating", "mass_six"]),
             (r"$\beta=1/16$", ["mix0625_64", "mix0625", "heat_only"]),
             (r"$\beta=1/4$", ["mix25"])]
    rows = []
    fig, axes = db.subplots(2, 2, figsize=(8.3, 5.9), layout="constrained", sharex=True)
    for i, (label, cases) in enumerate(rules):
        group = []
        for name in cases:
            rates = table(out, name, "rates")
            late = rates[(rates["first"] == 12) & (rates["last"] == 16)][0]
            disk = table(out, name, "disk")
            d = disk[disk["first"] == 12][0]
            wave = table(out, name, "acoustics")
            w = wave[(wave["r"] == 8) & (wave["field"] == "plus")]
            launch = table(out, name, "launch")
            row = {k: late[k] for k in ("run", "n", "beta", "r2_budget", "sink", "mass_growth",
                   "spin_growth", "mean_jstar", "R50", "cold_disk", "losses", "hydro_shared", "remap_shared")}
            for k in ("h_hot", "h_cold", "direct", "cold_z_rms", "cold_vz2_over_T", "rotating_vz2_over_T"):
                row[k] = d[k]
            row.update(updates_0_16=table(out, name, "budget")["updates_0_16"][0],
                       energy8=launch["energy_plus"][launch["r"] == 8][0],
                       start_rms8=w["rms_vs_reference"][w["first"] == 0][0],
                       late_rms8=w["rms_vs_reference"][w["first"] == 12][0])
            group.append(row)
        rows.extend(group)
        for ax, key, title in zip(axes.flat, ("h_hot", "cold_z_rms", "cold_vz2_over_T", "late_rms8"),
                                  (r"Hot cell size  $h/R_{\rm circ}$", r"Cold thickness  $z_{\rm rms}/R_{\rm circ}$",
                                   r"Cold gas  $\langle v_z^2\rangle/\langle T\rangle$",
                                   r"Late RMS of $\langle A_+(8)\rangle/v_c$")):
            ax.plot([x["n"] for x in group], [x[key] for x in group], color=f"C{i}",
                    marker=("o", "s", "^")[i], label=label)
            ax.set(xscale="log", xlim=(55, 300), ylabel=title)
            db.format_axis(ax.xaxis, "decimal", ticks=[64, 128, 256])
    for ax in axes[1]:
        ax.set_xlabel(r"Mass resolution $N$")
    axes[0, 0].legend(fontsize=8)
    write_table(out/"comparison.csv", rows)
    save(fig, out/"resolution")


def disk_profiles(root, labels):
    """Pool vertical integrals, pairing two successive equal-area radii in each bin."""
    fig, axes = db.subplots(3, 1, figsize=(7.2, 7.), layout="constrained", sharex=True)
    rows = []
    for k, (name, label) in enumerate(labels.items()):
        folder = case_folder(root, name, .1)
        cuts = []
        for mesh, q in disk_samples(folder, 12, 16):
            cuts.extend(vertical_cuts(mesh, q))
        with np.load(folder/"initial.npz") as z:
            scale = float(z["mdot"]*z["tstar"])

        def mean(key):
            return np.array([c[key] for c in cuts]).reshape(-1, 32, 4).mean(axis=(0, 2))

        r, mass = mean("R"), mean("column")
        data = dict(sigma=2*mass/scale, height=np.sqrt(mean("column_z2")/mass),
                    motion=mean("column_vz2")/mean("column_pressure"))
        rows.extend(dict(run=name, R=x, **{key: a[i] for key, a in data.items()})
                    for i, x in enumerate(r))
        for ax, y in zip(axes, data.values()):
            ax.plot(r, y, ls="--" if k % 2 == 0 else "-", color=f"C{k//2}", label=label)
    axes[0].set_ylabel(r"$\Sigma_{\rm cold} R_{\rm circ}^2/(\dot M_0 t_\star)$")
    axes[1].set_ylabel(r"$z_{\rm rms}/R_{\rm circ}$")
    axes[2].set_ylabel(r"$\langle v_z^2\rangle/\langle T\rangle$")
    axes[2].set(xlim=(.2, 1.), xlabel=r"$R/R_{\rm circ}$")
    for ax in axes:
        ax.set_ylim(bottom=0.)
    axes[1].legend(loc="upper left", fontsize=8, ncol=2)
    write_table(root/"diagnostics/disk_profiles.csv", rows)
    save(fig, root/"diagnostics/disk_profiles")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("output/subsonic"))
    parser.add_argument("--movie", action="store_true")
    args = parser.parse_args()
    out = args.root/"diagnostics"
    columns = [("rotating", "Mass"), ("mass_six", r"Mass, $N=256$"), ("mix0625", r"$\beta=1/16$"),
               ("heat_only", r"$\beta=1/16$, $N=256$"), ("mix25", r"$\beta=1/4$")]
    if args.movie:
        from movingmesh.visualization.animate_flow_box import canvas, encode
        with db.style_context(theme="talk", font="fira"):
            fig, draw = canvas(args.root, columns)
            encode(out/"wave_and_disk.mp4", (draw(i) for i in range(0, 2049, 2)))
    else:
        for name in ("return64", "return128", "returnmix", "edge64"):
            transit(out, name)
        comparison(out)
        labels = {k: label if "256" in label else label+r", $N=128$" for k, label in columns[:4]}
        mesh_figure(args.root, out, list(labels), labels=labels)
        disk_profiles(args.root, labels)
