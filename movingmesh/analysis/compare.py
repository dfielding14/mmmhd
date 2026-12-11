"""Compare matched thermal and mass runs in the two subdirectories of a run folder."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
from cmcrameri import cm as cmc
from matplotlib.collections import PolyCollection
from matplotlib.colors import LogNorm
from scipy.spatial import cKDTree

from movingmesh.adapt import measure
from movingmesh.mesh import build
from movingmesh.visualization.plotting import db, map_label, save


def midplane(points, lo=0., hi=1., pixels=640):
    """Nearest generators give the exact Voronoi section at the pixel centers."""
    axis = lo+(np.arange(pixels)+.5)*(hi-lo)/pixels
    x,y = np.meshgrid(axis,axis)
    xyz = np.column_stack((x.ravel(),y.ravel(),np.full(x.size,.5)))
    return cKDTree(points,boxsize=1.).query(xyz)[1].reshape(x.shape)


def plot_mass_temperature(folder, runs):
    """Sum cell masses in shared 0.05 dex bins with a bin centered at T = 1."""
    series = []
    for run in runs:
        mass = run["U"][:, 0]
        T = (run["gamma"] - 1) * measure(run["U"], "thermal") / mass
        series.append((np.log10(T), mass))
    width = .05
    lo = min(x.min() for x, _ in series)
    hi = max(x.max() for x, _ in series)
    first, last = np.rint(np.array([lo, hi]) / width)
    edges = (np.arange(first - 1, last + 3) - .5) * width

    fig, ax = db.subplots(layout="constrained")
    db.reference_band(ax, .5, 2, axis="x", color="#eff3f7", alpha=1, zorder=0)
    for cut in (.5, 2):
        ax.axvline(cut, color="#96a3b1", lw=1, ls=":")
    _, orange, purple = db.colors("dark2", 3)
    styles = [("Thermal energy target", purple, "-"), ("Mass target", orange, "--")]
    for (logT, mass), (label, color, style) in zip(series, styles):
        density = np.histogram(logT, bins=edges, weights=mass)[0] / np.diff(edges)
        np.testing.assert_allclose(density @ np.diff(edges), mass.sum(), rtol=1e-12)
        ax.stairs(density, 10**edges, baseline=None, label=label, lw=2.2, color=color, ls=style)
    ax.set(xscale="log", yscale="log", xlabel=r"Temperature $T$ (code units)",
           ylabel=r"$\mathrm{d}M / \mathrm{d}\log_{10} T$  (mass per dex)")
    ax.set_xticks([.2, .25, .5, 1, 2, 4, 5], ["0.2", "0.25", "0.5", "1", "2", "4", "5"])
    db.suppress_minor_labels(ax, axis="x")
    ax.set_xlim(10**edges[0], 10**edges[-1])
    ax.margins(y=.12)
    ax.legend(loc="upper center", ncol=2, fontsize=9)
    count = " × ".join([str(runs[0]["n"])]*runs[0]["points"].shape[1])
    db.context(ax, f"{count} initial cells   ·   t = {runs[0]['time']:g}   ·   {width} dex bins",
               loc="lower center", fontsize=9)
    save(fig, folder / "dMdlogT")


def draw(folder):
    names = ("thermal", "mass")
    runs = [dict(np.load(folder / name / "final.npz")) for name in names]
    for key in ("n", "time", "box", "seed", "drive", "correlation", "cooling_time", "gamma"):
        if runs[0][key] != runs[1][key]:
            raise ValueError(f"Runs differ in {key}")
    for key in ("conductivity", "viscosity", "parallel_conductivity"):
        if runs[0].get(key, 0.) != runs[1].get(key, 0.):
            raise ValueError(f"Runs differ in {key}")
    dim = runs[0]["points"].shape[1]
    if dim != runs[1]["points"].shape[1] or runs[0].get("remap_order",1) != runs[1].get("remap_order",1):
        raise ValueError("Runs differ in dimension or remap order")
    if ("mhd_U" in runs[0]) != ("mhd_U" in runs[1]):
        raise ValueError("Cannot pair hydro and MHD boxes")
    if "mhd_U" in runs[0]:
        np.testing.assert_array_equal(runs[0]["mean_field"], runs[1]["mean_field"])
        np.testing.assert_allclose(*(r["volume"]@r["Bz"] for r in runs), atol=1e-13, rtol=0.)
    n, time = runs[0]["n"], runs[0]["time"]
    fig, axes = db.subplots(2, 2, figsize=(9, 8.8), height_ratios=(1, .57),
                             sharey="row", layout="constrained")
    count = " × ".join([str(n)]*dim)
    maps = []
    for col, (name, run) in enumerate(zip(names, runs)):
        if run["criterion"] != name:
            raise ValueError(f"Expected a {name} run")
        U, gamma = run["U"], run["gamma"]
        mass = U[:, 0]
        T = (gamma - 1) * measure(U, "thermal") / mass
        cold, hot = mass[T < .5], mass[T > 2]
        ratio = np.median(cold) / np.median(hot) if len(cold) and len(hot) else np.nan
        print(f"{name}  cold={len(cold)}  hot={len(hot)}  median mass ratio={ratio:.3f}")
        ax, scatter = axes[:, col]
        title = "Thermal energy target" if col == 0 else "Mass target"
        colors = dict(cmap=cmc.vik, norm=LogNorm(vmin=.25, vmax=4))
        if dim == 3:
            cells = ax.imshow(T[midplane(run["points"])],origin="lower",extent=(0,1,0,1),
                              interpolation="nearest",**colors)
        else:
            polygons = build(run["points"], run["box"]).polygons
            # Include the pieces of boundary cells visible on the opposite side.
            pieces, temperature = [], []
            for polygon, value in zip(polygons, T):
                lo, hi = np.floor(polygon.min(axis=0)).astype(int), np.floor(polygon.max(axis=0)).astype(int)
                for shift in product(range(lo[0], hi[0] + 1), range(lo[1], hi[1] + 1)):
                    pieces.append(polygon - shift)
                    temperature.append(value)
            cells = PolyCollection(pieces, array=np.array(temperature), edgecolors="#10182899",
                                   linewidth=.32, **colors)
            ax.add_collection(cells)
        maps.append(cells)
        ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal", xticks=[], yticks=[])

        db.naked(ax, fill_canvas=False)
        map_label(ax, f"{title}   ·   {len(U):,} cells")
        temp = np.geomspace(.16, 6, 100)
        center = run["target"] * n**dim * ((gamma - 1) / temp if col == 0 else np.ones_like(temp))
        scatter.fill_between(temp, .5 * center, 2 * center, color="#e6ebf0")
        scatter.plot(temp, center, color="#364556", lw=1.1, ls="--")
        scatter.scatter(T, mass * n**dim, s=6, c=T, alpha=.63, linewidths=0, **colors)
        scatter.set(xscale="log", yscale="log", xlim=(.16, 6), ylim=(.1, 8),
                    xlabel="Temperature")
        db.context(scatter, f"Median cold / hot cell mass   {ratio:.2f}×", loc="upper right", fontsize=9)
        for axis, ticks in [(scatter.xaxis, [.25, .5, 1, 2, 4]), (scatter.yaxis, [.125, .25, .5, 1, 2, 4, 8])]:
            axis.set_ticks(ticks, [f"{t:g}" for t in ticks])
        scatter.minorticks_off()
    axes[1, 0].set_ylabel("Cell mass / initial mean")
    bar = db.shared_colorbar(maps, layout_axes=axes[0], orientation="horizontal",
                             pad=.015, aspect=45, extend="both")
    bar.set_ticks([.25, .5, 1, 2, 4], labels=["0.25", "0.5", "1", "2", "4"])
    db.suppress_minor_labels(bar.ax, axis="x")
    bar.set_label(f"Temperature   ·   {count} initial cells   ·   t = {time:g}")
    fig.supxlabel("Gray bands span 0.5–2 times the target.   Cold T < 0.5   ·   Hot T > 2", fontsize=10)
    save(fig, folder / "comparison.png")
    plot_mass_temperature(folder, runs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path("output"))
    draw(parser.parse_args().folder)
