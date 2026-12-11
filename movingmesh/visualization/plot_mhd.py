"""Plot the saved moving-mesh MHD benchmarks and matched superbubble histories."""

import cmasher as cmr
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.patheffects import withStroke
from scipy.spatial import cKDTree

from movingmesh.adapt import measure
from movingmesh.visualization.plotting import db, map_label, save
from movingmesh.benchmarks.validate_mhd import EPS, ROOT, audit


def draw(folder=ROOT):
    teal, rust = db.colors("dark2",2)
    ink = "0.2"
    fig, ((cells, div), (wave, tube)) = db.subplots(
        2, 2, figsize=(11.2, 8.1), width_ratios=(1, 1.4),
        height_ratios=(1.13, 1), layout="constrained"
    )

    with np.load(folder/"vortex_96.npz") as data:
        audit(data)
        h = data["history"]
        # A nearest-generator query renders the actual periodic Voronoi cells.
        axis = (np.arange(720)+.5)/720
        pixels = np.stack(np.meshgrid(axis, axis), axis=-1)
        index = cKDTree(data["points"], boxsize=1.).query(pixels)[1]
        strength = np.linalg.norm(data["Bxy"], axis=1)[index]
        im = cells.imshow(strength, origin="lower", extent=(0, 1, 0, 1), interpolation="nearest",
                          cmap=cmr.ember, vmin=0.)
    cells.set(xticks=[0, .5, 1], yticks=[0, .5, 1], xlabel="x", ylabel="y")
    map_label(cells, r"Orszag–Tang   $96^2$,  $t=0.5$")
    db.colorbar(im, layout_axes=cells, fraction=.048, pad=.04, label=r"Field strength $|\mathbf{B}|$")

    # Take maxima over cells first, then over steps in each 2% interval.
    def peaks(t, error, color, label):
        binned = np.zeros(50)
        np.maximum.at(binned, np.minimum((50*t).astype(int), 49), error/EPS)
        assert np.all((binned > 0.) & (binned < 64.))
        div.stairs(binned, np.linspace(0, 1, 51), baseline=None, lw=1.8, color=color, label=label)

    histories = [np.genfromtxt(p, names=True, delimiter=",") for p in
                 sorted((folder/"ism48/insert").glob("*/*/history.csv"))]
    if histories:
        assert len(histories) == 8 and all(a["time"][-1] == .05 for a in histories)
        peaks(np.concatenate([a["time"]/.05 for a in histories]),
              np.concatenate([a["divB_relative"] for a in histories]), rust, "4 superbubbles + 4 controls")
    else:
        with np.load(folder/"rotor_48.npz") as data:
            rotor = data["history"]
        peaks(rotor[:, 0]/rotor[-1, 0], rotor[:, 2], rust, "Rotor")
    peaks(h[:, 0]/h[-1, 0], h[:, 2], teal, "Orszag–Tang vortex")
    div.axhline(1., ls="--", lw=1., color=ink)
    div.text(.985, 1.027, r"$1\,\epsilon_{64}$", ha="right", va="bottom", color=ink)
    div.set(xlim=(0, 1), ylim=(0., 1.16), yticks=[0, .25, .5, .75, 1],
            xlabel="Fraction of run completed", ylabel=r"Peak relative flux imbalance / $\epsilon_{64}$")
    div.legend(loc="lower left", frameon=False, fontsize=10)

    table = np.genfromtxt(folder/"benchmarks.csv", names=True, dtype=None, encoding="utf-8",
                          delimiter=",", filling_values=np.nan)
    for key, label, c, marker in (("fast", "Fast wave", teal, "o"), ("alfven", "Alfvén wave", rust, "s")):
        group = table[table["case"] == key]
        n = group["n"]
        wave.loglog(n, group["max_L1"], marker=marker, color=c, lw=1.9, label=label)
    guide, _ = db.powerlaw(wave, -2, anchor=(n[0], .08), xlim=(n[0], n[-1]), color=ink, lw=1.1)
    guide.set_label(r"$N^{-2}$")
    wave.set_ylim(bottom=.064*(n[0]/n[-1])**2)
    wave.set_xticks(n, labels=[str(k) for k in n])
    db.suppress_minor_labels(wave, axis="x")
    wave.set(xlabel=r"Initial cells per side $N$", ylabel=r"Largest $L^1$ error / wave amplitude")
    wave.legend(loc="upper right", frameon=False, fontsize=9)

    with np.load(folder/"brio_128.npz") as data, np.load(folder/"reference.npz") as ref:
        audit(data)
        x = 2*(data["centroid"][:, 0] % 1 - .5)
        keep = x >= 0
        tube.plot(ref["x"], ref["q"][4], color=ink, lw=1.7, label="4,096-cell fixed grid")
        tube.scatter(x[keep], data["q"][keep, 6], s=8, alpha=.55, edgecolors="none",
                     color=rust, label=r"$128\times32$ moving mesh", rasterized=True)
    tube.set(xlim=(0, 1), ylim=(-1.22, 1.22), xlabel=r"Brio–Wu position at $t_{\rm tube}=0.1$",
             ylabel=r"Transverse field $B_y$")
    tube.legend(loc="lower left", frameon=False, fontsize=10, markerscale=2.)
    save(fig, folder / "mhd_validation")


def bubble(folder=ROOT):
    """Contours of total A_z follow the in-plane field and share the CT endpoints."""
    root = folder/"ism48"
    pair = root/"insert/thermal"
    fig, axes = db.subplots(1, 3, figsize=(11.5, 4.7), layout="constrained", sharey=True)
    paths = (root/"initial.npz", pair/"control/final.npz", pair/"driven/final.npz")
    lo, hi = .24, .76
    x = lo + (hi-lo)*(np.arange(600)+.5)/600
    pixels = np.stack(np.meshgrid(x, x), axis=-1)
    for ax, path, label in zip(axes, paths, ("Prepared ISM", "No wind", "Continuous wind")):
        with np.load(path) as data:
            audit(data)
            sites, corners = data["points"], data["vertex"]
            gas = data["U"]
            temp = (data["gamma"]-1)*measure(gas, "thermal")/gas[:, 0]
            index = cKDTree(sites, boxsize=1.).query(pixels)[1]
            ax.imshow(temp[index], extent=(lo, hi, lo, hi), origin="lower",
                           cmap=cmr.rainforest, norm=LogNorm(.25, 1000), interpolation="nearest")
            # Triangulate each polygon from its own site. Exclude wrapped
            # triangles outside this central patch, where the chart changes.
            p, q = data["face_start"], data["face_end"]
            i, j = data["face_i"], data["face_j"]
            tri = np.column_stack((np.r_[i, j]+len(corners), np.r_[p, q], np.r_[q, p]))
            xy = np.vstack((corners, sites))
            tri = tri[(abs(xy[tri]-.5) < .4).all(axis=(1, 2))]
            bx, by = data["mean_field"]
            A = np.r_[data["vertex_a"], data["potential"]] + xy @ [-by, bx]
            lines = ax.tricontour(*xy.T, tri, A, levels=np.arange(-.5, .5, .01),
                                  colors="white", linewidths=.8, linestyles="solid")
            # TriContourSet does not implement db.outline's line interface.
            lines.set_path_effects([withStroke(linewidth=1.6, foreground="#10203080")])
            ax.set(xlim=(lo, hi), ylim=(lo, hi), xticks=[.3, .5, .7], yticks=[.3, .5, .7])
            ax.set_xlabel("x")
            map_label(ax, f"{label}   $t={float(data['time']):g}$")
    axes[0].set_ylabel("y")
    bar = db.shared_colorbar([ax.images[0] for ax in axes], orientation="horizontal", aspect=58, pad=.04)
    bar.set_ticks([.25, 1, 4, 10, 100, 1000], labels=["0.25", "1", "4", "10", "100", "1,000"])
    bar.set_label("Gas temperature (code units)")
    bar.minorticks_off()
    save(fig, folder / "magnetized_bubble")


if __name__ == "__main__":
    draw()
    bubble()
