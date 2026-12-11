"""Plot the common initial state and the four driven superbubble snapshots."""

import argparse
from pathlib import Path

import cmasher as cmr
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.colors import LogNorm
from matplotlib.patches import Circle

from movingmesh.adapt import measure
from movingmesh.mesh import build
from movingmesh.superbubble import RADIUS, SCHEMES
from movingmesh.visualization.plotting import db, map_label, save


def draw(folder):
    paths = [folder / "initial.npz", *(folder / s / "driven/final.npz" for s in SCHEMES)]
    titles = ("Initial state", "Mass", "Thermal energy", "Hybrid", "Tracer")
    fig, axes = db.subplots(2, 5, figsize=(13.5, 5.7), layout="constrained", sharex=True, sharey=True)
    for col, (title, path) in enumerate(zip(titles, paths)):
        with np.load(path) as data:
            polygons = build(data["points"]).polygons
            U = data["U"]
            mass = U[:, 0]
            rho = mass / data["volume"]
            thermal = measure(U, "thermal")
            temp = (data["gamma"] - 1) * thermal / mass
            t = float(data["time"])
        for row, (values, cmap, limits, label) in enumerate((
                (rho, db.cmap("density"), (.001, 10), r"Density $\rho$"),
                (temp, cmr.ember, (.1, 1000), r"Temperature $P/\rho$"))):
            if not np.all(np.isfinite(values) & (values > 0)):
                raise ValueError(f"{path} contains invalid {label} values")
            ax = axes[row, col]
            cells = PolyCollection(polygons, array=values, cmap=cmap, norm=LogNorm(*limits),
                                   edgecolors="none", antialiased=False, rasterized=True)
            ax.add_collection(cells)
            ax.add_patch(Circle((.5, .5), RADIUS, fill=False, lw=.9, ls="--", color="white"))
            ax.set(xlim=(.25, .75), ylim=(.25, .75), aspect="equal",
                   xticks=(.3, .5, .7), yticks=(.3, .5, .7))
            if row == 0:
                map_label(ax, f"{title}  $t={t:g}$")
            else:
                ax.set_xlabel(r"$x/L$")
            if col == 0:
                ax.set_ylabel(r"$y/L$")
            if col == 4:
                db.shared_colorbar([a.collections[0] for a in axes[row]], layout_axes=axes[row],
                                   extend="both", label=label)
    save(fig, folder / "ism")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=Path("output/superbubble_ism96"))
    draw(parser.parse_args().folder)
