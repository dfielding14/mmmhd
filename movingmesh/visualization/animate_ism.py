"""Replay the thermal run to visualize expansion without changing its CFL steps."""

from pathlib import Path

import cmasher as cmr
import matplotlib.pyplot as plt
import numpy as np
from cmcrameri import cm as cmc
from matplotlib.animation import FFMpegWriter
from matplotlib.collections import PolyCollection
from matplotlib.colors import LogNorm, Normalize

from movingmesh.adapt import measure
from movingmesh.mesh import build
from movingmesh.superbubble import GAMMA, RADIUS, run
from movingmesh.visualization.plotting import db

ROOT = Path("output/superbubble_ism96")
FRAMES = ROOT / "movie"


def record():
    FRAMES.mkdir(exist_ok=True)
    ticks = iter(np.linspace(0, .05, 81))
    target = next(ticks)
    index = 0

    def save(t, mesh, U):
        nonlocal index, target
        if t >= target:
            np.savez(FRAMES / f"frame{index:03}.npz", time=t, points=mesh.points,
                     U=U[:, :-1], tag=U[:, -1], volume=mesh.volume)
            index += 1
            target = next(ticks, np.inf)

    run("thermal", ism=ROOT / "initial.npz", output=FRAMES, observe=save)
    assert index == 81


def render():
    files = sorted(FRAMES.glob("frame*.npz"))
    assert len(files) == 81
    with np.load(files[-1]) as last, np.load(ROOT / "thermal/driven/final.npz") as ref:
        for key in last.files:
            np.testing.assert_array_equal(last[key], ref[key])
    fig, axes = db.subplots(1, 3, figsize=(12, 5.2), layout="constrained")
    clock = db.context(axes[0], "t = 0.00000")
    fig.supxlabel("Thermal energy refinement    ·    Central half of the box    ·    Dashed circle marks the source",
                  fontsize=10)
    layers = []
    for ax, (label, cmap, norm) in zip(axes, (
            (r"Density $\rho$", db.cmap("density"), LogNorm(.001, 10)),
            (r"Temperature $P/\rho$", cmr.ember, LogNorm(.1, 1000)),
            ("Ejecta mass fraction", cmc.batlow, Normalize(0, 1)))):
        layer = PolyCollection([], cmap=cmap, norm=norm, edgecolors="none", antialiased=False)
        ax.add_collection(layer)
        layers.append(layer)
        ax.add_patch(plt.Circle((.5, .5), RADIUS, fill=False, color="white", lw=1, ls="--"))
        ax.set(xlim=(.25, .75), ylim=(.25, .75), aspect="equal", xticks=[], yticks=[])
        db.naked(ax, fill_canvas=False)
        db.colorbar(layer, layout_axes=ax, orientation="horizontal", pad=.05, label=label)

    db.polish(fig)
    db.audit(fig, strict=True, ignore=("figure.size",))
    writer = FFMpegWriter(fps=10, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "17"])
    with writer.saving(fig, str(ROOT / "expansion.mp4"), dpi=140):
        for path in files:
            with np.load(path) as frame:
                U, volume = frame["U"], frame["volume"]
                cells = build(frame["points"]).polygons
                T = (GAMMA - 1) * measure(U, "thermal") / U[:, 0]
                for layer, values in zip(layers, (U[:, 0]/volume, T, frame["tag"]/U[:, 0])):
                    layer.set_verts(cells)
                    layer.set_array(values)
                clock.set_text(f"t = {frame['time']:.5f}")
                writer.grab_frame()
    plt.close(fig)


if __name__ == "__main__":
    record()
    render()
