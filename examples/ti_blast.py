"""Thermal instability and a single thermal explosion in the same periodic box."""

from pathlib import Path
import subprocess

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter
from matplotlib.colors import LogNorm
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from movingmesh.adapt import measure
from movingmesh.box import GAMMA, initial
from movingmesh.hydro import step, timestep
from movingmesh.sources import MODES, kick
from movingmesh.superbubble import weights
from movingmesh.visualization.plotting import db

ROOT = Path("output/ti_blast")
N = 128
COOLING_TIME = .02
BLAST_TIME = .24
BLAST_ENERGY = 3.
END = .336
BEFORE, AFTER = 120, 180
NO_DRIVING = np.zeros((2, len(MODES)))


def record():
    ROOT.mkdir(parents=True, exist_ok=True)
    mesh, U = initial(N, np.random.default_rng(7))
    # Correlate the isobaric seed over a few cells. Keep unit mean density.
    noise = np.log(U[:, 0] / mesh.volume).reshape(N, N)
    smooth = gaussian_filter(noise, sigma=1.7, mode="wrap").ravel()
    mass = mesh.volume * np.exp(.10 * smooth / smooth.std())
    U[:, 0] = mass / mass.sum()
    initial_energy = U[:, -1].sum()
    t = heat = 0.
    frame = steps = 0
    for start, stop, count in [(0., BLAST_TIME, BEFORE), (BLAST_TIME, END, AFTER)]:
        if start == BLAST_TIME:
            # Area overlap with the central disk. No reset, mass or momentum source.
            U = U.copy()
            U[:, -1] += BLAST_ENERGY * weights(mesh)
        for target in np.linspace(start, stop, count + 1):
            while t < target:
                dt = min(timestep(mesh, U, GAMMA), target - t)
                first, _, h1 = kick(mesh, U, NO_DRIVING, dt/2, GAMMA, 0., COOLING_TIME)
                mesh, U = step(mesh, first, dt, GAMMA)
                U, _, h2 = kick(mesh, U, NO_DRIVING, dt/2, GAMMA, 0., COOLING_TIME)
                heat += h1 + h2
                t += dt
                steps += 1
            np.savez(ROOT / f"frame{frame:03d}.npz", time=t, points=mesh.points,
                     volume=mesh.volume, U=U, heat=heat)
            if frame % 10 == 0 or t == stop:
                print(f"Frame {frame}   t={t:.5f}   steps={steps}", flush=True)
            frame += 1
    np.testing.assert_allclose(U.sum(axis=0), [1., 0., 0., initial_energy + heat + BLAST_ENERGY],
                               atol=1.e-11, rtol=0.)


def movie_canvas():
    """Draw the same physical square and fixed logarithmic scales in every frame."""
    db.use(theme="talk", font="fira")
    fig, axes = db.subplots(1, 2, figsize=(12.5, 7.5), dpi=128, layout="none")
    title = fig.text(.018, .949, "", va="center", fontsize=24, weight="bold")
    clock = fig.text(.982, .949, "", ha="right", va="center", fontsize=19)
    size = 760
    pixel = (np.arange(size) + .5) / size
    xy = np.stack(np.meshgrid(pixel, pixel), axis=-1)
    layers = []
    for ax, left, label, cmap, ticks in [
            (axes[0], 28, "Density", "cmr.ocean", [.1, .3, 1, 3, 10]),
            (axes[1], 812, "Temperature", "cmr.sunburst", [.1, 1, 10, 100])]:
        ax.set_position([left/1600, 100/960, size/1600, size/960])
        layer = ax.imshow(np.ones((size, size)), origin="lower", interpolation="nearest",
                          cmap=db.cmap(cmap), norm=LogNorm(ticks[0], ticks[-1]))
        db.naked(ax, fill_canvas=False)
        layers.append(layer)
        bar = fig.add_axes([(left + 224)/1600, 60/960, 507/1600, 17/960])
        cb = db.colorbar(layer, cax=bar, orientation="horizontal", ticks=ticks, extend="both")
        cb.set_label(label, fontsize=16, va="center", ha="left", weight="bold")
        bar.xaxis.set_label_coords(left/1600, 53/960, transform=fig.transFigure)
        cb.set_ticks(ticks, labels=[str(t) for t in ticks])
        cb.outline.set_visible(False)
        cb.ax.minorticks_off()
        cb.ax.tick_params(labelsize=13, length=0, pad=4)
    db.polish(fig)

    def draw(frame):
        with np.load(ROOT / f"frame{frame:03d}.npz") as data:
            U = data["U"]
            rho = U[:, 0] / data["volume"]
            temperature = (GAMMA - 1) * measure(U, "thermal") / U[:, 0]
            # Nearest periodic generator is the Voronoi cell that contains this pixel.
            tree = cKDTree(data["points"], boxsize=1.)
            cells = tree.query(xy, workers=4)[1]
            for layer, field in zip(layers, [rho, temperature]):
                layer.set_data(field[cells])
            if frame <= BEFORE:
                title.set_text("Thermal instability")
            elif frame == BEFORE + 1:
                title.set_text("Central heat pulse")
            else:
                title.set_text("Blast wave")
            clock.set_text(f"t = {data['time']:.4f}")

    return fig, draw


def render():
    fig, draw = movie_canvas()
    movie = ROOT / "ti-blast.mp4"
    writer = FFMpegWriter(fps=24, codec="libx264",
                          extra_args=["-pix_fmt", "yuv420p", "-crf", "21", "-movflags", "+faststart"])
    last = BEFORE + AFTER + 1
    with writer.saving(fig, str(movie), dpi=fig.dpi):
        for frame in range(last + 1):
            draw(frame)
            if frame in (0, BEFORE + 1, last):
                db.audit(fig, strict=True, ignore=("figure.size", "figure.dpi"))
            # Hold the instant of injection for half a second and the last frame for one.
            for _ in range({BEFORE + 1: 12, last: 24}.get(frame, 1)):
                writer.grab_frame()
    plt.close(fig)
    preview = ("fps=10,scale=720:-2:flags=area,split[a][b];"
               "[a]palettegen=max_colors=96[p];[b][p]paletteuse=dither=none")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", movie, "-filter_complex",
                    preview, "-loop", "0", ROOT / "ti-blast.gif"], check=True)


if __name__ == "__main__":
    record()
    render()
