"""Direct comparison of the hot-flow startup wave and disk mesh at equal ages."""

import argparse
from pathlib import Path

import cmasher as cmr
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.colors import LogNorm, SymLogNorm
from scipy.spatial import cKDTree

from movingmesh.visualization.animate_rotating_flow import HEIGHT, WIDTH, encode, fields, pixels
from movingmesh.analysis.flow_interface import case_folder
from movingmesh.analysis.flow_waves import ROOT
from movingmesh.cgm import Flow, TCIRC, TVIR
from movingmesh.cylmesh import Mesh
from movingmesh.visualization.plotting import db

COLUMNS = [("original", "Original ICs, mass"), ("rotating", "Coupled ICs, mass"),
           ("mix0625", r"Coupled, $\beta=1/16$"), ("mix25", r"Coupled, $\beta=1/4$"),
           ("fine", r"Coupled, mass, $N=256$")]


def canvas(root, columns=COLUMNS):
    """Top row shows the halo velocity change. Bottom row shows actual Voronoi faces."""
    flow = Flow(.1)
    fig, axes = db.subplots(2, 5, figsize=(16, 9), dpi=160, layout="none", sharex="row", sharey="row")
    size, gap, margin = 422, 34, 115
    end = margin+5*size+4*gap

    def box(x, y, w, h):
        return [x/WIDTH, 1-(y+h)/HEIGHT, w/WIDTH, h/HEIGHT]

    fig.text(margin/WIDTH, 1-41/HEIGHT, r"Subsonic inflow     $R_{\rm sonic}/R_{\rm circ}=0.1$",
             va="center", fontsize=21)
    fig.text(.5, 1-43/HEIGHT, r"$N=128$ unless indicated", ha="center", va="center",
             color=".75", fontsize=14)
    stamp = fig.text(end/WIDTH, 1-41/HEIGHT, "", ha="right", va="center", fontsize=21)
    full_xy, inside = pixels(size, True)
    radii = np.arange(2., 100., .5)
    mu = 2*(np.arange(256)+.5)/256-1
    shells = radii[:, None, None]*np.column_stack((np.sqrt(1-mu**2), mu))
    images, patches = [], []
    profile = fig.add_axes(box(margin+60, 1115, 1004, 217))
    history = fig.add_axes(box(end-1004, 1115, 1004, 217))
    profile.set(xlim=(2., 100.), xlabel=r"$r/R_{\rm circ}$",
                ylabel=r"$\langle\Delta v_r\rangle/v_c$", ylim=(-.23, .23))
    profile.set_yscale("symlog", linthresh=.01)
    db.format_axis(profile.yaxis, "decimal", ticks=[-.1, -.01, 0., .01, .1])
    history.set(xlim=(0., 16.), ylim=(0., 1.2), xticks=np.arange(0., 17., 2.),
                xlabel=r"$t/t_{\rm circ}$", ylabel=r"$\dot M_\star/\dot M_0$")
    history.axhline(1., color=".55", ls=":", lw=1.)
    profile.axhline(0., color=".55", ls=":", lw=1.)
    cursor = history.axvline(0., color="white", lw=1.)
    tracks = []
    for k, (name, title) in enumerate(columns):
        folder = case_folder(root, name, .1)
        h = np.genfromtxt(folder/"history.csv", delimiter=",", names=True)
        with np.load(folder/"initial.npz") as z:
            ic = str(z.get("ic", "legacy"))
            segments = int(z["segments"])
        x = margin+k*(size+gap)
        fig.text((x+.5*size)/WIDTH, 1-112/HEIGHT, title, color=f"C{k}",
                 fontsize=14, va="center", ha="center")
        a, b = axes[:, k]
        a.set_position(box(x, 148, size, size))
        a.set(xticks=[-80, -40, 0, 40, 80], yticks=[-100, -50, 0, 50, 100])
        images.append(a.imshow(np.zeros((2, 2)), origin="lower", interpolation="nearest",
                               extent=(-100, 100, -100, 100), cmap=db.cmap("signed-velocity"),
                               norm=SymLogNorm(.005, vmin=-.1, vmax=.1)))
        b.set_position(box(x, 713, size, size*.8/1.3))
        art = PolyCollection([], cmap=cmr.ember, norm=LogNorm(.015, 1.6),
                             edgecolors=(1., 1., 1., .48), lw=.35)
        art.set_array(np.array([1.]))
        patches.append(b.add_collection(art))
        b.set(xlim=(0., 1.3), ylim=(-.4, .4), xticks=[0., .3, .6, .9, 1.2],
              yticks=[-.4, -.2, 0., .2, .4], aspect="equal")
        for ax in (a, b):
            ax.tick_params(labelsize=10, labelleft=k == 0)
            if k == 0:
                ax.set_ylabel(r"$z/R_{\rm circ}$")
        style = dict(color=f"C{k}", lw=1.8, ls="--" if name == "fine" else "-")
        radial, = profile.plot([], [], **style)
        sink, = history.plot([], [], **style)
        rate = np.diff(h["mass_star"])/np.diff(h["time"])/flow.mdot
        times = .5*(h["time"][:-1]+h["time"][1:])/TCIRC
        tracks.append((folder, h, ic, segments, radial, sink, times, rate))
    axes[0, 2].set_xlabel(r"$x/R_{\rm circ}$    ($R=|x|$)")
    axes[1, 2].set_xlabel(r"$R/R_{\rm circ}$")
    for objects, y, height, label, ticks in (
            (images, 148, size, r"$\Delta v_r/v_c$", [-.1, -.01, 0., .01, .1]),
            (patches, 713, size*.8/1.3, r"$T/T_{\rm vir}$", [.02, .05, .1, .3, 1.])):
        cax = fig.add_axes(box(end+32, y, 17, height))
        cb = db.shared_colorbar(objects, cax=cax, label=label, orientation="vertical")
        db.format_axis(cb, "decimal", ticks=ticks)
        cb.ax.tick_params(labelsize=10)
    db.polish(fig)
    db.audit(fig, strict=True, ignore=("figure.size", "figure.dpi"))
    moving = [*images, *patches, stamp, cursor, *(a for row in tracks for a in row[4:6])]
    for artist in moving:
        artist.set_visible(False)
    fig.canvas.draw()
    background = fig.canvas.copy_from_bbox(fig.bbox)
    for artist in moving:
        artist.set_visible(True)

    def draw(index):
        fig.canvas.restore_region(background)
        for k, (folder, h, ic, segments, radial, sink, times, rate) in enumerate(tracks):
            with np.load(folder.parent/"movies"/"frames"/folder.name/f"{index:04d}.npz") as z:
                data = dict(z)
            assert data["time"] == h["time"][index] and data["step"] == h["step"][index]
            tree = cKDTree(data["points"])
            dv = fields(data, flow, True, ic)[-1]
            half = np.full(inside.shape, np.nan)
            half[inside] = dv[tree.query(full_xy)[1]]
            im = images[k]
            im.set_data(np.column_stack((half[:, ::-1], half)))
            im.axes.draw_artist(im)
            mesh = Mesh.sphere(data["points"], 100., segments,
                               incremental=data.get("solver", "reference") != "reference")
            np.testing.assert_allclose(mesh.centroid, data["centroid"], atol=2.e-13)
            cells = np.flatnonzero(np.linalg.norm(mesh.centroid, axis=1) < 2.5)
            polygons = mesh.polygons
            art = patches[k]
            art.set_verts([polygons[i] for i in cells])
            art.set_array(data["q"][cells, 4]/data["q"][cells, 0]/TVIR)
            art.axes.draw_artist(art)
            radial.set_data(radii, dv[tree.query(shells)[1]].mean(axis=1))
            profile.draw_artist(radial)
            sink.set_data(times[:index], rate[:index])
            history.draw_artist(sink)
        stamp.set_text(rf"$t/t_{{\rm circ}}={index/128:.3f}$")
        fig.draw_artist(stamp)
        cursor.set_xdata([index/128]*2)
        history.draw_artist(cursor)
        return fig.canvas.buffer_rgba()

    return fig, draw


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    with db.style_context(theme="talk", font="fira"):
        figure, draw = canvas(args.root)
        encode(args.root/"diagnostics"/"wave_and_disk.mp4", (draw(i) for i in range(0, 2049, 2)))
        plt.close(figure)
