"""Check matched R-z cooling flows and measure the cold layer in saved cells."""

import csv
from pathlib import Path

import cmasher as cmr
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LogNorm, Normalize
from matplotlib.tri import Triangulation
from scipy.spatial import cKDTree

from movingmesh.problems import cooling_flow as flow
from movingmesh import cylindrical as cyl
from movingmesh.visualization.plotting import db, map_label, save
from movingmesh.benchmarks.validate_cylindrical import audit

ROOT = flow.ROOT
LATE = Path("output/cooling_flow_late")


def layer(m, q, threshold=.08):
    """Moments of piecewise-constant density, including each cell's internal width."""
    R, z = m.centroid.T
    rho, vphi = q[:, 0], q[:, 2]
    cold = q[:, 4] < threshold*rho
    mass = rho*m.volume*cold
    # Integrate R^3 and R z^2 by Green's theorem on each counterclockwise
    # polygon. Three Gauss points are exact for the quartic edge polynomials.
    x, w = np.polynomial.legendre.leggauss(3)
    r, h = (m.mid[:, None]+.5*m.delta[:, None]*x[:, None]).transpose(2, 0, 1)
    dz = m.delta[:, 1]
    V = np.pi*m.net(dz*(r**2 @ (.5*w)))
    np.testing.assert_allclose(V, m.volume, rtol=1.e-10, atol=1.e-15)
    radial = .5*np.pi*m.net(dz*(r**4 @ (.5*w)))
    vertical = np.pi*m.net(dz*((r*h)**2 @ (.5*w)))
    # Count cold cells intersected by the vertical line at half a core radius.
    a = m.mid[:, 0]-.5*abs(m.delta[:, 0])
    b = m.mid[:, 0]+.5*abs(m.delta[:, 0])
    lo, hi = np.full(len(q), np.inf), np.zeros(len(q))
    for ids in (m.i, m.j):
        np.minimum.at(lo, ids, a)
        np.maximum.at(hi, ids, b)
    through = (lo <= .5*flow.CORE) & (.5*flow.CORE < hi)
    vc2 = R**2/(flow.CORE**2+R**2+z**2)
    total = mass.sum()
    return dict(threshold=threshold, cells=int(cold.sum()), vertical_cells=int((through & cold).sum()),
                mass=total, mass_fraction=total/(rho@m.volume),
                rms_R=np.sqrt((cold*rho)@radial/total) if total else 0.,
                rms_z=np.sqrt((cold*rho)@vertical/total) if total else 0.,
                centrifugal_fraction=mass@(vphi**2)/(mass@vc2) if total else 0.)


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def summarize():
    results, layers = [], []
    for root in (ROOT, LATE):
        for path in sorted(root.glob("*/*/*/final.npz")):
            h = np.genfromtxt(path.with_name("history.csv"), names=True, delimiter=",")
            with np.load(path) as data:
                n, bz = int(path.parents[1].name), float(data["bz"])
                case = str(data["case"])
                assert path.parent.name == case
                assert float(data["time"]) == h["time"][-1]
                assert np.all(np.diff(h["time"]) > 0)
                m = cyl.Mesh.rz(n, 2*n, zlim=(-1., 1.)).rebuild(data["points"])
                grid = cyl.Field(m, data["a"]) if bz else m
                q, U = data["q"], data["U"]
                np.testing.assert_allclose(m.volume, data["volume"], rtol=1.e-12)
                np.testing.assert_allclose(m.centroid, data["centroid"], atol=1.e-14)
                np.testing.assert_allclose(cyl.primitive(grid, U, flow.GAMMA), q, atol=1.e-13)
                _, U0 = flow.initial(n, float(data["rotation"]), bz)
                np.testing.assert_array_equal(U0, data["U0"])
                np.testing.assert_allclose(data["phi"], flow.potential(*m.centroid.T))
                # Normalize by M0 Rmax v0 = M0 when there is no initial spin.
                Lscale = abs(h["angular"][0]) or h["mass"][0]
                np.testing.assert_allclose(U[:, 0].sum()+h["mass_out"][-1], U0[:, 0].sum(), rtol=3.e-13)
                np.testing.assert_allclose(U[:, 2].sum()+h["angular_out"][-1], U0[:, 2].sum(),
                                           rtol=0., atol=3.e-13*Lscale)
                energy = U[:, 4].sum()+U[:, 0] @ data["phi"]
                np.testing.assert_allclose(energy+h["radiated"][-1]+h["energy_out"][-1],
                                           h["total"][0], rtol=3.e-13)
                params = dict(n=n, bz=bz, case=case, time=h["time"][-1],
                              criterion=str(data.get("criterion", "none")))
                splits = int(h["splits"][-1]) if "splits" in h.dtype.names else 0
                merges = int(h["merges"][-1]) if "merges" in h.dtype.names else 0
                assert len(U) == len(U0)+splits-merges
                updates = int(h["cells"][:-1].sum()) if "cells" in h.dtype.names else len(U)*(len(h)-1)
                row = dict(**params, steps=len(h)-1, core_density=h["core_density"][-1],
                           cells=len(U), cell_updates=updates, splits=splits, merges=merges,
                           core_temperature=h["core_temperature"][-1], core_vr=h["core_vr"][-1],
                           peak_density=h["peak_density"][-1], radiated=h["radiated"][-1],
                           mass_out=h["mass_out"][-1], angular_out=h["angular_out"][-1],
                           energy_out=h["energy_out"][-1], peak_speed=h["max_meridional"].max(),
                           mass_error=max(abs(h["mass_error"])),
                           angular_error=max(abs(h["angular_error"]))*h["mass"][0]/Lscale,
                           energy_error=max(abs(h["energy_error"])),
                           peak_relative=max(h["relative_divB"]), final_independent=audit(data) if bz else 0.)
                assert max(row[k] for k in ("mass_error", "angular_error", "energy_error")) < 1.e-11
                assert row["peak_relative"] < 64*np.finfo(float).eps
                results.append(row)
                if root == LATE:
                    for threshold in (.06, .08, .10):
                        layers.append(dict(**params, **layer(m, q, threshold)))
    write(ROOT/"summary.csv", results)
    if layers:
        write(LATE/"layer.csv", layers)


def images(n=64):
    """Piecewise-constant Voronoi maps on a common physical window."""
    fig, axes = db.subplots(2, 4, figsize=(12.0, 6.5), layout="constrained", sharex=True, sharey=True)
    specs = [
        (db.cmap("density"), LogNorm(.12, 12.), r"Density $\rho$"),
        (cmr.ember, Normalize(.03, .46), r"Temperature $P/\rho$"),
        (cmr.ocean, Normalize(0., .67), r"Rotation speed $v_\phi$"),
        (db.cmap("signed-velocity"), Normalize(-.26, .26), r"Radial velocity $v_r$"),
    ]
    x = (np.arange(640)+.5)*.5/640
    extent = (0., .5, -.25, .25)
    X, Y = np.meshgrid(x, x-.25)
    samples = np.stack((X, Y), axis=-1)
    panels = [[], [], [], []]
    for k, root in enumerate((ROOT, LATE)):
        with np.load(root/"hydro"/str(n)/"cooling"/"final.npz") as z:
            index = cKDTree(z["points"]).query(samples)[1]
            rho, u, v, w, p = z["q"].T
            r, h = z["centroid"].T
            vr = (r*u+h*w)/np.hypot(r, h)
            for j, values in enumerate((rho, p/rho, v, vr)):
                ax = axes[k, j]
                cmap, norm, _ = specs[j]
                panels[j].append(ax.imshow(values[index], extent=extent, origin="lower", cmap=cmap,
                                           norm=norm, interpolation="nearest", aspect="equal"))
                if j == 0:
                    ax.set_ylabel(r"$z$")
                    map_label(ax, f"$t={float(z['time']):g}$")
                if k == 1:
                    ax.set_xlabel(r"$R$")
                ax.set_xticks([0., .1, .2, .3, .4, .5])
                ax.set_yticks([-.2, -.1, 0., .1, .2])
    for j, group in enumerate(panels):
        bar = db.shared_colorbar(group, label=specs[j][2], location="top", layout_axes=axes[:, j])
        if j == 0:
            db.format_axis(bar, "decimal", ticks=[.2, .5, 1., 2., 5., 10.])
    save(fig, ROOT/"meridional")


def disk(models, name):
    """Inspect how many actual moving cells resolve the cold midplane."""
    fig, axes = db.subplots(1, len(models), figsize=(10., 3.05), layout="constrained", sharex=True, sharey=True)
    x = (np.arange(800)+.5)*.24/800
    samples = np.stack(np.meshgrid(x, x[:400]-.06), axis=-1)
    maps = []
    for (model, n, label), ax in zip(models, axes):
        with np.load(LATE/model/str(n)/"cooling"/"final.npz") as d:
            m = cyl.Mesh.rz(n, 2*n, zlim=(-1., 1.)).rebuild(d["points"])
            rho = d["q"][:, 0]
            index = cKDTree(m.points).query(samples)[1]
            maps.append(ax.imshow(rho[index], extent=(0., .24, -.06, .06), origin="lower",
                                  cmap=db.cmap("density"), norm=LogNorm(.3, 12.), interpolation="nearest"))
            # Draw the true shared edges, just once per face.
            use = ((m.mid[:, 0]-.5*abs(m.delta[:, 0]) < .24)
                   & (abs(m.mid[:, 1])-.5*abs(m.delta[:, 1]) < .06))
            ends = m.mid[use, None]+m.delta[use, None]*np.array([[-.5], [.5]])
            ax.add_collection(LineCollection(ends, colors="0.09", lw=.32, alpha=.68), autolim=False)
            ax.set(xlim=(0., .24), ylim=(-.06, .06), xlabel=r"$R$", xticks=np.arange(5)*.05,
                   yticks=[-.05, 0., .05])
            map_label(ax, label)
    axes[0].set_ylabel(r"$z$")
    bar = db.shared_colorbar(maps, location="top", layout_axes=axes, label=r"Density $\rho$")
    db.format_axis(bar, "decimal", ticks=[.3, .5, 1., 2., 5., 10.])
    save(fig, LATE/name)


def winding():
    """Toroidal field and poloidal flux surfaces in the magnetized cooling flow."""
    with np.load(LATE/"bz0.05"/"64"/"cooling"/"final.npz") as d:
        R = d["centroid"][:, 0]
        q, b0 = d["q"], float(d["bz"])
        fig, axes = db.subplots(1, 3, figsize=(10., 4.05), layout="constrained", sharex=True, sharey=True)
        fig.get_layout_engine().set(h_pad=.12)
        x = (np.arange(800)+.5)*.4/800
        index = cKDTree(d["points"]).query(np.stack(np.meshgrid(x, x-.2), axis=-1))[1]
        panels = [
            (q[:, 0], db.cmap("density"), LogNorm(.2, 12.), r"Density $\rho$"),
            (q[:, 2]/R, cmr.ocean, Normalize(0., 6.1), r"Angular speed $\Omega$"),
            (q[:, 6]/b0, db.cmap("diverging"), Normalize(-2.1, 2.1), r"Toroidal field $B_\phi/B_{z,0}$"),
        ]
        for ax, (values, cmap, norm, label) in zip(axes, panels):
            pic = ax.imshow(values[index], origin="lower", extent=(0., .4, -.2, .2), cmap=cmap, norm=norm,
                            interpolation="nearest")
            cb = db.colorbar(pic, location="top", layout_axes=ax, label=label)
            if ax is axes[0]:
                db.format_axis(cb, "decimal", ticks=[.2, .5, 1., 2., 5., 10.])
            ax.set(xlabel=r"$R$", xticks=np.arange(5)*.1, yticks=np.arange(-2, 3)*.1)
        axes[0].set_ylabel(r"$z$")
        # Triangulate each cell with its own site. The fitted flux potential
        # on every shared edge then agrees for both incident triangles.
        xy = np.vstack((d["vertex"], d["points"]))
        inside = d["face_kind"] == 0
        a, b = d["face_start"], d["face_end"]
        center = len(d["vertex"])+np.r_[d["face_i"], d["face_j"][inside]]
        triangles = np.column_stack((center, np.r_[a, b[inside]], np.r_[b, a[inside]]))
        flux = np.r_[-d["vertex_a"]/np.pi, d["points"][:, 0]**2*d["a"]]/b0
        tri = Triangulation(*xy.T, triangles=triangles)
        axes[-1].tricontour(tri, flux, levels=(np.arange(1, 12)*.04)**2, colors="0.15", linewidths=.7)
        axes[-1].set(xlim=(0., .4), ylim=(-.2, .2))
        save(fig, LATE/"winding")


if __name__ == "__main__":
    summarize()
    images()
    winding()
    disk([("hydro", n, rf"${n}\times{2*n}$") for n in (32, 64, 128)], "disk")
    disk([("bz0.05", 64, "Fixed count"), ("mass_bz0.05", 64, "Mass target"),
          ("thermal_bz0.05", 64, "Thermal target")], "targets")
