"""Check four driven/control pairs and compare energy, cost and source resolution."""

import argparse
import csv
from pathlib import Path

import cmasher as cmr
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.colors import LogNorm
from matplotlib.patches import Circle

from movingmesh.analysis.compare import midplane
from movingmesh.adapt import measure
from movingmesh.mesh import build
from movingmesh.superbubble import SCHEMES, weights
from movingmesh.visualization.plotting import db, map_label, save

LABELS = ("Mass", "Thermal energy", "Mass + energy cap", "Tracer-weighted cap")
_green, _orange, _purple, _pink = db.colors("dark2", 4)
COLORS = (_orange, _purple, _green, _pink)


def load(folder, scheme, kind):
    path = folder / scheme / kind
    with (path / "history.csv").open() as f:
        # All columns are numeric. Keep the long radial histories in flat arrays.
        fields = [(key, float) for key in f.readline().strip().split(",")]
        h = np.loadtxt(f, dtype=fields, delimiter=",", ndmin=1)
    with np.load(path / "final.npz") as snapshot:
        r = dict(snapshot)
    # Snapshots from the inviscid solver predate the two transport fields.
    for key in ("conductivity", "viscosity", "parallel_conductivity"):
        r[key] = r[key].item() if key in r else 0.
    r.setdefault("remap_order", 1)
    r.setdefault("target_scale", 1.)
    assert r["scheme"] == scheme and r["time"] == h["time"][-1]
    assert (r["power"] > 0 if kind == "driven" else r["power"] == 0)
    assert h["time"][0] == 0 and np.all(np.diff(h["time"]) > 0)
    assert np.all(np.diff(h["radiated"]) >= 0)
    inserts = h["inserted"] if "inserted" in h.dtype.names else 0
    r.setdefault("initial_cells",int(r["n"])**r["points"].shape[1])
    np.testing.assert_array_equal(h["cells"], r["initial_cells"] + h["splits"] - h["merges"] + inserts)
    assert h["updates"][-1] == h["cells"][:-1].sum()
    np.testing.assert_allclose(h["injected"], r["power"] * h["time"], atol=1e-14)
    dm = h["injected"] * (r["gamma"] - 1) / r["wind_T"]
    np.testing.assert_allclose(h["tag"], dm, rtol=0, atol=1e-12)
    np.testing.assert_allclose(h["mass"] - h["mass"][0], dm, rtol=0, atol=1e-12)
    np.testing.assert_allclose(h["residual"], 0, atol=1e-12)
    dim = r["points"].shape[1]
    if dim == 1:
        columns = ("mass", "momentum_r", "energy")
    else:
        columns = ("mass", "px", "py", "pz", "energy") if dim == 3 else ("mass", "px", "py", "energy")
        np.testing.assert_allclose([h["px"]-h["px"][0], h["py"]-h["py"][0]], 0, atol=1e-12)
        if dim == 3:
            np.testing.assert_allclose(h["pz"], h["pz"][0], atol=1e-12, rtol=0.)
    if "mhd_U" in r:
        columns = columns + ("tag",) if dim == 3 else ("mass", "px", "py", "pz", "energy", "Bz_integral", "tag")
        np.testing.assert_allclose(r["mhd_U"].sum(axis=0), [h[k][-1] for k in columns], atol=1e-12)
        for key in ("pz", "Bz_integral"):
            np.testing.assert_allclose(h[key], h[key][0], atol=1e-12, rtol=0.)
        np.testing.assert_allclose(r["U"][:, 4].sum()+h["magnetic"][-1], h["energy"][-1],
                                   atol=1e-12, rtol=0.)
        assert np.max(h["divB_relative"]) <= 64*np.finfo(float).eps
    else:
        np.testing.assert_allclose(r["U"].sum(axis=0), [h[k][-1] for k in columns], atol=1e-12)
    assert np.all((r["tag"] >= -1e-14) & (r["tag"] <= r["U"][:, 0] + 1e-14))
    return h, r


def draw(folder):
    fig, (energy, source, cost) = db.subplots(1, 3, figsize=(13.3, 4.5),
                                             width_ratios=(1.25, 1, .92), layout="constrained")
    maps, axes = db.subplots(1, 4, figsize=(13, 3.9), layout="constrained")
    temperatures = []
    rows = []
    for i, (scheme, label, color) in enumerate(zip(SCHEMES, LABELS, COLORS)):
        h, r = load(folder, scheme, "driven")
        c, control = load(folder, scheme, "control")
        if i == 0:
            ref = r
            dim = r["points"].shape[1]
            columns = ("mass", "px", "py", "pz", "energy") if dim==3 else ("mass", "px", "py", "energy")
            n_cells = int(ref["initial_cells"])
            ism = bool(ref.get("ambient_time", 0))
            if ism:
                # An added background field and source insertion can each add a subdirectory.
                candidates = (d / "initial.npz" for d in (folder, *folder.parents))
                with np.load(next((p for p in candidates if p.is_file()), folder / "initial.npz")) as initial:
                    initial_U = initial["U"]
                    initial_T = (ref["gamma"]-1) * measure(initial_U, "thermal") / initial_U[:, 0]
                    initial_area = initial["volume"][initial_T > 10].sum()
                    if "mhd_U" in initial:
                        values = initial["mhd_U"]
                        initial_total = (values if dim==3 else values[:, [0,1,2,4]]).sum(axis=0)
                    else:
                        initial_total = initial_U.sum(axis=0)
                        if "mhd_U" in ref:
                            initial_total[-1] += h["magnetic"][0]
        for key in ("n", "time", "seed", "gamma", "cold", "contrast", "cavity", "radius",
                    "cooling", "wind_T", "m0", "e0", "T_star", "f_crit", "conductivity", "viscosity",
                    "parallel_conductivity", "remap_order", "target_scale"):
            assert r[key] == control[key] == ref[key], f"Mismatch in {key}"
        assert r["power"] == ref["power"]
        for key in ("initial_id", "ambient_time"):
            assert r.get(key) == control.get(key) == ref.get(key), f"Mismatch in {key}"
        for run in (h, c):
            np.testing.assert_allclose(run["mass"][0], n_cells*ref["m0"], rtol=0, atol=1e-12)
            # Insertion precedes the first history row. Its conservative
            # remap can repartition magnetic, kinetic and thermal energy.
            if "inserted" in run.dtype.names and run["inserted"][0]:
                for key in ("thermal", "energy"):
                    np.testing.assert_allclose(run[key][0], h[key][0], rtol=0, atol=1e-12)
            else:
                np.testing.assert_allclose(run["thermal"][0], n_cells*ref["e0"], rtol=0, atol=1e-12)
            if ism:
                np.testing.assert_allclose([run[k][0] for k in columns],
                                           initial_total, rtol=0, atol=1e-12)
                assert np.all(np.diff(run["heating"]) >= 0)
        t, injected = h["time"][1:], h["injected"][1:]
        retained = h["energy"][1:] - np.interp(t, c["time"], c["energy"])
        excess = h["radiated"][1:] - np.interp(t, c["time"], c["radiated"])
        extra_heat = h["heating"][1:] - np.interp(t, c["time"], c["heating"]) if ism else 0.
        np.testing.assert_allclose(retained + excess - extra_heat, injected, rtol=0, atol=1e-12)
        eta = retained / injected
        thermal = (h["thermal"][-1] - c["thermal"][-1]) / injected[-1]
        magnetic = (h["magnetic"][-1] - c["magnetic"][-1])/injected[-1] if "mhd_U" in r else 0.
        style = ("-", "-", "--", "-.")[i]
        energy.plot(t, 100 * eta, color=color, lw=2, ls=style, label=f"{label}  {eta[-1]:.1%}")
        source.plot(h["time"], h["source_neff"], color=color, lw=1.8, ls=style)
        wall = h["wall_s"][-1]
        work = h["updates"][-1] / 1e6 if ism else wall
        cost.barh(i, work, color=color, height=.55)
        cost.annotate(f"{work:.2f} M" if ism else f"{wall:.1f} s", (work, i),
                      xytext=(5, 0), textcoords="offset points",
                      va="center", fontsize=10)

        mesh = build(r["points"])
        w = weights(mesh)
        np.testing.assert_allclose(1 / (w @ w), h["source_neff"][-1])
        T = (r["gamma"] - 1) * measure(r["U"], "thermal") / r["U"][:, 0]
        assert T.min() > 0
        ax = axes[i]
        colors = dict(cmap=cmr.ember,norm=LogNorm(1, 1000/r["cold"]))
        if dim==3:
            section = midplane(mesh.points,.32,.68)
            cells = ax.imshow(T[section]/r["cold"],origin="lower",interpolation="nearest",
                              extent=(.32,.68,.32,.68),**colors)
        else:
            cells = PolyCollection(mesh.polygons,array=T/r["cold"],edgecolors="#8495a883",linewidth=.3,**colors)
            ax.add_collection(cells)
        temperatures.append(cells)
        ax.add_patch(Circle((.5, .5), float(r["radius"]), fill=False, color="#17263c",
                                ls="--", lw=1.2))
        ax.set(xlim=(.32, .68), ylim=(.32, .68), aspect="equal", xticks=[], yticks=[])
        db.naked(ax, fill_canvas=False)
        map_label(ax, label)
        map_label(ax, f"{(w > 0).sum()} source cells  ·  {eta[-1]:.1%} retained",
                  loc="lower left", fontsize=9)

        row = dict(scheme=scheme, conductivity=r["conductivity"], viscosity=r["viscosity"],
                   retention=eta[-1], thermal_fraction=thermal,
                   kinetic_fraction=eta[-1]-thermal-magnetic, injected=injected[-1],
                   radiated=h["radiated"][-1], control_radiated=c["radiated"][-1],
                   excess_radiated=excess[-1], source_cells=int((w > 0).sum()),
                   source_neff=h["source_neff"][-1], hot_cells_T_gt_10=int((T > 10).sum()),
                   wall_s=wall, cpu_s=h["cpu_s"][-1], control_wall_s=c["wall_s"][-1],
                   remap_steps=np.count_nonzero(np.diff(h["splits"] + h["merges"])),
                   max_abs_residual=np.max(abs(h["residual"])))
        if "mhd_U" in r:
            row.update(magnetic_fraction=magnetic,
                       max_relative_divB=max(h["divB_relative"].max(), c["divB_relative"].max()))
        if ism:
            area = r["volume"][T > 10].sum()
            row.update(heating=h["heating"][-1], control_heating=c["heating"][-1],
                       net_excess_loss=excess[-1]-extra_heat[-1])
            if dim==3:
                row.update(hot_volume=area,hot_volume_ratio=area/initial_area,
                           hot_radius=np.cbrt(.75*area/np.pi))
            else:
                row.update(hot_area=area,hot_area_ratio=area/initial_area,hot_radius=np.sqrt(area/np.pi))
        for key in ("step", "cells", "updates", "splits", "merges", "retries"):
            row[key] = int(h[key][-1])
        rows.append(row)
        row["wall_vs_mass"] = wall / rows[0]["wall_s"]
        row["updates_vs_mass"] = row["updates"] / rows[0]["updates"]

    fig.legend(loc="outside upper center", ncol=4, frameon=False)
    energy.set(ylabel="Injected energy retained (%)", ylim=(0, max(105, energy.dataLim.ymax * 1.03)))
    source.set(ylabel="Effective cells receiving power", yscale="log")
    for ax in (energy, source):
        ax.set(xlim=(0, float(ref["time"])), xlabel="Time (code units)")
        ax.tick_params(axis="x", pad=6)
    cost.set(ylabel="Refinement criterion",
             xlabel="Cell updates (millions)" if ism else "Wall time (s)", yticks=range(4),
             yticklabels=["Mass", "Thermal", "Hybrid", "Tracer"])
    cost.set_xlim(0, cost.dataLim.xmax * 1.4)
    cost.invert_yaxis()
    db.shared_colorbar(temperatures, pad=.012, label=r"$T / T_{\rm cold}$")
    maps.supxlabel(f"Central 0.36 box lengths at t = {ref['time']:g}   ·   Dashed circles mark the source")
    save(fig, folder / "comparison")
    save(maps, folder / "temperature")
    with (folder / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path("output/superbubble96"))
    draw(parser.parse_args().folder)
