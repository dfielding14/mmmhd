"""Measure the disk-halo transition directly on axisymmetric Voronoi cells.

The short vertical cuts intersect the actual polygon edges. No display pixels
or interpolated temperatures enter the count of cells in the transition.
"""
import argparse
import csv
from pathlib import Path

import cmasher as cmr
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.colors import LogNorm
from scipy.optimize import brentq
from scipy.spatial import cKDTree

from movingmesh.analysis.flow_waves import ROOT, write_table
from movingmesh.cgm import Flow, GAMMA, TCIRC, TCUT, TVIR
from movingmesh.cylmesh import INNER
from movingmesh.visualization.plotting import db, map_label, save
from movingmesh.problems.rotating_flow import cell_scores, checkpoints, saved_mesh

COLD = 2*TCUT
HOT = .5*TVIR
RMIN, RMAX = .2, 1.
RGRID = np.unique(np.r_[np.geomspace(.08, 98., 96), .1, .25, .5, .75, 1., 1.5, 2., 4., 8., 20., 50.])
LABEL = {"original": "Original", "rotating": "Mass", "mix0625": r"$\beta=1/16$",
         "mix25": r"$\beta=1/4$", "fine": r"Mass, $N=256$"}


def snapshot(path):
    with np.load(path) as z:
        m = saved_mesh(z)
        return m, z["q"], float(z["time"])/TCIRC


def weighted_median(x, w):
    if not len(x):
        return np.nan
    order = np.argsort(x)
    return x[order[np.searchsorted(np.cumsum(w[order]), .5*w.sum())]]


def vertical_cuts(mesh, q, nr=64, zmax=1., hot=HOT):
    """Equal projected areas on both disk surfaces, from the midplane to |z|=zmax."""
    R = np.sqrt(RMIN**2+(RMAX**2-RMIN**2)*(np.arange(nr)+.5)/nr)
    T = q[:, 4]/q[:, 0]
    # Edges crossing the column. Half-open radial ranges count each vertex
    # once, and zero-length intersections are discarded below.
    a, b = mesh.mid-.5*mesh.delta, mesh.mid+.5*mesh.delta
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    keep = mesh.inside & (lo[:, 0] < RMAX) & (hi[:, 0] > RMIN)
    keep &= (lo[:, 1] < zmax) & (hi[:, 1] > -zmax)
    a, delta, lo, hi = a[keep], mesh.delta[keep], lo[keep, 0], hi[keep, 0]
    tree = cKDTree(mesh.points)
    rows = []
    for r in R:
        hits = (lo <= r) & (r < hi)
        z = a[hits, 1]+(r-a[hits, 0])*delta[hits, 1]/delta[hits, 0]
        for sign in (-1., 1.):
            heights = sign*z
            edges = np.r_[0., np.sort(heights[(heights > 0.) & (heights < zmax)]), zmax]
            edges = edges[np.r_[True, np.diff(edges) > 1.e-12]]
            mid = sign*.5*(edges[1:]+edges[:-1])
            cells = tree.query(np.column_stack((np.full_like(mid, r), mid)))[1]
            temp = T[cells]
            # Integrate the whole cold column, including partial cells and
            # detached material. The z^2 moment uses edges, not centers.
            cold = temp < COLD
            rho, vz, pressure = q[cells[cold]][:, [0, 3, 4]].T
            dz = np.diff(edges)[cold]
            mass = rho*dz
            cold_disk = temp[0] < COLD
            above = np.flatnonzero(temp >= hot)
            row = dict(R=r, side=sign, disk=cold_disk, transition=bool(cold_disk and len(above)),
                       column=mass.sum(), column_z2=rho @ np.diff(edges**3)[cold]/3,
                       column_vz2=mass @ vz**2, column_pressure=pressure @ dz)
            if row["transition"]:
                j = above[0]
                i = np.flatnonzero(temp[:j] < COLD)[-1]
                warm = cells[i+1:j]
                # A sound crossing in one instantaneous cooling time. This
                # does not specify a physical width for a contact discontinuity.
                ell = np.sqrt(GAMMA)*T[warm]**2/((GAMMA-1)*q[warm, 0]*np.sqrt(TVIR))
                row.update(z_cold=edges[i+1], z_hot=edges[j], width=edges[j]-edges[i+1],
                           n_mid=j-i-1, n_cold=np.sum(temp[:j] < COLD),
                           h_cold=mesh.h[cells[i]], h_hot=mesh.h[cells[j]],
                           P_hot=q[cells[j], 4], T_hot=temp[j], T_cold=temp[i],
                           stress_hot=q[cells[j], 4]+q[cells[j], 0]*q[cells[j], 3]**2,
                           min_cooling_cells=np.min(ell/mesh.h[warm]) if len(warm) else np.nan)
            rows.append(row)
    return rows


def cut_statistics(rows):
    valid = [x for x in rows if x["transition"]]
    data = dict(disk_fraction=np.mean([x["disk"] for x in rows]),
                coverage=len(valid)/len(rows), cuts=len(valid))
    # Equal projected areas and sampling on both disk faces. Keep all
    # columns, including those without a hot atmosphere by |z|=1.
    column, z2, vz2, pressure = [sum(x[key] for x in rows) for key in
                                ("column", "column_z2", "column_vz2", "column_pressure")]
    data.update(cold_surface_density=2*column/len(rows),
                cold_z_rms=np.sqrt(z2/column) if column else np.nan,
                cold_T=pressure/column if column else np.nan,
                cold_vz2_over_T=vz2/pressure if pressure else np.nan)
    for key in ("z_cold", "z_hot", "width", "n_mid", "n_cold", "h_cold", "h_hot",
                "P_hot", "stress_hot", "T_hot", "T_cold", "min_cooling_cells"):
        values = np.array([x[key] for x in valid])
        data[key] = np.nanmedian(values) if np.isfinite(values).any() else np.nan
    n = np.array([x["n_mid"] for x in valid])
    for key, fraction in (("direct", n == 0), ("one_or_less", n <= 1), ("three_plus", n >= 3)):
        data[key] = fraction.mean() if len(n) else np.nan
    data["mean_mid"] = n.mean() if len(n) else np.nan
    return data


def face_statistics(mesh, q, hot=HOT):
    """Independent area-weighted measurement on all faces leaving cold gas."""
    T = q[:, 4]/q[:, 0]
    R, z = mesh.face.T
    i, j = mesh.i, mesh.j
    hit = mesh.inside & (R >= RMIN) & (R < RMAX) & (abs(z) < 1.)
    hit &= (T[i] < COLD) != (T[j] < COLD)
    a, b = i[hit], j[hit]
    c, w = np.where(T[a] < COLD, a, b), np.where(T[a] < COLD, b, a)
    area = mesh.area[hit]
    return dict(faces=len(area), area=area.sum(),
                direct_area=area[T[w] >= hot].sum()/area.sum() if len(area) else np.nan,
                face_h_cold=weighted_median(mesh.h[c], area), face_h_other=weighted_median(mesh.h[w], area),
                face_jump=weighted_median(abs(np.log(q[c, 4]/q[w, 4])), area))


def polar_statistics(m, q):
    """Locate the first hot cell touching the axis inside the sink sphere."""
    k = (m.kind == INNER) & (m.length > 0.)
    cell = m.i[k]
    result = []
    for sign in (-1., 1.):
        z = sign*m.mid[k, 1]
        near = np.maximum(0., z-.5*m.length[k])
        inside = (z+.5*m.length[k] > 0.) & (near < 2.)
        hot = q[cell, 4] >= HOT*q[cell, 0]
        candidates = inside & hot
        if candidates.any():
            i = np.argmin(np.where(candidates, near, np.inf))
            result.append([near[i], m.length[k][i], m.h[cell[i]], candidates.sum()])
    values = np.mean(result, axis=0) if result else np.full(4, np.nan)
    return dict(zip(("first_hot", "axis_span", "axis_h", "axis_hot_cells"), values))


def radial_cuts(mesh, q, nmu=128):
    """Measure the supersonic cooling layer on equal-solid-angle rays from r=2 to 8."""
    T = q[:, 4]/q[:, 0]
    tree = cKDTree(mesh.points)
    distance = np.linalg.norm(mesh.mid, axis=1)
    mask = mesh.inside & (distance+.5*mesh.length > 2.) & (distance-.5*mesh.length < 8.)
    delta = mesh.delta[mask]
    a, b = mesh.mid[mask]-.5*delta, mesh.mid[mask]+.5*delta
    rows = []
    for mu in 2*(np.arange(nmu)+.5)/nmu-1:
        sine = np.sqrt(1-mu**2)
        ray, normal = np.array([sine, mu]), np.array([-mu, sine])
        u, v = a @ normal, b @ normal
        crossing = (u <= 0.) != (v <= 0.)
        fraction = u[crossing]/(u[crossing]-v[crossing])
        r = (a[crossing]+fraction[:, None]*delta[crossing]) @ ray
        edges = np.r_[2., np.sort(r[(r > 2.) & (r < 8.)]), 8.]
        edges = edges[np.r_[True, np.diff(edges) > 1.e-12]]
        cells = tree.query(.5*(edges[1:]+edges[:-1])[:, None]*ray)[1]
        temp = T[cells]
        hot = np.flatnonzero(temp >= HOT)
        row = dict(mu=mu, r_cold=np.nan, r_hot=np.nan, n_mid=np.nan, h_hot=np.nan, h_cold=np.nan)
        if temp[0] < COLD and len(hot):
            j = hot[0]
            i = np.flatnonzero(temp[:j] < COLD)[-1]
            row.update(r_cold=edges[i+1], r_hot=edges[j], n_mid=j-i-1,
                       h_hot=mesh.h[cells[j]], h_cold=mesh.h[cells[i]])
        rows.append(row)
    return rows


def scan_front(root, out, name):
    """Keep the radial cooling front separate from the disk surface."""
    folder = case_folder(root, name, 10.)
    rows = []
    for path in checkpoints(folder)[24:]:
        mesh, q, time = snapshot(path)
        rows.extend(dict(orbit=time, **row) for row in radial_cuts(mesh, q))
    assert time == 16 and len(rows) == 9*128
    write_table(out/f"front_{name}.csv", rows)
    good = [s for s in rows if np.isfinite(s["r_hot"])]
    result = dict(run=name, coverage=len(good)/len(rows))
    for key in ("r_cold", "r_hot", "n_mid", "h_cold", "h_hot"):
        lo, median, hi = np.quantile([s[key] for s in good], [.16, .5, .84])
        result.update({key+"_16": lo, key: median, key+"_84": hi})
    result["direct"] = np.mean([s["n_mid"] == 0 for s in good])
    result["three_plus"] = np.mean([s["n_mid"] >= 3 for s in good])
    result["mean_mid"] = np.mean([s["n_mid"] for s in good])
    write_table(out/f"front_summary_{name}.csv", [result])
    print(f"{name} radial front from {result['r_cold']:.3f} to {result['r_hot']:.3f}, "
          f"median {result['n_mid']:g} cells, coverage {result['coverage']:.3f}", flush=True)


def plot_fronts(out):
    """Compare full-strength weighting radii of 1 and 5 in the cold flow."""
    labels = {"original": "Original, mass", "rotating": "Coupled, mass",
              "mix0625": r"$\beta=1/16,\ r_w=1$", "mix25": r"$\beta=1/4,\ r_w=1$",
              "front0625": r"$\beta=1/16,\ r_w=5$", "front25": r"$\beta=1/4,\ r_w=5$",
              "fine": r"Coupled, mass, $N=256$"}
    rows = []
    for name in labels:
        with (out/f"front_summary_{name}.csv").open(newline="") as stream:
            row = next(csv.DictReader(stream))
        with (out/f"late_{name}_rs10.csv").open(newline="") as stream:
            rates = next(csv.DictReader(stream))
        for key in ("n", "beta", "thermal_radius", "all_updates", "sink", "mean_jstar", "R50"):
            row[key] = float(rates[key])
        rows.append(row)
    for row in rows:
        row["cost"] = row["all_updates"]/rows[1]["all_updates"]
    write_table(out/"fronts.csv", rows)
    fig, axes = db.subplots(1, 4, figsize=(10.6, 3.6), sharey=True, layout="constrained")
    ref = Flow(10.)
    y = np.arange(len(rows))[::-1]
    for ax, key, xlabel in zip(axes, ("r_cold", "r_hot", "n_mid", "cost"),
                               (r"Last cold $r/R_{\rm circ}$", r"First hot $r/R_{\rm circ}$",
                                "Intermediate cells", "Relative cell updates")):
        x = np.array([float(row[key]) for row in rows])
        if key == "cost":
            ax.axvline(1., lw=1., color=".45", ls=":")
        else:
            ax.hlines(y, [float(row[key+"_16"]) for row in rows],
                       [float(row[key+"_84"]) for row in rows], color=".65", lw=1.3)
        if key in ("r_cold", "r_hot"):
            temp = COLD if key == "r_cold" else HOT
            ax.axvline(brentq(lambda r: ref.spherical(r)[2]-temp, 2., 8.), color=".45", ls=":")
        ax.scatter(x, y, c=["C0", "C0", "C2", "C2", "C1", "C1", "C0"], s=24, zorder=3)
        ax.set(xlabel=xlabel, ylim=(-.5, len(rows)-.5))
    axes[0].set_yticks(y, list(labels.values()))
    save(fig, out/"cooling_front")


def radial_resolution(mesh, q):
    """Measure angular coverage and resolution on shells at fixed physical radius."""
    mu = 2*(np.arange(1024)+.5)/1024-1
    rays = RGRID[:, None, None]*np.column_stack((np.sqrt(1-mu**2), mu))
    cells = cKDTree(mesh.points).query(rays)[1]
    T = q[cells, 4]/q[cells, 0]
    n = RGRID[:, None]/mesh.h[cells]
    result = {}
    for sector, angular in (("all", np.ones_like(mu, bool)), ("pole", abs(mu) > .75),
                            ("equator", abs(mu) < .25)):
        for phase, temp in (("all", np.ones_like(T, bool)), ("hot", T >= HOT),
                            ("cold", T < COLD), ("warm", (T >= COLD) & (T < HOT))):
            selected = angular & temp
            key = sector+"_"+phase
            result[key] = np.where(selected, n, 0.).sum(1)
            result[key+"_count"] = selected.sum(1)
    return result


def audit_snapshot(path, flow, n, cap, weight, nr=64):
    mesh, q, time = snapshot(path)
    r = np.linalg.norm(mesh.centroid, axis=1)
    T = q[:, 4]/q[:, 0]
    mass = q[:, 0]*mesh.volume
    with np.load(path) as z:
        score = cell_scores(flow, mesh.centroid, z["U"], n, cap, weight,
                            float(z.get("thermal_radius", 1.)))
    inner = r < 2.
    warm = inner & (T >= COLD) & (T < HOT)
    hot = inner & (T >= HOT)
    ell = np.sqrt(GAMMA)*T[warm]**2/((GAMMA-1)*q[warm, 0]*np.sqrt(TVIR))
    res = ell/mesh.h[warm]
    cuts = vertical_cuts(mesh, q, nr)
    data = dict(orbit=time, cells=len(T), inner=inner.sum(), hot=hot.sum(), mid=warm.sum(),
                cold=(inner & (T < COLD)).sum(), hot_mass=mass[hot].sum(), warm_mass=mass[warm].sum(),
                subcell_cooling=(res < 1.).mean() if len(res) else np.nan,
                off_target=np.mean((score < .5) | (score > 2.)),
                inner_off_target=np.mean(((score < .5) | (score > 2.))[inner]),
                score_max=score.max(), **cut_statistics(cuts), **face_statistics(mesh, q),
                **polar_statistics(mesh, q))
    return data, cuts, radial_resolution(mesh, q)


def case_folder(root, name, sonic):
    return next((root/name).glob(f"n*/rs{sonic:g}"))


def scan(root, out, name, sonic):
    folder = case_folder(root, name, sonic)
    with np.load(folder/"initial.npz") as z:
        n, cap = int(z["resolution"]), int(z["shell_cap"])
        beta = float(z.get("thermal_weight", 0.))
        thermal_radius = float(z.get("thermal_radius", 1.))
    flow = Flow(sonic)
    rows, cuts, angular = [], [], []
    for path in checkpoints(folder):
        data, sample, shells = audit_snapshot(path, flow, n, cap, beta)
        rows.append(data)
        cuts.extend(dict(orbit=data["orbit"], **item) for item in sample)
        angular.append(shells)
    tag = name.replace("/", "_")+f"_rs{sonic:g}"
    write_table(out/f"interface_{tag}.csv", rows)
    cut_keys = list(dict.fromkeys(key for item in cuts for key in item))
    write_table(out/f"cuts_{tag}.csv", [{k: item.get(k, np.nan) for k in cut_keys} for item in cuts])
    end = rows[-1]["orbit"]
    # Equal weight per half-orbit snapshot and per projected area.
    first = max(end-4, 1.)
    late = [s for s in rows if s["orbit"] >= first-1.e-9]
    pool = [s for s in cuts if s["orbit"] >= first-1.e-9]
    stats = cut_statistics(pool)
    for k in rows[0]:
        if k in stats or k == "orbit":
            continue
        values = np.array([s[k] for s in late])
        stats[k] = np.nanmean(values) if np.isfinite(values).any() else np.nan
    values = {k: np.sum([x[k] for x in angular[-len(late):]], axis=0) for k in angular[0]}
    result = {}
    for k, a in values.items():
        if k.endswith("_count"):
            continue
        count = values[k+"_count"]
        result[k] = np.divide(a, count, out=np.full_like(a, np.nan), where=count > 0)
        result[k+"_fraction"] = count/values[k.split("_")[0]+"_all_count"]
    write_table(out/f"resolution_{tag}.csv",
                [dict(r=r, **{k: v[i] for k, v in result.items()}) for i, r in enumerate(RGRID)])
    summary = dict(run=name, sonic=sonic, resolution=n, cap=cap, beta=beta,
                   thermal_radius=thermal_radius, first=first, last=end,
                   snapshots=len(late), **stats)
    write_table(out/f"layer_{tag}.csv", [summary])
    print(f"{name} {sonic:g}  hot h={stats['h_hot']:.4f}, cold h={stats['h_cold']:.4f}  "
          f"cuts={stats['cuts']}, direct={stats['direct']:.3f}, coverage={stats['coverage']:.3f}",
          flush=True)
    return summary


def mesh_figure(root, out, names, orbit=None, labels=LABEL, filename="disk_mesh"):
    fig, axes = db.subplots(2, 2, figsize=(9.5, 6.9), sharex=True, sharey=True, layout="constrained")
    images = []
    for ax, name in zip(axes.ravel(), names, strict=True):
        case = case_folder(root, name, .1)
        path = "final.npz" if orbit is None else f"half_orbit_{round(2*orbit)}.npz"
        mesh, q, time = snapshot(case/path)
        T = q[:, 4]/(q[:, 0]*TVIR)
        polygons = mesh.polygons
        # Draw the actual R-z cross sections, using a common viewport.
        keep = np.flatnonzero(np.linalg.norm(mesh.centroid, axis=1) < 2.5)
        art = PolyCollection([polygons[i] for i in keep], array=T[keep], cmap=cmr.ember,
                             norm=LogNorm(.015, 1.6), edgecolors=(1., 1., 1., .5), lw=.35)
        images.append(ax.add_collection(art))
        ax.set(xlim=(0., 1.3), ylim=(-.4, .4), aspect="equal")
        map_label(ax, labels[name], loc="upper right")
    for ax in axes[1]:
        ax.set_xlabel(r"$R/R_{\rm circ}$")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$z/R_{\rm circ}$")
    cb = db.shared_colorbar(images, label=rf"$T/T_{{\rm vir}}$ at $t/t_{{\rm circ}}={time:.2f}$",
                            location="top", layout_axes=axes, extend="both", aspect=40)
    db.format_axis(cb, "decimal", ticks=[.02, .03, .05, .1, .2, .5, 1., 1.5])
    save(fig, out/filename)


def plot_resolution(out, names):
    fig, axes = db.subplots(2, 2, figsize=(8.7, 6.2), layout="constrained", sharex=True, sharey=True)
    for j, sonic in enumerate((.1, 10.)):
        for i, sector in enumerate(("equator", "pole")):
            ax = axes[i, j]
            for k, name in enumerate(names):
                data = np.genfromtxt(out/f"resolution_{name}_rs{sonic:g}.csv", names=True, delimiter=",")
                ax.plot(data["r"], data[sector+"_all"], color=f"C{k}", label=LABEL[name],
                        ls="--" if name == "fine" else "-")
            ax.set(xscale="log", yscale="log", xlim=(RGRID[0], RGRID[-1]), ylim=(.2, 130.))
            ax.axvline(1., lw=.8, color=".5", ls=":")
            db.context(ax, rf"$R_{{\rm sonic}}/R_{{\rm circ}}={sonic:g}$", loc="upper left")
            if j == 0:
                ax.set_ylabel(("Equator" if i == 0 else "Poles")+r"   $\langle r/h\rangle$")
            if i == 1:
                ax.set_xlabel(r"$r/R_{\rm circ}$")
    axes[0, 1].legend(loc="lower right", ncol=2, fontsize=7.5, columnspacing=.8)
    save(fig, out/"resolution_by_radius")


def plot_layer(out, names):
    fig, axes = db.subplots(2, 2, figsize=(8.7, 6.1), layout="constrained", sharex=True)
    for k, name in enumerate(names):
        data = np.genfromtxt(out/f"interface_{name}_rs0.1.csv", names=True, delimiter=",")
        for ax, key, label in zip(axes.ravel(), ("h_hot", "h_cold", "direct", "coverage"),
                                  (r"First hot cell  $h/R_{\rm circ}$",
                                   r"Last cold cell  $h/R_{\rm circ}$",
                                   "Direct cold to hot fraction", "Disk to halo coverage")):
            ax.plot(data["orbit"], data[key], color=f"C{k}", label=LABEL[name],
                    ls="--" if name == "fine" else "-")
            ax.set_ylabel(label)
            ax.set_xlim(0., data["orbit"][-1])
            ax.set_ylim(bottom=0.)
    for ax in axes[1]:
        ax.set(xlabel=r"$t/t_{\rm circ}$", ylim=(0., 1.05))
    axes[1, 1].legend(loc="lower right", fontsize=8)
    save(fig, out/"interface_history")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--scan", nargs="+", help="Campaign directories to measure")
    parser.add_argument("--sonic", type=float, nargs="+", default=[.1, 10.])
    parser.add_argument("--plots", action="store_true")
    parser.add_argument("--fronts", action="store_true", help="Compare the radial cooling layers at Rs=10")
    args = parser.parse_args()
    folder = args.root/"diagnostics"
    folder.mkdir(parents=True, exist_ok=True)
    if args.scan:
        for run in args.scan:
            for s in args.sonic:
                result = scan(args.root, folder, run, s)
                if s == 10. and result["last"] == 16.:
                    scan_front(args.root, folder, run)
    if args.fronts:
        with db.style_context(font="helvetica"):
            plot_fronts(folder)
    if args.plots:
        with db.style_context(font="helvetica"):
            mesh_figure(args.root, folder, ["rotating", "mix0625", "mix25", "fine"])
            plot_resolution(folder, ["rotating", "mix0625", "mix25", "fine"])
            plot_layer(folder, ["rotating", "mix0625", "mix25", "fine"])
