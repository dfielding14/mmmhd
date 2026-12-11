"""Near-axis measurements for comparison with Ginzburg et al. (arXiv:2611.31387)."""

import csv

import cmasher as cmr
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.colors import LogNorm
from scipy.integrate import trapezoid
from scipy.spatial import cKDTree

from movingmesh.cgm import GAMMA, OUTER, TCIRC, TCUT, TVIR, Flow
from movingmesh.cylmesh import INNER, Mesh
from movingmesh.visualization.plotting import db, map_label, save
from movingmesh.problems.rotating_flow import ROOT, surface_flux

OUT = ROOT/"comparison"
RADII = np.array([1/15, .08, .1, 2/15, 1/6, .2, .25, .3, 1/3, .375, .4, .45, .5,
                  .55, .6, .65, .7, .75, .8, .9, 1., 1.1, 1.2, 4/3, 1.5, 1.75, 2.,
                  2.25, 2.5, 2.75, 3., 3.5, 4., 4.5, 5., 6., 100/15])
HOT = .5  # in T_vir


def polar(mesh, q, tree, degrees=20, nmu=128):
    """Solid-angle quadrature of the actual Voronoi cells in both polar caps."""
    cutoff = np.cos(np.deg2rad(degrees))
    mu = 1.-(1.-cutoff)*(np.arange(nmu)+.5)/nmu
    mu = np.r_[mu, -mu]
    sin = np.sqrt(1.-mu**2)
    points = RADII[:, None, None]*np.column_stack((sin, mu))
    cell = tree.query(points)[1]
    rho, vR, _, vz, p = np.moveaxis(q[cell], -1, 0)
    T = p/rho/TVIR
    hot = T > HOT
    u = -(vR*sin+vz*mu)
    # Record unconditional contributions. Divide by hot coverage after the
    # time integration so nearly empty cones do not get full weight.
    data = dict(fhot=hot.mean(axis=1), fvir=(T > 1.).mean(axis=1), h=mesh.h[cell].mean(axis=1))
    for name, value in [("rho", rho), ("temp", T), ("entropy", p/rho**GAMMA),
                        ("inward", u), ("mach", u/np.sqrt(GAMMA*p/rho)),
                        ("cool_rate", (GAMMA-1)*rho/(TVIR*T**1.5))]:
        data[name] = (hot*value).mean(axis=1)
    # An independent count of actual cell centroids in 0.8r <= r' < 1.2r.
    R, z = mesh.centroid.T
    r = np.hypot(R, z)
    cap = abs(z) > cutoff*r
    for name, keep in [("centers", cap), ("hot_centers", cap & (q[:, 4] > HOT*TVIR*q[:, 0]))]:
        x = np.sort(r[keep])
        data[name] = np.searchsorted(x, 1.2*RADII)-np.searchsorted(x, .8*RADII)
    # Compare the surface quadrature with volume-weighted hot centroids.
    hot_cap = cap & (q[:, 4] > HOT*TVIR*q[:, 0])
    s = r[hot_cap]
    band = (s >= .8*RADII[:, None]) & (s < 1.2*RADII[:, None])
    vol = mesh.volume[hot_cap]
    data["shell_volume"] = band @ vol
    data["shell_entropy"] = band @ (vol*q[hot_cap, 4]/q[hot_cap, 0]**GAMMA)
    data["shell_inward"] = band @ (-vol*(q[hot_cap, 1]*R[hot_cap]+q[hot_cap, 3]*z[hot_cap])/s)
    return data


def axis(mesh, q):
    """First hot cell on each axis ray. Measure its true axial span and area."""
    k = np.flatnonzero((mesh.kind == INNER) & (mesh.length > 0.))
    cell = mesh.i[k]
    hot = q[cell, 4] > HOT*TVIR*q[cell, 0]
    for sign in (1., -1.):
        z = sign*mesh.mid[k, 1]
        near = np.maximum(0., z-.5*mesh.length[k])
        take = hot & (z+.5*mesh.length[k] > 0)
        i = np.argmin(np.where(take, near, np.inf))
        assert take[i]
        # A scale estimate at fixed pressure on the cooling side of the
        # cutoff. It does not measure an interface thickness.
        p = q[cell[i], 4]
        ell = np.sqrt(GAMMA)*TCUT**3/((GAMMA-1)*np.sqrt(TVIR)*p)
        yield sign, near[i], mesh.length[k[i]], mesh.h[cell[i]], p, ell


def average(times, samples):
    def mean(key):
        return trapezoid([s[key] for s in samples], x=times, axis=0)/(times[-1]-times[0])

    result = {k: mean(k) for k in samples[0]}
    f = result["fhot"]
    for k in ("rho", "temp", "entropy", "inward", "mach", "cool_rate"):
        result[k] = np.divide(result[k], f, out=np.full_like(f, np.nan), where=f > 0.)
    V = result["shell_volume"]
    for k in ("shell_entropy", "shell_inward"):
        result[k] = np.divide(result[k], V, out=np.full_like(V, np.nan), where=V > 0.)
    return result


def measure():
    OUT.mkdir(parents=True, exist_ok=True)
    profiles, contacts, fluxes = [], [], []
    for n, cap in ((16, 0), (16, 192), (64, 768), (128, 1536)):
        for sonic in (.1, 10.):
            root = ROOT/f"n{n}_cap{cap}"
            case = f"rs{sonic:g}"
            if n == 128:
                paths = [root/"movies"/"frames"/case/f"{i:04d}.npz" for i in range(768, 1025)]
            else:
                paths = [root/case/f"{name}.npz" for name in ("half_orbit_6", "half_orbit_7", "final")]
            times = []
            angles = (10, 20, 30) if n == 128 else (20,)
            data = {a: [] for a in angles}
            for path in paths:
                with np.load(path) as z:
                    m = Mesh.sphere(z["points"], OUTER)
                    q, t = z["q"], float(z["time"])/TCIRC
                    np.testing.assert_array_equal(m.centroid, z["centroid"])
                times.append(t)
                for row in axis(m, q):
                    contacts.append([n, cap, sonic, t, *row])
                tree = cKDTree(m.points)
                for a in angles:
                    data[a].append(polar(m, q, tree, a))
                if n == 128:
                    _, rate, _, _ = surface_flux(m.points, q, 2.)
                    inward = np.maximum(rate, 0.)
                    mu = 2*(np.arange(len(rate))+.5)/len(rate)-1
                    polar_in = inward[abs(mu) > np.cos(np.pi/9)].sum()
                    fluxes.append([sonic, t, polar_in, inward.sum()])

            for a in angles:
                series = data[a]
                windows = {"snapshots": slice(None, None, 128 if n == 128 else 1)}
                if n == 128:
                    windows.update(orbit4=slice(None), first_half=slice(None, 129), second_half=slice(128, None))
                for label, window in windows.items():
                    means = average(times[window], series[window])
                    for i, r in enumerate(RADII):
                        profiles.append(dict(N=n, cap=cap, sonic=sonic, angle=a, window=label, r=r,
                                             **{k: value[i] for k, value in means.items()}))
                if n == 128 and a == 20:
                    np.savez_compressed(OUT/f"{case}_orbit4.npz", time=times, r=RADII,
                                        **{k: np.stack([d[k] for d in series]) for k in series[0]})
            print(root.name, case, len(times), "states", flush=True)

    with (OUT/"polar.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=profiles[0])
        writer.writeheader()
        writer.writerows(profiles)
    np.savetxt(OUT/"axis.csv", contacts, delimiter=",", fmt="%.10g", comments="",
               header="N,cap,sonic,t_over_tcirc,hemisphere,first_hot_z,axial_span,h,p_hot,ell_cut")
    np.savetxt(OUT/"polar_flux.csv", fluxes, delimiter=",", fmt="%.10g", comments="",
               header="sonic,t_over_tcirc,inward_polar_r2,inward_total_r2")


def plot_profiles():
    data = np.genfromtxt(OUT/"polar.csv", names=True, delimiter=",", dtype=None, encoding=None)
    rows = data[(data["window"] == "orbit4") & (data["angle"] == 20)]
    local = rows[(rows["sonic"] == .1) & (rows["r"] >= .5)]
    r = local["r"]
    j = np.flatnonzero(r == 3.)[0]
    speed = Flow(.1).spherical(r)[1]
    fig, axes = db.subplots(2, 3, figsize=(10.6, 5.65), layout="constrained")
    axs = axes.ravel()
    for i, (key, scale) in enumerate([("rho", local["rho"][j]), ("temp", 4/3),
                                      ("entropy", local["entropy"][j]), ("inward", 1.), ("inward", speed)]):
        ax = axs[i]
        ax.set(xscale="log", xlim=(.46, 7.))
        ax.axvspan(.46, 1., color=".95", lw=0., zorder=-4)
        db.format_axis(ax.xaxis, "significant", digits=2, ticks=[.5, 1., 2., 3., 5.])
        with np.load(OUT/"rs0.1_orbit4.npz") as series:
            k = series["r"] >= .5
            trace = series[key][:, k]/series["fhot"][:, k]/scale
        lo, hi = np.percentile(trace, [16., 84.], axis=0)
        ax.fill_between(r, lo, hi, color="C0", alpha=.2, lw=0.)
        ax.plot(r, local[key]/scale, color="C0", label="Moving mesh, hot")
    for case, style, color in [("unmasked", "--", ".12"), ("masked", "-.", "C1")]:
        paper = np.loadtxt(OUT/f"fig1_{case}.csv", delimiter=",", skiprows=1)
        x, rho, T, K, u, u0 = paper[paper[:, 0] >= 7.5].T
        j = np.flatnonzero(x == 45.)[0]
        for ax, y in zip(axs, [rho/rho[j], T/2., K/K[j], u/200., u/u0]):
            ax.plot(x/15., y, ls=style, color=color, label=f"Ginzburg et al., {case}")
    for ax, ticks in [(axs[0], [.4, .7, 1., 2., 4., 8.]), (axs[2], [.3, .5, .7, 1., 1.5, 2.]),
                      (axs[3], [.03, .05, .1, .2, .5, 1.])]:
        ax.set_yscale("log")
        db.format_axis(ax.yaxis, "significant", digits=2, ticks=ticks)
    db.context(axs[0], "Sparse cells", loc="lower left", color=".35", bbox=None)
    axs[3].legend(loc="upper right")
    axs[4].axhline(1., color=".65", ls=":", zorder=-1)
    axs[4].set_ylim(bottom=0.)
    for i, s in enumerate((.1, 10.)):
        case = rows[rows["sonic"] == s]
        axs[5].plot(case["r"], case["fhot"], color=f"C{i}", ls=("-", "--")[i],
                    label=rf"$R_{{\rm sonic}}/R_{{\rm circ}}={s:g}$")
    axs[5].set(xscale="log", xlim=(.055, 7.), ylim=(-.05, 1.07))
    axs[5].axvline(1/15, color=".4", ls=":", zorder=-1)
    db.format_axis(axs[5].xaxis, "significant", digits=2, ticks=[.1, .2, .5, 1., 2., 5.])
    axs[5].text(.072, .68, "1 kpc", rotation=90, va="center", color=".35", fontsize=8)
    axs[5].legend(loc="center")
    labels = [r"Density $\rho/\rho(3R_{\rm circ})$", r"Temperature $T/T_{\rm sph}$",
              r"Entropy $K/K(3R_{\rm circ})$", r"Inflow $-v_r/v_c$",
              r"Relative inflow $-v_r/u_{\rm sph}$", r"Hot fraction of polar area"]
    for ax, label in zip(axs, labels):
        ax.set_ylabel(label)
        ax.set_xlabel(r"$r/R_{\rm circ}$")
    save(fig, OUT/"polar_profiles")


def plot_mesh():
    """Show the measurement region at true scale on the meridional mesh."""
    fig, axes = db.subplots(1, 3, figsize=(8.3, 4.6), sharex=True, sharey=True, layout="constrained")
    maps = []
    for ax, n in zip(axes, (16, 64, 128)):
        with np.load(ROOT/f"n{n}_cap{12*n}/rs0.1/final.npz") as z:
            m = Mesh.sphere(z["points"], OUTER)
            q = z["q"]
        T = q[:, 4]/q[:, 0]/TVIR
        # Crop the display only after building the complete tessellation.
        polygons = m.polygons
        keep = np.flatnonzero(np.linalg.norm(m.centroid, axis=1) < 1.5)
        image = PolyCollection([polygons[i] for i in keep], array=T[keep], cmap=cmr.ember,
                               norm=LogNorm(.015, 3.), edgecolors=(1., 1., 1., .40), lw=.4)
        maps.append(ax.add_collection(image))
        ax.scatter(*m.centroid[keep].T, color="white", edgecolor="0.12", s=5., lw=.3)
        theta = np.deg2rad(np.linspace(0., 20., 81))
        for sign in (1., -1.):
            ax.plot([0., .5*np.tan(theta[-1])], [0., sign*.5], color="cyan", lw=1., ls="--")
            ax.plot(np.sin(theta)/15., sign*np.cos(theta)/15., color="cyan", lw=2.)
        ax.set(xlim=(0., .65), ylim=(-.5, .5), aspect="equal", xlabel=r"$R/R_{\rm circ}$")
        map_label(ax, rf"$N={n}$", loc="upper right")
    axes[0].set_ylabel(r"$z/R_{\rm circ}$")
    cb = db.shared_colorbar(maps, label=r"Temperature $T/T_{\rm vir}$", location="top",
                            layout_axes=axes, extend="both")
    db.format_axis(cb, "decimal", ticks=[.02, .05, .1, .2, .5, 1., 2.])
    save(fig, OUT/"polar_mesh")


if __name__ == "__main__":
    measure()
    with db.style_context(font="helvetica"):
        plot_profiles()
        plot_mesh()

