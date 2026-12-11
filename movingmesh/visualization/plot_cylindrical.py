"""Convergence and physical-space diagnostics from the saved cylindrical tests."""

import numpy as np
from scipy.spatial import cKDTree

from movingmesh.visualization.plotting import db, map_label, save
from movingmesh.benchmarks.validate_cylindrical import AMPLITUDE, ROOT, spot

TEAL, RUST, VIOLET, PINK = db.colors("dark2", 4)
INK = "0.2"


def table(case):
    return np.atleast_1d(np.genfromtxt(ROOT/f"{case}.csv", names=True, delimiter=","))


def error_panel(ax, case, series, x_label, y_label, guide):
    data = table(case)
    n = data["n"].astype(int)
    for key, label, color, marker in series:
        style = dict(marker=marker, color=color, ms=4)
        if key == "Bphi_rel_L2":
            style.update(marker="o", mfc="none", ms=8, ls="none")
        ax.loglog(n, abs(data[key]), label=label, **style)
    power, anchor = guide
    line, _ = db.powerlaw(ax, power, anchor=anchor, xlim=(n[1], n[-2] if len(n)>3 else n[-1]),
                          color=INK, lw=1.)
    line.set_label(rf"$N^{{{power}}}$")
    ax.set(xlabel=x_label, ylabel=y_label)
    ax.set_xticks(n, list(map(str, n)))
    db.suppress_minor_labels(ax, axis="both")
    low, high = ax.get_ylim()
    ticks = [m*10.**k for k in range(-7, 1) for m in (1., 2., 5.) if low <= m*10.**k <= high]
    if len(ticks) > 7:
        ticks = ticks[::2]
    db.format_axis(ax.yaxis, "significant", digits=2, ticks=ticks)
    ax.legend(frameon=False, loc="lower left")


def convergence():
    fig, axes = db.subplots(2, 2, figsize=(9.4, 6.95), layout="constrained")
    error_panel(axes[0, 0], "collapse",
                [("rho_error", r"$\rho$", TEAL, "o"), ("p_error", r"$P$", RUST, "s")],
                r"Initial spherical shells $N$", r"Collapse, relative $L^1$ error", (-2, (256, 1.7e-3)))
    error_panel(axes[0, 1], "blast",
                [("rho_error", r"Density $L^1$", TEAL, "o"),
                 ("momentum_error", "Radial momentum", RUST, "s")],
                r"Initial radial cells $N_R$", r"Spherical blast in $R$–$z$, relative error",
                (-1, (32, .036)))
    error_panel(axes[1, 0], "torsion",
                [("vphi_rel_L2", r"$v_\phi$ profile", VIOLET, "o"),
                 ("Bphi_rel_L2", r"$B_\phi$ profile", PINK, "x")],
                r"Axial cells $N_z$", r"Torsional wave, relative $L^2$ error", (-2, (24, .024)))
    error_panel(axes[1, 1], "kepler",
                [("mass_loss", "Mass lost", RUST, "s"), ("vphi_error", r"Rotation speed $L^1$", TEAL, "o")],
                r"Initial radial cells $N_R$", r"Keplerian disk, fractional error",
                (-1, (16, .00021)))
    save(fig, ROOT/"convergence")


def blast():
    n = int(table("blast")["n"][-1])
    reference = int(table("blast")["reference"][-1])
    fig, (a, b) = db.subplots(1, 2, figsize=(8.6, 3.95), layout="constrained")
    with np.load(ROOT/f"blast_{n}.npz") as d, np.load(ROOT/f"sphere_{reference}.npz") as ref:
        x = np.linspace(-.33, .33, 780)
        X, Y = np.meshgrid(x, x)
        ij = cKDTree(d["points"]).query(np.stack((abs(X), Y), axis=-1))[1]
        y = d["q"][:, 0]
        pic = a.imshow(y[ij], extent=(-.33, .33, -.33, .33), origin="lower", interpolation="nearest",
                       vmin=0., vmax=max(y), cmap=db.cmap("density"))
        a.set(xlabel=r"Signed distance from axis", ylabel=r"$z$")
        db.colorbar(pic, layout_axes=a, label=r"Density $\rho$")
        map_label(a, rf"${n}\times{2*n}$")
        r = np.linalg.norm(d["centroid"], axis=1)
        b.scatter(r, y, color=TEAL, s=2.5, alpha=.38, rasterized=True, linewidths=0,
                  label=r"$R$–$z$ cells")
        b.plot(ref["r"], ref["rho"], c=INK, label=f"1D, {reference:,} shells")
        b.set(xlabel=r"Spherical radius $r$", ylabel=r"Density $\rho$", xlim=(0., .33), ylim=(0., None))
        b.legend(frameon=False, loc="upper left", markerscale=2)
    save(fig, ROOT/"blast")


def orbit():
    n = int(table("loop")["n"][-1])
    fig, (a, b) = db.subplots(1, 2, figsize=(9., 4.1), layout="constrained")
    fig.get_layout_engine().set(w_pad=.11)
    with np.load(ROOT/f"loop_{n}.npz") as d:
        x = np.linspace(-1.42, 1.42, 1001)
        X, Y = np.meshgrid(x, x)
        r = np.hypot(X, Y)
        phi = np.arctan2(Y, X) % (2*np.pi)
        tree = cKDTree(d["points"], boxsize=[0., 2*np.pi])
        index = tree.query(np.stack((r, phi), axis=-1))[1]
        strength = np.linalg.norm(d["in_plane"], axis=1) / (AMPLITUDE/.12)
        image = np.ma.masked_where((r < .6) | (r > 1.4), strength[index])
        pic = a.imshow(image, extent=(-1.42, 1.42, -1.42, 1.42), origin="lower", cmap=db.cmap("density"),
                       interpolation="nearest", vmin=0., vmax=.61)
        a.set(xlabel=r"$x$", ylabel=r"$y$")
        db.colorbar(pic, layout_axes=a, label=r"$|\mathbf{B}|\,\sigma/A_0$")
        R, angle = d["centroid"].T
        dist = np.sqrt((R-1)**2+2*R*(1-np.cos(angle-d["time"])))/.12
        use = dist <= 3.
        b.scatter(dist[use], strength[use], color=TEAL, s=10, alpha=.75, linewidths=0,
                  label=rf"${n}\times{6*n}$ cells")
        t = np.linspace(0., 3., 300)
        b.plot(t, t*spot(1.+.12*t, 0.), c=INK, label="Analytic loop")
        b.set(xlabel=r"Distance from loop center / $\sigma$", ylabel=r"$|\mathbf{B}|\,\sigma/A_0$",
              xlim=(0., 3.), ylim=(0., .66))
        b.legend(frameon=False, loc="upper right")
    save(fig, ROOT/"orbit")


if __name__ == "__main__":
    convergence()
    blast()
    orbit()
