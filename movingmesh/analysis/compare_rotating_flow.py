"""Audit and compare two completed rotating cooling-flow runs with dbfplot."""

import argparse
import csv
from pathlib import Path

import cmasher as cmr
import numpy as np
import shapely
from matplotlib.colors import LogNorm, Normalize, SymLogNorm
from scipy.integrate import trapezoid
from scipy.spatial import cKDTree

from movingmesh import cylindrical as cyl
from movingmesh.adapt import _polygons
from movingmesh.cgm import GAMMA, OUTER, TCUT, TCIRC, TVIR, Flow, totals
from movingmesh.visualization.plotting import db, map_label, save
from movingmesh.problems.rotating_flow import cell_scores, checkpoints, saved_mesh, surface_flux

CASES = (.1, 10.)


def label(s):
    return rf"$R_{{\rm sonic}}/R_{{\rm circ}}={s:g}$"


def enclosed(mesh, U, radius=2.):
    """Clip cells at a sphere for an independent measure of mass and spin growth."""
    aperture = shapely.Point(0., 0.).buffer(radius, quad_segs=1024)
    polygons = _polygons(mesh.polygons)
    cells = shapely.STRtree(polygons).query(aperture)
    parts = shapely.intersection(polygons[cells], aperture)
    area = shapely.area(parts)
    keep = area > 0.
    R = shapely.get_x(shapely.centroid(parts[keep]))
    volume = 2*np.pi*R*area[keep]
    np.testing.assert_allclose(volume.sum(), 4*np.pi*radius**3/3, rtol=6.e-7)
    i = cells[keep]
    return (volume/mesh.volume[i]) @ U[i][:, [0, 2]]


def check(folder):
    """Reconstruct the saved meshes, then close all recorded open budgets."""
    h = np.genfromtxt(folder/"history.csv", delimiter=",", names=True)
    with np.load(folder/"rates.npz") as data:
        rates = dict(data)
    np.testing.assert_array_equal(h["time"], rates["time"])
    assert np.all(np.diff(h["time"]) > 0)
    end = h[-1]
    keys = ("mass", "angular", "energy")
    states = np.column_stack([h[k] for k in keys])
    rates["enclosed"] = np.full((len(h), 2), np.nan)
    snapshots = checkpoints(folder)
    for path in snapshots:
        with np.load(path) as z:
            data = dict(z)
        index = np.searchsorted(h["time"], float(data["time"]))
        assert index < len(h) and h["time"][index] == float(data["time"])
        m = saved_mesh(data)
        U = data["U"]
        q = cyl.primitive(m, U, GAMMA)
        assert len(U) == h["cells"][index]
        np.testing.assert_allclose(m.volume, data["volume"], rtol=2.e-12)
        np.testing.assert_allclose(m.center, data["centroid"], atol=1.e-12)
        np.testing.assert_allclose(q, data["q"], atol=1.e-12)
        if path.stem == "initial":
            assert index == 0
            reference = Flow(float(data["sonic"])).initial(m.centroid, str(data.get("ic", "legacy")))
            np.testing.assert_allclose(q, reference, atol=1.e-12)
        measured = totals(m, U)
        np.testing.assert_allclose(measured, states[index], rtol=2.e-13)
        states[index] = measured
        rates["enclosed"][index] = enclosed(m, U)
    assert index == len(h)-1
    np.testing.assert_array_equal(h["cells"], h["cells"][0]+h["splits"]-h["merges"])
    out = np.column_stack([h[k+"_out"] for k in keys])
    stars = np.column_stack([h[k+"_star"] for k in keys])
    residual = states-states[0]+out+stars
    residual[:, 2] += h["radiated"]
    # Normalize by the mass actually delivered (v_c = R_circ = 1). This is
    # a tighter check than dividing by the entire initial halo reservoir.
    error = np.max(abs(residual), axis=0)/abs(end["mass_out"])
    assert error.max() < 1.e-8
    assert end["mass_out"] < 0 and end["angular_out"] < 0
    _, flux, T, _ = surface_flux(data["points"], data["q"], 2.)
    np.testing.assert_allclose(flux.sum(), end["net_r2"], atol=1.e-12)
    np.testing.assert_allclose(np.maximum(flux[T < 2*TCUT], 0.).sum(), end["cold_r2"], atol=1.e-12)
    # Check for double counting. Report flux outside the logarithmic bins
    # separately, using the unbinned flux for all physical fractions.
    assert np.all(rates["formed_R"].sum(axis=1) <= stars[:, 0]+1.e-9)
    assert np.all(rates["inward_T"].sum(axis=1) <= h["inward_r2"]+1.e-9)
    assert np.all(rates["inward_j"].sum(axis=1)+h["retrograde_r2"] <= h["inward_r2"]+1.e-9)
    return data, h, rates, error


def means(h, rates, start, stop):
    """Use cumulative sink differences and time-weighted surface samples."""
    t = h["time"]
    dt = t[stop]-t[start]
    weights = np.diff(t[start:stop+1])/(2*dt)

    def average(x):
        return weights @ (x[start+1:stop+1] + x[start:stop])

    def change(x):
        return (x[stop]-x[start])/dt

    supply = change(-h["mass_out"])
    spin = change(-h["angular_out"])
    formed = change(rates["formed_R"])
    # The upper bin edge at 0.1 T_cut is exact up to floating point rounding.
    very_cold = rates["T_edges"][1:] <= (.1+1.e-12)*TCUT/TVIR
    temperature_flux = average(rates["inward_T"])
    # Interpolate within the mass-weighted median bin in log cylindrical radius.
    cumulative = np.r_[0., np.cumsum(formed)]
    median = np.nan
    if cumulative[-1] > 0:
        median = np.exp(np.interp(.5*cumulative[-1], cumulative, np.log(rates["R_edges"])))
    late = dict(window_start=t[start], window_end=t[stop], supply=supply, jin=spin/supply,
                sfr=change(h["mass_star"])/supply, jstar_rate=change(h["angular_star"])/supply,
                spin_fraction=change(h["angular_star"])/spin, median_R=median,
                growth=change(h["mass_inside"])/supply, spin_growth=change(h["angular_inside"])/spin,
                r2_net=average(h["net_r2"])/supply, r2_in=average(h["inward_r2"])/supply,
                r2_spin=average(h["angular_r2"])/spin,
                r2_cold=average(h["cold_r2"])/average(h["inward_r2"]),
                r2_very_cold=temperature_flux[very_cold].sum()/average(h["inward_r2"]))
    curves = [temperature_flux, average(rates["inward_j"]), formed]
    return late, [y/supply for y in curves]


def late_means(h, rates):
    """Last quarter orbit, or all available samples for a shorter run."""
    t = h["time"]
    start = np.searchsorted(t, max(0., t[-1]-TCIRC/4))
    return means(h, rates, start, len(t)-1)


def summary(data, h, rates, error):
    end = h[-1]
    beta = float(data.get("thermal_weight", 0.))
    score = cell_scores(Flow(float(data["sonic"])), data["centroid"], data["U"],
                        int(data["resolution"]), int(data["shell_cap"]), beta,
                        float(data.get("thermal_radius", 1.)))
    last, _ = late_means(h, rates)
    delivered = trapezoid(h["inward_r2"], h["time"])
    missed_T = h["inward_r2"]-rates["inward_T"].sum(axis=1)
    missed_j = h["inward_r2"]-h["retrograde_r2"]-rates["inward_j"].sum(axis=1)
    unbinned = np.maximum([trapezoid(x, h["time"])/delivered for x in (missed_T, missed_j)], 0.)
    return dict(sonic=float(data["sonic"]), mdot=float(data["mdot"]), time=end["time"],
                initial_N=int(h["cells"][0]), final_N=int(end["cells"]),
                cell_updates=int(end["updates"]), splits=int(end["splits"]), merges=int(end["merges"]),
                seconds=end["seconds"], steps=int(end["step"]), retries=int(end["retries"]),
                mdot_ratio=-end["mass_out"]/(end["time"]*float(data["mdot"])),
                mass_in=-end["mass_out"], angular_in=-end["angular_out"], energy_in=-end["energy_out"],
                mass_star=end["mass_star"], angular_star=end["angular_star"], energy_star=end["energy_star"],
                radiated=end["radiated"], cold_mass=end["cold_mass"], cold_cells=int(end["cold_cells"]),
                formed_fraction=-end["mass_star"]/end["mass_out"],
                jstar=end["angular_star"]/end["mass_star"] if end["mass_star"] else np.nan, max_mass_ratio=end["max_mass_ratio"],
                ic=str(data.get("ic", "legacy")), thermal_weight=beta,
                thermal_radius=float(data.get("thermal_radius", 1.)),
                off_target=np.mean((score < .5) | (score > 2.)),
                hlle_fraction=end["hlle_cells"]/end["updates"], shared=end["shared_heat"]/end["radiated"],
                remapped=end["remap"]/end["radiated"], extended=end["extended_heat"]/end["radiated"],
                predictor=end["predictor_heat"]/end["radiated"], deferred=int(end["deferred"]),
                predictor_extended=end["predictor_extended_heat"]/end["radiated"],
                unbinned_T=unbinned[0], unbinned_j=unbinned[1],
                unbinned_star=max(0., 1-rates["formed_R"][-1].sum()/end["mass_star"]) if end["mass_star"] else 0.,
                mass_error=error[0], angular_error=error[1], energy_error=error[2], **last)


def profiles(root):
    fig, axes = db.subplots(1, 2, figsize=(7.6, 3.25), layout="constrained", sharex=True)
    for k, s in enumerate(CASES):
        flow = Flow(s)
        r = np.sort(np.r_[np.geomspace(.02, OUTER, 1500), s, flow.cutoff])
        _, u, T = flow.spherical(r)
        for ax, y in zip(axes, (T/TVIR, u/np.sqrt(GAMMA*T))):
            ax.loglog(r, y, color=f"C{k}", ls=("-", "--")[k], label=label(s))
            ax.plot(s, y[np.searchsorted(r, s)], "o", color=f"C{k}", ms=4)
    for ax in axes:
        ax.set(xlabel=r"$r/R_{\rm circ}$", xlim=(.02, OUTER))
        ax.axvline(1., color=".5", ls=":", zorder=0)
    axes[0].set(ylabel=r"$T/T_{\rm vir}$", ylim=(.018, 2.1))
    axes[0].axhline(TCUT/TVIR, color=".5", ls=":", zorder=0)
    axes[0].legend(loc="center right")
    axes[1].set(ylabel=r"$|v_r|/c_s$", ylim=(.02, 30))
    axes[1].axhline(1., color=".5", ls=":", zorder=0)
    db.context(axes[1], "Spherical reference", loc="lower left")
    save(fig, root/"spherical_profiles")


def evolved_profiles(root, pair):
    """Show the measured inflow and the spherical reference on the same radii."""
    fig, axes = db.subplots(2, 3, figsize=(10., 5.25), layout="constrained",
                            sharex=True, sharey="col")
    # Remain inside the inscribed facets. Include the diagnostic radius exactly.
    r = np.sort(np.r_[np.geomspace(1., .9999*OUTER, 220), 2.])
    rows = []
    for k, (data, _, _, _) in enumerate(pair):
        s = float(data["sonic"])
        _, flux, T, u = surface_flux(data["points"], data["q"], r)
        incoming = np.maximum(flux, 0.)
        gross = incoming.sum(axis=1)
        weight = incoming/np.where(gross > 0., gross, np.nan)[:, None]
        temp = np.sum(weight*T, axis=1)/TVIR
        mach = np.sum(weight*u/np.sqrt(GAMMA*T), axis=1)
        net = flux.sum(axis=1)/float(data["mdot"])
        rows.append(np.column_stack((np.full_like(r, s), r, temp, mach, net, gross/data["mdot"])))
        _, u0, T0 = Flow(s).spherical(r)
        reference = (T0/TVIR, u0/np.sqrt(GAMMA*T0), np.ones_like(r))
        for ax, y, y0 in zip(axes[k], (temp, mach, net), reference):
            ax.axvline(2., color=".7", ls=":", zorder=0)
            ax.plot(r, y, color=f"C{k}", label="Evolved flow")
            ax.plot(r, y0, color=".22", ls="--", label="Spherical reference")
            ax.set(xscale="log", xlim=(1., OUTER))
        axes[k, 0].set(yscale="log", ylabel=r"Inflow $T/T_{\rm vir}$", ylim=(.018, 2.1))
        axes[k, 1].set(yscale="log", ylabel=r"Inflow $-v_r/c_s$")
        axes[k, 1].axhline(1., color=".6", ls=":", zorder=0)
        axes[k, 2].set(ylabel=r"Net $\dot M/\dot M_0$")
        db.context(axes[k, 0], label(s), loc="lower right")
    for ax in axes[-1]:
        ax.set_xlabel(r"$r/R_{\rm circ}$")
    axes[0, 1].legend(loc="upper right")
    np.savetxt(root/"radial.csv", np.vstack(rows), delimiter=",", comments="",
               header="sonic,r,T_in_Tvir,mach_in,net_mdot_mdot0,inward_mdot_mdot0")
    save(fig, root/"radial")


def maps(root, pair):
    """Nearest-site sampling shows the actual piecewise constant Voronoi cells."""
    fig, axes = db.subplots(2, 4, figsize=(12.6, 6.75), layout="constrained", sharex=True, sharey=True)
    specs = [(db.cmap("density"), LogNorm(.02, 500.), r"Density $\rho/\rho_{\rm ref}$"),
             (cmr.ember, LogNorm(.008, 2.), r"Temperature $T/T_{\rm vir}$"),
             (cmr.ocean, Normalize(0., 1.5), r"Rotation $v_\phi/v_c$"),
             (db.cmap("signed-velocity"), SymLogNorm(.5, vmin=-16., vmax=16.),
              r"Inward Mach number $-v_r/c_s$")]
    limit = 3.
    x = limit*(np.arange(768)+.5)/768
    X, Z = np.meshgrid(x, x-limit/2)
    pixels = np.stack((X, Z), axis=-1)
    images = [[] for _ in specs]
    for k, (data, _, _, _) in enumerate(pair):
        index = cKDTree(data["points"]).query(pixels)[1]
        rho, vR, vp, vz, p = data["q"].T
        R, z = data["centroid"].T
        vr = (R*vR+z*vz)/np.hypot(R, z)
        values = (rho/data["rho_ref"], p/rho/TVIR, vp, -vr/np.sqrt(GAMMA*p/rho))
        for j, (arr, (cmap, norm, _)) in enumerate(zip(values, specs)):
            ax = axes[k, j]
            images[j].append(ax.imshow(arr[index], origin="lower", extent=(0., limit, -limit/2, limit/2),
                                       cmap=cmap, norm=norm, interpolation="nearest", aspect="equal"))
            if j == 0:
                ax.set_ylabel(r"$z/R_{\rm circ}$")
                map_label(ax, label(float(data["sonic"])))
                # Unit arrows indicate the meridional flow direction only.
                arrows = np.s_[36::70, 36::70]
                ids = index[arrows]
                speed = np.hypot(vR[ids], vz[ids])
                scale = np.maximum(speed, .05)
                show = (Z[arrows] < 1.2) | (X[arrows] > 1.3)
                ax.quiver(X[arrows][show], Z[arrows][show], (vR[ids]/scale)[show], (vz[ids]/scale)[show],
                          color="white", alpha=.8, scale=17, width=.004, pivot="middle")
            if j == 1:
                map_label(ax, rf"$t/t_{{\rm circ}}={float(data['time'])/TCIRC:g}$")
            if k == 1:
                ax.set_xlabel(r"$R/R_{\rm circ}$")
            ax.set_xticks([0., 1., 2., 3.])
            ax.set_yticks([-1., 0., 1.])
    for j, group in enumerate(images):
        norm = specs[j][1]
        low = any(im.get_array().min() < norm.vmin for im in group)
        high = any(im.get_array().max() > norm.vmax for im in group)
        extend = ("neither", "min", "max", "both")[int(low)+2*int(high)]
        cb = db.shared_colorbar(group, label=specs[j][2], location="top",
                                layout_axes=axes[:, j], extend=extend)
        if j == 3:
            db.format_axis(cb, "decimal", ticks=[-10., -1., 0., 1., 10.])
    save(fig, root/"inner_flow")


def evolution(root, pair):
    fig, axes = db.subplots(2, 2, figsize=(8.1, 5.7), sharex=True, layout="constrained")
    for k, (data, h, _, _) in enumerate(pair):
        supply = float(data["mdot"])
        t = h["time"]/TCIRC
        style = dict(color=f"C{k}", ls=("-", "--")[k], label=label(float(data["sonic"])))
        # Finite differences use the integrated sinks, with no temporal smoothing.
        mid = .5*(t[1:]+t[:-1])
        dt = np.diff(h["time"])
        axes[0, 0].plot(mid, np.diff(h["mass_star"])/dt/supply, **style)
        axes[0, 1].plot(mid, 1.5*np.diff(h["angular_star"])/dt/supply, **style)
        axes[1, 0].plot(t, h["cold_mass"]/(supply*TCIRC), **style)
        axes[1, 1].plot(t, h["angular_inside"]/(2/3*supply*TCIRC), **style)
    for ax in axes[0]:
        ax.axhline(1., ls=":", color=".45", zorder=0)
        ax.set_ylim(bottom=0.)
    axes[0, 0].set_ylabel(r"Mass removal $\dot M_\star/\dot M_0$")
    axes[0, 1].set_ylabel(r"Angular momentum loss $\dot J_\star/\dot J_0$")
    axes[1, 0].set_ylabel(r"Cold mass $M_{\rm cold}(<2)/(\dot M_0 t_{\rm circ})$")
    axes[1, 1].set_ylabel(r"Gas spin $J_z(<2)/(\dot J_0 t_{\rm circ})$")
    for ax in axes[1]:
        ax.set(xlabel=r"$t/t_{\rm circ}$", xlim=(0., t[-1]))
        ax.set_ylim(bottom=0.)
    axes[0, 0].legend(loc="best")
    save(fig, root/"evolution")


def distributions(root, pair):
    """Positive inward flux at r=2 and mass removed by cylindrical radius."""
    fig, axes = db.subplots(1, 3, figsize=(10.1, 3.25), layout="constrained")
    for k, (data, h, rates, _) in enumerate(pair):
        _, curves = late_means(h, rates)
        edges = [rates[key+"_edges"] for key in ("T", "j", "R")]
        for ax, y, x in zip(axes, curves, edges):
            ax.stairs(y/np.diff(np.log10(x)), x, color=f"C{k}", ls=("-", "--")[k],
                      label=label(float(data["sonic"])), baseline=None)
    specs = [(r"$T/T_{\rm vir}$", r"\dot M_{\rm in}", "T", (1.e-5, 4.)),
             (r"$j_z/(R_{\rm circ} v_c)$", r"\dot M_{\rm in}", "j_z", (.002, 2.)),
             (r"$R/R_{\rm circ}$", r"\dot M_\star", "R", (.003, 2.))]
    for ax, (xlabel, component, field, xlim) in zip(axes, specs):
        ax.set(xlabel=xlabel, ylabel=rf"$(1/\dot M_{{\rm b}})\,d{component}/d\log_{{10}}{field}$",
               xscale="log", xlim=xlim)
        ax.set_ylim(bottom=0.)
    axes[0].axvline(TCUT/TVIR, color=".4", ls=":", zorder=0)
    # An isotropic supply with j = 1 - cos(theta)^2 has F(<j) = 1 - sqrt(1-j).
    # Integrate this distribution over the same log bins as the measured flux.
    j = pair[0][2]["j_edges"]
    cdf = 1-np.sqrt(np.maximum(0., 1-j))
    axes[1].stairs(np.diff(cdf)/np.diff(np.log10(j)), j, color=".3", ls=":", zorder=0,
                   label="Supply model", baseline=None)
    axes[1].legend(loc="upper left")
    save(fig, root/"distributions")


def compare(root):
    pair = [check(root/f"rs{s:g}") for s in CASES]
    for key in ("resolution", "shell_cap", "time", "tstar", "tcut", "outer"):
        assert pair[0][0][key] == pair[1][0][key]
    for key, default in (("ic", "legacy"), ("thermal_weight", 0.), ("thermal_radius", 1.)):
        assert pair[0][0].get(key, default) == pair[1][0].get(key, default)
    rows = [summary(*run) for run in pair]
    with (root/"summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    with (root/"orbits.csv").open("w", newline="") as stream:
        writer = None
        for data, h, rates, _ in pair:
            edges = np.arange(int(h["time"][-1]/TCIRC)+1)*TCIRC
            indices = np.searchsorted(h["time"], edges)
            for orbit, (start, stop) in enumerate(zip(indices, indices[1:]), 1):
                averages, _ = means(h, rates, start, stop)
                dm, dj = rates["enclosed"][stop]-rates["enclosed"][start]
                row = dict(sonic=float(data["sonic"]), orbit=orbit, **averages,
                           volume_growth=dm/(h["mass_out"][start]-h["mass_out"][stop]),
                           volume_spin_growth=dj/(h["angular_out"][start]-h["angular_out"][stop]))
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
    # Use the TrueType preset to keep PDF font descriptors and embedded
    # programs consistent on this Matplotlib installation.
    with db.style_context(font="helvetica"):
        profiles(root)
        evolved_profiles(root, pair)
        maps(root, pair)
        evolution(root, pair)
        distributions(root, pair)
    for row in rows:
        print(f"Rs = {row['sonic']:g}, SFR / supply = {row['sfr']:.3f}, "
              f"cold fraction of inflow = {row['r2_cold']:.3f}, "
              f"largest budget residual = {max(row[k+'_error'] for k in ('mass','angular','energy')):.2g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Directory containing both rs0.1 and rs10")
    compare(parser.parse_args().root)
