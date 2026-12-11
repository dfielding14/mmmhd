"""Compare matched rotating-halo and seeded-disk runs saved with --frames.

Pass the two rs0.1 directories, control first. Time in the CSVs is in
R_circ/v_c. Acoustic energies use Mdot_0 (R_circ/v_c) v_c^2.
"""
import argparse
from pathlib import Path

import cmasher as cmr
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.colors import LogNorm
from scipy.integrate import trapezoid

from movingmesh.analysis.compare_rotating_flow import check
from movingmesh.analysis.flow_waves import pulse_metrics, shell_series, window, write_table
from movingmesh.cgm import Flow, TCIRC, TSTAR, TVIR
from movingmesh.cylmesh import Mesh
from movingmesh.visualization.plotting import db, map_label, save

RADII = np.array([2., 4., 8.])


def initial_surface(output):
    """Incident halo flux at the two analytic disk surfaces, before a Riemann solve."""
    flow = Flow(.1)
    R, sigma, height, B = flow.disk
    rho, vR, vphi, vz, P = flow.initial(np.column_stack((R, height)), "rotating").T
    slope = np.gradient(height, R)
    normal = (slope*vR-vz)/np.sqrt(1+slope**2)
    incident = 4*np.pi*R*rho*(slope*vR-vz)/flow.mdot
    sink = 2*np.pi*R*sigma/(flow.mdot*TSTAR)
    j = R*np.sqrt(R*B(R, 1))
    ram = rho*normal**2/P
    np.savetxt(output/"surface.csv", np.column_stack((R, height, sigma, j, incident, sink, ram)),
               delimiter=",", comments="",
               header="R,height,sigma,j_disk,dMin_dR_over_mdot,dMsink_dR_over_mdot,ram_over_P")
    print(f"Initial incident flux / supply = {trapezoid(incident, R):.5f}, "
          f"sink / supply = {trapezoid(sink, R):.5f}, max ram / P = {ram.max():.5f}")


def storage(name, h, rates):
    """Aperture budgets at checkpoints with exact clipped volumes inside r=2."""
    mass = rates["enclosed"][:, 0]
    scale = float(rates["mdot"])*TCIRC
    for i in np.flatnonzero(np.isfinite(mass)):
        stars = h["mass_star"][i]
        cold = h["cold_mass"][i]
        yield dict(run=name, orbits=h["time"][i]/TCIRC, mass=mass[i]/scale,
                   cold=cold/scale, removed=stars/scale,
                   net_inward=(mass[i]-mass[0]+stars)/scale,
                   cold_gain_plus_removed=(cold-h["cold_mass"][0]+stars)/scale)


def disk_maps(folders, histories, end, output):
    """Plot actual cells at matched stages of the initial adjustment."""
    fig, axes = db.subplots(3, 2, figsize=(8.6, 7.5), sharex=True, sharey=True,
                            layout="constrained")
    images = []
    for column, folder, h, label in zip(axes.T, folders, histories, ("Halo only", "Halo + disk")):
        with np.load(folder/"initial.npz") as z:
            outer, segments = float(z["outer"]), int(z["segments"])
        for ax, time in zip(column, (0., .25*TCIRC, end)):
            index = np.argmin(abs(h["time"]-time))
            path = folder.parent/"movies"/"frames"/folder.name/f"{index:04d}.npz"
            with np.load(path) as z:
                assert z["time"] == h["time"][index]
                m = Mesh.sphere(z["points"], outer, segments)
                q = z["q"]
            keep = np.flatnonzero(np.linalg.norm(m.centroid, axis=1) < 2.5)
            cells = m.polygons
            art = PolyCollection([cells[i] for i in keep], array=q[keep, 4]/q[keep, 0]/TVIR,
                                 cmap=cmr.ember, norm=LogNorm(.015, 1.6),
                                 edgecolors=(1., 1., 1., .42), lw=.32)
            images.append(ax.add_collection(art))
            ax.set(xlim=(0., 1.4), ylim=(-.38, .38), yticks=[-.3, 0., .3], aspect="equal")
            map_label(ax, label+rf"    $t/t_{{\rm circ}}={time/TCIRC:g}$", loc="upper right")
        column[-1].set_xlabel(r"$R/R_{\rm circ}$")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$z/R_{\rm circ}$")
    cb = db.shared_colorbar(images, label=r"$T/T_{\rm vir}$", location="top",
                            layout_axes=axes, extend="both", aspect=40)
    db.format_axis(cb, "decimal", ticks=[.02, .05, .1, .2, .5, 1., 1.5])
    save(fig, output/"disk_maps")


def compare(control, disk, output):
    with np.load(control/"initial.npz") as a, np.load(disk/"initial.npz") as b:
        if a["ic"] != "rotating" or b["ic"] != "disk" or a["sonic"] != .1:
            raise ValueError("Expected a rotating control and a disk trial at sonic radius 0.1")
        for key in ("points", "resolution", "shell_cap", "sonic", "mdot", "gamma",
                    "tcut", "tvir", "tstar", "tcirc", "outer", "segments"):
            np.testing.assert_array_equal(a[key], b[key], err_msg=key)
        for key, default in (("thermal_weight", 0.), ("thermal_radius", 1.)):
            np.testing.assert_equal(float(a.get(key, default)), float(b.get(key, default)))
        hot = b["q"][:, 4] > 2*float(b["tcut"])*b["q"][:, 0]
        np.testing.assert_array_equal(a["U"][hot], b["U"][hot])
        mdot, tstar = float(a["mdot"]), float(a["tstar"])

    histories, aperture = [], []
    for path in (control, disk):
        data, history, rates, _ = check(path)
        histories.append(history)
        aperture.extend(storage(str(data["ic"]), history, rates))
    end = min(h["time"][-1] for h in histories)
    if end < 13:
        raise ValueError("Need both runs through t=13 for the full r=8 wave window")
    fig, axes = db.subplots(3, 1, figsize=(6.8, 7.4), sharex=True, layout="constrained")
    pulses, series, budgets, sensitivity = [], [], [], []
    for folder, h, name, label in zip((control, disk), histories, ("rotating", "disk"),
                                      ("Halo only", "Halo + disk")):
        # Keep one bracketing frame for endpoint interpolation.
        n = np.searchsorted(h["time"], end)+1
        waves = shell_series(folder, RADII, limit=n, ic=name)
        pulses.extend(pulse_metrics(waves, name, RADII))
        # Vary the angular sampling and the arrival window independently.
        finer = shell_series(folder, RADII, nmu=512, limit=n, ic=name)
        for j, r in enumerate(RADII):
            for w, pad in ((waves, -1.), (waves, 0.), (waves, 1.), (finer, 0.)):
                left, right = max(0., r-4-pad), r+5+pad
                if right <= end:
                    times, power = window(w["time"], w["power_out"][:, j], left, right)
                    sensitivity.append(dict(run=name, r=r, rays=w["nmu"], t0=left, t1=right,
                                            energy_plus=trapezoid(power, times)))
        t = np.minimum(h["time"][:n], end)

        def sample(values):
            return np.interp(t, h["time"][:n], values[:n])

        mass = sample(h["mass_star"])
        angular = sample(h["angular_star"])
        rate = np.diff(mass)/np.diff(t)/mdot
        net = sample(h["net_r2"])/mdot
        cold = sample(h["cold_mass"])/(mdot*tstar)
        plus = sample(waves["plus"][:, -1])
        axes[0].plot(t/TCIRC, plus, label=label)
        axes[1].plot(t/TCIRC, net)
        axes[2].plot((t[1:]+t[:-1])/(2*TCIRC), rate)
        for i, time in enumerate(t):
            series.append(dict(run=name, time=time, Aplus8=plus[i], net_r2=net[i], cold_over_mdot_tstar=cold[i],
                               sink_previous_interval=rate[i-1] if i else np.nan,
                               mass_star=mass[i], angular_star=angular[i]))
        row = dict(run=name, end=end, cold_initial=cold[0], cold_final=cold[-1],
                   cold_peak=cold.max(), t_peak_orbits=t[cold.argmax()]/TCIRC,
                   updates=sample(h["updates"])[-1], seconds=sample(h["seconds"])[-1],
                   sink_first_orbit=np.interp(TCIRC, t, mass)/(mdot*TCIRC),
                   sink_last_half_orbit=(mass[-1]-np.interp(end-.5*TCIRC, t, mass))/(.5*TCIRC*mdot),
                   mean_sink=mass[-1]/(mdot*end),
                   mean_jstar=angular[-1]/mass[-1] if mass[-1] else np.nan)
        for key in ("mass", "angular", "energy"):
            residual = sample(h[key]+h[key+"_out"]+h[key+"_star"]-h[key][0])
            if key == "energy":
                residual += sample(h["radiated"])
            row["max_abs_"+key+"_residual_over_supplied"] = abs(residual).max()/abs(sample(h["mass_out"])[-1])
        budgets.append(row)

    axes[0].set_ylabel(r"$\langle A_+(8)\rangle/v_c$")
    axes[0].legend(loc="lower left")
    axes[1].set_ylabel(r"$\dot M_{\rm net}(2)/\dot M_0$")
    axes[2].set(ylabel=r"$\dot M_\star/\dot M_0$", xlabel=r"$t/t_{\rm circ}$", xlim=(0, end/TCIRC))
    for ax, level in zip(axes, (0, 1, 1)):
        ax.axhline(level, ls=":", lw=.8, color=".6")
    output.mkdir(parents=True, exist_ok=True)
    initial_surface(output)
    for name, rows in (("pulses", pulses), ("series", series), ("budgets", budgets),
                       ("storage", aperture), ("sensitivity", sensitivity)):
        write_table(output/f"{name}.csv", rows)
    save(fig, output/"disk_start")
    disk_maps((control, disk), histories, end, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("disk", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    compare(**vars(parser.parse_args()))
