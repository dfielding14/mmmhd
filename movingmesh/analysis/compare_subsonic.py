"""Audit first-order R-z starts and their unmodified late continuations."""
import argparse
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid

from movingmesh.analysis.compare_flow_box import averages
from movingmesh.analysis.compare_rotating_flow import check, enclosed
from movingmesh.analysis.flow_interface import COLD, case_folder, cut_statistics, vertical_cuts
from movingmesh.analysis.flow_waves import pulse_metrics, shell_series, window, write_table
from movingmesh.cgm import TCIRC
from movingmesh.cylmesh import Mesh
from movingmesh.problems.rotating_flow import checkpoints, saved_mesh


def acoustic_windows(waves, run, end):
    """Compare equal durations, separating mean offset from time variability."""
    t = waves["time"]/TCIRC
    rows = []
    for j, r in enumerate(waves["r"]):
        for key in ("plus", "minus", "vr"):
            y = waves[key][:, j]
            # Fix the inner-flow reference before examining the 12-16 holdout.
            times, sample = window(t, y, 8, 12)
            reference = trapezoid(sample, times)/4
            for a in range(0, end, 4):
                times, sample = window(t, y, a, a+4)
                mean = trapezoid(sample, times)/4
                rms = np.sqrt(trapezoid((sample-mean)**2, times)/4)
                rows.append(dict(run=run, r=r, field=key, first=a, last=a+4,
                                 mean=mean, rms=rms, min=sample.min(), max=sample.max(),
                                 reference=reference, rms_vs_reference=np.hypot(rms, mean-reference)))
    return rows


def disk_samples(folder, first, last):
    """Sample 16 times per orbit, including both endpoints of the interval."""
    with np.load(folder/"initial.npz") as z:
        outer, segments = float(z["outer"]), int(z["segments"])
    with np.load(folder/"rates.npz") as z:
        times = z["time"]
    frames = folder.parent/"movies"/"frames"/folder.name
    for i in range(first*128, last*128+1, 8):
        with np.load(frames/f"{i:04d}.npz") as z:
            assert z["time"] == times[i]
            mesh = Mesh.sphere(z["points"], outer, segments,
                               incremental=z.get("solver", "reference") != "reference")
            np.testing.assert_allclose(mesh.centroid, z["centroid"], atol=2.e-13)
            yield mesh, z["q"]


def disk_columns(samples):
    """Integrate the cold layer on both faces, with an independent rotation cut."""
    cuts = []
    cold_mass = rotating_mass = kinetic = pressure = inward = 0.
    for mesh, q in samples:
        cuts.extend(vertical_cuts(mesh, q))
        R, z = mesh.centroid.T
        rho, vR, vphi, vz, p = q.T
        cold = (R >= .2) & (R < 1.) & (abs(z) < 1.) & (p/rho < COLD)
        m = rho*mesh.volume
        cold_mass += m[cold].sum()
        disk = cold & (vphi > .8) & (abs(vR) < .25)
        rotating_mass += m[disk].sum()
        kinetic += m[disk] @ vz[disk]**2
        pressure += mesh.volume[disk] @ p[disk]
        inward -= m[disk] @ (np.sign(z[disk])*vz[disk])
    return dict(**cut_statistics(cuts), rotating_fraction=rotating_mass/cold_mass,
                rotating_vz2_over_T=kinetic/pressure, rotating_inward=inward/rotating_mass)


def halo_fluxes(paths, h, waves, run, end):
    """Check primitive shell sampling against the change of clipped gas plus the sink."""
    rows = []
    for last in sorted({16, end}):
        count = [last-4, last]
        a, b = h[np.array(count)*128]
        mass = []
        radii = [80., 90., 98.]
        for orbit in count:
            with np.load(paths[2*orbit]) as z:
                mesh = saved_mesh(z)
                mass.append([enclosed(mesh, z["U"], r)[0] for r in radii])
                mdot = float(z["mdot"])
        dt = b["time"]-a["time"]
        for r, dm in zip(radii, np.subtract(mass[1], mass[0])):
            j = np.flatnonzero(waves["r"] == r)[0]
            t, y = window(waves["time"], waves["mdot"][:, j], a["time"], b["time"])
            rows.append(dict(run=run, first=last-4, last=last, r=r,
                             sampled=trapezoid(y, t)/dt, net=(dm+b["mass_star"]-a["mass_star"])/(dt*mdot),
                             boundary=(a["mass_out"]-b["mass_out"])/(dt*mdot)))
    return rows


def measure(root, name):
    folder = case_folder(root, name, .1)
    out = root/"diagnostics"
    out.mkdir(exist_ok=True)
    z, h, rates, errors = check(folder)
    n, beta = int(z["resolution"]), float(z["thermal_weight"])
    assert z["sonic"] == .1 and z["ic"] == "rotating" and not z.get("disk_mesh", False)
    assert z["shell_cap"] == 12*n and z.get("thermal_radius", 1.) == 1.
    end = round(h["time"][-1]/TCIRC)
    assert end >= 16 and end % 4 == 0 and h["time"][-1] == end*TCIRC
    paths = checkpoints(folder)
    assert len(paths) == 2*end+1
    if beta:
        mass = {64: "return64", 128: "rotating", 256: "mass_six"}[n]
        with np.load(paths[0]) as a, np.load(case_folder(root, mass, .1)/"initial.npz") as b:
            for k in ("points", "U"):
                np.testing.assert_array_equal(a[k], b[k])

    meta = dict(run=name, n=n, beta=beta)
    rows = [dict(**meta, **averages(h, rates, a, a+width))
            for width in (1, 4) for a in range(0, end, width)]
    write_table(out/f"{name}_rates.csv", rows)
    cols = [dict(**meta, first=a, last=a+4, **disk_columns(disk_samples(folder, a, a+4)))
            for a in range(8, end, 4)]
    write_table(out/f"{name}_disk.csv", cols)
    write_table(out/f"{name}_budget.csv", [dict(**meta, end=end, mass=errors[0],
                angular=errors[1], energy=errors[2], retries=int(h["retries"][-1]),
                updates=int(h["updates"][-1]), updates_0_16=int(h["updates"][16*128]))])

    radii = np.arange(2., 99., 2.) if end > 16 else np.array([2., 4., 8., 16., 32., 64., 80., 90., 98.])
    waves = shell_series(folder, radii)
    np.savez_compressed(out/f"{name}_waves.npz", **waves)
    write_table(out/f"{name}_launch.csv", pulse_metrics(waves, name, radii))
    write_table(out/f"{name}_acoustics.csv", acoustic_windows(waves, name, end))
    write_table(out/f"{name}_halo.csv", halo_fluxes(paths, h, waves, name, end))
    print(f"{name}  {end} orbits  max error {max(errors):.2g}  "
          f"last four orbits  sink {rows[-1]['sink']:.5f}  net {rows[-1]['r2_budget']:.5f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--root", type=Path, default=Path("output/subsonic"))
    args = parser.parse_args()
    for name in args.names:
        measure(args.root, name)
