"""Rotating hydro cooling flows in a spherical R-z volume with a live reservoir."""

import argparse
import csv
import shutil
import warnings
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.spatial import cKDTree

from movingmesh import cylindrical as cyl
from movingmesh.adapt import measure
from movingmesh.cgm import GAMMA, OUTER, TCIRC, TCUT, TSTAR, TVIR, Flow, cool, potential, star_formation, totals

ROOT = Path("output/rotating_flow")


def target_mass(flow, r, resolution, shell_cap=0):
    """Mass per cell, optionally coarsened using the *initial* outer halo."""
    mass = flow.mdot/resolution
    if shell_cap == 0:
        return np.full_like(r, mass, dtype=float)
    rho, _, _ = flow.spherical(np.maximum(r, 1.))
    return np.maximum(mass, 4*np.pi*r**3*rho/shell_cap)


def disk_sites(flow, mesh, resolution):
    """Resolve the cold column and put a hot site across each surface."""
    R, sigma, height, _ = flow.disk
    # For square cells in R,z, m = 2 pi R [Sigma/(2 height)] spacing^2.
    inv_spacing = np.sqrt(np.pi*R*sigma/height*resolution/flow.mdot)
    count = cumulative_trapezoid(inv_spacing, R, initial=0.)
    last = np.flatnonzero(2*height*inv_spacing >= .6)[-1]
    n = max(1, round(count[last]))
    radii = np.interp((np.arange(n)+.5)*count[last]/n, count, R)
    thickness = 2*np.interp(radii, R, height)
    nz = np.maximum(1, np.rint(thickness*np.interp(radii, R, inv_spacing))).astype(int)
    dz = thickness/nz
    columns = [np.column_stack((np.full(m+2, r), d*(np.arange(-1, m+1)+.5-m/2)))
               for r, d, m in zip(radii, dz, nz)]
    # Straddle the midplane where the tail is thinner than one cell.
    # Otherwise a large halo cell at exactly z=0 can sample the cold phase.
    dx = 1/inv_spacing[last]
    tail = np.arange(radii[-1]+dx, R[-1]+dx, dx)
    columns.append(np.column_stack((np.repeat(tail, 2), np.tile([-.5*dx, .5*dx], len(tail)))))
    sites = np.vstack(columns)
    spacing = np.r_[np.repeat(dz, nz+2), np.full(2*len(tail), dx)]
    distance, nearest = cKDTree(sites).query(mesh.points)
    keep = distance > .92*spacing[nearest]
    return mesh.rebuild(np.vstack((mesh.points[keep], sites)))


def initial(flow, resolution, shell_cap=0, ic="legacy", disk_mesh=False, *, incremental=False):
    """Seed approximately equal-mass rings, evenly spaced in solid angle."""
    r = np.geomspace(.001, OUTER, 16385)
    rho, _, _ = flow.spherical(np.maximum(r, 1.))
    count = 4*np.pi*r**3*rho/target_mass(flow, r, resolution, shell_cap)
    mass = cumulative_trapezoid(count, np.log(r), initial=0.)
    left = round(mass[-1])
    rings = []
    while left > 0:
        # Square cells near the equator. Work inwards from the fixed surface.
        per_log = np.interp(left, mass, count)
        # Evaluate the shell population half a shell inwards. In the
        # constant-density core d(count per log r)/d(count) = 3.
        n = min(left, max(1, round(np.sqrt(2*per_log+2.25)-1.5)))
        radius = np.interp(left-.5*n, mass, r)
        cosine = 2*(np.arange(n)+.5)/n-1
        rings.append(radius*np.column_stack((np.sqrt(1-cosine**2), cosine)))
        left -= n
    mesh = cyl.Mesh.sphere(np.vstack(rings), OUTER)
    # Move sites towards the area centroid to reduce polar aspect ratios.
    for _ in range(2):
        mesh = mesh.rebuild(mesh.area_center)
    if disk_mesh or ic == "disk":
        mesh = disk_sites(flow, mesh, resolution)
    if incremental:
        # Keep the original initial site layout at each resolution.
        mesh = cyl.Mesh.sphere(mesh.points, OUTER, mesh.segments, incremental=True)
    return mesh, cyl.conserved(mesh, flow.initial(mesh.centroid, ic), GAMMA)


def advance(flow, mesh, U, dt, counters=None, *, region=None):
    """Symmetric source splitting around one moving PLM/HLLC/RK2 step."""
    mask = {} if region is None or region.active is None else {"active": region.active}
    a, stars1 = star_formation(mesh, U, flow.rho_ref, dt/2, **mask)
    a, loss1 = cool(mesh, a, dt/2, **mask)
    new, b, budget = cyl.step(mesh, a, dt, GAMMA, potential=potential,
                              boundary=flow.reservoir, budget=True, _region=region)
    b, loss2 = cool(new, b, dt/2, **mask)
    b, stars2 = star_formation(new, b, flow.rho_ref, dt/2, **mask)
    out = np.array([budget["mass_out"], budget["angular_out"], budget["energy_out"]])
    removed = totals(mesh, stars1) + totals(new, stars2)
    if counters is not None:
        for key in ("predictor_heat", "shared_heat", "hlle_cells", "extended_heat", "predictor_extended_heat"):
            counters[key] += budget[key]
    return new, b, out, removed, loss1+loss2, stars1[:, 0], stars2[:, 0]


def refinement_score(gas, r, targets, thermal_weight, thermal_radius=1.):
    """Blend mass and internal energy locally, matching their targets at T_cut.

    cyl.adapt supplies linear momenta here, including m v_phi rather than L_z.
    The thermal fraction tapers to zero between one and two thermal radii.
    """
    if thermal_weight == 0:
        return gas[:, 0]/targets
    weight = .5*thermal_weight*(1+np.cos(np.pi*np.clip(r/thermal_radius-1., 0., 1.)))
    equivalent_mass = measure(gas, "thermal")*((GAMMA-1)/TCUT)
    return ((1-weight)*gas[:, 0]+weight*equivalent_mass)/targets


def cell_scores(flow, centroid, U, resolution, shell_cap, thermal_weight, thermal_radius=1.):
    """Evaluate the adaptation score on a saved R-z state containing L_z."""
    r = np.linalg.norm(centroid, axis=1)
    targets = target_mass(flow, r, resolution, shell_cap)
    gas = U.copy()
    gas[:, 2] /= centroid[:, 0]
    return refinement_score(gas, r, targets, thermal_weight, thermal_radius)


def refine(flow, mesh, U, resolution, shell_cap, counters=None, thermal_weight=0., thermal_radius=1.,
           *, archived_centroids=False):
    if shell_cap or thermal_weight:
        r = np.linalg.norm(mesh.centroid, axis=1)
        targets = target_mass(flow, r, resolution, shell_cap)

        def ratio(gas):
            return refinement_score(gas, r, targets, thermal_weight, thermal_radius)

        criterion, target = ratio, 1.
    else:
        criterion, target = "mass", flow.mdot/resolution
    return cyl.adapt(mesh, U, criterion, target, potential=potential, remap_order=2, corrections=counters,
                     archived_centroids=archived_centroids)


# Integrate snapshot diagnostics over equal solid angles on the r=2 sphere.
# The conservative budget uses the actual RK flux at the outer boundary.
# The cooling cutoff does not forbid colder, expanding gas. Include the
# low-temperature tail without changing the 1/12 dex bins around the cutoff.
T_EDGES = np.geomspace(1.e-12, 100., 169)
J_EDGES = np.geomspace(1.e-6, 4., 85)
R_EDGES = np.geomspace(.001, 2., 57)


def surface_flux(points, q, r):
    """Sample one or several spheres on equal solid angles. Inflow is positive."""
    mu = (np.arange(2048)+.5)/1024-1
    sine = np.sqrt(1-mu**2)
    r = np.asarray(r, dtype=float)
    x = r[..., None, None]*np.column_stack((sine, mu))
    cell = cKDTree(points).query(x)[1]
    rho, vR, _, vz, pressure = np.moveaxis(q[cell], -1, 0)
    u = -(vR*sine+vz*mu)
    return cell, 4*np.pi*r[..., None]**2/len(mu)*rho*u, pressure/rho, u


def inflow(mesh, q):
    """One-sided gross inflow and net mass flux just upstream of the sink region."""
    cell, rate, T, _ = surface_flux(mesh.points, q, 2.)
    j = mesh.radius[cell]*q[cell, 2]
    inward = np.maximum(rate, 0.)
    data = dict(net_r2=rate.sum(), inward_r2=inward.sum(), angular_r2=rate@j,
                cold_r2=inward[T < 2*TCUT].sum(), retrograde_r2=inward[j <= 0].sum())
    by_temp = np.histogram(T/TVIR, T_EDGES, weights=inward)[0]
    prograde = j > 0.
    by_j = np.histogram(j[prograde], J_EDGES, weights=inward[prograde])[0]
    return data, by_temp, by_j


def checkpoints(folder):
    """Snapshots ordered by their integer half-orbit index."""
    middle = sorted(folder.glob("half_orbit_*.npz"), key=lambda p: int(p.stem.split("_")[-1]))
    return [folder/"initial.npz", *middle, folder/"final.npz"]


def saved_mesh(data):
    """Reconstruct using the geometry that produced this particular checkpoint."""
    return cyl.Mesh.sphere(data["points"], float(data["outer"]), int(data["segments"]),
                           incremental=data.get("solver", "reference") != "reference")


def archived_remap(data):
    """Reference trajectories predating component-wise Shapely centroids."""
    return data.get("solver", "reference") == "reference" and data.get("remap_version", 1) == 1


def interval(flow, mesh, U, limit, step, counters, solver, subcycles, formed=None):
    """One synchronization interval, including all accepted source terms."""
    if solver != "reference":
        from movingmesh import multirate

    # Never straddle a split/merge or skip an output sample. Preserve the
    # original cadence of one adaptation per five inner steps.
    count = min(subcycles, 5-step % 5)
    if subcycles > 1:
        limit = min(limit, TCIRC/128)
    attempts = 10 + int(count > 1)
    for attempt in range(attempts):
        # A failed substep or join discards this entire tentative ledger.
        ledger = counters.copy()
        flux, stars = np.zeros(3), np.zeros(3)
        bins = np.zeros(len(R_EDGES)-1) if formed is None else formed.copy()
        loss = work = 0
        trial_dt = limit

        def take(m, state, dt, region):
            nonlocal loss, work, trial_dt
            trial_dt = dt
            new, V, out, removed, radiation, a, b = advance(flow, m, state, dt, ledger, region=region)
            flux[:] += out
            stars[:] += removed
            loss += radiation
            for grid, dm in ((m, a), (new, b)):
                if dm.any():
                    bins[:] += np.histogram(grid.radius, R_EDGES, weights=dm)[0]
            work += len(V) if region is None or region.active is None else int(region.active.sum())
            return new, V

        try:
            if solver == "reference":
                dt = min(cyl.timestep(mesh, U, GAMMA, potential=potential), limit)
                new, V = take(mesh, U, dt, None)
                steps = 1
            else:
                new, V, dt, steps = multirate.cycle(mesh, U, limit, count, solver == "fast",
                                                    flow.reservoir, take)
            break
        except FloatingPointError:
            if attempt == attempts-1:
                raise
            if count > 1:
                count = 1
            else:
                limit = .5*trial_dt
    counters.update(ledger)
    return new, V, dt, steps, work, attempt, flux, stars, loss, bins


def run(sonic, resolution=16, shell_cap=0, end=TCIRC, output=ROOT, restart=None, frames=False,
        thermal_weight=0., ic="legacy", thermal_radius=1., disk_mesh=False,
        solver="reference", subcycles=1):
    """Run one rotating reference, storing the full open-system budget."""
    if resolution < 1 or shell_cap < 0 or not 0 < end < np.inf:
        raise ValueError("Require positive resolution and duration and a nonnegative shell cap")
    if not 0 <= thermal_weight <= 1:
        raise ValueError("Thermal weight must be between 0 and 1")
    if not 0 < thermal_radius < np.inf:
        raise ValueError("Thermal radius must be positive and finite")
    if solver not in ("reference", "fast-jax", "fast"):
        raise ValueError("Unknown rotating flow solver")
    if (not isinstance(subcycles, (int, np.integer)) or subcycles not in range(1, 6)
            or (solver == "reference" and subcycles != 1)):
        raise ValueError("Use 1 to 5 subcycles with fast or fast-jax, or 1 with reference")
    fast = solver != "reference"
    if fast:
        try:
            from movingmesh import _gcl, _remap, _rz_flux, _voronoi, multirate  # noqa: F401
        except ImportError as exc:
            raise ImportError("Build the CPU kernels with python setup.py build_ext --inplace") from exc
    disk_mesh = disk_mesh or ic == "disk"
    if disk_mesh and sonic != .1:
        raise ValueError("The disk mesh requires --sonic 0.1")
    start = perf_counter()
    flow = Flow(sonic)
    folder = Path(output)/f"n{resolution}_cap{shell_cap}"/f"rs{sonic:g}"
    folder.mkdir(parents=True, exist_ok=True)
    archived = False
    if restart is None:
        mesh, U = initial(flow, resolution, shell_cap, ic, disk_mesh, incremental=fast)
    else:
        restart = Path(restart)
        source = restart.parent
        if folder.resolve() == source.resolve():
            raise ValueError("Restart into a separate output directory")
        with np.load(restart) as z:
            if ((z["resolution"], z["shell_cap"], z["sonic"]) != (resolution, shell_cap, sonic)
                    or z.get("thermal_weight", 0.) != thermal_weight or z.get("ic", "legacy") != ic
                    or z.get("thermal_radius", 1.) != thermal_radius
                    or z.get("disk_mesh", False) != disk_mesh):
                raise ValueError("Restart parameters differ from the saved run")
            mesh = cyl.Mesh.sphere(z["points"], float(z["outer"]), int(z["segments"]), incremental=fast)
            U, saved_time = z["U"], float(z["time"])
            if fast and z.get("solver", "reference") != "reference" and "plm_taper" not in z:
                warnings.warn("Continuing an older fast checkpoint with tapered PLM and the updated "
                              "moving-interface scheduler. The numerical trajectory will change.",
                              stacklevel=2)
            same_geometry = (z.get("solver", "reference") != "reference") == fast
            archived = not fast and archived_remap(z)
            if archived:
                warnings.warn("Continuing the archived reference remap for exact restart compatibility",
                              stacklevel=2)
    if frames:
        movie = folder.parent/"movies"/"frames"/folder.name
        movie.mkdir(parents=True, exist_ok=True)
    metadata = dict(sonic=sonic, mdot=flow.mdot, rho_ref=flow.rho_ref, cutoff=flow.cutoff,
                    resolution=resolution, shell_cap=shell_cap, gamma=GAMMA, tcut=TCUT,
                    tvir=TVIR, segments=mesh.segments, outer=OUTER, tcirc=TCIRC, tstar=TSTAR,
                    thermal_weight=thermal_weight, thermal_radius=thermal_radius, ic=ic, disk_mesh=disk_mesh)
    if fast:
        metadata.update(solver=solver, subcycles=subcycles, plm_taper=multirate.PLM_TAPER,
                        time_interface="moving" if subcycles > 1 else "single")
    elif not archived:
        metadata["remap_version"] = 2
    first = totals(mesh, U)
    out = np.zeros(3)
    stars = np.zeros(3)
    step = splits = merges = updates = retries = 0
    counters = dict(shared_heat=0., predictor_heat=0., hlle_cells=0, remap=0., deferred=0,
                    extended_heat=0., predictor_extended_heat=0.)
    if fast:
        counters.update(syncs=0, subcycled_steps=0)
    t = radiated = 0.
    formed = np.zeros(len(R_EDGES)-1)
    times, by_T, by_j, by_R = [], [], [], []
    sample = 0
    if restart is not None:
        # Restore the accepted-step count (sets the refinement phase) and all
        # cumulative budgets. The original files remain untouched.
        with (source/"history.csv").open(newline="") as stream:
            history = list(csv.DictReader(stream))
        with np.load(source/"rates.npz") as z:
            k = np.searchsorted(z["time"], saved_time)
            if (k >= len(z["time"]) or z["time"][k] != saved_time or k % 64 or
                    not 0 < saved_time < end or int(saved_time*128/TCIRC+1.e-10) != k):
                raise ValueError("Restart from an earlier half-orbit checkpoint")
            times = list(z["time"][:k+1])
            by_T, by_j, by_R = (list(z[key][:k+1]) for key in ("inward_T", "inward_j", "formed_R"))
        formed = by_R[-1].copy()
        last = history[k]
        t, radiated = saved_time, float(last["radiated"])
        step, splits, merges, updates, retries = (int(last[key]) for key in
                                                 ("step", "splits", "merges", "updates", "retries"))
        if fast and "syncs" not in last:
            for row in history[:k+1]:
                row.update(syncs=row["step"], subcycled_steps=0)
        if "syncs" in last:
            counters.update(syncs=0, subcycled_steps=0)
        counters = {key: type(val)(last[key]) for key, val in counters.items()}
        keys = ("mass", "angular", "energy")
        first = np.array([float(history[0][x]) for x in keys])
        out = np.array([float(last[x+"_out"]) for x in keys])
        stars = np.array([float(last[x+"_star"]) for x in keys])
        recorded = [float(last[x]) for x in keys]
        if same_geometry:
            np.testing.assert_array_equal(totals(mesh, U), recorded)
        else:
            np.testing.assert_allclose(totals(mesh, U), recorded, rtol=2.e-13)
        for i, path in enumerate(checkpoints(source)[:k//64+1]):
            shutil.copyfile(path, folder/("initial.npz" if i == 0 else f"half_orbit_{i}.npz"))
        if frames:
            previous = source.parent/"movies"/"frames"/source.name
            if (previous/"0000.npz").is_file():
                # The original movies used two frames per history sample.
                # Keep precisely the accepted states in the copied history.
                with np.load(previous/"0001.npz") as z:
                    stride = 1 if z["time"] == times[1] else 2
                for i, time in enumerate(times):
                    path = previous/f"{stride*i:04d}.npz"
                    with np.load(path) as z:
                        if z["time"] != time or z["step"] != int(history[i]["step"]):
                            raise ValueError("Movie frames do not match the restart history")
                    shutil.copyfile(path, movie/f"{i:04d}.npz")
        start -= float(last["seconds"])
        sample = k+1
    with (folder/"history.csv").open("w", newline="") as stream:
        if restart is not None:
            writer = csv.DictWriter(stream, fieldnames=last)
            writer.writeheader()
            writer.writerows(history[:sample])
        while True:
            if t >= sample*TCIRC/128 or t >= end:
                q = cyl.primitive(mesh, U, GAMMA)
                mass, angular, energy = current = totals(mesh, U)
                error = (current+out+stars+[0., 0., radiated]-first)/np.where(first != 0, abs(first), 1.)
                r = np.linalg.norm(mesh.centroid, axis=1)
                T = q[:, 4]/q[:, 0]
                cold = (T < 2*TCUT) & (r < 2.)
                ratio = U[:, 0]/target_mass(flow, r, resolution, shell_cap)
                rates, dT, dj = inflow(mesh, q)
                row = dict(time=t, step=step, cells=len(U), splits=splits, merges=merges,
                           updates=updates, retries=retries, seconds=perf_counter()-start,
                           mass=mass, angular=angular, energy=energy, mass_out=out[0],
                           angular_out=out[1], energy_out=out[2], radiated=radiated,
                           mass_star=stars[0], angular_star=stars[1], energy_star=stars[2],
                           mass_error=error[0], angular_error=error[1], energy_error=error[2],
                           mass_inside=U[r < 2., 0].sum(), angular_inside=U[r < 2., 2].sum(),
                           cold_mass=U[cold, 0].sum(), cold_cells=cold.sum(),
                           low_mass=(ratio < .5).sum(), high_mass=(ratio > 2.).sum(),
                           max_mass_ratio=ratio.max(), min_T=T.min(), peak_rho=q[:, 0].max(),
                           **rates, **counters)
                if step == 0:
                    writer = csv.DictWriter(stream, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
                times.append(t)
                by_T.append(dT)
                by_j.append(dj)
                by_R.append(formed.copy())
                if frames:
                    np.savez(movie/f"{sample:04d}.npz", time=t, step=step, points=mesh.points,
                             centroid=mesh.centroid, q=q, **({"solver": solver} if fast else {}))
                if sample % 16 == 0 or t >= end:
                    print(f"rs={sonic:g}  t={t:.5f}  step={step}  N={len(U)}  "
                          f"Mstar/Mdot={stars[0]/flow.mdot:.4g}  retries={retries}  "
                          f"budget={max(abs(error)):.2g}  wall={row['seconds']:.1f}s", flush=True)
                if sample % 64 == 0 or t >= end:
                    name = "initial" if t == 0 else ("final" if t >= end else f"half_orbit_{sample//64}")
                    np.savez_compressed(folder/f"{name}.npz", points=mesh.points, U=U, q=q,
                                        centroid=mesh.centroid, volume=mesh.volume, time=t, **metadata)
                    np.savez_compressed(folder/"rates.npz", time=times, T_edges=T_EDGES,
                                        j_edges=J_EDGES, R_edges=R_EDGES, inward_T=by_T,
                                        inward_j=by_j, formed_R=by_R, **metadata)
                if t >= end:
                    return row
                sample = int(np.floor(t*128/TCIRC + 1.e-10))+1

            result = interval(flow, mesh, U, end-t, step, counters, solver, subcycles, formed)
            mesh, U, dt, steps, work, rejected, flux, removed, loss, formed = result
            updates += work
            retries += rejected
            if "syncs" in counters:
                counters["syncs"] += 1
                if steps > 1:
                    counters["subcycled_steps"] += steps
            t += dt
            step += steps
            out += flux
            stars += removed
            radiated += loss
            if step % 5 == 0:
                mesh, U, ns, nm = refine(flow, mesh, U, resolution, shell_cap, counters,
                                         thermal_weight, thermal_radius, archived_centroids=archived)
                splits += ns
                merges += nm


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sonic", type=float, nargs="+", choices=[.1, 10.])
    parser.add_argument("--resolution", type=int, default=16, help="Cells per Mdot times Rcirc/vc")
    parser.add_argument("--shell-cap", type=int, default=0, help="Outer cells per ln r (0 = uniform target)")
    parser.add_argument("--end", type=float, default=TCIRC, help="Time in Rcirc/vc")
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--restart", type=Path, help="Resume one matching half-orbit state into a new output tree")
    parser.add_argument("--frames", action="store_true", help="Record a movie state at each new history sample")
    parser.add_argument("--ic", choices=["legacy", "smooth", "rotating", "disk"], default="legacy",
                        help="The disk start adds a pressure-matched cold disk to the rotating hot flow")
    parser.add_argument("--disk-mesh", action="store_true",
                        help="Use the same starting mesh as --ic disk for a disk-free control")
    parser.add_argument("--thermal-weight", type=float, default=0.,
                        help="Inner thermal fraction of the refinement score (0 = mass, 1 = thermal)")
    parser.add_argument("--thermal-radius", type=float, default=1.,
                        help="Use the full weight to this radius, then taper to mass at twice the radius")
    parser.add_argument("--solver", choices=("reference", "fast-jax", "fast"), default="reference",
                        help="Original JAX solver, compiled geometry with JAX fluxes, or compiled CPU kernels")
    parser.add_argument("--subcycles", type=int, choices=range(1, 6), default=1,
                        help="Maximum fast steps per slow step on the moving mesh, synchronized before refinement")
    args = vars(parser.parse_args())
    if args["solver"] == "reference" and args["subcycles"] > 1:
        parser.error("--subcycles greater than 1 requires --solver fast or fast-jax")
    disk = args["disk_mesh"] or args["ic"] == "disk"
    if args["sonic"] is None:
        args["sonic"] = [.1] if disk or args["solver"] != "reference" else [.1, 10.]
    if disk and args["sonic"] != [.1]:
        parser.error("The disk start and mesh require --sonic 0.1")
    if args["restart"] and len(args["sonic"]) != 1:
        parser.error("--restart requires one --sonic value")
    for s in args.pop("sonic"):
        run(s, **args)
