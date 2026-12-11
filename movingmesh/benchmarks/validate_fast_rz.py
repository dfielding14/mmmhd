"""Source-free comparisons of the spherical R-z kernels on standard flow problems.

No cooling-flow initial state, sink or driving is used. The hydro tests call
the production two-level scheduler with zero potential and no ghost cooling.
CT has one clock. Its accelerated comparison changes only geometry and GCL.
"""

import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from movingmesh.problems import rotating_flow as driver
from movingmesh import cylindrical as cyl, gcl, multirate
from movingmesh.benchmarks.validate_cylindrical import audit, blast_pressure
from movingmesh.benchmarks.validation import sod_density

ROOT = Path("output/standard_compare")
RADIUS = 5.
SCALE = 10.  # The spherical blast and Sod tube use x = r/10 and t' = t/10.
END = dict(uniform=.5, pulse=2., contact=1.5, sod=.8, blast=.7, adaptive=.7, torsion=1., magblast=.7)
CT = ("torsion", "magblast")
MODES = ("ref", "mesh", "jax", "jax-five", "global", "two", "five")


def zero(R, z):
    return np.zeros_like(R)


def sites(case, n):
    h = RADIUS/n
    xy = h*(np.indices((n, 2*n)).reshape(2, -1).T+[.5, .5-n])
    xy = xy[np.linalg.norm(xy, axis=1) < RADIUS-.1*h]
    if case in ("uniform", "pulse", "sod", "contact"):
        # A small central patch sets the short CFL step. The wave crosses
        # the time-level boundary at r ~ 2 on a spatially uniform mesh.
        m = n//16
        xy = xy[(xy[:, 0] > m*h) | (abs(xy[:, 1]) > m*h)]
        k = 8*m
        core = (h/8)*(np.indices((k, 2*k)).reshape(2, -1).T+[.5, .5-k])
        xy = np.vstack((xy, core))
    if case in ("uniform", "pulse", "torsion", "contact"):
        # Keep coordinate and topology perturbations identical across modes.
        width = np.where(np.max(abs(xy), axis=1) < RADIUS/16, h/8, h)
        xy += np.random.default_rng(417).uniform(-.04, .04, xy.shape)*width[:, None]
    return xy


def pulse(r, t):
    """Outgoing linear sound pulse from velocity potential -a f(r-t)/r, c=1."""
    width = .875
    phase = np.clip((r-t-1.25)/width, -1., 1.)*np.pi/2
    c, s = np.cos(phase), np.sin(phase)
    density = (2*np.pi*1.e-6/width)*s*c**3/r
    return density, density+1.e-6*c**4/r**2


def torsion(R, z, t):
    """Localized torsional Alfvén wave moving in +z at unit speed."""
    radial = np.maximum(0., 1.-(R/2)**2)**3
    axial = np.maximum(0., 1.-((z+.5-t)/1.25)**2)**4
    return 1.e-5*R*radial*axial


def contact_mass(m, t):
    """Excess mass of a translating spherical contact in each Voronoi ring."""
    # Integrate 2*pi*R inside the sphere via the R derivative of
    # -pi*max(0, a^2 - R^2 - (z-z0)^2) along each oriented edge.
    mid = m.mid - [0., 1.35+t]
    length2 = (m.delta**2).sum(axis=1)
    length2 = np.where(length2 > 0., length2, 1.)
    u = -(mid*m.delta).sum(axis=1)/length2
    peak = .5**2 - ((mid+u[:, None]*m.delta)**2).sum(axis=1)
    span = np.sqrt(np.maximum(0., peak)/length2)
    lo, hi = np.clip([u-span, u+span], -.5, .5)
    integral = (hi-lo)*(peak-length2*((.5*(hi+lo)-u)**2+(hi-lo)**2/12))
    fraction = m.net(-np.pi*m.delta[:, 1]*integral)/m.volume
    excess = 9.*m.volume*np.clip(fraction, 0., 1.)
    np.testing.assert_allclose(excess.sum(), 9.*4*np.pi*.5**3/3, rtol=1.e-12)
    return excess


def initial(case, n, mode):
    m = cyl.Mesh.sphere(sites(case, n), RADIUS, 128, incremental=mode != "ref")
    gamma = 1.4 if case == "sod" else 5/3
    R, z = m.centroid.T
    q = np.tile([1., 0., 0., 0., 1/gamma], (len(R), 1))
    if case == "uniform":
        q[:, 3] = .25
    elif case == "contact":
        q[:, 0] += contact_mass(m, 0.)/m.volume
        q[:, 3] = 1.
    elif case == "pulse":
        r = np.hypot(R, z)
        d, v = pulse(r, 0.)
        q[:, 0] += d
        q[:, 1] = v*R/r
        q[:, 3] = v*z/r
        q[:, 4] += d
    elif case == "sod":
        q[:, 0] = np.where(z < 1.25, 1., .125)
        q[:, 4] = np.where(z < 1.25, 1., .1)
    elif case in ("blast", "adaptive", "magblast"):
        # All cells at the initial shock are square, well inside the outer wall.
        scaled = SimpleNamespace(points=m.points/SCALE, volume=m.volume/SCALE**3)
        q[:, 4] = blast_pressure(scaled, 2*n)
        if case == "magblast":
            q = np.column_stack((q, np.zeros(len(R))))
            m = cyl.Field(m, np.ones(len(R)))
    elif case == "torsion":
        q[:, 4] = 1.
        q[:, 2] = torsion(R, z, 0.)
        q = np.column_stack((q, -q[:, 2]))
        m = cyl.Field(m, np.ones(len(R)))
    return m, cyl.conserved(m, q, gamma), gamma


def sod_average(m, t):
    """Average the analytic density in each ring using its oriented edges."""
    # Integrate pi*R^2*rho(z) dz, splitting at the fan, contact and shock.
    # Three-dimensional ring volume includes the azimuthal integral.
    a = np.sqrt(1.4)
    tail = .927452620048950-np.sqrt(1.4*.303130178050647**(1-1/1.4))
    breaks = 1.25+t*np.array([-a, tail, .927452620048950, 1.75215573203])
    r, z = (m.mid-.5*m.delta).T
    dr, dz = m.delta.T
    inv = np.divide(1., dz, out=np.zeros_like(dz), where=dz != 0.)
    cuts = np.sort(np.clip((breaks[:, None]-z)*inv, 0., 1.), axis=0)
    lo = np.zeros_like(z)
    flux = np.zeros_like(z)
    # At gamma=1.4 the rarefaction density is a quintic. Including R^2,
    # four-point Gauss quadrature is exact on each smooth part of an edge.
    x, w = np.polynomial.legendre.leggauss(4)
    for hi in [*cuts, np.ones_like(z)]:
        for u, weight in zip(x, w):
            s = .5*(lo+hi+u*(hi-lo))
            coord = .75+(z+dz*s-1.25)/SCALE
            flux += weight*(hi-lo)*(r+dr*s)**2*sod_density(coord, t/SCALE)
        lo = hi
    return m.net(.5*np.pi*dz*flux)/m.volume


def errors(case, m, q, U, t, reference):
    R, z = m.centroid.T
    r, V = np.hypot(R, z), m.volume
    if case == "uniform":
        return dict(error=abs(q-[1., 0., 0., .25, .6]).max())
    if case == "contact":
        excess = contact_mass(m, t)
        return dict(error=abs(U[:, 0]-V-excess).sum()/excess.sum(),
                    pressure_error=abs(q[:, 4]-.6).max(),
                    velocity_error=abs(q[:, 1:4]-[0., 0., 1.]).max())
    if case == "sod":
        exact = sod_average(m, t)
        keep = (R < 1.) & (z >= 0.) & (z < 3.5)
        return dict(error=np.average(abs(q[keep, 0]-exact[keep]), weights=V[keep]))
    if case == "pulse":
        d, v = pulse(r, t)
        e = q[:, 0]-1-d
        vr = (R*q[:, 1]+z*q[:, 3])/r
        return dict(error=(V@abs(e))/(V@abs(d)), velocity=(V@abs(vr-v))/(V@abs(v)),
                    trail=(V@(abs(e)*(r < 2.)))/(V@abs(d)), amplitude=(V*d)@(q[:, 0]-1)/(V@(d*d)))
    if case == "torsion":
        exact = torsion(R, z, t)
        norm = V@(exact**2)
        return dict(error=np.sqrt(V@((q[:, 2]-exact)**2)/norm),
                    field=np.sqrt(V@((q[:, 6]+exact)**2)/norm), amplitude=(V*exact)@q[:, 2]/norm)
    if case == "magblast":
        # Purely poloidal flow and field must remain poloidal. The nonlinear
        # compression and magnetic amplification have no analytic target here.
        return dict(error=abs(q[:, [2, 6]]).max(), compression=V@abs(q[:, 0]-1.)/V.sum(),
                    magnetic_ratio=V@(q[:, 5:]**2).sum(axis=1)/V.sum(),
                    momentum=((R*U[:, 1]+z*U[:, 3])/r).sum()/SCALE**3)
    with np.load(reference) as data:
        np.testing.assert_allclose(t/SCALE, data["time"], rtol=1.e-14)
        rho = np.interp(r/SCALE, data["r"], data["rho"])
        target = data["U"][:, 1].sum()
    radial = (R*U[:, 1]+z*U[:, 3])/r
    transverse = (z*U[:, 1]-R*U[:, 3])/r
    return dict(error=(V@abs(q[:, 0]-rho))/(V@rho), momentum=radial.sum()/SCALE**3,
                momentum_error=radial.sum()/SCALE**3/target-1,
                transverse=abs(transverse).sum()/abs(radial).sum())


def run(case, n, mode, output, reference, *, ease_contact_wall=True):
    ct = case in CT
    if ct and mode not in ("ref", "mesh", "jax"):
        raise ValueError("The CT tests use a single clock and JAX HLLD")
    grid, U, gamma = initial(case, n, mode)
    m = grid.mesh if ct else grid
    start = U[:, [0, 2, 4]].sum(axis=0)
    initial_sites, initial_U = m.points.copy(), U.copy()
    motion = cyl._motion

    def through_flow(mesh, q, gamma):
        # The transonic contact would otherwise push generators onto the
        # stationary sphere. Change only the mesh drift outside r = 3.5.
        w, v, c = motion(mesh, q, gamma)
        s = np.clip((RADIUS-np.linalg.norm(mesh.points,axis=1))/(.3*RADIUS), 0., 1.)
        return w*(s*s*(3.-2.*s))[:, None], v, c

    buffered = case == "contact" and ease_contact_wall

    def boundary(mesh, q, mask):
        # A uniform far field, or the local extrapolated trace in the tube.
        if case == "sod":
            return q[mesh.i[mask]]
        if case == "contact":
            return np.broadcast_to([1., 0., 0., 1., .6], (mask.sum(), 5))
        state = [1., 0., 0., .25 if case == "uniform" else 0., 1/gamma if case in ("uniform", "pulse") else .1]
        return np.broadcast_to(state, (mask.sum(), 5))

    limit = {"two": 2, "five": 5, "jax-five": 5}.get(mode, 1)
    steps = syncs = updates = splits = merges = 0
    t = grouped = divb = 0.
    transfer = np.zeros(3)
    worst = np.zeros(3)
    min_p = cyl.primitive(grid, U, gamma)[:, 4].min()
    clocks = np.zeros(6, int)
    counts, rejected = defaultdict(float), Counter()
    retries = 0
    tic = perf_counter()

    def adiabatic(flow, mesh, state, dt, ledger, *, region):
        # Keep the production interval transaction, including rollback, but
        # remove gravitational, thermodynamic and mass source operations.
        new, result, b = cyl.step(mesh, state, dt, gamma, budget=True, _region=region,
                                  boundary=boundary, potential=zero)
        if region is not None and region.active is not None and region.incoming is None:
            cut = region.active[mesh.i] != region.active[mesh.j]
            if case == "contact":
                rho = state[:, 0]/mesh.volume
                jump = abs(rho[mesh.i[cut]]-rho[mesh.j[cut]])
                ledger["contact_pairs"] += int(np.count_nonzero(jump > 1.))
            if case == "sod":
                # A second fast patch can now surround the reservoir. Check
                # the shock directly in the same interior column as the norm.
                z = 1.25+1.75215573203*(t+region.elapsed-dt)
                i, j = mesh.i[cut], mesh.j[cut]
                near = np.maximum(mesh.radius[i], mesh.radius[j]) < 1.
                across = (mesh.center[i, 1]-z)*(mesh.center[j, 1]-z) <= 0.
                ledger["shock_pairs"] += int(np.count_nonzero(near & across))
            ledger["cut_time"] += dt
            ledger["cut_radius"] += dt*np.median(np.linalg.norm(mesh.mid[cut], axis=1))
        ledger["hlle"] += b["hlle_cells"]
        ledger["heat"] += b["shared_heat"]
        out = np.array([b["mass_out"], b["angular_out"], b["energy_out"]])
        empty = np.zeros(len(state))
        return new, result, out, np.zeros(3), 0., empty, empty

    cycle = multirate.cycle

    def tracked(*args):
        try:
            return cycle(*args)
        except FloatingPointError as e:
            rejected[str(e)] += 1
            raise

    correction = gcl.face_speeds if ct and mode == "jax" else cyl._face_speeds
    solver = "reference" if mode in ("ref", "mesh") else "fast-jax" if mode in ("jax", "jax-five") else "fast"
    # The coarse ghost predictor also needs the adiabatic equations.
    flow = SimpleNamespace(reservoir=boundary)
    with patch.multiple(multirate, GAMMA=gamma, potential=zero, cycle=tracked,
                        cool=lambda m, u, h, active: (u, 0.)), \
            patch.multiple(driver, GAMMA=gamma, potential=zero, advance=adiabatic), \
            patch.object(cyl, "_face_speeds", correction), \
            patch.object(cyl, "_motion", through_flow if buffered else motion):
        while t < END[case]:
            remaining = END[case]-t
            if ct:
                dt = min(remaining, cyl.timestep(grid, U, gamma))
                grid, U, b = cyl.step(grid, U, dt, gamma, budget=True)
                transfer += [b["mass_out"], b["angular_out"]-b["torque"], b["energy_out"]]
                updates += len(U)
                k = 1
            else:
                result = driver.interval(flow, grid, U, remaining, steps, counts, solver, limit)
                grid, U, dt, k, work, rejected_count, out, *_ = result
                updates += work
                retries += rejected_count
                transfer += out
            clocks[k] += 1
            steps += k
            syncs += 1
            t += dt
            if k > 1:
                grouped += dt
            if case == "adaptive" and steps % 5 == 0:
                # Keep a nearly uniform meridional cell area behind the shock.
                score = np.where(np.linalg.norm(grid.centroid, axis=1) < .7*RADIUS,
                                 grid.cross_section/(RADIUS/n)**2, 1.)
                grid, U, ns, nm = cyl.adapt(grid, U, lambda gas: score, 1., remap_order=2)
                splits += ns
                merges += nm
            m = grid.mesh if ct else grid
            if ct:
                divb = max(divb, grid.divergence()[1].max())
            q = cyl.primitive(grid, U, gamma)
            min_p = min(min_p, q[:, 4].min())
            delta = U[:, [0, 2, 4]].sum(axis=0)+transfer-start
            worst = np.maximum(worst, abs(delta)/np.maximum(1., abs(start)))
    elapsed = perf_counter()-tic
    assert t == END[case] and min_p > 0. and np.isfinite(q).all()
    assert worst.max() < 1.e-10 and divb < 64*np.finfo(float).eps
    summary = dict(case=case, n=n, mode=mode, cells=len(U), t=t, steps=steps, syncs=syncs,
                   updates=updates, splits=splits, merges=merges, full_groups=clocks[limit],
                   grouped=grouped/t, cut_r=counts["cut_radius"]/counts["cut_time"] if counts["cut_time"] else 0.,
                   retries=retries, reasons=str(dict(rejected)), hlle_cells=int(counts["hlle"]),
                   heat=counts["heat"], seconds=elapsed,
                   min_p=min_p, budget=worst.max(), divB=divb, **errors(case, m, q, U, t, reference))
    if case == "sod":
        summary["shock_pairs"] = int(counts["shock_pairs"])
    if case == "contact":
        summary["contact_pairs"] = int(counts["contact_pairs"])
        summary["eased_wall"] = buffered
    summary["plm_taper"] = multirate.PLM_TAPER if not ct and solver != "reference" else 0.
    path = output/f"{case}_{n}_{mode}"
    np.savez_compressed(path.with_suffix(".npz"), points=m.points, centroid=m.centroid, q=q, U=U,
                        initial_sites=initial_sites, initial_U=initial_U, volume=m.volume,
                        transfer=transfer, budget=worst, clocks=clocks, **(grid.snapshot() if ct else {}))
    if ct:
        with np.load(path.with_suffix(".npz")) as data:
            summary["independent"] = audit(data)
    with path.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=summary)
        writer.writeheader()
        writer.writerow(summary)
    print(case, n, mode, " ".join(f"{k}={summary[k]:.6g}" for k in
                                  ("error", "budget", "divB", "grouped", "cut_r", "steps", "updates",
                                   "splits", "merges", "retries", "seconds")), flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=END)
    parser.add_argument("n", type=int, nargs="+", help="Regular cell widths per outer radius, multiple of 16")
    parser.add_argument("--modes", nargs="+", choices=MODES)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--classic-plm", action="store_true",
                        help="Use the original untapered limiter on both hydro clocks")
    parser.add_argument("--reference", type=Path, default=ROOT/"new/output/cylindrical/sphere_8192.npz")
    args = parser.parse_args()
    if args.classic_plm:
        multirate.PLM_TAPER = 0.
    if args.output is None:
        args.output = Path("output/moving_interface")/("classic" if args.classic_plm else "rz")
    if args.modes is None:
        args.modes = ["ref", "mesh", "jax"] if args.case in CT else ["ref", "global", "five"]
    args.output.mkdir(parents=True, exist_ok=True)
    for n in args.n:
        if n < 16 or n % 16:
            parser.error("Use positive multiples of 16")
        for mode in args.modes:
            run(args.case, n, mode, args.output, args.reference)
