"""Time equal physical intervals of the rotating subsonic flow from saved states."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from time import perf_counter, time

import numpy as np

from movingmesh.cgm import TCIRC, Flow, totals
from movingmesh.cylmesh import Mesh
from movingmesh.problems.rotating_flow import R_EDGES, interval, refine

# Incremental geometry is carried by the mesh, so it can also be timed with
# the original sparse projection, timestep calculation and JAX flux function.
MODES = {
    "reference": (False, "reference", 1),
    "mesh": (True, "reference", 1),
    "jax1": (True, "fast-jax", 1),
    "jax5": (True, "fast-jax", 5),
    "cpu1": (True, "fast", 1),
    "cpu5": (True, "fast", 5),
}


def trial(flow, data, start_step, mode, duration, warm=False):
    incremental, solver, subcycles = MODES[mode]
    m = Mesh.sphere(data["points"], float(data["outer"]), int(data["segments"]),
                    incremental=incremental)
    U = data["U"].copy()
    n, cap = int(data["resolution"]), int(data["shell_cap"])
    beta, radius = float(data.get("thermal_weight", 0.)), float(data.get("thermal_radius", 1.))
    first = totals(m, U)
    counters = defaultdict(float)
    formed = np.zeros(len(R_EDGES)-1)
    out, stars = np.zeros(3), np.zeros(3)
    step = start_step
    t = radiated = 0.
    work = syncs = retries = splits = merges = 0
    wall = time()
    tic = perf_counter()
    # Exclude setup, JIT warmup, movie and checkpoint I/O. Include CFL,
    # sources, adaptation, transaction retries, and the cumulative budgets.
    while t < duration:
        result = interval(flow, m, U, duration-t, step, counters, solver, subcycles, formed)
        m, U, dt, k, updates, rejected, flux, removed, loss, formed = result
        t += dt
        step += k
        work += updates
        syncs += 1
        retries += rejected
        out += flux
        stars += removed
        radiated += loss
        if step % 5 == 0:
            m, U, ns, nm = refine(flow, m, U, n, cap, counters, beta, radius)
            splits += ns
            merges += nm
        if warm and step-start_step >= 10:
            return
    seconds = perf_counter()-tic
    if abs(time()-wall-seconds) > 1.:
        return None  # The laptop slept during this measurement.
    assert t == duration
    error = abs(totals(m, U)-first+out+stars+[0., 0., radiated])/abs(out[0])
    assert error.max() < 1.e-7, error
    return dict(n=n, beta=beta, start_orbit=float(data["time"])/TCIRC, orbits=t/TCIRC,
                mode=mode, seconds=seconds, sec_per_orbit=seconds*TCIRC/t, steps=step-start_step,
                syncs=syncs, updates=work, splits=splits, merges=merges, retries=retries,
                star_rate=stars[0]/(t*flow.mdot), star_j=stars[1]/stars[0] if stars[0] else np.nan,
                luminosity=radiated/(t*flow.mdot), max_budget=error.max())


def benchmark(paths, orbits, repeats, output):
    flow = Flow(.1)
    duration = orbits*TCIRC
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("w", newline="") as fp:
        writer = None
        for path in paths:
            with np.load(path) as z:
                data = dict(z)
            if data["sonic"] != .1 or data["ic"] != "rotating":
                raise ValueError("Use a subsonic, rotating checkpoint")
            h = np.genfromtxt(path.parent/"history.csv", delimiter=",", names=True)
            index, = np.flatnonzero(h["time"] == data["time"])
            step = int(h["step"][index])
            print(path, flush=True)
            for mode in MODES:
                trial(flow, data, step, mode, duration, warm=True)
            timings = defaultdict(list)
            for i in range(repeats):
                # Reverse alternating sweeps to reduce sensitivity to run order.
                for mode in (MODES if i % 2 == 0 else reversed(MODES)):
                    row = trial(flow, data, step, mode, duration)
                    while row is None:
                        print(f"Repeating interrupted timing for {mode}", flush=True)
                        row = trial(flow, data, step, mode, duration)
                    row.update(repeat=i+1, checkpoint=str(path))
                    if writer is None:
                        writer = csv.DictWriter(fp, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    fp.flush()
                    timings[mode].append(row["sec_per_orbit"])
                    print(f"{i+1} {mode:>9}  {row['seconds']:.3f} s  {row['steps']:5d} fine steps  "
                          f"{row['syncs']:5d} syncs  budget {row['max_budget']:.2g}", flush=True)
            median = {k: np.median(v) for k, v in timings.items()}
            for mode, s in median.items():
                print(f"{mode:>9}  {s:7.2f} s/orbit  {median['reference']/s:.2f}x", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--orbits", type=float, default=1/16)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("output/fast_rz/timings.csv"))
    args = parser.parse_args()
    if args.repeats < 1 or not 0 < args.orbits < np.inf:
        parser.error("Require positive repetitions and duration")
    benchmark(args.checkpoints, args.orbits, args.repeats, args.output)
