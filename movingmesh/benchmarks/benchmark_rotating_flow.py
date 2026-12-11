"""Time short R-z hydro windows without changing the solver or saved states."""

import csv
from contextlib import ExitStack
from time import perf_counter
from unittest.mock import patch

import jax
import numpy as np

from movingmesh.problems import rotating_flow as run
from movingmesh import adapt, cylindrical as cyl, gravity, hydro
from movingmesh.cgm import GAMMA, OUTER, Flow, potential, totals

# Subtract all nested timers, e.g. a rebuild during refinement counts as mesh.
TIMERS = [(cyl.Mesh, "rebuild", "mesh"), (hydro, "spsolve", "solve"),
          (cyl, "_face_speeds", "face_motion"), (cyl, "_flux", "jax_flux"),
          (gravity, "values", "potential"), (cyl, "_rhs", "rhs_other"),
          (adapt, "remap", "remap"), (run, "refine", "refine_other"),
          (cyl, "timestep", "timestep"), (cyl, "step", "rk_other")]


def timed(func, key, elapsed):
    def call(*args, **kwargs):
        before = sum(elapsed.values())
        tic = perf_counter()
        result = func(*args, **kwargs)
        if key == "jax_flux":
            # Include synchronization and the actual transfer back to NumPy.
            result = (np.asarray(result[0]), *result[1:])
        elapsed[key] += (perf_counter()-tic) - (sum(elapsed.values())-before)
        return result
    return call


def benchmark(n, sonic, block, steps):
    f = Flow(sonic)
    cap = 12*n
    if block:
        path = run.ROOT/f"n{n}_cap{cap}"/f"rs{sonic:g}"
        h = np.genfromtxt(path/"history.csv", names=True, delimiter=",")
        with np.load(path/f"half_orbit_{block}.npz") as z:
            mesh = cyl.Mesh.sphere(z["points"], OUTER, int(z["segments"]))
            U = z["U"]
        first = int(h["step"][64*block])
    else:
        mesh, U = run.initial(f, n, cap)
        first = 0

    elapsed = {k: 0. for _, _, k in TIMERS}
    updates, span = 0, 0.
    with ExitStack() as stack:
        for obj, name, key in TIMERS:
            stack.enter_context(patch.object(obj, name, timed(getattr(obj, name), key, elapsed)))
        warmup = 5
        for i in range(warmup+steps):
            if i == warmup:
                elapsed.update(dict.fromkeys(elapsed, 0.))
                start = perf_counter()
            dt = cyl.timestep(mesh, U, GAMMA, potential=potential)
            if i >= warmup:
                updates += len(U)
                span += dt
            mesh, U, *_ = run.advance(f, mesh, U, dt)
            if (first+i+1) % 5 == 0:
                mesh, U, *_ = run.refine(f, mesh, U, n, cap)
        wall = perf_counter()-start
    elapsed["sources_other"] = wall-sum(elapsed.values())
    assert min(elapsed.values()) >= 0.
    return dict(N=n, sonic=sonic, start_orbit=block/2, steps=steps, updates=updates,
                sim_time=span, seconds=wall, **elapsed)


def precision(sonic, block, single):
    """Only change PLM and the Riemann flux. Keep all accumulation in FP64."""
    path = run.ROOT/"n128_cap1536"/f"rs{sonic:g}"
    h = np.genfromtxt(path/"history.csv", names=True, delimiter=",")
    with np.load(path/f"half_orbit_{block}.npz") as z:
        m = cyl.Mesh.sphere(z["points"], OUTER)
        U = z["U"]
    flow, flux = Flow(sonic), cyl._flux

    def reduced(*args, **kwargs):
        with jax.enable_x64(False):
            f, _, _ = flux(*args, **kwargs)
            assert f.dtype == np.float32
            return np.asarray(f, dtype=np.float64), None, None

    initial = totals(m, U)
    t = radiation = 0.
    out, sink = np.zeros(3), np.zeros(3)
    start = step = int(h["step"][64*block])
    with patch.object(cyl, "_flux", reduced if single else flux):
        while t < .1:
            dt = min(cyl.timestep(m, U, GAMMA, potential=potential), .1-t)
            m, U, boundary, stars, loss, *_ = run.advance(flow, m, U, dt)
            out += boundary
            sink += stars
            radiation += loss
            t += dt
            step += 1
            if step % 5 == 0:
                m, U, *_ = run.refine(flow, m, U, 128, 1536)
    error = (totals(m, U)-initial+out+sink+[0., 0., radiation])/abs(out[0])
    return dict(sonic=sonic, start_orbit=block/2, flux_bits=32 if single else 64,
                steps=step-start, cells=len(U), duration=t, mass_removed=sink[0],
                spin_removed=sink[1], radiated=radiation, mass_error=error[0],
                spin_error=error[1], energy_error=error[2])


def check_precision(folder):
    with (folder/"precision.csv").open("w", newline="") as file:
        for s in (.1, 10.):
            for block in (6, 7):
                for single in (False, True):
                    row = precision(s, block, single)
                    if not file.tell():
                        writer = csv.DictWriter(file, fieldnames=row)
                        writer.writeheader()
                    writer.writerow(row)
                    file.flush()
                    print(s, block/2, row["flux_bits"], row["steps"], row["radiated"], flush=True)


if __name__ == "__main__":
    print(jax.devices(), "FP64 enabled", jax.config.jax_enable_x64, flush=True)
    folder = run.ROOT/"comparison"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/"profile.csv").open("w", newline="") as file:
        for n in (64, 128, 256, 512):
            for block in ((6, 7, 0) if n <= 128 else (0,)):
                for s in (.1, 10.):
                    result = benchmark(n, s, block, 40 if block else 15)
                    if not file.tell():
                        writer = csv.DictWriter(file, fieldnames=result)
                        writer.writeheader()
                    writer.writerow(result)
                    file.flush()
                    print(n, s, block/2, f"{result['seconds']/result['steps']*1000:.1f} ms/step",
                          f"{result['jax_flux']/result['seconds']:.1%} JAX", flush=True)
    check_precision(folder)

