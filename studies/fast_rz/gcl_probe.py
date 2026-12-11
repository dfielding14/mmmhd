"""Compare the compiled GCL with a direct projection on saved subsonic states.

From the repository root, with the native modules built, run

    mkdir -p output/fast_rz
    PYTHONPATH=. OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        .venv/bin/python studies/fast_rz/gcl_probe.py >output/fast_rz/gcl_probe.csv

Use --all to include every saved half-orbit. The full, inner and outer probes
each start from the same unadvanced snapshot. Timing excludes mesh generation.
"""
import argparse
import csv
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from movingmesh import cylindrical as cyl, gcl, hydro
from movingmesh.cgm import GAMMA, potential
from movingmesh.multirate import _grow


def timed(f, repeats):
    samples = []
    for _ in range(repeats):
        t = perf_counter()
        result = f()
        samples.append(1000*(perf_counter()-t))
    return result, np.median(samples)


def probe(m, w, dt, active, sound, repeats, region):
    new = m.rebuild(m.points+dt*w)
    if region == "full":
        def direct():
            return hydro._face_speeds(m, new, w, dt)
    else:
        def direct():
            return gcl._direct(m, new, w, dt, active)

    fallback = gcl._gcl.face_speeds(m, new, w, dt, active) is None
    (a, b), tfast = timed(lambda: gcl.face_speeds(m, new, w, dt, active=active), repeats)
    (ra, rb), tref = timed(direct, repeats)
    change = .5*dt*(hydro._volume_rate(m, a)+hydro._volume_rate(new, b))
    error = abs(change-(new.volume-m.volume))/new.volume
    area = np.r_[m.area, new.area]
    raw = np.r_[m.speed(w), new.speed(w)]
    reference = np.r_[ra, rb]-raw
    fast = np.r_[a, b]-raw
    delta = np.r_[a-ra, b-rb]
    cs = np.concatenate([np.minimum(sound[g.i], sound[g.j]) for g in (m, new)])
    for grid, speed in ((m, a), (new, b)):
        assert np.all(speed[~(grid.inside & active[grid.i] & active[grid.j])] == 0.)
    norm2 = area @ reference**2
    return dict(region=region, cells=active.sum(), dt=dt, direct_ms=tref, fast_ms=tfast,
                speedup=tref/tfast, fallback=int(fallback), max_dV_over_V=error[active].max(),
                relative_correction_error=np.sqrt((area @ delta**2)/norm2),
                excess_squared_norm=(area @ fast**2)/norm2-1.,
                max_speed_error=abs(delta).max(), max_error_over_sound=abs(delta/cs).max())


def cases(path, repeats):
    with np.load(path) as z:
        m = cyl.Mesh.sphere(z["points"], float(z["outer"]), int(z["segments"]), incremental=True)
        U = z["U"]
    q = cyl.primitive(m, U, GAMMA)
    w, _, sound = cyl._motion(m, q, GAMMA)
    dt = cyl.timestep(m, U, GAMMA, potential=potential)
    yield probe(m, w, dt, np.ones(len(U), bool), sound, repeats, "full")

    # Exercise a fixed cut near 2 R_circ. Four outer steps' worth of motion
    # tests the geometry independently of the driver's adaptive time bins.
    fine = _grow(m, np.linalg.norm(m.centroid, axis=1) < 2.)
    seam = _grow(m, fine) & _grow(m, ~fine)
    fixed = _grow(m, seam, 2)
    ids = np.flatnonzero(_grow(m, fine, 3))
    local = m.rebuild(m.points[ids], old_index=ids)
    w[fixed] = 0.
    v = w[ids]
    v[~fine[ids]] = 0.
    yield probe(local, v, dt, fine[ids], sound[ids], repeats, "inner")
    w[fine] = 0.
    yield probe(m, w, 4*dt, ~fine, sound, repeats, "outer")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="*", default=["returnmix", "heat_only", "fine"])
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    writer = None
    for run in args.runs:
        folder = next(Path("output/subsonic", run).glob("n*/rs0.1"))
        middle = sorted(folder.glob("half_orbit_*.npz")) if args.all else [folder/"half_orbit_8.npz"]
        for path in [folder/"initial.npz", *middle, folder/"final.npz"]:
            for data in cases(path, args.repeats):
                row = dict(run=run, snapshot=path.stem, **data)
                if writer is None:
                    writer = csv.DictWriter(sys.stdout, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
