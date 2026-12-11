"""Time two short stretches of each coupled hot trajectory without analysis or I/O.

Run from the project root with PYTHONPATH=. after the full runs finish.
The reverse ordering of the second pass reduces systematic load drift.
"""
from time import perf_counter, process_time

import numpy as np

from movingmesh.analysis.flow_interface import case_folder
from movingmesh.analysis.flow_waves import ROOT, write_table
from movingmesh import cylindrical as cyl
from movingmesh.cgm import GAMMA, TCIRC, Flow, potential
from movingmesh.problems.rotating_flow import advance, refine

CASES = ["mass64", "mix0625_64", "mix25_64", "rotating", "mix0625", "mix25", "fine", "mix0625_fine"]


def measure(name, orbit):
    f = Flow(.1)
    case = case_folder(ROOT, name, .1)
    h = np.genfromtxt(case/"history.csv", names=True, delimiter=",")
    first = 128*orbit
    with np.load(case/f"half_orbit_{2*orbit}.npz") as z:
        m = cyl.Mesh.sphere(z["points"], float(z["outer"]), int(z["segments"]))
        U, t = z["U"], float(z["time"])
        n, cap, beta = int(z["resolution"]), int(z["shell_cap"]), float(z["thermal_weight"])
    assert t == h["time"][first]
    step = int(h["step"][first])
    updates = 0
    # Two warmup samples followed by eight timed samples (1/16 of an orbit).
    for stop in (first+2, first+10):
        start, warm, base = t, step, updates
        start_wall, start_cpu = perf_counter(), process_time()
        while step < h["step"][stop]:
            dt = cyl.timestep(m, U, GAMMA, potential=potential)
            for attempt in range(10):
                try:
                    m, U, *_ = advance(f, m, U, dt)
                    break
                except FloatingPointError:
                    if attempt == 9:
                        raise
                    dt *= .5
            step += 1
            updates += len(U)
            t += dt
            if step % 5 == 0:
                m, U, *_ = refine(f, m, U, n, cap, thermal_weight=beta)
        cpu, wall = process_time()-start_cpu, perf_counter()-start_wall
        with np.load(case.parent/"movies"/"frames"/case.name/f"{stop:04d}.npz") as state:
            assert t == state["time"] and step == state["step"]
            np.testing.assert_array_equal(m.points, state["points"])
            np.testing.assert_array_equal(cyl.primitive(m, U, GAMMA), state["q"])
        assert updates == h["updates"][stop]-h["updates"][first]
    return dict(run=name, n=n, beta=beta, orbit=orbit, start=start/TCIRC, end=t/TCIRC,
                steps=step-warm, updates=updates-base, cpu=cpu, wall=wall,
                cpu_per_orbit=cpu*TCIRC/(t-start), wall_per_orbit=wall*TCIRC/(t-start))


if __name__ == "__main__":
    rows = []
    for orbit, names in ((12, CASES), (14, reversed(CASES))):
        for name in names:
            result = measure(name, orbit)
            print(result, flush=True)
            rows.append(result)
            write_table(ROOT/"diagnostics"/"timing.csv", rows)

