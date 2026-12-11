"""Isolate the clock and mesh contributions in the adiabatic R-z blast.

Advance three full-domain RK2 copies alongside an unmodified hierarchical run.
Replay the hierarchy's generator paths at its fine step and half that step.
A third copy allows ordinary motion at the same short steps, subdividing
only to respect its own CFL limit.
Keep the copies independent of all accepted and rejected hydro transactions.
"""

import argparse
import csv
from pathlib import Path
from unittest.mock import patch

import numpy as np

from movingmesh import cylindrical as cyl, gcl, multirate as mr, rz_flux
from movingmesh.benchmarks.validate_fast_rz import END, ROOT, errors, initial, run, zero

OUT = Path("output/moving_interface/replay")
REFERENCE = ROOT/"new/output/cylindrical/sphere_8192.npz"


class Prescribed(mr.Region):
    """Follow the prescribed path with one full-domain volume projection."""

    def __init__(self, target):
        super().__init__(native=True)
        self.target = target

    def move(self, m, w, dt):
        new = m.rebuild(self.target)
        w = (self.target-m.points)/dt
        return new, *gcl.face_speeds(m, new, w, dt)


def replay(n, output=OUT):
    cycle = mr.cycle
    replayed, A, gamma = initial("blast", n, "global")
    free, B = replayed, A.copy()
    half, C = replayed, A.copy()
    start = A[:, [0, 2, 4]].sum(axis=0)
    max_cfl_ratio = np.zeros(3)
    time = 0.
    extra = 0
    peak = np.zeros(3)

    def full_step(m, U, h, boundary, region, index):
        if isinstance(region, Prescribed):
            speed = (region.target-m.points)/h
            safe = rz_flux.local_timestep(m, U, gamma, potential=zero, w=speed).min()
            max_cfl_ratio[index] = max(max_cfl_ratio[index], h/safe)
        new, V, b = cyl.step(m, U, h, gamma, boundary=boundary, potential=zero,
                             _region=region, budget=True)
        # The unperturbed exterior has zero normal velocity.
        assert b["mass_out"] == b["angular_out"] == b["energy_out"] == 0.
        assert b["hlle_cells"] == 0 and b["shared_heat"] == 0.
        correction = abs(V[:, [0, 2, 4]].sum(axis=0)-start)/np.maximum(abs(start), 1.)
        peak[index] = max(peak[index], correction.max())
        return new, V

    def diagnose(m, U, limit, count, native, boundary, advance):
        nonlocal replayed, free, half, A, B, C, time, extra
        path = []
        fine = None

        def record(grid, state, dt, region):
            nonlocal fine
            new, V = advance(grid, state, dt, region)
            if region.incoming is not None:
                fine = ~region.active
                return new, V
            mask = region.active if region.active is not None else slice(None)
            path.append((dt, new.points[mask]))
            return new, V

        # The controls advance only after a successful hierarchy transaction.
        new, V, H, k = cycle(m, U, limit, count, native, boundary, record)
        assert len(path) == k
        elapsed = 0.
        try:
            for j, (dt, inside) in enumerate(path):
                elapsed += dt
                # The outer generators move at constant speed for this interval.
                target = new.points.copy() if j == k-1 else m.points+(elapsed/H)*(new.points-m.points)
                if fine is not None:
                    target[fine] = inside
                replayed, A = full_step(replayed, A, dt, boundary, Prescribed(target), 0)
                for positions in (.5*(half.points+target), target):
                    half, C = full_step(half, C, .5*dt, boundary, Prescribed(positions), 2)
                left = dt
                while left > 0.:
                    safe = rz_flux.local_timestep(free, B, gamma, potential=zero).min()
                    h = min(left, safe)
                    max_cfl_ratio[1] = max(max_cfl_ratio[1], h/safe)
                    free, B = full_step(free, B, h, boundary, mr.Region(True), 1)
                    left -= h
                    extra += int(left > 0.)
        except FloatingPointError as exc:
            raise RuntimeError("Full-domain control failed") from exc
        np.testing.assert_array_equal(replayed.points, new.points)
        np.testing.assert_array_equal(half.points, new.points)
        np.testing.assert_allclose(replayed.volume, new.volume, rtol=2.e-11, atol=0.)
        time += H
        return new, V, H, k

    with patch.object(mr, "cycle", diagnose):
        hierarchy = run("blast", n, "five", output, REFERENCE)
    assert time == END["blast"] and peak.max() < 1.e-10
    assert max_cfl_ratio[1:].max() <= 1.
    with np.load(output/f"blast_{n}_five.npz") as d, np.load(output.parent/f"rz/blast_{n}_five.npz") as original:
        np.testing.assert_array_equal(d["U"], original["U"])
        np.testing.assert_array_equal(d["points"], original["points"])
        mass = d["U"][:, 0]
    print("Maximum step / local CFL limit", max_cfl_ratio, flush=True)
    steps = hierarchy["steps"]
    controls = (("replayed", replayed, A, steps), ("free", free, B, steps+extra), ("half", half, C, 2*steps))
    for index, (mode, mesh, state, count) in enumerate(controls):
        q = cyl.primitive(mesh, state, gamma)
        metrics = errors("blast", mesh, q, state, time, REFERENCE)
        row = dict(n=n, mode=mode, steps=count, budget=peak[index], max_step_ratio=max_cfl_ratio[index],
                   cell_mass_L1_vs_five=abs(state[:, 0]-mass).sum()/start[0] if mode != "free" else "",
                   **metrics)
        filename = output/f"blast_{n}_{mode}"
        np.savez_compressed(filename.with_suffix(".npz"), points=mesh.points, centroid=mesh.centroid,
                            volume=mesh.volume, q=q, U=state)
        with filename.with_suffix(".csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=row)
            writer.writeheader()
            writer.writerow(row)
        print(mode, n, "steps", row["steps"], "error", row["error"], "budget", peak[index],
              "cell mass L1 vs hierarchy", row["cell_mass_L1_vs_five"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n", type=int, nargs="+")
    parser.add_argument("--output", type=Path, default=OUT,
                        help="Replay directory alongside the study's rz/ snapshots")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for n in args.n:
        replay(n, args.output)
