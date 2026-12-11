"""Isolate the clock and mesh contributions in the adiabatic R-z blast.

Advance two full-domain RK2 copies alongside an unmodified hierarchical run.
One uses the hierarchy's generator paths, the other allows ordinary motion
at the same short steps (subdividing only to respect its own CFL limit).
Keep the copies independent of all accepted and rejected hydro transactions.
"""

import argparse
import csv
from unittest.mock import patch

import numpy as np

from movingmesh import cylindrical as cyl, gcl, multirate as mr, rz_flux
from movingmesh.benchmarks.validate_fast_rz import END, RADIUS, ROOT, errors, initial, run, zero

OUT = ROOT/"replay"
REFERENCE = ROOT/"new/output/cylindrical/sphere_8192.npz"


class Prescribed(mr.Region):
    """Reconstruct both meshes at each fine step, keeping zero speed at the cut."""

    def __init__(self, target, fine):
        super().__init__(native=True)
        self.target, self.fine = target, fine

    def move(self, m, w, dt):
        new = m.rebuild(self.target)
        w = (self.target-m.points)/dt
        if self.fine is None:
            return new, *gcl.face_speeds(m, new, w, dt)
        a, b = gcl.face_speeds(m, new, w, dt, active=self.fine)
        c, d = gcl.face_speeds(m, new, w, dt, active=~self.fine)
        return new, a+c, b+d


def replay(n):
    cycle = mr.cycle
    pinned, A, gamma = initial("blast", n, "global")
    free, B = pinned, A.copy()
    start = A.sum(axis=0)[[0, 2, 4]]
    stats = []
    time = 0.
    extra = 0
    peak = np.zeros(2)

    def full_step(m, U, h, boundary, region, index):
        new, V, b = cyl.step(m, U, h, gamma, boundary=boundary, potential=zero,
                             _region=region, budget=True)
        # The unperturbed exterior has zero normal velocity.
        assert b["mass_out"] == b["angular_out"] == b["energy_out"] == 0.
        assert b["hlle_cells"] == 0 and b["shared_heat"] == 0.
        correction = abs(V.sum(axis=0)[[0, 2, 4]]-start)/np.maximum(abs(start), 1.)
        peak[index] = max(peak[index], correction.max())
        return new, V

    def diagnose(m, U, limit, count, native, boundary, advance):
        nonlocal pinned, free, A, B, time, extra
        path = []
        fine = None

        def record(grid, state, dt, region):
            nonlocal fine
            new, V = advance(grid, state, dt, region)
            if region.incoming is not None:
                fine = ~region.active
                return new, V
            mask = region.active if region.active is not None else slice(None)
            # Count steps limited by the generator strain across the innermost
            # pinned row, independently of the Riemann signal speed.
            w, _, _ = cyl._motion(grid, cyl.primitive(grid, state, gamma), gamma)
            fixed = region.fixed if region.fixed is not None else np.zeros(len(V), bool)
            w[fixed] = 0.
            i, j = grid.i[grid.inside], grid.j[grid.inside]
            strain = np.linalg.norm(w[i]-w[j], axis=1)/grid.distance[grid.inside]
            f = np.argmax(strain)
            radius = np.linalg.norm(.5*(grid.points[i[f]]+grid.points[j[f]]))
            spacing = np.linalg.norm(grid.points[i[f]]-grid.points[j[f]])/(RADIUS/n)
            path.append((dt, new.points[mask], dt*strain[f], fixed[i[f]] != fixed[j[f]], radius, spacing))
            return new, V

        # Rejected trials return via the driver's ordinary rollback. Neither
        # control advances before the original transaction has succeeded.
        new, V, H, k = cycle(m, U, limit, count, native, boundary, record)
        assert len(path) == k
        elapsed = 0.
        try:
            for j, (dt, inside, strain, on_pin, radius, spacing) in enumerate(path):
                elapsed += dt
                # The outer generators move at constant speed for this interval.
                target = new.points.copy() if j == k-1 else m.points+(elapsed/H)*(new.points-m.points)
                if fine is not None:
                    target[fine] = inside
                pinned, A = full_step(pinned, A, dt, boundary, Prescribed(target, fine), 0)
                left = dt
                while left > 0.:
                    h = min(left, rz_flux.local_timestep(free, B, gamma, potential=zero).min())
                    free, B = full_step(free, B, h, boundary, mr.Region(True), 1)
                    left -= h
                    extra += int(left > 0.)
                stats.append((time+elapsed, dt, k, strain, int(on_pin), radius, spacing))
        except FloatingPointError as exc:
            raise RuntimeError("Full-domain control failed") from exc
        np.testing.assert_array_equal(pinned.points, new.points)
        np.testing.assert_allclose(pinned.volume, new.volume, rtol=2.e-11, atol=0.)
        time += H
        return new, V, H, k

    with patch.object(mr, "cycle", diagnose):
        hierarchy = run("blast", n, "five", OUT, REFERENCE)
    assert time == END["blast"] and peak.max() < 1.e-10
    with np.load(OUT/f"blast_{n}_five.npz") as d, np.load(ROOT/f"rz/blast_{n}_five.npz") as original:
        np.testing.assert_array_equal(d["U"], original["U"])
        np.testing.assert_array_equal(d["points"], original["points"])
        difference = abs(A[:, 0]-d["U"][:, 0]).sum()/start[0]
    s = np.array(stats)
    np.savetxt(OUT/f"strain_{n}.csv", s, delimiter=",", comments="",
               header="t,dt,k,strain_dt,pinned_edge,radius,spacing_in_dx")
    limited = (s[:, 3] >= .3-1.e-10) & (s[:, 4] == 1)
    print("strain-limited steps at pinned edge", limited.sum(), "of", len(s),
          "median radius", np.median(s[limited, 5]) if limited.any() else None, flush=True)
    for index, (mode, mesh, state) in enumerate((("replayed", pinned, A), ("free", free, B))):
        q = cyl.primitive(mesh, state, gamma)
        metrics = errors("blast", mesh, q, state, time, REFERENCE)
        row = dict(n=n, mode=mode, steps=hierarchy["steps"]+(extra if index else 0),
                   budget=peak[index], pinned_limits=limited.sum(),
                   cell_mass_L1_vs_five=difference if index == 0 else "", **metrics)
        filename = OUT/f"blast_{n}_{mode}"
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
    OUT.mkdir(parents=True, exist_ok=True)
    for n in parser.parse_args().n:
        replay(n)
