"""Replay a saved half orbit and attribute changes of cold mass to individual operators.

The default replay must reproduce every conserved variable and generator at
the next checkpoint exactly. An optional matched control omits only splitting
and merging for this interval. Neither mode modifies the saved simulation.
With subcycling, the immediate remap diagnostic applies the first accepted
fine half-step uniformly to both copies. The budget uses the actual local steps.
"""
import argparse
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np

from movingmesh.problems import rotating_flow as driver
from movingmesh.analysis.flow_interface import COLD, HOT, RMAX, RMIN, case_folder, cut_statistics, vertical_cuts
from movingmesh.analysis.flow_waves import ROOT, write_table
from movingmesh import cylindrical as cyl
from movingmesh.cgm import GAMMA, TCIRC, TCUT, TVIR, Flow, cool, star_formation, totals


def phase_masses(grid, U):
    T = cyl.primitive(grid, U, GAMMA)[:, 4]*grid.volume/U[:, 0]
    return np.array([U[T < limit, 0].sum() for limit in (COLD, 5*TCUT, 10*TCUT, HOT)])


def thermal(grid, U):
    p = cyl.primitive(grid, U, GAMMA)[:, 4]
    return p @ grid.volume/(GAMMA-1)


def split_loss(grid, U, V, active=None):
    """Exact isochoric losses in temperature intervals, including a crossing within a step."""
    m = U[:, 0]
    t = cyl.primitive(grid, U, GAMMA)[:, 4]*grid.volume/m
    end = cyl.primitive(grid, V, GAMMA)[:, 4]*grid.volume/m
    delta = np.maximum(0., t-end)
    R, z = grid.centroid.T
    if active is None:
        active = np.ones(len(m), bool)
    inside = active & (R >= RMIN) & (R < RMAX) & (abs(z) < 1.)
    lo, hi = np.maximum(end[inside], COLD), np.minimum(t[inside], HOT)
    mid = np.maximum(0., hi-lo)
    # At fixed density c_s t_cool is proportional to T^2 and dE/dT is
    # constant. Split the exact loss at the temperatures where it spans
    # one or three cell widths, even when one step crosses both limits.
    rho = m[inside]/grid.volume[inside]
    t1 = np.sqrt(grid.h[inside]*(GAMMA-1)*rho*np.sqrt(TVIR/GAMMA))
    subcell = np.maximum(0., np.minimum(hi, t1)-lo)
    several = np.maximum(0., hi-np.maximum(lo, np.sqrt(3)*t1))
    hot = np.maximum(0., t-np.maximum(end, HOT))
    loss = m/(GAMMA-1)*delta
    zone = (m/(GAMMA-1))[inside]
    return np.array([m[active & (t < COLD)].sum(), m[active & (end < COLD)].sum(),
                     loss[active].sum(), loss[inside].sum(),
                     zone @ mid, zone @ hot[inside], zone @ subcell, zone @ several])


def replay(folder, block, no_adapt=False, columns=None):
    """A block starts at t/t_circ = block/2, as indexed by the driver."""
    history = np.genfromtxt(folder/"history.csv", names=True, delimiter=",")
    checkpoints = driver.checkpoints(folder)
    with np.load(checkpoints[block+1]) as target:
        solver = str(target.get("solver", "reference"))
        archived = driver.archived_remap(target)
        subcycles = int(target.get("subcycles", 1))
        end = float(target["time"])
    with np.load(checkpoints[block]) as z:
        # A restart may switch solvers at the start of this block.
        m = cyl.Mesh.sphere(z["points"], float(z["outer"]), int(z["segments"]),
                            incremental=solver != "reference")
        U, t = z["U"], float(z["time"])
        n, cap = int(z["resolution"]), int(z["shell_cap"])
        beta, flow = float(z.get("thermal_weight", 0.)), Flow(float(z["sonic"]))
        thermal_radius = float(z.get("thermal_radius", 1.))
    rows = np.searchsorted(history["time"], [t, end])
    before, after = history[rows]
    assert t == before["time"] and end == after["time"]
    # Interior checkpoints are sampled after synchronization, without
    # shortening a step. An exact half orbit can also be a prior run's stop.
    limit = history["time"][-1] if checkpoints[-1].exists() else np.inf
    if no_adapt or end == (block+1)*TCIRC/2:
        limit = end
    first = phase_masses(m, U)[0]
    initial = totals(m, U)
    exported = np.zeros(3)
    remap = np.zeros(4)
    cooling = hydro = removed = gain = lost = net_heat = gross_heat = 0.
    energy = np.zeros(6)
    # Check the logarithmically binned removal radii against the same sink
    # samples recorded to within 0.001 R_circ during this shorter replay.
    formed = np.zeros(2000)
    with np.load(folder/"rates.npz") as rates:
        bins, expected_bins = rates["formed_R"][rows]
    before_remap = None
    immediate = np.zeros_like(energy)
    probes = 0

    def measure_columns():
        cuts = vertical_cuts(m, cyl.primitive(m, U, GAMMA))
        columns.append(dict(orbit=t/TCIRC, step=step, **cut_statistics(cuts)))

    advance = driver.advance

    def measure_advance(flow, mesh, state, dt, ledger, *, region):
        halves = []

        def measure_cooling(grid, gas, h, *, active=None):
            updated, radiated = cool(grid, gas, h, active=active)
            halves.append(split_loss(grid, gas, updated, active))
            return updated, radiated

        # Only the physical source calls in advance, never the ghost predictor.
        with patch.object(driver, "cool", measure_cooling):
            result = advance(flow, mesh, state, dt, ledger, region=region)
        new, _, _, _, _, dm1, dm2 = result
        samples = []
        for grid, dm in ((mesh, dm1), (new, dm2)):
            sink = dm > 0.
            samples.append(((1000*grid.radius[sink]).astype(int), dm[sink]))
        # interval shallow-copies the ledger on retry. Replace the tuple so
        # a rejected join discards even the completed fine steps.
        ledger["stages"] += ((dt, *halves, samples),)
        return result

    def first_loss(grid, state, h):
        gas, _ = star_formation(grid, state, flow.rho_ref, h)
        post, _ = cool(grid, gas, h)
        return split_loss(grid, gas, post)[2:]

    counters = defaultdict(float)
    with patch.object(driver, "advance", measure_advance):
        step = int(before["step"])
        if columns is not None:
            measure_columns()
        while t < end:
            counters["stages"] = ()
            result = driver.interval(flow, m, U, limit-t, step, counters, solver, subcycles, bins)
            if before_remap is not None:
                h = counters["stages"][0][0]/2
                immediate += first_loss(m, U, h)-first_loss(*before_remap, h)
                probes += 1
                before_remap = None
            m, U, dt, steps, _, _, flux, stars, loss, bins = result
            t += dt
            step += steps
            exported += flux+stars+[0., 0., loss]
            for _, a, b, samples in counters["stages"]:
                for radius, dm in samples:
                    formed += np.bincount(radius, weights=dm, minlength=len(formed))
                energy += a[2:]+b[2:]
                cooling += (a[1]-a[0])+(b[1]-b[0])
                hydro += b[0]-a[1]
            removed += stars[0]
            if not no_adapt and step % 5 == 0:
                new, V, ns, nm = driver.refine(flow, m, U, n, cap, thermal_weight=beta,
                                              thermal_radius=thermal_radius, archived_centroids=archived)
                if ns+nm:
                    before_remap = m, U
                    dm = phase_masses(new, V)-phase_masses(m, U)
                    de = thermal(new, V)-thermal(m, U)
                    remap += dm
                    gain += max(0., dm[0])
                    lost += max(0., -dm[0])
                    net_heat += de
                    gross_heat += abs(de)
                m, U = new, V
            # At most one accepted step past each common sample time. Do
            # not shorten a hydro step to make a measurement.
            if columns is not None and t >= (block/2+len(columns)/64)*TCIRC:
                measure_columns()
    if columns is not None:
        assert len(columns) == 1 + int(np.floor((end/TCIRC-block/2)*64+1.e-10))
    if not no_adapt:
        with np.load(checkpoints[block+1]) as z:
            assert t == z["time"] == end and step == after["step"]
            np.testing.assert_array_equal(m.points, z["points"])
            np.testing.assert_array_equal(U, z["U"])
        np.testing.assert_array_equal(bins, expected_bins)
        np.testing.assert_allclose(removed, after["mass_star"]-before["mass_star"], rtol=2.e-11)
        np.testing.assert_allclose(energy[0], after["radiated"]-before["radiated"], rtol=2.e-10)
    final = phase_masses(m, U)[0]
    norm = flow.mdot*(t-before["time"])
    error = (final-first-cooling-hydro-remap[0]+removed)/norm
    budget = np.max(abs(totals(m, U)-initial+exported))/norm
    assert t == end and abs(error) < 2.e-10 and budget < 1.e-8
    assert energy[4]+energy[5] <= energy[2]*(1+1.e-12)
    np.testing.assert_allclose(formed.sum(), removed, rtol=2.e-12)
    radii = np.full(3, np.nan)
    if removed > 0.:
        radii = (np.searchsorted(formed.cumsum(), removed*np.array([.16, .50, .84]))+.5)/1000
    return dict(sonic=flow.sonic, n=n, cap=cap, beta=beta, thermal_radius=thermal_radius,
                start=before["time"]/TCIRC, stop=t/TCIRC,
                steps=step-int(before["step"]), R16=radii[0], R50=radii[1], R84=radii[2],
                cold_growth=(final-first)/norm,
                cooling=cooling/norm, hydro=hydro/norm, remap=remap[0]/norm, sink=removed/norm,
                remap_5cut=remap[1]/norm, remap_10cut=remap[2]/norm, remap_halfvir=remap[3]/norm,
                remap_gain=gain/norm, remap_loss=lost/norm, phase_error=error, radiated=energy[0]/norm,
                disk_radiated=energy[1]/norm, disk_mid=energy[2]/norm, disk_hot=energy[3]/norm,
                disk_cold=(energy[1]-energy[2]-energy[3])/norm,
                mid_subcell=energy[4]/norm, mid_three_plus=energy[5]/norm,
                net_remap_heat=net_heat/norm,
                probe_count=probes, first_loss_delta=immediate[0]/norm, disk_first_delta=immediate[1]/norm,
                disk_first_mid=immediate[2]/norm, disk_first_hot=immediate[3]/norm,
                absolute_remap_heat=gross_heat/norm, budget_error=budget, matched=not no_adapt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--block", type=int, default=24)
    parser.add_argument("--sonic", type=float, default=.1)
    parser.add_argument("--no-adapt", action="store_true", help="Move the mesh without splitting or merging")
    parser.add_argument("--columns", action="store_true", help="Measure thickness and vertical motion 64 times per orbit")
    args = parser.parse_args()
    out = args.root/"diagnostics"
    out.mkdir(parents=True, exist_ok=True)
    for name in args.names:
        folder = case_folder(args.root, name, args.sonic)
        columns = [] if args.columns else None
        result = dict(run=name, **replay(folder, args.block, args.no_adapt, columns))
        prefix = "no_adapt" if args.no_adapt else "phase"
        file = f"{prefix}_{name.replace('/', '_')}_rs{args.sonic:g}_{args.block}.csv"
        write_table(out/file, [result])
        if columns:
            write_table(out/("columns_"+file), columns)
        print(result, flush=True)
