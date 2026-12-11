"""Audit paired rotating-flow histories and reconstruct the cold layer, orbits 12–16."""

import argparse
import csv
from pathlib import Path
import re

import numpy as np
from scipy.integrate import trapezoid

from movingmesh.analysis.compare_flow_box import averages
from movingmesh.analysis.compare_rotating_flow import check
from disk_moments import RADII, decomposition, metrics
from movingmesh.analysis.flow_interface import cut_statistics, vertical_cuts
from movingmesh.analysis.flow_waves import write_table
from movingmesh.cgm import TCIRC
from movingmesh.cylmesh import Mesh

ROOT = Path("output/clock_convergence")
OUT = ROOT/"diagnostics"
FAST = Path("output/fast_rz")
ARCHIVE = {"h128": FAST/"cpu5_mix128", "jg128": FAST/"end1_mix128", "jh128": FAST/"end5_mix128",
           "j128": Path("output/subsonic/mix0625"), "j256": Path("output/subsonic/heat_only")}


def folder(run):
    n = int(re.search(r"\d+$", run)[0])
    return ARCHIVE.get(run, ROOT/run)/f"n{n}_cap{12*n}"/"rs0.1"


def same_state(a, b, ignore=()):
    """Compare archived cell data and parameters without a numerical tolerance."""
    with np.load(a) as x, np.load(b) as y:
        assert set(x.files) == set(y.files)
        for key in set(x.files)-set(ignore):
            np.testing.assert_array_equal(x[key], y[key], err_msg=f"{key} in {a} and {b}")


def audit_start(run, n, h):
    mode = run.removesuffix(str(n))
    if mode == "h":
        same_state(folder(run)/"initial.npz", folder(f"g{n}")/"initial.npz", ("subcycles",))
    if len(mode) == 2:
        parent = folder(f"{mode[0]}{n}")
        file = "half_orbit_24.npz"
        same_state(folder(run)/file, parent/file)
        original = np.genfromtxt(parent/"history.csv", delimiter=",", names=True, max_rows=1537)
        for key in original.dtype.names:
            np.testing.assert_array_equal(h[key][:1537], original[key])
        with np.load(parent/"rates.npz") as a, np.load(folder(run)/"rates.npz") as b:
            for key in ("inward_T", "inward_j", "formed_R"):
                np.testing.assert_array_equal(a[key][:1537], b[key][:1537])


def collect(run, folder, data, h):
    """Use every saved frame for the exact integral and every eighth for the original cuts."""
    frames = folder.parent/"movies"/"frames"/folder.name
    nt = 128
    times, parts, samples = [], [], []
    for i in range(12*nt, 16*nt+1):
        with np.load(frames/f"{i:04d}.npz") as z:
            assert z["time"] == h["time"][i] and z["step"] == h["step"][i]
            times.append(float(z["time"])/TCIRC)
            m = Mesh.sphere(z["points"], float(data["outer"]), int(data["segments"]),
                            incremental=z.get("solver", "reference") != "reference")
            np.testing.assert_allclose(m.centroid, z["centroid"], rtol=2.e-12, atol=2.e-13)
            q = z["q"]
        parts.append(decomposition(m, q))
        if i % 8 == 0:
            samples.append(vertical_cuts(m, q))
    times = np.asarray(times)
    series = {k: np.stack([p[k] for p in parts]) for k in parts[0]}
    np.savez_compressed(OUT/f"{run}_moments.npz", time=times, radii=RADII, **series)
    return times, series, samples


def aggregate(times, series, interval, *, weighted=True):
    t = times[interval]
    if weighted:
        return {k: trapezoid(v[interval], x=t, axis=0)/(t[-1]-t[0]) for k, v in series.items()}
    return {k: v[interval].mean(axis=0) for k, v in series.items()}


def measure(run):
    case = folder(run)
    data, h, rates, error = check(case)
    n = int(data["resolution"])
    assert len(h) == 2049 and h["time"][-1] == 16*TCIRC
    assert data["sonic"] == .1 and data["ic"] == "rotating" and not data["disk_mesh"]
    assert data["thermal_weight"] == 1/16 and data["thermal_radius"] == 1. and data["shell_cap"] == 12*n
    assert data["solver"] == "fast" and data["subcycles"] == (1 if run.removesuffix(str(n))[-1] == "g" else 5)
    audit_start(run, n, h)
    print(run, "starting state, checkpoints and global budgets checked", flush=True)
    t, series, samples = collect(run, case, data, h)
    rows = []
    for first, last in [(12, 16)] + [(i, i+1) for i in range(12, 16)]:
        i, j = first-12, last-12
        hist = averages(h, rates, first, last)
        hist["mean_active"] = hist.pop("cells")
        a, b = h[first*128], h[last*128]
        def delta(key):
            return b[key]-a[key]
        residual = np.array([delta(k)+delta(k+"_out")+delta(k+"_star")
                             for k in ("mass", "angular", "energy")])
        residual[2] += delta("radiated")
        closed = abs(residual)/abs(delta("mass_out"))
        assert closed.max() < 1.e-8
        hist.update(syncs=int(delta("syncs")), splits=int(delta("splits")), merges=int(delta("merges")),
                    mass_error=closed[0], angular_error=closed[1], energy_error=closed[2])
        cuts = cut_statistics([c for block in samples[i*16:j*16+1] for c in block])
        exact = metrics(aggregate(t, series, slice(i*128, j*128+1)))
        sparse = metrics(aggregate(t, series, slice(i*128, j*128+1, 8), weighted=False))
        row = dict(run=run, n=n, **hist, **cuts, **exact, H_sparse=sparse["H"], Q_sparse=sparse["Q"],
                   budget_full=error.max())
        rows.append(row)
    row = rows[0]
    if run in ("jg128", "jh128", "h128"):
        old = ARCHIVE[run].name
        with (FAST/"diagnostics"/f"{old}_summary.csv").open() as fp:
            previous = next(csv.DictReader(fp))
        for key in ("cold_z_rms", "cold_vz2_over_T", "sink", "mean_jstar"):
            np.testing.assert_allclose(row[key], float(previous[key]), rtol=2.e-12)
    write_table(OUT/f"{run}_late.csv", rows)
    print(run, " ".join(f"{k}={row[k]:.7g}" for k in ("cold_z_rms", "cold_vz2_over_T", "H", "Q",
                                                         "H_centered", "Q_residual", "H_rot", "Q_rot",
                                                         "sink", "budget_full")), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for run in args.runs:
        measure(run)
