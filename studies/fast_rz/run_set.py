"""Repeat the measured subsonic checks from the project root, one job at a time."""

import argparse
import os
from math import tau
from pathlib import Path
import subprocess
import sys

# Resolution, thermal weight, subcycle limit, stop orbit, optional restart.
LOW = Path("output/subsonic/mix0625/n128_cap1536/rs0.1/half_orbit_24.npz")
HIGH = Path("output/subsonic/heat_only/n256_cap3072/rs0.1/half_orbit_30.npz")
CASES = {
    "cpu5_mass128": (128, 0., 5, 16, None),
    "cpu5_mix128": (128, 1/16, 5, 16, None),
    "start1_mass128": (128, 0., 1, 2.5, None),
    "start1_mix128": (128, 1/16, 1, 2.5, None),
    "end1_mix128": (128, 1/16, 1, 16, LOW),
    "end5_mix128": (128, 1/16, 5, 16, LOW),
    "orbit_mix256": (256, 1/16, 5, 16, HIGH),
}


def run(root, name):
    n, beta, k, stop, restart = CASES[name]
    out = root/name
    folder = out/f"n{n}_cap{12*n}"/"rs0.1"
    if (folder/"final.npz").exists():
        print("Already completed", name, flush=True)
        return
    cmd = [sys.executable, "-u", "-m", "movingmesh.problems.rotating_flow", "--sonic", "0.1", "--ic", "rotating",
           "--resolution", str(n), "--shell-cap", str(12*n), "--thermal-weight", str(beta),
           "--solver", "fast", "--subcycles", str(k), "--end", str(stop*tau), "--output", str(out)]
    if restart:
        cmd += ["--restart", str(restart)]
    if n == 128:
        cmd += ["--frames"]
    out.mkdir(parents=True, exist_ok=True)
    print("Running", name, "in", out, flush=True)
    with (out/"run.log").open("w") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", nargs="+", choices=CASES)
    parser.add_argument("--output", type=Path, default=Path("output/fast_rz"))
    args = parser.parse_args()
    os.environ.update(VECLIB_MAXIMUM_THREADS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                      MKL_NUM_THREADS="1", MPLBACKEND="Agg")
    for job in args.jobs:
        run(args.output, job)
