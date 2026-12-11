"""Look for persistent differences after branching from a common disk at orbit 12."""

import argparse
import csv

import numpy as np
from pathlib import Path

from movingmesh.analysis.compare_subsonic import disk_samples
from movingmesh.analysis.flow_interface import cut_statistics, vertical_cuts
from movingmesh.analysis.flow_waves import write_table


def compare(root):
    rows = []
    for run in ("mix0625", "end1_mix128", "end5_mix128"):
        folder = (Path("output/subsonic") if run == "mix0625" else root)/run/"n128_cap1536/rs0.1"
        with (root/"diagnostics"/f"{run}_summary.csv").open() as fp:
            original = next(csv.DictReader(fp))
        cuts = [vertical_cuts(m, q) for m, q in disk_samples(folder, 12, 16)]
        full = cut_statistics(sum(cuts, []))
        for key in ("cold_z_rms", "cold_vz2_over_T"):
            np.testing.assert_allclose(full[key], float(original[key]), rtol=2e-13)
        for i in range(4):
            # Include both endpoints, as in the combined four-orbit measurement.
            sample = cut_statistics(sum(cuts[16*i:16*(i+1)+1], []))
            rows.append(dict(run=run, first=12+i, last=13+i,
                             cold_z_rms=sample["cold_z_rms"], cold_vz2_over_T=sample["cold_vz2_over_T"]))
            print(run, 12+i, sample["cold_z_rms"], sample["cold_vz2_over_T"], flush=True)
    write_table(root/"diagnostics"/"disk_orbits.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("output/fast_rz"))
    compare(parser.parse_args().output)
