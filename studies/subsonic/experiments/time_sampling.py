"""Measure how disk thickness changes between 9 and 65 samples per four orbits."""
from pathlib import Path

import numpy as np

from movingmesh.analysis.compare_subsonic import disk_samples
from movingmesh.analysis.flow_interface import case_folder, cut_statistics, vertical_cuts
from movingmesh.analysis.flow_waves import write_table

root = Path("output/subsonic")
out = root/"diagnostics"
rows = []
for name in ("return64", "rotating", "mass_six", "mix0625_64", "mix0625", "heat_only",
             "mix25", "fine", "mix0625_fine", "return128", "returnmix"):
    folder = case_folder(root, name, .1)
    first = 32 if name in ("return128", "returnmix") else 12
    all_cuts = [vertical_cuts(m, q) for m, q in disk_samples(folder, first, first+4)]
    assert len(all_cuts) == 65
    disk = np.genfromtxt(out/f"{name}_disk.csv", names=True, delimiter=",")
    ref = disk[disk["first"] == first][0]
    for stride in (8, 1):
        cuts = [x for sample in all_cuts[::stride] for x in sample]
        data = cut_statistics(cuts)
        if stride == 1:
            for k, value in data.items():
                np.testing.assert_allclose(value, ref[k], rtol=1.e-12, equal_nan=True)
        # Same annulus as the plotted profile point centered on R=0.543.
        local = [x for x in cuts if .53 < x["R"] < .56]
        assert len(local) == 4*len(all_cuts[::stride])
        bins = cut_statistics(local)
        rows.append(dict(run=name, first=first, last=first+4, samples=len(all_cuts[::stride]),
                         z_rms=data["cold_z_rms"], h_hot=data["h_hot"], motion=data["cold_vz2_over_T"],
                         direct=data["direct"], z_at_0543=bins["cold_z_rms"]))
    print(name, rows[-1], flush=True)
write_table(out/"time_sampling.csv", rows)
