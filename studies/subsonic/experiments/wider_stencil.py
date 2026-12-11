"""Sensitivity control with heat transfer only, from the exact pre-failure state.

The N=256 cell spacing is approximately 1/sqrt(2) times the N=128 spacing.
Here six layers replace four. Disable rotational dissipation throughout.
This is an isolated process and never edits the production solver.
"""
from pathlib import Path
import sys

import numpy as np
from movingmesh.problems import rotating_flow as driver
from movingmesh import cylindrical as cyl
from movingmesh.cgm import TCIRC
from movingmesh.analysis.compare_subsonic import disk_columns
from movingmesh.analysis.compare_rotating_flow import enclosed
from movingmesh.analysis.flow_interface import snapshot
from movingmesh.analysis.flow_waves import write_table

root = Path("output/subsonic")
relative = Path("n256_cap3072/rs0.1")
source = root/"mix0625_fine"/relative
trial = root/"experiments"/"six_rings"
if "--continue" in sys.argv:
    driver.run(.1, 256, 3072, 16*TCIRC, root/"heat_only", restart=trial/relative/"half_orbit_14.npz",
               thermal_weight=1/16, ic="rotating", frames=True)
    sys.exit()
driver.run(.1, 256, 3072, 7.01*TCIRC, trial, restart=source/"half_orbit_13.npz",
           thermal_weight=1/16, ic="rotating", frames=True)

with np.load(source/"half_orbit_13.npz") as a, np.load(trial/relative/"half_orbit_13.npz") as b:
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])

rows = []
for label, p in (("shear_trial", source), ("thermal_only", trial/relative)):
    h = np.genfromtxt(p/"history.csv", names=True, delimiter=",")
    a, b = h[[13*64, 14*64]]
    contents = []
    for i in [13, 14]:
        with np.load(p/f"half_orbit_{i}.npz") as z:
            m = cyl.Mesh.sphere(z["points"], 100., int(z["segments"]))
            contents.append(enclosed(m, z["U"]))
            mdot = float(z["mdot"])
    dm = mdot*(b["time"]-a["time"])
    ds = b["mass_star"]-a["mass_star"]
    columns = disk_columns([snapshot(p/"half_orbit_14.npz")[:2]])
    rows.append(dict(run=label, t0=a["time"]/TCIRC, t1=b["time"]/TCIRC,
                     sink=ds/dm, net=(contents[1][0]-contents[0][0]+ds)/dm,
                     mean_jstar=(b["angular_star"]-a["angular_star"])/ds,
                     radiation=(b["radiated"]-a["radiated"])/dm,
                     retries=b["retries"]-a["retries"], shear_count=(b["shear_count"]-a["shear_count"]) if "shear_count" in h.dtype.names else 0,
                     thickness=columns["cold_z_rms"], vz2_T=columns["cold_vz2_over_T"]))
write_table(root/"diagnostics/recovery_control.csv", rows)
print(rows)
