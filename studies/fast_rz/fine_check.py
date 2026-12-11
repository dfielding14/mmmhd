"""Compare the final orbit at N=256 with a restart from the same stored state."""

import argparse
from pathlib import Path

import numpy as np

from movingmesh.analysis.compare_flow_box import averages
from movingmesh.analysis.compare_rotating_flow import check
from movingmesh.analysis.flow_waves import write_table
from movingmesh.cgm import TCIRC


def measure(folder, method):
    data, h, rates, _ = check(folder)
    row = averages(h, rates, 15, 16)
    row["updates_per_step"] = row.pop("cells")
    i = np.searchsorted(h["time"], 15*TCIRC)

    def delta(key):
        return h[key][-1]-h[key][i]

    residual = np.array([delta(key)+delta(key+"_out")+delta(key+"_star")
                         for key in ("mass", "angular", "energy")])
    residual[2] += delta("radiated")
    relative = abs(residual).max()/(float(data["mdot"])*delta("time"))
    row.update(rule="mix", method=method, budget=relative,
               syncs=int(delta("syncs")) if "syncs" in h.dtype.names else row["steps"])
    print(method, *(f"{key}={row[key]:.7g}" for key in
                    ("sink", "r2_budget", "mean_jstar", "losses", "R50", "steps", "syncs", "budget")))
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("output/fast_rz"))
    root = parser.parse_args().output
    ref = Path("output/subsonic/heat_only/n256_cap3072/rs0.1")
    fast = root/"orbit_mix256/n256_cap3072/rs0.1"
    with np.load(ref/"half_orbit_30.npz") as a, np.load(fast/"half_orbit_30.npz") as b:
        for field in a:
            np.testing.assert_array_equal(a[field], b[field])
    rows = [measure(ref, "reference"), measure(fast, "two levels")]
    (root/"diagnostics").mkdir(exist_ok=True)
    write_table(root/"diagnostics/fine_orbit.csv", rows)
