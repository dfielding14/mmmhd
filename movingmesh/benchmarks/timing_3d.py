"""Time the four matched-work 16³ winds serially, checking each trajectory."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from movingmesh.analysis.compare_superbubble import load
from movingmesh import superbubble as wind

ROOT = Path("output/mhd3d/native16")


def replay(directory, scheme):
    h, z = load(ROOT / directory, scheme, "driven")
    with TemporaryDirectory() as tmp:
        start = perf_counter()
        wind.run(
            scheme,
            n=int(z["n"]),
            ism=ROOT / "initial.npz",
            output=tmp,
            source_mesh="insert",
            remap_order=2,
            parallel_conductivity=z["parallel_conductivity"],
            viscosity=z["viscosity"],
            target_scale=float(z["target_scale"]),
            t_star=float(z["T_star"]),
        )
        elapsed = perf_counter() - start
        measured, result = load(Path(tmp) / directory, scheme, "driven")
    for key in h.dtype.names:
        if key not in ("cpu_s", "wall_s"):
            np.testing.assert_array_equal(h[key], measured[key])
    for key in ("points", "volume", "mhd_U", "potential", "face_flux", "tag"):
        np.testing.assert_array_equal(z[key], result[key])
    return [
        directory,
        scheme,
        int(h["updates"][-1]),
        measured["cpu_s"][-1],
        measured["wall_s"][-1],
        elapsed,
    ]


if __name__ == "__main__":
    with (ROOT / "budget1400000/synchronized/summary.csv").open() as f:
        cases = [(row["data_dir"], row["scheme"]) for row in csv.DictReader(f)]
    assert [scheme for _, scheme in cases] == list(wind.SCHEMES)
    with (ROOT / "timing.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("data_dir", "scheme", "updates", "cpu_s", "wall_s", "end_to_end_s"))
        for case in cases:
            writer.writerow(replay(*case))
            f.flush()
