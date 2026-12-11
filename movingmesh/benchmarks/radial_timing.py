"""Warm, sequential replays at matched work and at a common hot-gas energy cap."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from movingmesh.analysis.compare_superbubble import load
from movingmesh import superbubble as wind
from movingmesh.benchmarks.radial_convergence import END, ROOT, conductivity


def replay(directory, scheme, n, target):
    subdir = f"T{target:g}" if target != wind.T_STAR else ""
    wind.run(
        scheme,
        n=n,
        radial=True,
        end=END,
        conductivity=conductivity,
        remap_order=2,
        t_star=target,
        output=directory,
    )
    h, final = load(directory / subdir, scheme, "driven")
    original, saved = load(ROOT / "order2" / str(n) / subdir, scheme, "driven")
    for key in ("points", "volume", "U", "tag", "initial_id", "pressure_work"):
        np.testing.assert_array_equal(saved[key], final[key])
    np.testing.assert_array_equal(h["updates"], original["updates"])
    return dict(
        scheme=scheme,
        n=n,
        T_star=target if scheme in ("tracer", "hybrid") else "",
        updates=int(h["updates"][-1]),
        cpu_s=h["cpu_s"][-1],
        wall_s=h["wall_s"][-1],
    )


if __name__ == "__main__":
    with (ROOT / "matched.csv").open() as f:
        matched = [(r["scheme"], int(r["n"]), wind.T_STAR) for r in csv.DictReader(f)]
    assert [s for s, n, t in matched] == list(wind.SCHEMES)
    groups = {"work": matched, "cap": [("thermal", 1024, wind.T_STAR), ("tracer", 1024, 1.0)]}
    rows = []
    with TemporaryDirectory() as tmp:
        for group, cases in groups.items():
            for case in cases:
                replay(Path(tmp), *case)
            # Each scheme occupies each timing position equally often.
            for first in (0, 1, 2, 3) if group == "work" else (0, 1, 1, 0):
                for case in cases[first:] + cases[:first]:
                    rows.append(dict(group=group, **replay(Path(tmp), *case)))
    with (ROOT / "timing.csv").open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0])
        out.writeheader()
        out.writerows(rows)
    for group, cases in groups.items():
        for scheme, n, target in cases:
            values = [r["wall_s"] for r in rows if r["group"] == group and r["scheme"] == scheme]
            print(f"{group} {scheme} {np.median(values):.2f} s ({min(values):.2f} to {max(values):.2f})")
