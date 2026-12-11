"""Count exact matches after interruption, including any solver-version change.

Run from the project root. The only excluded history field is wall time.
The high-resolution cold case first encounters the close-pair intervention
at step 17654 in this replay. Check both versions with restart_guard.py.
"""
import csv
from pathlib import Path

import numpy as np

ROOT = Path("output/flow_box")
ARCHIVE = ROOT/"tests/interrupted"


def compare(folder):
    source = folder.parent
    current = ROOT/source.relative_to(ARCHIVE)
    if (ROOT/"tests/continued"/source.relative_to(ARCHIVE)).is_dir():
        current = ROOT/"tests/continued"/source.relative_to(ARCHIVE)
    before = np.genfromtxt(folder, delimiter=",", names=True)
    after = np.genfromtxt(current/"history.csv", delimiter=",", names=True)
    with np.load(source/"rates.npz") as rates:
        k = len(rates["time"])-1
    if source.parent.parent.name == "outer_no_split":
        k = 6*64
    end = min(len(before), len(after))
    assert end > k+1, source
    same = np.ones(end, bool)
    for key in before.dtype.names:
        if key != "seconds":
            same &= after[key][:end] == before[key][:end]
    first = int(np.flatnonzero(~same)[0]) if not same.all() else end
    if first < end:
        assert (source.parent.parent.name, source.name, first) == ("fine", "rs10", 584)
    for i in range(k, first):
        frame = f"{i:04d}.npz"
        path = Path("movies/frames")/source.name/frame
        with np.load(source.parent/path) as old, np.load(current.parent/path) as new:
            for key in ("points", "centroid", "q", "step", "time"):
                np.testing.assert_array_equal(old[key], new[key], err_msg=str(source)+" "+frame+" "+key)
    return dict(run=source.parent.parent.name, sonic=source.name[2:], restart=k/128, replayed=first-1-k,
                changed=end-first, first_change=first if first < end else "",
                remaining=len(before)-end, last_time=before["time"][end-1]/(2*np.pi))


if __name__ == "__main__":
    rows = []
    for folder in sorted(ARCHIVE.rglob("history.csv")):
        result = compare(folder)
        rows.append(result)
        print(result["run"], result["sonic"], "matched", result["replayed"],
              "changed", result["changed"], "to go", result["remaining"])
    if rows and all(row["remaining"] == 0 for row in rows):
        (ROOT/"diagnostics").mkdir(parents=True, exist_ok=True)
        with (ROOT/"diagnostics/restart_overlap.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
