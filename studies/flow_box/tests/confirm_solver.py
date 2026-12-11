"""Check the early campaigns against the final close-pair rule, starting at t=0.

An exact prefix can be joined to the existing continuation. If any states
differ, integrate the replacement run to 16 orbits in a separate directory.
Neither path edits an earlier run. Run from the project root with PYTHONPATH=.
"""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from movingmesh.problems import rotating_flow as driver
from movingmesh.cgm import TCIRC

ROOT = Path("output/flow_box")
OUT = ROOT/"tests/checked"


class MatchedPrefix(Exception):
    """Stop at a fully verified checkpoint already continued with this solver."""


def verify(name, sonic):
    reference = next((ROOT/name).glob(f"n*/rs{sonic:g}"))
    archive = ROOT/"tests/interrupted"/reference.relative_to(ROOT)
    if archive.exists():
        reference = archive
    destination = OUT/name/reference.parent.name/reference.name
    assert not destination.exists()
    with np.load(reference/"rates.npz") as saved:
        k = len(saved["time"])-1
        n, cap, beta = int(saved["resolution"]), int(saved["shell_cap"]), float(saved["thermal_weight"])
        assert str(saved["ic"]) == "rotating" and float(saved.get("thermal_radius", 1.)) == 1.
    history = np.genfromtxt(reference/"history.csv", delimiter=",", names=True)
    assert k % 64 == 0 and history["retries"][k] == 0
    attempts = 0
    first_guard = None
    old_advance = driver.advance
    old_motion = driver.cyl._motion

    def measure(m, q, gamma):
        nonlocal first_guard
        if first_guard is None:
            near = m.inside & (m.distance < .005*np.minimum(m.h[m.i], m.h[m.j]))
            if near.any():
                first_guard = attempts
                print("First close pair on attempted step", attempts, "at", m.mid[near], flush=True)
        return old_motion(m, q, gamma)

    def advance(*args, **kwargs):
        nonlocal attempts
        if attempts == history["step"][k] and first_guard is None and k < 2048:
            # This state is immediately after the last adaptation and output.
            with np.load(reference/f"half_orbit_{k//64}.npz") as z:
                np.testing.assert_array_equal(args[1].points, z["points"])
                np.testing.assert_array_equal(args[2], z["U"])
            raise MatchedPrefix
        attempts += 1
        return old_advance(*args, **kwargs)

    with patch.object(driver, "advance", advance), patch.object(driver.cyl, "_motion", measure):
        try:
            driver.run(sonic, n, cap, end=16*TCIRC, frames=True, output=OUT/name,
                       ic="rotating", thermal_weight=beta)
        except MatchedPrefix:
            pass
    fresh = np.genfromtxt(destination/"history.csv", delimiter=",", names=True)
    same = np.ones(k+1, bool)
    for key in history.dtype.names:
        if key != "seconds":
            same &= fresh[key][:k+1] == history[key][:k+1]
    if same.all():
        for i in range(k//64+1):
            filename = "initial.npz" if i == 0 else ("final.npz" if i == 32 else f"half_orbit_{i}.npz")
            with np.load(reference/filename) as a, np.load(destination/filename) as b:
                for key in ("time", "points", "U"):
                    np.testing.assert_array_equal(a[key], b[key])
        print("Identical through", k/128, "orbits", flush=True)
    else:
        assert first_guard is not None and (destination/"final.npz").is_file()
        print("Fresh run completed. First changed sample", np.flatnonzero(~same)[0], flush=True)
    print(f"Verified {name} {sonic:g} guard={first_guard} match={same.all()} k={k}", flush=True)


if __name__ == "__main__":
    verify(sys.argv[1], float(sys.argv[2]))
