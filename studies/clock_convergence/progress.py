"""Read only completed history records. Estimate speed on the last full orbit."""
from collections import deque
from pathlib import Path
import csv
import math
import sys

root = Path("output/clock_convergence")
for folder in sorted(root.glob("*/n*/rs0.1")):
    run = folder.parents[1]
    if sys.argv[1:] and run.name not in sys.argv[1:]:
        continue
    with (folder/"history.csv").open() as stream:
        history = deque(csv.DictReader(stream), maxlen=130)
    if len(history) < 2:
        continue
    if None in history[-1].values():
        history.pop()
    b = history[-1]
    a = history[max(0,len(history)-129)]
    def delta(key):
        return float(b[key])-float(a[key])
    end = float(b["time"])/math.tau
    elapsed = delta("time")/math.tau
    sec = delta("seconds")/elapsed
    left = (16-end)*sec/60
    status = (run/"exit").read_text().strip() if (run/"exit").exists() else "-"
    if status == "0" and not sys.argv[1:]:
        continue
    err = max(abs(float(b[k+"_error"])) for k in ("mass","angular","energy"))
    print(f"{run.name:>10} {end:6.3f} orbits, {b['cells']:>6} cells, {b['step']:>6} steps, "
          f"{b['retries']} retries, {sec:5.0f} s/orbit, {left:5.1f} min remaining, "
          f"budget {err:.1e}, exit {status}")
