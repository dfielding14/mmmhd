"""Time whole matched runs sequentially. Discard the first pair, reverse the order each trial."""
import csv
from pathlib import Path

import numpy as np

from movingmesh.benchmarks.validate_fast_rz import ROOT, run

here = Path("output/moving_interface")
out = here/"timing"
out.mkdir(parents=True, exist_ok=True)
ref = ROOT/"new/output/cylindrical/sphere_8192.npz"


def measure(case, n, rows):
    modes = ("global","five")
    samples = {m:[] for m in modes}
    for trial in range(4):
        for mode in modes[::(-1)**trial]:
            result = run(case,n,mode,out,ref)
            name = f"{case}_{n}_{mode}.npz"
            with np.load(out/name) as sample, np.load(here/"rz"/name) as baseline:
                for key in ("points","initial_sites","initial_U","clocks","U","transfer"):
                    np.testing.assert_array_equal(sample[key],baseline[key])
            rows.append(dict(case=case,n=n,mode=mode,trial=trial,seconds=result["seconds"],
                             steps=result["steps"],updates=result["updates"],retries=result["retries"]))
            if trial:
                samples[mode].append(result["seconds"])
            write("times.csv",rows)
    g, f = [np.median(samples[m]) for m in modes]
    print(case,n,"warmed median, global and five",g,f,"speedup",g/f,flush=True)
    return dict(case=case,n=n,global_s=g,five_s=f,speedup=g/f,
                global_min=min(samples["global"]),global_max=max(samples["global"]),
                five_min=min(samples["five"]),five_max=max(samples["five"]))


def write(name, rows):
    with (out/name).open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    history, summary = [], []
    for n, case in [(64,"blast"),(64,"adaptive"),(128,"blast"),(128,"adaptive"),(64,"pulse")]:
        summary.append(measure(case,n,history))
        write("summary.csv",summary)
