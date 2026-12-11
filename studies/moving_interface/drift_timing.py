"""Warmed, sequential costs in the drift experiment, including prediction and CFL checks."""
import numpy as np

from compare import write
from drift import OUT, experiment

methods = ("linear","midpoint","history")


def measure(case,mode,records):
    samples = {key:[] for key in methods}
    filename = f"{case}_64_{mode}.npz"
    for trial in range(4):
        # One warmup for each method. Cycle who runs first, second and third.
        for i in range(3):
            key = methods[(trial+i)%3]
            row = experiment(key,case,64,mode,root=OUT/"timed")
            with np.load(OUT/"timed"/key/filename) as result, np.load(OUT/key/filename) as target:
                for field in ("points","U","initial_sites","initial_U","clocks","transfer"):
                    np.testing.assert_array_equal(result[field],target[field])
            if trial:
                samples[key].append(row["seconds"])
            records.append(dict(method=key,trial=trial,**{k:row[k] for k in
                                ("case","mode","n","seconds","steps","updates","retries","probes","resets")}))
            write(OUT/"timing.csv",records)
    base = np.median(samples["linear"])
    summary=[]
    for key,data in samples.items():
        t = np.median(data)
        print(case,mode,key,"median",t,"relative",t/base,flush=True)
        summary.append(dict(case=case,mode=mode,n=64,method=key,median=t,relative=t/base,
                            shortest=min(data),longest=max(data)))
    return summary


if __name__=="__main__":
    records,summary = [],[]
    for case,mode in (("blast","global"),("blast","five"),("adaptive","five")):
        summary.extend(measure(case,mode,records))
        write(OUT/"medians.csv",summary)
