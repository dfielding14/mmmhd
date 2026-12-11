"""Compare three gas-driven trajectories at matched initial state and CFL safety factor."""
import numpy as np

from compare import HERE, differences, projected, read, write
from drift import OUT
from movingmesh.benchmarks.validate_fast_rz import END


def collect():
    summaries,overlaps = [],[]
    for n in (16,32,64):
        for case in ("blast","adaptive","sod","pulse","contact"):
            name = f"{case}_{n}_"
            for method in ("linear","midpoint","history"):
                folder = OUT/method
                for mode in ("global","five"):
                    path = folder/(name+mode+".npz")
                    r = read(path.with_suffix(".csv"))
                    assert float(r["t"]) == END[case]
                    with np.load(path) as a, np.load(HERE/"rz"/(name+"global.npz")) as b:
                        for key in ("initial_sites","initial_U"):
                            np.testing.assert_array_equal(a[key],b[key])
                        assert np.all(np.isfinite(a["U"])) and np.all(a["q"][:,[0,4]]>0.)
                        assert int(r["steps"]) == a["clocks"]@np.arange(6)
                        initial = a["initial_U"][:,[0,2,4]].sum(axis=0)
                        residual = a["U"][:,[0,2,4]].sum(axis=0)+a["transfer"]-initial
                        assert np.max(abs(residual)/np.maximum(abs(initial),1.))<1.e-11
                    error = float(r["error"])
                    if case in ("blast","adaptive"):
                        error = projected(path,"drift_"+method)["L1_8192"]
                    summaries.append(dict(method=method,error_primary=error,**r))
                if n==64:
                    delta = differences(folder/(name+"global.npz"),folder/(name+"five.npz"))
                    overlaps.append(dict(method=method,case=case,n=n,**delta))
    write(OUT/"summary.csv",summaries)
    write(OUT/"overlap.csv",overlaps)
    for r in summaries:
        if r["n"]=="64":
            print(r["case"],r["mode"],r["method"],"error %.8g"%r["error_primary"],
                  "steps",r["steps"],"retries",r["retries"],"HLLE",r["hlle_cells"])


if __name__=="__main__":
    collect()
