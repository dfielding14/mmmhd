"""Run full standard problems with JAX fluxes and intersect each with its compiled counterpart."""
import sys

import numpy as np

from compare import HERE, differences, projected, read, write
from movingmesh.benchmarks.validate_fast_rz import ROOT, run

out = HERE/"backends"
reference = ROOT/"new/output/cylindrical/sphere_8192.npz"


def compare(case,n,mode,run_again):
    jax = "jax" if mode=="global" else "jax-five"
    if run_again:
        run(case,n,jax,out,reference)
    left = HERE/"rz"/f"{case}_{n}_{mode}.npz"
    right = out/f"{case}_{n}_{jax}.npz"
    stats = read(right.with_suffix(".csv"))
    with np.load(left) as a, np.load(right) as b:
        for k in ("initial_sites","initial_U"):
            np.testing.assert_array_equal(a[k],b[k])
        same_clocks = np.array_equal(a["clocks"],b["clocks"])
        assert np.all(b["q"][:,[0,4]]>0.)
        if mode=="five":
            assert b["clocks"][5]>0 and float(stats["grouped"])>.5
    delta = differences(left,right)
    assert float(stats["budget"])<1.e-11
    error = float(stats["error"])
    if case in ("blast","adaptive"):
        error = projected(right,"backends")["L1_8192"]
    print(case,n,mode,"same histogram",same_clocks,"relative density difference",delta["density"],
          "error",error,flush=True)
    return dict(case=case,n=n,mode=mode,same_clocks=same_clocks,budget=stats["budget"],
                steps=stats["steps"],retries=stats["retries"],error_primary=error,**delta)


if __name__=="__main__":
    out.mkdir(parents=True, exist_ok=True)
    rows=[]
    for n in (16,32):
        for case in ("blast","adaptive","sod","pulse","contact"):
            for mode in ("global","five"):
                rows.append(compare(case,n,mode,"--saved" not in sys.argv))
                write(out/"summary.csv",rows)
