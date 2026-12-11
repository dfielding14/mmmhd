"""Gas-driven drift experiment on the adiabatic standard tests only.

All methods use 95% of the ordinary initial CFL estimate. Check the true
limit with the actual predicted drift before accepting any hydro step.
"""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from movingmesh import cylindrical as cyl, multirate as mr, rz_flux
from movingmesh.cylmesh import SPHERE
from movingmesh.benchmarks.validate_fast_rz import ROOT, run, zero

OUT = Path("output/moving_interface")/"drift"
base_cycle = mr.cycle
bound = rz_flux.local_timestep


def experiment(method,case,n,mode,root=OUT):
    output = root/method
    output.mkdir(parents=True,exist_ok=True)
    gamma = 1.4 if case=="sod" else 5/3
    probes = resets = 0

    def cycle(m,U,limit,count,native,boundary,advance):
        nonlocal probes, resets
        motion = cyl._motion
        q = cyl.primitive(m,U,gamma)
        w0 = motion(m,q,gamma)[0]
        limits = .95*bound(m,U,gamma,potential=zero,w=w0)
        h = min(limit,limits.min())
        cap = min(limit,count*h)
        accel = np.zeros_like(w0)
        if method=="midpoint":
            k = rz_flux.rhs(m,U,q,gamma,m.speed(w0),zero,boundary,None,taper=mr.PLM_TAPER)[0]
            mid = m.rebuild(m.points+.5*h*w0)
            qmid = cyl.primitive(mid,U+.5*h*k,gamma)
            accel = (motion(mid,qmid,gamma)[0]-w0)*2./h
            probes += len(U)
        if method=="history":
            history = getattr(m,"velocity_history",None)
            if history is None:
                resets += 1
            else:
                last,elapsed = history
                accel = (w0-last)/elapsed
        accel[m.i[m.kind==SPHERE]] = 0.
        if count>1:
            fast = mr._patch(m,mr._grow(m,(np.linalg.norm(m.centroid,axis=1)<2.) | (limits<count*h)))

        def clocks(grid,state,gamma,*,potential,w=None):
            if grid is m and w is None:
                return limits
            return .95*bound(grid,state,gamma,potential=potential,w=w)

        def slow(grid,gas,gamma):
            w,v,c = motion(grid,gas,gamma)
            if grid is m:
                w += .5*cap*accel
            return w,v,c

        def take(grid,state,dt,region):
            gas = cyl.primitive(grid,state,gamma)
            w,v,c = motion(grid,gas,gamma)
            active = slice(None) if region.active is None else region.active
            if isinstance(region,mr.Fine):
                w[active] += .5*dt*accel[fast]
                w[~active] = region.drift
            elif isinstance(region,mr.Coarse):
                w = region.drift
            else:
                w += .5*dt*accel
            safe = bound(grid,state,gamma,potential=zero,w=w)[active].min()
            if dt>safe*(1.+1.e-12):
                raise FloatingPointError("Predicted drift CFL")
            with patch.object(cyl,"_motion",lambda *args:(w,v,c)):
                return advance(grid,state,dt,region)

        with patch.object(cyl,"_motion",slow), patch.object(rz_flux,"local_timestep",clocks):
            result = base_cycle(m,U,limit,count,native,boundary,take)
        if method=="history":
            result[0].velocity_history = w0,result[2]
        return result

    with patch.object(mr,"cycle",cycle):
        summary = run(case,n,mode,output,ROOT/"new/output/cylindrical/sphere_8192.npz")
    print(method,case,n,mode,"extra cell predictions",probes,"history resets",resets,
          "rejections",summary["reasons"],flush=True)
    return dict(summary,probes=probes,resets=resets)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method",choices=["linear","midpoint","history"])
    parser.add_argument("n",nargs="+",type=int)
    parser.add_argument("--cases",nargs="+",default=["blast","adaptive","sod","pulse","contact"])
    args = parser.parse_args()
    for n in args.n:
        for case in args.cases:
            for mode in ("global","five"):
                experiment(args.method,case,n,mode)
