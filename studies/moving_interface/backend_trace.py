"""Locate backend differences before and after every remap in the symmetric blast."""
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

from movingmesh.problems import rotating_flow as driver
from backends import out,reference
from compare import HERE, differences, write
from movingmesh import cylindrical as cyl, multirate as mr
from movingmesh.benchmarks.validate_fast_rz import run

dest = out/"trace"
dest.mkdir(parents=True, exist_ok=True)
interval,adapt,rhs = driver.interval,cyl.adapt,mr.Region.rhs


def trial(clock,backend):
    """Also compare each derivative on the very same state and geometry."""
    steps = 0
    elapsed = 0.
    states,rates = {},[]
    mode = ({"global":"jax","five":"jax-five"}[clock] if backend=="jax" else clock)
    folder = dest/backend
    folder.mkdir(parents=True, exist_ok=True)

    def stage(region,m,U,q,speed,boundary,troubled):
        values = rhs(region,m,U,q,speed,boundary,troubled)
        if backend=="compiled":
            with patch.object(region,"native",False):
                other = rhs(region,m,U,q,speed,boundary,troubled)
            delta = abs(values[0]-other[0])
            rates.append(dict(mode=clock,start=steps,stage=len(rates),kind=type(region).__name__,
                              absolute=delta.max(),relative=delta.sum()/abs(values[0]).sum()))
        return values

    def evolve(flow,m,U,limit,step,counters,solver,subcycles,formed=None):
        nonlocal steps,elapsed
        # The hybrid differs from the compiled run only in the first interval.
        if backend=="first" and step==0:
            solver = "fast-jax"
        result = interval(flow,m,U,limit,step,counters,solver,subcycles,formed)
        steps = step+result[3]
        elapsed += result[2]
        states[steps,"advance"] = (elapsed,result[0].points,result[1],0,0)
        return result

    def remap(m,U,*args,**kwargs):
        new,V,ns,nm = adapt(m,U,*args,**kwargs)
        states[steps,"remap"] = (elapsed,new.points,V,ns,nm)
        return new,V,ns,nm

    with patch.object(mr.Region,"rhs",stage), patch.object(driver,"interval",evolve), \
            patch.object(cyl,"adapt",remap):
        run("adaptive",32,mode,folder,reference)
    path = folder/f"adaptive_32_{mode}.npz"
    if backend!="first":
        source = HERE/"rz" if backend=="compiled" else out
        with np.load(path) as a, np.load(source/path.name) as b:
            for key in ("U","points","clocks","transfer"):
                np.testing.assert_array_equal(a[key],b[key])
    if rates:
        write(dest/f"rates_{clock}.csv",rates)
        print(clock,len(rates),"stage maximum L1",max(r["relative"] for r in rates),flush=True)
    return path,states


def trace(clock):
    target,base = trial(clock,"compiled")
    rows,summary=[],[]
    for backend in ("jax","first"):
        path,states = trial(clock,backend)
        assert base.keys()==states.keys()
        for step,phase in base:
            t,x,U,ns,nm = base[step,phase]
            s,y,V,ms,mm = states[step,phase]
            distance,index = cKDTree(y).query(x)
            inverse = cKDTree(x).query(y)[0].max()
            paired = len(x)==len(y)==len(np.unique(index))
            mass = abs(U[:,0]-V[index,0]).sum()/U[:,0].sum() if paired else np.nan
            rows.append(dict(mode=clock,backend=backend,step=step,phase=phase,t=t,time_gap=abs(t-s),
                             splits=ns,other_splits=ms,merges=nm,other_merges=mm,paired=paired,
                             separation=max(inverse,distance.max()),mass=mass))
        delta = differences(target,path)
        summary.append(dict(mode=clock,other=backend,**delta))
        print(clock,backend,delta,flush=True)
    write(dest/f"states_{clock}.csv",rows)
    return summary


if __name__=="__main__":
    summary = trace("global")+trace("five")
    write(dest/"summary.csv",summary)
