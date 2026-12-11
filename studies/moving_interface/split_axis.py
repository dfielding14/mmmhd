"""Does the shape tensor used to orient a split respond continuously to a disappearing edge?"""
from importlib import import_module
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

from compare import HERE, differences, projected, write
from movingmesh.benchmarks.validate_fast_rz import ROOT, run
from movingmesh import cylindrical as cyl

adapt = import_module("movingmesh.adapt")
out = HERE/"axis"
reference = ROOT/"new/output/cylindrical/sphere_8192.npz"


def covariance(vertices,measure):
    """Exact covariance of uniform polygon area or perimeter, using edge integrals."""
    if measure=="vertices":
        return np.cov(vertices.T)
    a = vertices-vertices.mean(axis=0)
    b = np.roll(a,-1,axis=0)
    if measure=="area":
        w = abs(a[:,0]*b[:,1]-a[:,1]*b[:,0])
        divisor = 3.
    else:
        w = np.linalg.norm(a-b,axis=1)
        divisor = 2.
    w /= w.sum()
    c = w@(a+b)/divisor
    moment = sum((v.T*w)@v for v in (a,b,a+b))/(divisor*(divisor+1.))
    return moment-np.outer(c,c)


def pair(n,clock,measure,event=None):
    """Compare two flux backends. Change only the split directions on the requested sweeps."""
    label = measure if event is None else measure+str(event)
    folder = out/label
    folder.mkdir(exist_ok=True,parents=True)
    original = cyl.adapt
    records = []
    shapes = []
    paths=[]
    for mode in (clock,"jax" if clock=="global" else "jax-five"):
        parents = []
        sweeps = 0
        changed = 0
        def remap(m,U,*args,**kwargs):
            nonlocal sweeps
            sweeps += 1
            use = event is None or 5*sweeps==event
            def tensor(vt):
                nonlocal changed
                if measure=="one":
                    # A diagnostic intervention only on the parent identified by the trace.
                    section = slice(*m.polygon_offsets[208:210])
                    if not np.array_equal(vt.T,m.polygon_vertices[section]):
                        return np.cov(vt)
                    changed += 1
                    return covariance(vt.T,"area")
                return covariance(vt.T,measure)
            numpy = SimpleNamespace(**{**vars(np),"cov":tensor})
            with patch.object(adapt,"np",numpy if use else np):
                new,V,ns,nm = original(m,U,*args,**kwargs)
            if 5*sweeps==55 and n==32:
                begin = len(V)-2*ns-nm
                pairs = new.points[begin:begin+2*ns].reshape(-1,2,2)
                for a,b in pairs:
                    parent = np.linalg.norm(m.center-.5*(a+b),axis=1).argmin()
                    xy = m.polygon_vertices[slice(*m.polygon_offsets[parent:parent+2])]
                    if parent==208 and label=="vertices":
                        np.savetxt(folder/f"{mode}_208.csv",xy,delimiter=",",comments="",header="R,z")
                        row = dict(clock=clock,mode=mode,step=55,parent=parent,vertex_count=len(xy),
                                   min_edge=min(np.linalg.norm(xy-np.roll(xy,1,axis=0),axis=1)))
                        for rule in ("vertices","area","perimeter"):
                            vals,axes = np.linalg.eigh(covariance(xy,rule))
                            row[rule] = np.rad2deg(np.arctan2(*axes[::-1,-1]))%180
                        shapes.append(row)
                parents.append(new.points)
            return new,V,ns,nm
        with patch.object(cyl,"adapt",remap):
            result = run("adaptive",n,mode,folder,reference)
        if measure=="one":
            assert changed==1
        path = folder/f"adaptive_{n}_{mode}.npz"
        paths.append(path)
        if label=="vertices" and (n<=32 or not mode.startswith("jax")):
            source = HERE/("backends" if mode.startswith("jax") else "rz")
            with np.load(source/path.name) as a,np.load(path) as b:
                for k in ("U","points","clocks"):
                    np.testing.assert_array_equal(a[k],b[k])
        error = projected(path,"axis_"+label)["L1_8192"]
        records.append(dict(mode=mode,error=error,steps=result["steps"],splits=result["splits"],
                            merges=result["merges"],budget=result["budget"],retries=result["retries"]))
        if parents:
            if mode==clock:
                first = parents[0]
            else:
                last = parents[0]
    if shapes:
        write(folder/f"shapes_{clock}.csv",shapes)
    delta = differences(*paths)
    gap = max(cKDTree(x).query(y)[0].max() for x,y in ((first,last),(last,first))) if n==32 else np.nan
    row = dict(n=n,clock=clock,split=label,gap55=gap,**delta)
    for prefix,r in zip(("compiled","jax"),records):
        row.update({prefix+"_"+k:v for k,v in r.items()})
    print(clock,label,"gap at 55",gap,"density",delta["density"],"velocity",delta["velocity"],flush=True)
    return row


if __name__=="__main__":
    for n in (map(int,sys.argv[1:]) if sys.argv[1:] else [32]):
        rows=[]
        for clock in ("global","five"):
            for measure,event in (("vertices",None),("one",55),("area",55),("area",None),("perimeter",None)):
                if event is not None and n!=32:
                    continue
                rows.append(pair(n,clock,measure,event))
                write(out/f"summary_{n}.csv",rows)
