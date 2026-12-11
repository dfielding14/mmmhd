"""Locate the HLLE fallback cells in the rotating atmosphere and verify the traced states."""
import csv
from unittest.mock import patch

import numpy as np
import rotation
from movingmesh import multirate as mr
from movingmesh.cylmesh import SPHERE

out = rotation.OUT/"trace"
out.mkdir(parents=True, exist_ok=True)
rhs = mr.Region.rhs
table = []


def locate(m, U, dt, gamma, **kwargs):
    region = kwargs["_region"]
    flagged = np.zeros(len(U),bool)

    def record(mesh,state,q,speed,boundary,troubled):
        flagged[:] |= troubled
        return rhs(region,mesh,state,q,speed,boundary,troubled)

    with patch.object(region,"rhs",record):
        new, V, diag = original(m,U,dt,gamma,**kwargs)
    assert diag["hlle_cells"] == flagged.sum()
    if flagged.any():
        wall = np.zeros(len(U),bool)
        wall[m.i[m.kind==SPHERE]] = True
        cut = np.zeros(len(U),bool)
        if region.active is not None:
            shared = region.active[m.i]!=region.active[m.j]
            cut[m.i[shared]] = cut[m.j[shared]] = True
        for i in np.flatnonzero(flagged):
            R,z = m.centroid[i]
            table.append(dict(n=n,mode=mode,R=R,z=z,r=np.hypot(R,z),wall=int(wall[i]),cut=int(cut[i]),
                              rho=U[i,0]/m.volume[i],vz=U[i,3]/U[i,0]))
    return new,V,diag


if __name__ == "__main__":
    original = rotation.cyl.step
    with patch.object(rotation,"OUT",out), patch.object(rotation.cyl,"step",locate):
        for n in (16,32,64,128):
            for ratio,mode in ((1,"global"),(5,"five")):
                rotation.run(n,ratio)
                path = f"equilibrium_{n}_{mode}.npz"
                with np.load(out/path) as a, np.load(out.parent/path) as b:
                    for key in ("points","U"):
                        np.testing.assert_array_equal(a[key],b[key])
                subset = [r for r in table if r["mode"]==mode and r["n"]==n]
                print(n,mode,len(subset),"min r",min(r["r"] for r in subset),
                      "wall",sum(r["wall"] for r in subset),"cut",sum(r["cut"] for r in subset),flush=True)
    with (out/"locations.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=table[0])
        writer.writeheader()
        writer.writerows(table)
