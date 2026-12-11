"""Replay only the remesh actions on the opposite clock, at prescribed physical times.

Copy the IDs removed and the new positions. All other sites and all gas
integrals evolve independently. Each remap integrates the recipient's gas.
"""
import sys
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

import axis_schedule as schedule
from compare import differences,write
from movingmesh import cylindrical as cyl
from movingmesh.local_remap import remesh

root = schedule.out/"actions"
original = cyl.adapt


def test(n,phase,source):
    recipient = "global" if source=="five" else "five"
    records = []
    displacement = 0.
    index = 0

    def record(m,U,*args,**kw):
        new,V,ns,nm = original(m,U,*args,**kw)
        count = len(V)-2*ns-nm
        inserted = new.points[count:]
        keep = cKDTree(m.points).query(new.points[:count])[1]
        np.testing.assert_array_equal(m.points[keep],new.points[:count])
        removed = np.setdiff1d(np.arange(len(U)),keep)
        assert len(removed)==ns+2*nm
        if ns+nm:
            check,W = remesh(m,U,removed,inserted,2,None)
            np.testing.assert_array_equal(check.points,new.points)
            np.testing.assert_array_equal(W,V)
        records.append((m.points,m.h,removed,inserted,ns,nm))
        return new,V,ns,nm

    def replay(m,U,*args,**kw):
        nonlocal displacement,index
        x,h,removed,inserted,ns,nm = records[index]
        displacement = max(displacement,np.max(np.linalg.norm(m.points-x,axis=1)/h))
        index += 1
        if ns+nm==0:
            return m,U,0,0
        new,V = remesh(m,U,removed,inserted,2,None)
        cyl.primitive(new,V,5./3.)
        return new,V,ns,nm

    replay_dir = root/source
    folder = schedule.out/"schedule"/f"vertices_{phase:g}"
    with patch.object(schedule,"out",replay_dir),patch.object(cyl,"adapt",record):
        base,base_stats = schedule.solve(n,source,"vertices",phase)
    with np.load(base) as a,np.load(folder/base.name) as b:
        for k in ("points","U","events","clocks"):
            np.testing.assert_array_equal(a[k],b[k])
    with patch.object(schedule,"out",replay_dir),patch.object(cyl,"adapt",replay):
        other,stats = schedule.solve(n,recipient,"vertices",phase)
    assert index==len(records)==5*n//8-1
    assert all(stats[k]==base_stats[k] for k in ("splits","merges"))
    before = differences(folder/f"adaptive_{n}_global.npz",folder/f"adaptive_{n}_five.npz")
    after = differences(base,other) if source=="global" else differences(other,base)
    result = dict(n=n,phase=phase,source=source,events=index,max_shift_in_h=displacement,
                  source_error=base_stats["error"],replay_error=stats["error"],budget=stats["budget"],
                  **{"before_"+k:v for k,v in before.items()},**{"after_"+k:v for k,v in after.items()})
    print(result,flush=True)
    return result


if __name__=="__main__":
    for phase in map(float,sys.argv[1:]):
        rows=[]
        for n in (32,64,128):
            for source in ("global","five"):
                rows.append(test(n,phase,source))
                write(root/f"summary_{phase:g}.csv",rows)
