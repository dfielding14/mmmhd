"""Set the physical adaptation schedule before advancing either solution.

Use 5N/8 equally spaced intervals, and repeat after moving each event by
half an interval. Neither clock supplies the other's synchronization times.
"""
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from compare import differences,projected,write
from movingmesh import cylindrical as cyl, multirate as mr
from split_axis import adapt,covariance,out
from movingmesh.benchmarks.validate_fast_rz import END,RADIUS,initial,zero


def solve(n,mode,rule,phase):
    m,U,gamma = initial("adaptive",n,mode)
    x0,U0 = m.points.copy(),U.copy()
    initial_sum = U[:,[0,2,4]].sum(axis=0)
    count = 5*n//8
    end = END["adaptive"]
    events = (np.arange(1,count)-phase)*(end/count)
    transfer = np.zeros(3)
    clocks = np.zeros(6,int)
    t = worst = grouped = 0.
    updates = splits = merges = 0

    def boundary(mesh,q,wall):
        return np.broadcast_to([1.,0.,0.,0.,.1],(wall.sum(),5))

    def advance(mesh,state,dt,region):
        nonlocal updates
        new,V,b = cyl.step(mesh,state,dt,gamma,budget=True,boundary=boundary,potential=zero,_region=region)
        assert b["hlle_cells"]==0 and b["shared_heat"]==0.
        transfer[:] += [b["mass_out"],b["angular_out"],b["energy_out"]]
        updates += len(V) if region.active is None else region.active.sum()
        return new,V

    numpy = SimpleNamespace(**{**vars(np),"cov":lambda vt:covariance(vt.T,rule)})
    cap = 1 if mode=="global" else 5
    with patch.object(adapt,"np",numpy),patch.multiple(mr,potential=zero,cool=lambda m,U,dt,active:(U,0.)):
        for stop in np.r_[events,end]:
            while t<stop:
                m,U,dt,k = mr.cycle(m,U,stop-t,cap,True,boundary,advance)
                clocks[k] += 1
                if k>1:
                    grouped += dt
                t += dt
            assert t==stop
            if stop<end:
                score = np.where(np.linalg.norm(m.centroid,axis=1)<.7*RADIUS,
                                 m.cross_section/(RADIUS/n)**2,1.)
                m,U,ns,nm = cyl.adapt(m,U,lambda state:score,1.,remap_order=2)
                splits += ns
                merges += nm
            delta = U[:,[0,2,4]].sum(axis=0)+transfer-initial_sum
            worst = max(worst,np.max(abs(delta)/np.maximum(1.,abs(initial_sum))))
    assert worst<1.e-11 and (cap==1 or grouped>.5*t)
    folder = out/"schedule"/f"{rule}_{phase:g}"
    folder.mkdir(exist_ok=True,parents=True)
    path = folder/f"adaptive_{n}_{mode}.npz"
    q = cyl.primitive(m,U,gamma)
    np.savez_compressed(path,initial_sites=x0,initial_U=U0,points=m.points,U=U,volume=m.volume,q=q,
                        transfer=transfer,clocks=clocks,events=events)
    err = projected(path,folder.relative_to(out.parent))["L1_8192"]
    stats = dict(steps=clocks@np.arange(6),updates=updates,grouped=grouped/t,splits=splits,
                 merges=merges,budget=worst,error=err)
    print(n,phase,rule,mode,stats,flush=True)
    return path,stats


if __name__=="__main__":
    phase = float(sys.argv[1])
    assert phase in (0.,.5)
    for n in map(int,sys.argv[2:]):
        rows = []
        for rule in ("vertices","area","perimeter"):
            left,g = solve(n,"global",rule,phase)
            right,h = solve(n,"five",rule,phase)
            diff = differences(left,right)
            record = dict(n=n,phase=phase,rule=rule,events=5*n//8-1,**diff)
            for mode,stats in (("global",g),("five",h)):
                record.update({mode+"_"+k:v for k,v in stats.items()})
            print(n,phase,rule,"density",diff["density"],"velocity",diff["velocity"],flush=True)
            rows.append(record)
            write(out/"schedule"/f"summary_{n}_{phase:g}.csv",rows)
