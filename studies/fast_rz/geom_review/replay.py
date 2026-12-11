"""Reproduce just the logged subsonic intervals and preserve failed geometry calls."""
from pathlib import Path
import csv
import json
import traceback
from time import perf_counter
import numpy as np
from movingmesh import _voronoi, cylindrical as cyl
from movingmesh.cgm import Flow, GAMMA, totals
from movingmesh.problems.rotating_flow import saved_mesh, interval, refine
base=Path("output/fast_rz/geom_review").resolve()
base.mkdir(parents=True, exist_ok=True)
flow=Flow(.1)
raw=_voronoi.build
events=[]
def record(*args):
    global calls
    calls+=1
    try:
        return raw(*args)
    except RuntimeError as e:
        tag=f'{name}_{idx}_{len(events)}'
        p,arc,offsets,neighbors,old_index,site_order=args
        rec=dict(case=name,checkpoint=idx,interval_start_step=step,start_time=t,stage=stage,
                 call=calls,cells=len(p),global_cells=len(U),error=str(e),tag=tag,
                 trace=[f'{Path(k.filename).name}:{k.lineno}:{k.name}' for k in traceback.extract_stack()[-11:-1]])
        print('FALLBACK',rec,flush=True)
        np.savez(base/(tag+'.npz'),points=p,arc=arc,offsets=offsets,neighbors=neighbors,old_index=old_index,site_order=site_order)
        events.append(rec)
        (base/'events.json').write_text(json.dumps(events,indent=2))
        raise
_voronoi.build=record
for name,idx,end in [('mass128',5,352),('mix128',4,288),('mix128',10,656)]:
    start=idx*64
    folder=base.parent/f'cpu5_{name}'/'n128_cap1536'
    runs=folder/'rs0.1'
    with (runs/'history.csv').open() as f: hist=list(csv.DictReader(f))
    with np.load(runs/f'half_orbit_{idx}.npz') as z:
        assert str(z['solver'])=='fast' and int(z['subcycles'])==5
        U=z['U']; t=float(z['time']); beta=float(z['thermal_weight']); radius=float(z['thermal_radius'])
        calls=0; step=int(hist[start]['step']); stage='load'
        m=saved_mesh(z)
        np.testing.assert_array_equal(m.volume,z['volume'])
    counters={k:type(v)(hist[start][k]) for k,v in dict(shared_heat=0.,predictor_heat=0.,hlle_cells=0,remap=0.,deferred=0,extended_heat=0.,predictor_extended_heat=0.,syncs=0,subcycled_steps=0).items()}
    before=len(events); ncycles=0; retries=0; tick=perf_counter()
    for s in range(start+1,end+1):
        while step<int(hist[s]['step']):
            stage='interval'
            m,U,dt,ns,work,rejected,*_=interval(flow,m,U,100.,step,counters,'fast',5)
            ncycles+=1;retries+=rejected;step+=ns;t+=dt
            if step%5==0:
                stage='adapt'
                m,U,*_=refine(flow,m,U,128,1536,counters,beta,radius)
        with np.load(folder/'movies'/'frames'/'rs0.1'/f'{s:04d}.npz') as z:
            assert t==float(z['time']) and step==int(z['step']), (t,z['time'],step,z['step'])
            np.testing.assert_array_equal(m.points,z['points'])
            np.testing.assert_array_equal(m.centroid,z['centroid'])
            np.testing.assert_array_equal(cyl.primitive(m,U,GAMMA),z['q'])
        if s%16==0:
            print('MATCH',name,'sample',s,'step',step,'time',t,'calls',calls,'fallbacks',len(events)-before,'wall',perf_counter()-tick,flush=True)
    print('SUMMARY',name,idx,start,end,'cycles',ncycles,'rejected',retries,'calls incl load',calls,
          'fallbacks',len(events)-before,'all saved frame coordinates, centers and primitives bit identical',flush=True)
