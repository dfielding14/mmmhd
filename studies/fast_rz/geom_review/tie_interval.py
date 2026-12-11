"""Single-interval sensitivity. Use prior movie primitives twice and checkpoint U once."""
import csv,json
from pathlib import Path
import numpy as np
from movingmesh import _voronoi,cylindrical as cyl
from movingmesh.cgm import Flow,GAMMA,totals
import sys
from movingmesh.problems.rotating_flow import refine,interval
root=Path("output/fast_rz/geom_review").resolve()
sys.path.insert(0, str(root))
import _guardprobe as probe
raw=_voronoi.build
flow=Flow(.1)
def testbuild(*args):
    try:return raw(*args)
    except RuntimeError:
        if not seen:
            delta=np.abs(args[0]-target)
            print('first fallback position differences',np.max(delta),'exact fraction',np.mean(delta==0.),flush=True)
            assert np.max(delta)<1.e-11
        seen.append(len(args[0]))
        if choice==128:raise
        probe.set_multiplier(choice)
        return probe.build(*args)
def compare(a,b):
    ma,ua=a;mb,ub=b
    print("max change in position over h",np.max(np.linalg.norm(ma.points-mb.points,axis=1)/ma.h))
    if np.max(np.linalg.norm(ma.points-mb.points,axis=1)/ma.h)>1.e-6:return
    qa=cyl.primitive(ma,ua,GAMMA); qb=cyl.primitive(mb,ub,GAMMA)
    delta=np.abs(qa-qb)
    delta[:,[0,4]]/=qa[:,[0,4]]
    delta[:,1:4]/=np.sqrt(GAMMA*qa[:,4]/qa[:,0])[:,None]
    mass_err=np.abs(ub[:,0]-ua[:,0])
    print('d_rho_rel,d_velocity_over_cs,d_p_rel',delta.max(axis=0),'max local mass rel',np.max(mass_err/ua[:,0]),'L1_mass_rel',np.sum(mass_err)/ua[:,0].sum(),'max cell R',ma.radius[np.argmax(delta.max(axis=1))])
events=json.loads((root/'events.json').read_text())
for event,sample in zip((e for e in events if e['stage']=='interval'),(336,285,653)):
    name=event['case'];beta=.0625 if name=='mix128' else 0.
    folder=root.parent/f'cpu5_{name}'/'n128_cap1536'
    with np.load(root/(event['tag']+'.npz')) as z:target=z['points']
    _voronoi.build=raw
    if sample==653:
        with np.load(folder/"rs0.1"/"half_orbit_10.npz") as z:
            m=cyl.Mesh.sphere(z["points"],100.,incremental=True)
            u=z["U"];step=17520;t=float(z["time"])
    else:
        with np.load(folder/'movies'/'frames'/'rs0.1'/f'{sample:04d}.npz') as z:
            step=int(z['step']);t=float(z['time']);m=cyl.Mesh.sphere(z['points'],100.,incremental=True)
            u=cyl.conserved(m,z['q'],GAMMA)
    counters=dict(shared_heat=0.,predictor_heat=0.,hlle_cells=0,remap=0.,deferred=0,extended_heat=0.,predictor_extended_heat=0.,syncs=0,subcycled_steps=0)
    while step<event['interval_start_step']:
        m,u,dt,ns,*_=interval(flow,m,u,100.,step,counters,'fast',5)
        step+=ns;t+=dt
        if step%5==0: m,u,*_=refine(flow,m,u,128,1536,counters,beta)
    print('event',name,'step',step,'dtstart error',t-event['start_time'],flush=True)
    assert step==event['interval_start_step']
    _voronoi.build=testbuild
    pairs=[]
    for choice in (128,127.9,128.1):
        seen=[]
        c=counters.copy()
        a,b,dt,ns,*_=interval(flow,m,u,100.,step,c,'fast',5)
        assert seen and ns==5
        x,y,split,merge=refine(flow,a,b,128,1536,c,beta)
        print('choice',choice,'native exceptions',seen,'split merge counts',split,merge)
        pairs.append(((a,b),(x,y)))
    for i,j in [(1,2),(0,1),(0,2)]:
        print('compare',i,j)
        compare(pairs[i][0],pairs[j][0])
        compare(pairs[i][1],pairs[j][1])
