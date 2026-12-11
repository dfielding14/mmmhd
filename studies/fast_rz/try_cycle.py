from pathlib import Path
from time import perf_counter
import numpy as np
from movingmesh import multirate as mr
from movingmesh.cgm import Flow, GAMMA, totals
from movingmesh.cylmesh import Mesh
from movingmesh.problems.rotating_flow import advance, refine
from collections import defaultdict
import sys
flow=Flow(.1)
def probe(name, state, count, loops,native):
    folder=next(Path('output/subsonic',name).glob('n*/rs0.1'))
    with np.load(folder/(state+'.npz')) as z:
        mesh=Mesh.sphere(z['points'],float(z['outer']),int(z['segments']),incremental=True)
        U=z['U']; n=int(z['resolution']); beta=float(z['thermal_weight'])
    first=totals(mesh,U)
    t=steps=work=0
    outward=np.zeros(3); counters=defaultdict(float)
    def run(m,u,h,reg):
        nonlocal work
        new,v,b,s,l,_,_=advance(flow,m,u,h,counters,region=reg)
        outward[:] += b+s+[0.,0.,l]
        work+=len(v) if reg.active is None else reg.active.sum()
        return new,v
    tic=perf_counter()
    for i in range(loops):
        mesh,U,dt,ns=mr.cycle(mesh,U,1.,min(count,5-steps%5),native,flow.reservoir,run)
        t+=dt; steps+=ns
        if steps%5==0:mesh,U,*_=refine(flow,mesh,U,n,12*n,counters,beta)
        if i<2 or i==loops-1:
            error=totals(mesh,U)-first+outward
            print(name,state,'n',n,'sub',count,'steps',steps,'t',round(t,6),'ms/fine',round(1.e3*(perf_counter()-tic)/steps,2),'real work',work,'totals',error,'max frac',abs(error/first).max(),'recovery',round(counters["shared_heat"],7))
for key in (sys.argv[1:] or ['returnmix:half_orbit_64:5:2:1']):
    name,state,c,l,nat=key.split(':')
    probe(name,state,int(c),int(l),int(nat))
