from pathlib import Path
import numpy as np
from movingmesh import cylindrical as cyl, multirate as mr, rz_flux
from movingmesh.cgm import Flow, GAMMA,potential
from movingmesh.problems.rotating_flow import advance
flow=Flow(.1)
def evaluate(m,U,limit,count,native):
    clocks=[]
    def take(grid,state,h,region):
        constrained=region.fixed
        if constrained is not None:
            dt=mr._limits(grid,state,constrained)[region.active].min()
        else:
            dt=rz_flux.local_timestep(grid,state,GAMMA,potential=potential).min()
        clocks.append([h,dt, h/dt])
        return advance(flow,grid,state,h,region=region)[:2]
    n,V,elapsed,steps=mr.cycle(m,U,limit,count,native,flow.reservoir,take)
    assert elapsed<=limit and steps<=count
    print(len(U),count,'requested',limit,'actual',elapsed,steps,'CFLmax',np.array(clocks)[:,2].max(),'steps',np.array(clocks)[:,0],flush=True)
    return n,V
with np.load(next(Path('output/subsonic','return64').glob('n*/rs0.1/final.npz'))) as z:
    m=cyl.Mesh.sphere(z['points'],float(z['outer']),int(z['segments']),incremental=True)
    U=z['U']
dt=rz_flux.local_timestep(m,U,GAMMA,potential=potential).min()
for mult in [.9,1.,1.0000000000000002,1.1,1.5,2.,2.5,3.,4.,5.,20.]:
    n,V=evaluate(m,U,dt*mult,5,True)
j,W=evaluate(m,U,dt*20,5,False)
print('CPU/JAX max diff',abs(j.points-n.points).max(),abs(V-W).max(),'L1 fraction',abs(V-W).sum()/abs(W).sum())
