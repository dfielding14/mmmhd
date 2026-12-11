from pathlib import Path
import time
import numpy as np
from movingmesh.cylmesh import Mesh
from movingmesh.cgm import GAMMA, potential
from movingmesh import cylindrical as cyl

def bench(m, U, loops=50):
    w = cyl._motion(m,cyl.primitive(m,U,GAMMA),GAMMA)[0]
    dt = cyl.timestep(m,U,GAMMA,potential=potential)
    x = m.points + w*dt
    mask=np.linalg.norm(m.center,axis=1)<2.
    for _ in range(3):
        crossing=mask[m.i]|mask[m.j]
        mask[m.i[crossing]]=mask[m.j[crossing]]=True
    ids=np.flatnonzero(mask)
    sub=m.rebuild(m.points[ids], old_index=ids)
    xsub=x[ids]
    t=[]
    for _ in range(loops):
        tic=time.perf_counter_ns()
        full=m.rebuild(x)
        a=time.perf_counter_ns()
        partial=m.rebuild(m.points[ids],old_index=ids)
        b=time.perf_counter_ns()
        updated=sub.rebuild(xsub)
        end=time.perf_counter_ns()
        t.append([(a-tic)*1e-6,(b-a)*1e-6,(end-b)*1e-6])
    return [len(m.points),len(ids), *np.median(t,axis=0), *np.std(t,axis=0)]
for case in ['mix0625','heat_only']:
    with np.load(next(Path('output/subsonic',case).rglob('half_orbit_24.npz'))) as z:
        m=Mesh.sphere(z['points'],100.,128,incremental=True)
        print(' '.join(f'{q:.4f}' for q in bench(m,z['U'])),flush=True)
