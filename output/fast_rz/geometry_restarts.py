from pathlib import Path
import warnings
from time import perf_counter
from collections import Counter
import numpy as np
from movingmesh.cylmesh import Mesh
from movingmesh import cylindrical as cyl
from movingmesh.cgm import GAMMA,potential
warnings.simplefilter('error',RuntimeWarning)
tic=perf_counter();counts=Counter()
for case in ['returnmix','return128','return64','heat_only','mass_six']:
    folder=next(Path('output/subsonic', case).glob('n*/rs0.1'))
    for p in [folder/'initial.npz',*sorted(folder.glob('half_orbit*.npz')),folder/'final.npz']:
        with np.load(p) as z:
            x=z['points'];u=z['U']
        try:
            m=Mesh.sphere(x,100.,incremental=True)
            dt=cyl.timestep(m,u,GAMMA,potential=potential)
            w=cyl._motion(m,cyl.primitive(m,u,GAMMA),GAMMA)[0]
            new=m.rebuild(x+dt*w)
            cold=Mesh.sphere(new.points,100.,incremental=True)
            if not np.array_equal(new.volume,cold.volume) or not np.array_equal(new.polygon_vertices,cold.polygon_vertices):
                counts['mismatch']+=1
                print(case,p.name,'mismatch',np.max(abs(new.volume/cold.volume-1)),flush=True)
            else:
                counts['ok']+=1
        except Exception as e:
            counts['error']+=1
            print(case,p.name,type(e).__name__,str(e)[:160],flush=True)
print('elapsed',perf_counter()-tic,'results',counts)
