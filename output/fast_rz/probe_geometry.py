import numpy as np
from time import perf_counter
from pathlib import Path
from movingmesh.cylmesh import Mesh
from movingmesh import cylindrical as cyl
from movingmesh.cgm import GAMMA, potential

def compare(x, radius, u=None):
    start=perf_counter()
    old=Mesh.sphere(x, radius)
    orig=perf_counter()-start
    start=perf_counter()
    m=Mesh.sphere(x,radius,incremental=True)
    cold=perf_counter()-start
    m2=m.rebuild(x)
    start=perf_counter()
    for k in range(5): m2=m.rebuild(x)
    warm=(perf_counter()-start)/5
    print(f'N {len(x):6d} reference {orig*1e3:.3f} ms cold {cold*1e3:.3f} ms warm {warm*1e3:.3f} ms reuse {m2.reused_cells}/{len(x)} faces {len(old.i)} {len(m.i)} fallback {m.geometry_fallback} {m2.geometry_fallback} ∆volume {abs(m.volume/old.volume-1).max():.2g} center {np.max(np.linalg.norm(m.center-old.center,axis=1)/old.h):.2g} exactly same {np.array_equal(m.volume,m2.volume)}',flush=True)
    if u is None:return
    q=cyl.primitive(m,u,GAMMA)
    w=cyl._motion(m,q,GAMMA)[0]
    dt=cyl.timestep(m,u,GAMMA,potential=potential)
    x2=x+dt*w
    start=perf_counter()
    new=m.rebuild(x2)
    elapsed=perf_counter()-start
    y=Mesh.sphere(x2,radius)
    z=Mesh.sphere(x2,radius,incremental=True)
    print(f' motion {elapsed*1e3:.3f} ms reuse {new.reused_cells}/{len(x)} fallback {new.geometry_fallback} ∆V {abs(new.volume/y.volume-1).max():.2g} exact restart {np.array_equal(z.volume,new.volume)} rel {np.max(abs(z.volume/new.volume-1)):.2g}',flush=True)
    ids=np.linalg.norm(x,axis=1)<2
    for _ in range(3):
        k=ids[m.i]|ids[m.j]
        ids[m.i[k]]=ids[m.j[k]]=True
    ids=np.flatnonzero(ids)
    start=perf_counter()
    sub=m.rebuild(x[ids],old_index=ids)
    elapsed=perf_counter()-start
    xcompact=1.01*max(np.linalg.norm(x[ids],axis=1))
    start=perf_counter()
    tighter=Mesh.sphere(x[ids],xcompact,incremental=True)
    cold=perf_counter()-start
    start=perf_counter()
    tighter2=tighter.rebuild(x2[ids])
    warm=perf_counter()-start
    print(f' patch {len(ids)} same radius {elapsed*1e3:.3f} ms reuse {sub.reused_cells}, radius {xcompact:.3g} cold {cold*1e3:.3f} ms warm {warm*1e3:.3f} ms, fallback {sub.geometry_fallback} {tighter.geometry_fallback} {tighter2.geometry_fallback}',flush=True)

for case in ['mix0625','heat_only']:
    path=next(Path('output/subsonic',case).rglob('half_orbit_24.npz'))
    with np.load(path) as z:
        compare(z['points'],100.,z['U'])
        with np.load(path.with_name('initial.npz')) as init:
            compare(init['points'],100.)
R,z=np.meshgrid(np.arange(1,8)*.1,np.arange(-3,4)*.1)
compare(np.column_stack((R.ravel(),z.ravel())), 1.)
