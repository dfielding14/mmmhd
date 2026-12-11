from pathlib import Path
from time import perf_counter
import warnings
warnings.simplefilter('error',RuntimeWarning)
import numpy as np
from movingmesh.cylmesh import Mesh
from scipy.spatial import cKDTree

def check(m):
    p=m.polygon_vertices
    k=np.repeat(np.arange(len(m.points)),np.diff(m.polygon_offsets))
    d=np.linalg.norm(p-m.points[k],axis=1)
    nearest=cKDTree(m.points).query(p)[0]
    assert np.max((d-nearest)/(d+np.linalg.norm(p,axis=1)))<1e-12, np.max((d-nearest)/(d+np.linalg.norm(p,axis=1)))
    assert np.min(p[:,0])>=0
    assert abs(m.volume.sum()/m.box_volume-1)<2e-14

def random_xy(rng,n):
    r=rng.uniform(.0001,.96,n)
    t=rng.uniform(-1.57,1.57,n)
    return np.column_stack((r*np.cos(t),r*np.sin(t)))

rng=np.random.default_rng(57)
for it in range(200):
    n=rng.integers(1,1000)
    x=random_xy(rng,n)
    seg=int(rng.choice([8,16,32,64,128,256]))
    m=Mesh.sphere(x,1.,seg,incremental=True)
    check(m)
    for k in range(4):
        x2=x.copy()
        a=rng.choice(n,rng.integers(1,n+1),replace=False)
        x2[a]=random_xy(rng,len(a))
        m=m.rebuild(x2)
        check(m)
        if k%2==1:
            y=Mesh.sphere(x2,1.,seg,incremental=True)
            assert np.array_equal(y.volume,m.volume),np.max(abs(y.volume/m.volume-1))
    if it%40==0:print('random tests',it,flush=True)
for n in range(1,101):
    x=np.arange(1,n+1)/(n+1)
    cases=[np.column_stack((x,x*0)),np.column_stack((x*0+.5,x-.5)),np.column_stack((x*.5,x-.5))]
    for case in cases:
        m=Mesh.sphere(case,1.,128,incremental=True)
        check(m)
print("200 randomized layouts, 800 large displacements and 300 collinear layouts passed")
