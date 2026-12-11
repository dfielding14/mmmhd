from movingmesh.cylmesh import Mesh
from scipy.spatial import cKDTree
import numpy as np
import warnings
from collections import Counter
warnings.simplefilter('ignore',RuntimeWarning)
count=Counter()
for n in range(4,601):
    x=np.linspace(-1.55,1.55,n)
    pts=np.column_stack((np.cos(x),np.sin(x)))*.8
    try:
        m=Mesh.sphere(pts,1.,128,incremental=True)
        if m.geometry_fallback:
            count['qhull']+=1
            continue
        count['ok']+=1
        p=m.polygon_vertices
        k=np.repeat(np.arange(len(m.points)),np.diff(m.polygon_offsets))
        d=np.linalg.norm(p-m.points[k],axis=1)
        nearest=cKDTree(m.points).query(p)[0]
        if np.max((d-nearest)/(d+np.linalg.norm(p,axis=1)))>1e-11:
            count['bad']+=1
    except Exception as e:
        count['error: '+str(e)[:40]]+=1
print(count)
