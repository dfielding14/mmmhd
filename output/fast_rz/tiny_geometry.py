from pathlib import Path
import numpy as np
from movingmesh.cylmesh import Mesh
from scipy.spatial import cKDTree
from decimal import Decimal,localcontext

for label in ['return64','mix0625','heat_only']:
    z = np.load(next(Path('output/subsonic',label).rglob('initial.npz')))
    x=z['points']
    a=Mesh.sphere(x,100.)
    b=Mesh.sphere(x,100.,incremental=True)
    an = set(zip(a.i[a.inside],a.j[a.inside]))
    bn = set(zip(b.i[b.inside],b.j[b.inside]))
    delta=bn-an
    extra=np.array([k for k,(i,j) in enumerate(zip(b.i,b.j)) if (i,j) in delta],int)
    near = cKDTree(x).query(b.mid[extra],4)[1]
    margins=[]
    for f,ids in zip(extra,near):
        i,j=b.i[f],b.j[f]
        assert set((i,j)) == set(ids[:2])
        with localcontext() as ctx:
            ctx.prec=60
            p=tuple(map(Decimal,b.mid[f]))
            def distance2(q):
                return sum((Decimal(v)-u)**2 for v,u in zip(q,p))
            old = [distance2(x[k]) for k in (i,j)]
            margins.append(float((min(distance2(x[k]) for k in ids[2:])-max(old))/max(old)))
    print(label, len(x),'extra',len(bn-an),'missing',len(an-bn),'lengths',b.length[extra].min(initial=np.inf),b.length[extra].max(initial=0.),'min margin',min(margins, default=0.),'max rel ∆V',np.max(abs(b.volume/a.volume-1)),flush=True)
