"""Resolve the contested segments on the *input* double generators at 60 digits."""
from pathlib import Path
from decimal import Decimal as D, localcontext
import json, csv
import numpy as np
import sys
from movingmesh.cylmesh import Mesh
root=Path("output/fast_rz/geom_review").resolve()
sys.path.insert(0, str(root))
import _guardprobe as probe
def exact_face(sites,arc,i,j):
    # Parametrize the i-j bisector by its tangent. Every other site's
    # squared-distance condition is a linear bound on the one parameter.
    def pair(x): return D(float(x[0])),D(float(x[1]))
    def sub(a,b): return (a[0]-b[0],a[1]-b[1])
    def dot(a,b): return a[0]*b[0]+a[1]*b[1]
    with localcontext() as c:
        c.prec=60
        a,b=pair(sites[i]),pair(sites[j])
        d=sub(b,a)
        e=(-d[1],d[0])
        lo,hi=D('-inf'),D('inf')
        def cut(vector,rhs):
            nonlocal lo,hi
            value=rhs-dot(vector,d)
            slope=2*dot(vector,e)
            if slope>0: hi=min(hi,value/slope)
            elif slope<0: lo=max(lo,value/slope)
            else: assert value>=0
        for k,p in enumerate(sites):
            if k in (i,j):continue
            v=sub(pair(p),a)
            cut(v,dot(v,v))
        for p,q in zip(arc,np.roll(arc,-1,axis=0)):
            u,v=sub(pair(q),pair(p));n=(v,-u)
            cut(n,2*dot(n,sub(pair(p),a)))
        assert hi>lo
        return float((hi-lo)*dot(e,e).sqrt()),float((a[0]+b[0]+(hi+lo)*e[0])/2)
def face_pairs(g):
    k=g['inside'];return set(zip(g['i'][k],g['j'][k]))
rows=[]
for event in json.loads((root/'events.json').read_text()):
    with np.load(root/(event['tag']+'.npz')) as z:
        args=[z[k] for k in z.files]
    x,arc,*_=args
    probe.set_multiplier(128)
    try: probe.build(*args)
    except RuntimeError as err:
        i,j=map(int,str(err).split()[-2:])
        small=[r for r in probe.get_tiny() if set(r[:2])=={i,j}]
    else: raise ValueError('First reproduce the fallback')
    assert len(small)==2
    low,high=sorted(r[2] for r in small); tol=small[0][3]
    assert low<tol<high
    # Opposite roundoff decisions for only the contested diagonal.
    probe.set_multiplier(127.9)
    kept=probe.build(*args)
    probe.set_multiplier(128.1)
    lost=probe.build(*args)
    a,b=face_pairs(kept),face_pairs(lost)
    assert a-b=={tuple(sorted((i,j)))} and not b-a
    q=Mesh.sphere(x,arc[-1,1],len(arc)-1)
    exact,r=exact_face(x,arc,i,j)
    ids=[i,j]
    def vdiff(u,v):return np.max(np.abs(u/v-1))
    def cdiff(u,v):return np.linalg.norm(u-v,axis=1)/q.h
    f=(kept['i']==min(i,j))&(kept['j']==max(i,j))
    incident=(kept['i']==i)|(kept['j']==i)
    fraction=kept['area'][f].sum()/kept['area'][incident].sum()
    result=dict(tag=event['tag'],i=i,j=j,R=r,low=low,high=high,cutoff=tol,exact=exact,
                length_over_h=exact/min(q.h[ids]),face_fraction=fraction,
                tie_max_dV=vdiff(kept['volume'],lost['volume']),
                tie_max_dx=cdiff(kept['center'],lost['center']).max(),
                qhull_max_dV=vdiff(kept['volume'],q.volume),qhull_max_dx=cdiff(kept['center'],q.center).max(),
                qhull_pair_dV=vdiff(kept['volume'][ids],q.volume[ids]),
                qhull_extra_faces=len(kept['i'])-len(q.i),
                qhull_closure=abs(q.volume.sum()/q.box_volume-1))
    rows.append(result)
    print(result,flush=True)
with (root/'measurements.csv').open('w') as out:
    f=csv.DictWriter(out,fieldnames=rows[0]);f.writeheader();f.writerows(rows)
