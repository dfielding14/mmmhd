from pathlib import Path
from math import fsum
import numpy as np
from scipy.spatial import cKDTree
from movingmesh import cylindrical as cyl, multirate as mr, rz_flux
from movingmesh.cgm import Flow, GAMMA, potential
from movingmesh.problems.rotating_flow import advance

flow=Flow(.1)
original=mr.Region.rhs

def measure(m,U):
    return np.column_stack((U[:,0],U[:,2],U[:,4]+U[:,0]*potential(*m.centroid.T)))

def analyze(name, snapshot):
    with np.load(next(Path('output/subsonic',name).glob('n*/rs0.1/'+snapshot+'.npz'))) as z:
        M=cyl.Mesh.sphere(z['points'],float(z['outer']),int(z['segments']),incremental=True)
        S=z['U']
    transfers=[]
    moving=[]
    errs=[]
    def take(m,U,h,reg):
        nonlocal idx, old, hits
        if reg.active is not None and reg.incoming is None:
            if idx is None:
                dist,idx=cKDTree(M.points).query(m.points)
                assert not dist.any()
                old=m
            fullm=M
        new,V,out,removed,rad,_,_=advance(flow,m,U,h,region=reg)
        if reg.active is not None and reg.incoming is None:
            moved=(m.points!=new.points).any(axis=1)
            moving.append(int(moved.sum()))
            pairs=set(zip(m.i[m.inside],m.j[m.inside]))
            hits += len(set(zip(new.i[new.inside],new.j[new.inside]))-pairs)
            balance=(measure(new,V)-measure(m,U))[reg.active].sum(axis=0)+out+removed+[0,0,rad]
            balance+=reg.exchange[:,[0,2,4]].sum(axis=0)
            transfers.append(balance)
        budgets.append(out+removed+[0,0,rad])
        return new,V
    def check(self,m,U,q,speed,boundary,troubled):
        k,a,b=original(self,m,U,q,speed,boundary,troubled)
        if self.active is None or self.incoming is not None or idx is None or len(m.points)!=len(idx):
            return k,a,b
        fullx=M.points.copy()
        fullx[idx]=m.points
        full=M.rebuild(fullx)
        flag=np.zeros(len(M.points),bool)
        flag[idx]=self.active
        fspeed=np.zeros(len(full.i))
        cut=m.inside & (self.active[m.i]|self.active[m.j])
        active=full.inside & (flag[full.i]|flag[full.j])
        order=np.argsort(idx[m.i[cut]]*len(S)+idx[m.j[cut]])
        fkey=full.i[active].astype(np.int64)*len(S)+full.j[active]
        forder=np.argsort(fkey)
        assert np.array_equal((idx[m.i[cut]]*len(S)+idx[m.j[cut]])[order],fkey[forder])
        fspeed[np.flatnonzero(active)[forder]]=speed[cut][order]
        ft=np.zeros(len(S),bool)
        ft[idx]=troubled
        fU=S.copy()
        fU[idx]=U
        fq=cyl.primitive(M,S,GAMMA)
        fq[idx]=q
        fk,*_=rz_flux.rhs(full,fU,fq,GAMMA,fspeed,potential,boundary,ft,active=flag)
        e=abs(fk[idx]-k)
        errs.append((e.max(),e.sum()/abs(k).sum(),int(cut.sum())))
        return k,a,b
    idx=old=None
    budgets=[]
    hits=0
    mr.Region.rhs=check
    new,V,dt,n=mr.cycle(M,S,.049,5,True,flow.reservoir,take)
    mr.Region.rhs=original
    mom=measure(new,V)-measure(M,S)
    balance=np.array([fsum(a) for a in mom.T])+np.sum(budgets,axis=0)
    print(name,snapshot,len(S),'step',n,dt,'moved',moving,'topology',hits,'per-stage crop maxabs,L1,faceCount',np.max(errs,axis=0) if errs else None,'fine balance',np.max(np.abs(transfers),axis=0) if transfers else None,'full balance',balance,flush=True)
for state in [('return64','final'),('returnmix','half_orbit_64'),('mix0625_fine','final')]:
    analyze(*state)
