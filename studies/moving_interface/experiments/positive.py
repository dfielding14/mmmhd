import sys
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from movingmesh import multirate as mr
import rotation as r
from compare import differences

base=Path("output/moving_interface/experiments")/"predict"
orig_move=mr.Fine.move
orig_init=mr.Fine.__init__
def init(self,native,m,U,*args,**kw):
    orig_init(self,native,m,U,*args,**kw)
    self.r0=m.radius[self.owners]

def move(self,m,w,h):
    global count
    new,a,b=orig_move(self,m,w,h)
    u=self.ghost
    r=new.radius[~self.active]
    def bad():
        return (u[:,0]<=0.) | (2.*u[:,0]*u[:,4]<=u[:,1]**2+u[:,3]**2+(u[:,2]/r)**2)
    used=bad()
    if used.any():
        count+=used.sum()
        x=self.origin*new.volume[~self.active,None]
        x[:,2]*=r/self.r0
        assert not (self.rim[~self.active]&used).any()
        for k in range(10):
            if not used.any():break
            u[used]=x[used] if policy=="constant" else .5*(u[used]+x[used])
            used=bad()
        u[used]=x[used]
    return new,a,b

for policy in ("constant","limit"):
    count=0
    folder=base/policy
    folder.mkdir(parents=True,exist_ok=True)
    with patch.object(r,"OUT",folder),patch.object(r,"boundary",r.reflecting),patch.multiple(mr.Fine,move=move,__init__=init):
        r.run(16,5)
    ref=r.OUT/"reflecting/equilibrium_16_global.npz"
    for p in (r.OUT/"reflecting",folder):
        print(p,count,differences(ref,p/"equilibrium_16_five.npz"))
    print((folder/"equilibrium_16_five.csv").read_text().strip())
