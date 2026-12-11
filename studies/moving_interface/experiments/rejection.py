import sys
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from movingmesh import cylindrical as cyl, multirate as mr
import rotation as r

folder=Path("output/moving_interface/experiments")/"rejection"
folder.mkdir(parents=True, exist_ok=True)
primitive=cyl.primitive
step=cyl.step
reg=None
def masked_step(*args,**kw):
    global reg
    reg=kw["_region"]
    return step(*args,**kw)

def check(mesh,U,gamma,*args,**kw):
    try:
        return primitive(mesh,U,gamma,*args,**kw)
    except FloatingPointError as exc:
        a=U[:,0]
        e=U[:,4]-.5*(U[:,1]**2+(U[:,2]/mesh.radius)**2+U[:,3]**2)/a
        ids=np.flatnonzero((e<=0.) | (a<=0))
        for i in ids:
            print(type(reg).__name__, int(i), reg.active[i], "stencil",reg.stencil[i],"rim",reg.rim[i],"r",np.linalg.norm(mesh.centroid[i]),"e", e[i]/a[i], "rho",a[i]/mesh.volume[i],"elapsed",reg.elapsed, flush=True)
        raise

with patch.object(r,"OUT",folder),patch.object(r,"boundary",r.reflecting),patch.object(cyl,"step",masked_step),patch.object(cyl,"primitive",check):
    r.run(16,5)
