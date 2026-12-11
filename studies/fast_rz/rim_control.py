"""Time convergence for a common prescribed mesh motion and transmitting cut."""
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

from movingmesh.problems import rotating_flow as driver
from movingmesh import cylindrical as cyl, multirate as mr
from movingmesh.cgm import GAMMA

sites = .32*(np.indices((19, 38)).reshape(2, -1).T + [.5, -18.5])
sites += np.random.default_rng(157).uniform(-.04, .04, sites.shape)
m0 = cyl.Mesh.sphere(sites[np.linalg.norm(sites, axis=1) < 5.9], 6., 64, incremental=True)

def phi(R,z):
    return .01*(R*R+z*z)

def gas(R,z):
    return np.column_stack((.2+.01*z+.002*R**2, -.045*R, .04*R, .037-.04*z,
                            .15+.006*z+.0015*R**2))

def boundary(mesh,q,wall):
    return gas(*mesh.face[wall].T)

flow = SimpleNamespace(rho_ref=1., reservoir=boundary)
U0 = cyl.conserved(m0, gas(*m0.centroid.T), GAMMA)
end = 1/16
r = np.linalg.norm(m0.centroid, axis=1)
fine = mr._grow(m0,r < 2.)
seam = mr._grow(m0,fine) & mr._grow(m0,~fine)
fixed = mr._grow(m0,seam,2)
# Constant axial velocities. A gap around each threshold prevents the
# prescribed membership from switching during the short experiment.
R = m0.points[:,0]
w = np.zeros_like(m0.points)
w[:,1] = .07*np.sin(1.4*R)
w[fixed | (np.linalg.norm(m0.points,axis=1)>5.0)] = 0.
# Sites in the crop retain their cylindrical R exactly for the whole run.
order = np.argsort(R)
def motion(m,q,gamma):
    index = order[np.searchsorted(R[order],m.points[:,0])]
    return w[index].copy(), None, np.sqrt(gamma*q[:,4]/q[:,0])

def take(mesh,U,dt,region):
    return driver.advance(flow,mesh,U,dt,region=region)[:2]

# Diagnostic control only. Hold all boundary cells to the existing
# first-order HLLE reconstruction to suppress switches in their PLM slopes.
rhs = mr.Region.rhs
def pinned(self,m,U,q,speed,boundary,troubled):
    mask = troubled.copy()
    mask[m.i[m.kind==mr.SPHERE]]=True
    return rhs(self,m,U,q,speed,boundary,mask)
with patch.object(mr.Region,"rhs",pinned), patch.object(driver,'potential',phi), patch.object(mr,'potential',phi), patch.object(cyl,'_motion',motion):
    m,U = m0,U0
    for _ in range(256):
        m,U = take(m,U,end/256,mr.Region(True))
    reference = U
    print('cells, fine, seam, moving fine, moving halo',len(r),fine.sum(),seam.sum(),
          (fine & (w[:,1]!=0.)).sum(),(~fine & (w[:,1]!=0.)).sum())
    errors = []
    for intervals in (4,8,16,32,64):
        H = end/intervals
        def clocks(m,*args,**kw):
            return np.where(np.linalg.norm(m.centroid,axis=1)<2.,H/4,H)
        m,U = m0,U0
        with patch.object(mr.rz_flux,'local_timestep',clocks):
            for ix in range(intervals):
                m,U,h,j = mr.cycle(m,U,H,4,True,boundary,take)
                assert h==H and j==4
        dx = abs(m.points-m0.points-w*end).max()
        assert dx<2.e-13
        e = abs(U-reference)
        errors.append([e.sum(), e[seam&fine].sum(), e[seam&~fine].sum()])
        print(intervals, 'max site error', dx, 'absolute L1', *errors[-1])
    ratios = np.array(errors[:-1])/np.array(errors[1:])
    print('ratios global, fine cut, coarse cut',ratios,sep='\n')
