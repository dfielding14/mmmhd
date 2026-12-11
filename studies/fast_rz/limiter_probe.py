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

def limits(m,U,cell):
    q = cyl.primitive(m,U,GAMMA)
    f = m.inside & ((m.i == cell)|(m.j == cell))
    neighbors = m.i[f]+m.j[f]-cell
    dx = m.center[neighbors]-m.center[cell]
    weight = m.area[f]/(dx*dx).sum(axis=1)
    xu = (dx*weight[:,None]).T
    dq = q[neighbors]-q[cell]
    gradient = np.linalg.solve(xu@dx, xu@dq)
    increment = (m.face[f]-m.center[cell]) @ gradient
    bound = np.where(increment>0., dq.max(axis=0,initial=0),dq.min(axis=0,initial=0))
    limiter = np.divide(bound, increment, out=np.ones_like(increment), where=increment!=0).min(axis=0,initial=1.)
    return limiter, increment, dq, neighbors

with patch.object(driver,'potential',phi), patch.object(mr,'potential',phi), patch.object(cyl,'_motion',motion):
    m,U=m0,U0
    cells = (517,499,433,406,516,378,498,500)
    records = {cell:[] for cell in cells}
    for i in range(257):
        for cell in cells: records[cell].append(limits(m,U,cell))
        m,U=take(m,U,end/256,mr.Region(True))
    for cell,history in records.items():
        a=np.array([h[0] for h in history])
        step,field = np.unravel_index(abs(np.diff(a,axis=0)).argmax(), a[:-1].shape)
        print(cell,'step',step,'component',field,'limiter',a[step:step+2,field], 'neighbors',history[step][3])
        for k in (step,step+1):
            print('  predicted changes',history[k][1][:,field],'neighbor differences',history[k][2][:,field])
