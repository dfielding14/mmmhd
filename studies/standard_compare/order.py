"""Measure temporal order alone for an adiabatic sound pulse crossing the clock interface."""
import csv
from unittest.mock import patch

import numpy as np
from movingmesh import cylindrical as cyl, multirate as mr, rz_flux
from movingmesh.benchmarks.validate_fast_rz import ROOT, RADIUS, sites, pulse, zero

gamma = 5/3
m = cyl.Mesh.sphere(sites("torsion", 32), RADIUS, 128, incremental=True)
R,z = m.centroid.T
r = np.hypot(R,z)
drho,vr = (1000*d for d in pulse(r,.85))
q0 = np.column_stack((1+drho,vr*R/r,0*R,vr*z/r,1/gamma+drho))
U0 = cyl.conserved(m,q0,gamma)
T = 1/8
fine = mr._grow(m,r<2.)
cut = fine[m.i]!=fine[m.j]
edge = np.zeros(len(r),bool)
edge[m.i[cut]] = edge[m.j[cut]] = True
speed = np.zeros_like(m.area)
cfl = rz_flux.local_timestep


def boundary(mesh,q,wall):
    return np.broadcast_to([1.,0.,0.,0.,1/gamma], (wall.sum(),5))


def rhs(U):
    q = cyl.primitive(m,U,gamma)
    return rz_flux.rhs(m,U,q,gamma,speed,zero,boundary,None)[0]


def rk4(count):
    dt = T/count
    U = U0.copy()
    for _ in range(count):
        a = rhs(U)
        b = rhs(U+.5*dt*a)
        c = rhs(U+.5*dt*b)
        d = rhs(U+dt*c)
        U += (dt/6)*(a+2*b+2*c+d)
    return U


def trial(count,ratio):
    H = T/count
    h = H/5
    def clocks(mesh,*args,**kwargs):
        return np.where(np.linalg.norm(mesh.centroid,axis=1)<2.,h,H)

    def take(mesh,U,dt,region):
        active = region.active if region.active is not None else slice(None)
        limit = cfl(mesh,U,gamma,potential=zero,w=np.zeros_like(mesh.points))
        assert dt<=limit[active].min()
        new,V,b = cyl.step(mesh,U,dt,gamma,boundary=boundary,potential=zero,_region=region,budget=True)
        assert b["hlle_cells"]==0 and b["shared_heat"]==0
        return new,V

    with patch.object(cyl,"_motion",lambda grid,q,g:(np.zeros_like(grid.points),None,None)), \
            patch.multiple(mr,potential=zero,cool=lambda mesh,u,dt,active:(u,0.)), \
            patch.object(rz_flux,"local_timestep",clocks):
        grid,U = m,U0.copy()
        for _ in range(count*5//ratio):
            grid,U,dt,k = mr.cycle(grid,U,H if ratio==5 else h,ratio,True,boundary,take)
            assert k==ratio and dt==(H if ratio==5 else h)
    np.testing.assert_array_equal(grid.points,m.points)
    np.testing.assert_allclose(U.sum(axis=0)[[0,4]],U0.sum(axis=0)[[0,4]],rtol=1.e-12)
    return U


def measure(U,truth):
    err = abs(U[:,0]-truth[:,0])
    amplitude = abs(truth[:,0]-m.volume)
    return np.array([err[mask].sum()/amplitude[mask].sum() for mask in (slice(None),fine&edge,~fine&edge)])


truth = rk4(1024)
reference_error = measure(rk4(512),truth)
print('RK4 self-difference',reference_error,flush=True)
print('pulse transfer across fixed cut',abs((truth-U0)[fine,0].sum()),flush=True)
rows = []
for ratio in (1,5):
    previous = None
    for count in (8,16,32,64):
        x = measure(trial(count,ratio),truth)
        p = np.log2(previous/x) if previous is not None else ['']*3
        print('ratio',ratio,'fine steps',5*count,'errors',x,'order',p,flush=True)
        rows.append([ratio,5*count,*x,*p])
        previous = x
with (ROOT/'temporal_order.csv').open('w',newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['ratio','fine_steps','total','inner_edge','outer_edge','p_total','p_inner','p_outer'])
    writer.writerows(rows)
