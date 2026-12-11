"""Temporal refinement of both the gas and the gas-driven generator trajectories.

The production method holds each generator velocity for its own step. The
experiment also estimates one acceleration per generator at synchronization
using a full-domain Euler prediction to h/2, where h is the short step.
No adaptation, cooling or gravity.
"""
import csv
from pathlib import Path
from unittest.mock import patch

import numpy as np

from movingmesh import cylindrical as cyl, multirate as mr, rz_flux
from movingmesh.benchmarks.validate_fast_rz import zero, pulse, sites

gamma = 5/3
T = .125
motion = cyl._motion
local_bound = rz_flux.local_timestep
initial = cyl.Mesh.sphere(sites("torsion",24),5.,128,incremental=True)
R,z = initial.centroid.T
r = np.hypot(R,z)
drho,vr = (2000*d for d in pulse(r,.85))
q0 = np.column_stack((1.+drho,vr*R/r,0.*R,vr*z/r,1./gamma+drho))
U0 = cyl.conserved(initial,q0,gamma)


def boundary(m,q,wall):
    return np.broadcast_to([1.,0.,0.,0.,1./gamma],(wall.sum(),5))


def rhs(m,U):
    q = cyl.primitive(m,U,gamma)
    w = motion(m,q,gamma)[0]
    rate = rz_flux.rhs(m,U,q,gamma,m.speed(w),zero,boundary,None,taper=mr.PLM_TAPER)[0]
    return w,rate


def reference(count):
    dt = T/count
    m, U = initial, U0.copy()
    for _ in range(count):
        a,k1 = rhs(m,U)
        b,k2 = rhs(m.rebuild(m.points+.5*dt*a),U+.5*dt*k1)
        c,k3 = rhs(m.rebuild(m.points+.5*dt*b),U+.5*dt*k2)
        d,k4 = rhs(m.rebuild(m.points+dt*c),U+dt*k3)
        m = m.rebuild(m.points+(dt/6.)*(a+2.*b+2.*c+d))
        U += (dt/6.)*(k1+2.*k2+2.*k3+k4)
    return m,U


def trial(count,ratio,method):
    H = T/count
    h = H/ratio
    m, U = initial, U0.copy()
    worst = cfl = 0.
    previous = None
    centered = method != "linear"

    def clocks(grid,*args,**kwargs):
        return np.where(np.linalg.norm(grid.centroid,axis=1)<2.,h,2.*H)

    def synchronized(grid,q,gamma):
        w,v,c = motion(grid,q,gamma)
        if centered and grid is m:
            w += .5*H*accel
        return w,v,c

    def advance(grid,state,dt,region):
        nonlocal cfl
        gas = cyl.primitive(grid,state,gamma)
        w,v,c = synchronized(grid,gas,gamma)
        if isinstance(region,mr.Fine):
            if centered:
                w[region.active] += .5*dt*accel[fine]
            w[~region.active] = region.drift
        if isinstance(region,mr.Coarse):
            np.testing.assert_array_equal(~region.active,fine)
            np.testing.assert_array_equal(w,region.drift)
        active = slice(None) if region.active is None else region.active
        bound = local_bound(grid,state,gamma,potential=zero,w=w)[active].min()
        cfl = max(cfl, dt/bound)
        assert dt<=bound
        with patch.object(cyl,"_motion",lambda *args:(w,v,c)):
            new,V,stats = cyl.step(grid,state,dt,gamma,potential=zero,boundary=boundary,budget=True,_region=region)
        assert stats["hlle_cells"]==0 and stats["shared_heat"]==0.
        return new,V

    with patch.object(cyl,"_motion",synchronized), patch.object(rz_flux,"local_timestep",clocks), \
            patch.multiple(mr,potential=zero,cool=lambda m,u,h,active:(u,0.)):
        for _ in range(count):
            fine = mr._patch(m,mr._grow(m,np.linalg.norm(m.centroid,axis=1)<2.))
            if method == "midpoint":
                w0,rate = rhs(m,U)
                # A probe shorter than the fine CFL step is safe at both levels.
                mid = m.rebuild(m.points+.5*h*w0)
                qmid = cyl.primitive(mid,U+.5*h*rate,gamma)
                accel = (motion(mid,qmid,gamma)[0]-w0)*2./h
            elif method.startswith("history"):
                w0 = motion(m,cyl.primitive(m,U,gamma),gamma)[0]
                reset = method=="history_reset" and _ % 5 == 0
                accel = np.zeros_like(w0) if previous is None or reset else (w0-previous)/H
                previous = w0
            m,U,dt,k = mr.cycle(m,U,H,ratio,True,boundary,advance)
            assert k==ratio and dt==H
            worst = max(worst,np.max(abs(U[:,[0,4]].sum(axis=0)/U0[:,[0,4]].sum(axis=0)-1.)))
    assert worst < 1.e-12
    return (m,U),worst,cfl


def errors(state,ref):
    m,U = state
    target,V = ref
    q = cyl.primitive(m,U,gamma)
    exact = cyl.primitive(target,V,gamma)
    weight = initial.volume/initial.volume.sum()
    return dict(position=weight@np.linalg.norm(m.points-target.points,axis=1),
                density=weight@abs(q[:,0]-exact[:,0]),pressure=weight@abs(q[:,4]-exact[:,4]),
                mass=abs(U[:,0]-V[:,0]).sum()/U0[:,0].sum())


if __name__ == "__main__":
    ref = reference(2048)
    uncertainty = errors(reference(1024),ref)
    print("Reference sensitivity",uncertainty,flush=True)
    rows = []
    for method in ("linear","midpoint","history","history_reset"):
        for ratio in (1,5):
            previous = None
            for steps in (8,16,32,64):
                state,budget,cfl = trial(steps,ratio,method)
                err = errors(state,ref)
                p = {f"p_{k}":np.log2(previous[k]/v) if previous else np.nan for k,v in err.items()}
                print(method,ratio,steps,*("%.4g"%v for v in err.values()),*("%.3f"%v for v in p.values()),flush=True)
                rows.append(dict(method=method,ratio=ratio,steps=steps,budget=budget,cfl=cfl,
                                 **err,**p,**{"ref_"+k:v for k,v in uncertainty.items()}))
                previous = err
    path = Path("output/moving_interface/coupled_order.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
