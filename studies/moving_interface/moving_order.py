"""Temporal convergence on identical shearing paths with a 5:1 clock ratio."""
import argparse
import csv
from pathlib import Path
from unittest.mock import patch

import numpy as np
from movingmesh import cylindrical as cyl, multirate as mr, rz_flux
from movingmesh.benchmarks.validate_fast_rz import zero, sites, pulse

OUT = Path("output/moving_interface")
gamma = 5/3
T = .125


def experiment(n, amplitude, counts, refs, output):
    initial = cyl.Mesh.sphere(sites("torsion", n), 5., 128, incremental=True)
    R,z = initial.centroid.T
    r = np.hypot(R,z)
    drho,vr = (2000*d for d in pulse(r,.85))
    q0 = np.column_stack((1+drho,vr*R/r,0*R,vr*z/r,1/gamma+drho))
    U0 = cyl.conserved(initial,q0,gamma)
    # Radius never changes. Recover the prescribed velocities by matching R.
    x = initial.points
    drift = np.zeros_like(x)
    drift[:,1] = amplitude*np.cos(2*x[:,0])*np.clip((4.1-np.linalg.norm(x,axis=1))/.8,0.,1.)
    order = np.argsort(x[:,0])
    assert np.all(np.diff(x[order,0])>0.)
    fine = mr._grow(initial,r<2.)
    cut = fine[initial.i] != fine[initial.j]
    edge = np.zeros(len(r),bool)
    edge[initial.i[cut]]=edge[initial.j[cut]]=True
    zones = {'all':slice(None),'inner':edge&fine,'outer':edge&~fine,'density':slice(None)}
    cfl = rz_flux.local_timestep

    def motion(m,q,gamma):
        idx=order[np.searchsorted(x[order,0],m.points[:,0])]
        return drift[idx], None, None

    def boundary(mesh,q,wall):
        return np.broadcast_to([1.,0.,0.,0.,1/gamma], (wall.sum(),5))

    def rhs(mesh,U):
        q=cyl.primitive(mesh,U,gamma)
        return rz_flux.rhs(mesh,U,q,gamma,mesh.speed(drift),zero,boundary,None,taper=mr.PLM_TAPER)[0]

    def errors(U,ref):
        return {key:abs(U[zone]-ref[zone]).sum()/U0[zone,0].sum() if key!='density' else
                abs(U[:,0]-ref[:,0]).sum()/U0[:,0].sum() for key,zone in zones.items()}

    def rk4(count):
        h=T/count
        m=initial
        U=U0.copy()
        for it in range(count):
            a=rhs(m,U)
            mid=m.rebuild(x+((it+.5)*h)*drift)
            b=rhs(mid,U+.5*h*a)
            c=rhs(mid,U+.5*h*b)
            m=mid.rebuild(x+((it+1)*h)*drift)
            d=rhs(m,U+h*c)
            U+=(h/6)*(a+2*b+2*c+d)
        return U

    def trial(count,ratio):
        H=T/count
        h=H/ratio
        changes=0
        def clocks(mesh,*args,**kwargs):
            return np.where(np.linalg.norm(mesh.centroid,axis=1)<2.,h,H)

        def take(mesh,U,dt,region):
            nonlocal changes
            active = region.active if region.active is not None else slice(None)
            limit=cfl(mesh,U,gamma,potential=zero,w=motion(mesh,None,gamma)[0])
            assert dt<=limit[active].min(), (dt,limit[active].min())
            new,V,b=cyl.step(mesh,U,dt,gamma,boundary=boundary,potential=zero,_region=region,budget=True)
            assert b["hlle_cells"]==0 and b["shared_heat"]==0.
            if region.active is not None and region.incoming is None:
                def edges(g):
                    cut=active[g.i]!=active[g.j]
                    return set(zip(g.i[cut],g.j[cut]))
                changes+=len(edges(mesh)^edges(new))
            return new,V

        with patch.object(cyl,"_motion",motion), \
                patch.multiple(mr,potential=zero,cool=lambda mesh,u,dt,active:(u,0.)), \
                patch.object(rz_flux,"local_timestep",clocks):
            mesh,U=initial,U0.copy()
            for _ in range(count):
                mesh,U,dt,k=mr.cycle(mesh,U,H,ratio,True,boundary,take)
                assert k==ratio and dt==H
        np.testing.assert_allclose(mesh.points,x+T*drift,atol=2.e-13,rtol=0.)
        return U,changes

    ref=rk4(refs)
    coarse=rk4(refs//2)
    sensitivity=errors(coarse,ref)
    print("Reference sensitivity",sensitivity,flush=True)
    rows=[]
    for rat in (1,5):
        previous=None
        for nstep in counts:
            V, changes=trial(nstep,rat)
            err=errors(V,ref)
            p={f"p_{k}":np.log2(previous[k]/v) if previous else np.nan for k,v in err.items()}
            print(rat,nstep,changes,*('%.4g'%x for x in err.values()),*('%.3f'%x for x in p.values()),flush=True)
            rows.append(dict(n=n,amplitude=amplitude,steps=nstep,ratio=rat,cut_changes=changes,
                             taper=mr.PLM_TAPER,ref_steps=refs,**err,**p,
                             **{"ref_"+k:v for k,v in sensitivity.items()}))
            previous=err
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w',newline='') as stream:
        table=csv.DictWriter(stream,fieldnames=rows[0])
        table.writeheader()
        table.writerows(rows)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--n',type=int,default=24)
    p.add_argument('--amplitude',type=float,default=.35)
    p.add_argument('--counts',nargs='+',type=int,default=[8,16,32,64])
    p.add_argument('--reference',type=int,default=2048)
    p.add_argument('--taper',type=float,default=mr.PLM_TAPER)
    p.add_argument('--output',type=Path,default=OUT/'order.csv')
    a=p.parse_args()
    mr.PLM_TAPER=a.taper
    experiment(a.n,a.amplitude,a.counts,a.reference,a.output)
