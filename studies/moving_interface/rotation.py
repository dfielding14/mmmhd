"""Rotating isothermal equilibrium in a harmonic potential with no sources except gravity."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from movingmesh.problems import rotating_flow as driver
from movingmesh import cylindrical as cyl, multirate as mr
from movingmesh.cylmesh import SPHERE
from movingmesh.benchmarks.validate_fast_rz import sites

OUT = Path("output/moving_interface")/"rotation"
OUT.mkdir(parents=True, exist_ok=True)
gamma = 5/3
omega = .5
end = 1.   # One inverse vertical frequency.


def potential(R,z):
    return .5*((omega*R)**2+z*z)


def equilibrium(R,z):
    rho = np.exp(-.5*z*z)
    return np.column_stack((rho,0.*R,omega*R,0.*R,rho))


def prescribed(mesh,q,wall):
    return equilibrium(*mesh.face[wall].T)


def reflecting(mesh,q,wall):
    # Hydrostatic extrapolation followed by the exact symmetric normal
    # Riemann problem. Positive outward speed compresses the gas at the wall.
    trace = prescribed(mesh,q,wall)
    i = mesh.i[wall]
    un = (mesh.normal[wall]*q[i][:,[1,3]]).sum(axis=1)
    mach = un/np.sqrt(gamma*q[i,4]/q[i,0])
    B = .5*gamma*(gamma+1.)*mach**2
    shock = 1.+.5*B+np.sqrt(B*(2.*gamma/(gamma+1.)+.25*B))
    fan = np.maximum(0.,1.+.5*(gamma-1.)*mach)**(2.*gamma/(gamma-1.))
    hydro = np.exp(.5*(mesh.centroid[i,1]**2-mesh.face[wall,1]**2))
    trace[:,4] = q[i,4]*hydro*np.where(mach>0.,shock,fan)
    return trace


boundary = prescribed


def totals(m,U):
    return U[:,[0,2,4]].sum(axis=0)+[0.,0.,U[:,0]@potential(*m.centroid.T)]


def measure(m,U):
    q = cyl.primitive(m,U,gamma)
    R,z = m.centroid.T
    mass = U[:,0]
    weight = mass@(z*z)
    wall = m.kind==SPHERE
    surface = m.area[wall]@(m.face[wall,1]*boundary(m,q,wall)[:,4]*m.normal[wall,1])
    support = ((m.volume@q[:,4])-surface+mass@(q[:,3]**2))/weight
    err = m.volume@abs(q[:,0]-equilibrium(R,z)[:,0])/mass.sum()
    return dict(height=np.sqrt(weight/mass.sum()),support=support,density=err,
                vertical_rms=np.sqrt(mass@(q[:,3]**2)/mass.sum()))


def run(n,ratio):
    m = cyl.Mesh.sphere(sites("uniform",n),5.,128,incremental=True)
    U = cyl.conserved(m,equilibrium(*m.centroid.T),gamma)
    first, base = measure(m,U), totals(m,U)
    x0,U0 = m.points,U.copy()
    t = grouped = peak = 0.
    steps = syncs = retries = 0
    totals_log = defaultdict(float)
    flow = SimpleNamespace(reservoir=boundary)

    def take(flow,grid,state,dt,ledger,*,region):
        new,V,b = cyl.step(grid,state,dt,gamma,boundary=boundary,potential=potential,
                           _region=region,budget=True)
        assert b["mass_out"]==b["angular_out"]==b["energy_out"]==0.
        ledger["hlle"] += b["hlle_cells"]
        ledger["heat"] += b["shared_heat"]
        zero = np.zeros(len(state))
        return new,V,np.zeros(3),np.zeros(3),0.,zero,zero

    with patch.multiple(mr,potential=potential,cool=lambda m,u,h,active:(u,0.)), \
            patch.object(driver,"advance",take):
        while t < end:
            # No adaptation is scheduled here, so allow the full ratio on each call.
            m,U,dt,k,_,rejected,*_ = driver.interval(flow,m,U,end-t,0,totals_log,"fast",ratio)
            retries += rejected
            t += dt
            steps += k
            syncs += 1
            grouped += dt if k>1 else 0.
            peak = max(peak,np.max(abs(totals(m,U)/base-1.)))
    assert t==end and peak<1.e-11 and (ratio==1 or grouped>0.)
    last = measure(m,U)
    mode = "global" if ratio==1 else "five"
    np.savez_compressed(OUT/f"equilibrium_{n}_{mode}.npz",points=m.points,volume=m.volume,
                        q=cyl.primitive(m,U,gamma),U=U,initial_sites=x0,initial_U=U0)
    row = dict(n=n,mode=mode,t=t,steps=steps,syncs=syncs,grouped=grouped/t,budget=peak,
               hlle=int(totals_log["hlle"]),heat=totals_log["heat"],retries=retries,
               initial_height=first["height"],initial_support=first["support"],
               height_drift=last["height"]/first["height"]-1.,
               support_drift=last["support"]-first["support"],**last)
    print(n,mode,row["height_drift"],row["support_drift"],row["vertical_rms"],peak,flush=True)
    with (OUT/f"equilibrium_{n}_{mode}.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=row)
        writer.writeheader()
        writer.writerow(row)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("n",type=int,nargs="+")
    p.add_argument("--reflecting",action="store_true")
    args = p.parse_args()
    if args.reflecting:
        boundary = reflecting
        OUT = OUT/"reflecting"
        OUT.mkdir(parents=True, exist_ok=True)
    for n in args.n:
        for ratio in (1,5):
            run(n,ratio)
