"""Ablate the area correction at fixed gas state, geometry and clocks."""
import csv
from pathlib import Path
from unittest.mock import patch

import numpy as np

from movingmesh import cylindrical as cyl, multirate as mr, rz_flux
from movingmesh.benchmarks.validate_fast_rz import zero, sites

gamma = 5/3
m = cyl.Mesh.sphere(sites("torsion",24),5.,128,incremental=True)
x = m.points
index = np.argsort(x[:,0])
speed = np.zeros_like(x)
speed[:,1] = .68*np.cos(2*x[:,0])*np.clip((4.1-np.linalg.norm(x,axis=1))/.8,0.,1.)
h = 1/320
H = 5*h
reference = mr._area_flux
limits = rz_flux.local_timestep


def motion(mesh,q,gamma):
    return speed[index[np.searchsorted(x[index,0],mesh.points[:,0])]],None,None


def clocks(mesh,*args,**kwargs):
    return np.where(np.linalg.norm(mesh.centroid,axis=1)<2.,h,H)


def experiment(vz,mode):
    initial = np.tile([1.,0.,0.,vz,.6],(len(x),1))
    u0 = cyl.conserved(m,initial,gamma)
    grid, U = m, u0.copy()
    change = 0
    moment = np.zeros(2)
    error = np.zeros(5)
    transfer = np.zeros(3)
    residual = np.zeros(3)

    def boundary(mesh,q,wall):
        return np.broadcast_to(initial[0],(wall.sum(),5))

    def area(old,new,fine,defect,q):
        moment[:] = np.maximum(moment,abs(defect).max(axis=0))
        if mode=="volume":
            return np.zeros_like(q)
        if mode=="radial":
            defect[:,1] = 0.
        return reference(old,new,fine,defect,q)

    def advance(mesh, u, dt, region):
        nonlocal change
        assert region.active is not None
        w = motion(mesh,None,None)[0]
        bound = limits(mesh,u,gamma,potential=zero,w=w)
        assert dt <= bound[region.active].min()
        new, v, totals = cyl.step(mesh,u,dt,gamma,boundary=boundary,potential=zero,_region=region,budget=True)
        if region.incoming is None:
            def pairs(g):
                cut = region.active[g.i] != region.active[g.j]
                return set(zip(g.i[cut],g.j[cut]))
            change += len(pairs(mesh)^pairs(new))
        transfer[:] += [totals["mass_out"],totals["angular_out"],totals["energy_out"]]
        return new,v

    with patch.object(cyl,"_motion",motion), patch.object(rz_flux,"local_timestep",clocks), \
            patch.multiple(mr,potential=zero,cool=lambda mesh,u,dt,active:(u,0.),_area_flux=area):
        for iteration in range(16):
            grid,U,dt,n = mr.cycle(grid,U,H,5,True,boundary,advance)
            assert n==5 and dt==H
            np.testing.assert_allclose(grid.points,x+H*(iteration+1)*speed,atol=3.e-14,rtol=0.)
            q = cyl.primitive(grid,U,gamma)
            error = np.maximum(error,abs(q-initial).max(axis=0))
            diff = (U-u0)[:,[0,2,4]].sum(axis=0)+transfer
            residual = np.maximum(residual,abs(diff)/np.maximum(1.,u0[:,[0,2,4]].sum(axis=0)))
    assert change>0 and residual.max()<1.e-12
    if mode=="both":
        assert error.max()<1.e-12
    return dict(vz=vz,mode=mode,area_R=moment[0],area_z=moment[1],changes=change,
                budget=residual.max(),rho=error[0],vr=error[1],vphi=error[2],axial=error[3],pressure=error[4],
                peak=error.max())


if __name__ == "__main__":
    rows = [experiment(vz,mode) for vz in (0.,.4) for mode in ("volume","radial","both")]
    path = Path("output/moving_interface/free_stream.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w",newline="") as stream:
        table = csv.DictWriter(stream,fieldnames=rows[0])
        table.writeheader()
        for row in rows:
            print(row["vz"],row["mode"],row["changes"],"changes","error",row["peak"],"budget",row["budget"])
            table.writerow(row)
