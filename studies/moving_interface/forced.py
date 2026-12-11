"""Force a shock through a moving timestep boundary without violating local CFL.

Three synchronized copies share their generators and gas at the start. The
short and long global controls take h and H=5h respectively. The remaining
copy uses both on opposite sides of a prescribed radius. No refined core,
gravity, cooling, sink or split/merge is present in any copy.
"""
import argparse
import csv
from pathlib import Path
from unittest.mock import patch

import numpy as np
from movingmesh import cylindrical as cyl, multirate as mr, rz_flux
from movingmesh.benchmarks import validate_fast_rz as problems

OUT = Path("output/moving_interface")/"forced"
REF = problems.ROOT/"new/output/cylindrical/sphere_8192.npz"


def run(case, n):
    sites = problems.sites
    with patch.object(problems, "sites", lambda case, n: sites("blast", n)):
        m, U, gamma = problems.initial(case, n, "global")
    end = problems.END[case]
    initial = U[:, [0, 2, 4]].sum(axis=0)
    cfl = rz_flux.local_timestep
    labels = ("long", "short", "mixed")
    states = {key: (m, U.copy()) for key in labels}
    peaks, transferred, pressure, safety, repairs, work = {}, {}, {}, {}, {}, {}
    shock_faces = high_jump = flips = 0
    motion = 0.
    rows = []
    for key in labels:
        transferred[key] = np.zeros(3)
        peaks[key] = safety[key] = repairs[key] = work[key] = 0
        pressure[key] = np.inf

    def boundary(mesh, q, mask):
        if case == "sod":
            return q[mesh.i[mask]]
        return np.broadcast_to([1., 0., 0., 0., .1], (mask.sum(), 5))

    def take(mesh, u, dt, region):
        nonlocal high_jump, shock_faces, flips, motion
        active = region.active if region.active is not None else slice(None)
        q = cyl.primitive(mesh, u, gamma)
        w = cyl._motion(mesh, q, gamma)[0]
        if isinstance(region, mr.Fine):
            w[~active] = region.drift
        if isinstance(region, mr.Coarse):
            w = region.drift
        safe = cfl(mesh, u, gamma, potential=problems.zero, w=w)[active].min()
        safety[key] = max(safety[key], dt/safe)
        assert dt <= safe*(1+1.e-12), (key, dt, safe)
        new, v, b = cyl.step(mesh, u, dt, gamma, boundary=boundary, potential=problems.zero,
                             _region=region, budget=True)
        transferred[key] += [b["mass_out"], b["angular_out"], b["energy_out"]]
        work[key] += len(v[active])
        repairs[key] += b["hlle_cells"]
        if isinstance(region, mr.Fine):
            def cut(g):
                c = active[g.i] != active[g.j]
                return g.i[c], g.j[c]
            i,j = cut(mesh)
            flips += len(set(zip(i,j)) ^ set(zip(*cut(new))))
            motion = max(motion, np.linalg.norm(new.points[i]-mesh.points[i],axis=1).max()/(5/n))
            ratio = np.maximum(q[i,4],q[j,4])/np.minimum(q[i,4],q[j,4])
            high_jump += np.count_nonzero(ratio>1.5)
            if case == "sod":
                front = 1.25+1.75215573203*(t+region.elapsed-dt)
                near = np.maximum(mesh.radius[i], mesh.radius[j])<1.
                crossing = (mesh.center[i,1]-front)*(mesh.center[j,1]-front) <= 0.
                shock_faces += np.count_nonzero(near & crossing)
        return new, v

    def clocks(mesh, *args, **kwargs):
        # Select the fast cells geometrically. The effective duration of
        # the slow update is H, limited independently by the real CFL.
        return np.where(np.linalg.norm(mesh.centroid,axis=1)<2., h, 2*H)

    t = 0.
    intervals = 0
    with patch.multiple(mr, GAMMA=gamma, potential=problems.zero, cool=lambda m,u,h,active:(u,0.)):
        while t < end:
            H = min(end-t, min(cfl(g,u,gamma,potential=problems.zero).min() for g,u in states.values()))
            h = H/5
            for key in labels:
                g,u = states[key]
                if key=="mixed":
                    with patch.object(rz_flux, "local_timestep", clocks):
                        g,u,elapsed,k = mr.cycle(g,u,H,5,True,boundary,take)
                    assert k==5 and abs(elapsed-H)<1.e-14*H
                else:
                    count = 5 if key=="short" else 1
                    for _ in range(count):
                        g,u = take(g,u,H/count,mr.Region(True))
                states[key] = g,u
                err = u[:,[0,2,4]].sum(axis=0)+transferred[key]-initial
                peaks[key] = max(peaks[key], np.max(abs(err)/np.maximum(abs(initial),1.)))
                pressure[key] = min(pressure[key], cyl.primitive(g,u,gamma)[:,4].min())
            intervals += 1
            t += H
    assert t == end and max(peaks.values()) < 1.e-11
    assert min(pressure.values()) > 0 and motion>0 and flips>0
    assert shock_faces>0 if case=="sod" else high_jump>0
    for key, (g,u) in states.items():
        q = cyl.primitive(g,u,gamma)
        metrics = problems.errors(case,g,q,u,t,REF)
        row = dict(case=case,n=n,clock=key,intervals=intervals,updates=work[key],cfl=safety[key],
                   budget=peaks[key],min_p=pressure[key],hlle=repairs[key],
                   straddling_pairs=shock_faces if key=="mixed" else 0,
                   pressure_jumps=high_jump if key=="mixed" else 0,
                   cut_changes=flips if key=="mixed" else 0,
                   max_motion=motion if key=="mixed" else 0.,**metrics)
        rows.append(row)
        print(case,n,key,"error",row["error"],"intervals",intervals,"jumps",row["pressure_jumps"],
              "straddling",row["straddling_pairs"],"changes",row["cut_changes"],flush=True)
        path = OUT/f"{case}_{n}_{key}"
        np.savez_compressed(path.with_suffix('.npz'),points=g.points,centroid=g.centroid,q=q,U=u,volume=g.volume,
                            initial_sites=m.points,initial_U=U,transfer=transferred[key])
    with (OUT/f"{case}_{n}.csv").open("w",newline="") as stream:
        table = csv.DictWriter(stream,fieldnames=rows[0])
        table.writeheader()
        table.writerows(rows)

if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("case",choices=["sod","blast"])
    p.add_argument("n",type=int,nargs="+")
    a=p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for n in a.n:
        run(a.case,n)
