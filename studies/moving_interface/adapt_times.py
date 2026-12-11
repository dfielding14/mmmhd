"""Separate changes to refinement times from changes to the clocks and mesh."""
import argparse
import csv
from pathlib import Path
from unittest.mock import patch

import numpy as np
from movingmesh.problems import rotating_flow as driver
from movingmesh import cylindrical as cyl, multirate as mr, rz_flux
from movingmesh.benchmarks.validate_fast_rz import END, ROOT, RADIUS, initial, run, zero
from compare import differences, projected

HERE = Path("output/moving_interface")
OUT = HERE/"cadence"
BASE = HERE/"rz"
OUT.mkdir(parents=True, exist_ok=True)


def record(n):
    """Record every actual adaptation time of the production hierarchy."""
    interval = driver.interval
    events = []
    t = 0.

    def track(flow, grid, U, limit, step, *args, **kw):
        nonlocal t
        result = interval(flow, grid, U, limit, step, *args, **kw)
        t += result[2]
        if (step+result[3]) % 5 == 0:
            events.append(t)
        return result

    ref = ROOT/"new/output/cylindrical/sphere_8192.npz"
    with patch.object(driver,"interval",track):
        run("adaptive", n, "five", OUT, ref)
    path = f"adaptive_{n}_five.npz"
    with np.load(OUT/path) as a, np.load(BASE/path) as b:
        for key in ("points","U","clocks","transfer"):
            np.testing.assert_array_equal(a[key],b[key])
    np.savetxt(OUT/f"times_{n}.txt",events)
    return events


def matched(n):
    events = record(n)
    m, U, gamma = initial("adaptive", n, "global")
    initial_sum = U[:,[0,2,4]].sum(axis=0)
    transfer = np.zeros(3)
    t = residual = 0.
    steps = splits = merges = 0
    p_min = .1

    def boundary(mesh, q, mask):
        return np.broadcast_to([1., 0., 0., 0., .1], (mask.sum(),5))

    # Keep ordinary global moving timesteps, shortening the last one
    # before each recorded remap. All split and merge choices stay local.
    with patch.object(mr,"potential",zero):
        for index, stop in enumerate(events+[END["adaptive"]]):
            while t < stop:
                dt = min(stop-t, rz_flux.local_timestep(m,U,gamma,potential=zero).min())
                m, U, b = cyl.step(m,U,dt,gamma,boundary=boundary,potential=zero,
                                   _region=mr.Region(True),budget=True)
                transfer += [b["mass_out"],b["angular_out"],b["energy_out"]]
                assert not b["hlle_cells"] and not b["shared_heat"]
                t += dt
                steps += 1
            if index < len(events):
                score = np.where(np.linalg.norm(m.centroid,axis=1)<.7*RADIUS,
                                 m.cross_section/(RADIUS/n)**2,1.)
                m, U, s, d = cyl.adapt(m,U,lambda gas:score,1.,remap_order=2)
                splits += s
                merges += d
            q = cyl.primitive(m,U,gamma)
            p_min = min(p_min,q[:,4].min())
            delta = U[:,[0,2,4]].sum(axis=0)+transfer-initial_sum
            residual = max(residual, np.max(abs(delta)/np.maximum(abs(initial_sum),1.)))
    assert t == END["adaptive"] and residual < 1.e-11 and p_min>0.
    path = OUT/f"adaptive_{n}_matched.npz"
    np.savez_compressed(path,points=m.points,U=U,q=q,volume=m.volume,transfer=transfer)
    base = BASE/f"adaptive_{n}_global.npz"
    five = OUT/f"adaptive_{n}_five.npz"
    row = dict(n=n,events=len(events),global_steps=steps,splits=splits,merges=merges,
               budget=residual,min_p=p_min,L1_8192=projected(path,OUT.relative_to(HERE))["L1_8192"])
    for key,a,b in (("original",base,five),("matched",path,five),("change",base,path)):
        row.update({key+"_"+field:value for field,value in differences(a,b).items()})
    print(row,flush=True)
    with (OUT/f"matched_{n}.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=row)
        writer.writeheader()
        writer.writerow(row)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("n",type=int,nargs="+")
    for n in p.parse_args().n:
        matched(n)
