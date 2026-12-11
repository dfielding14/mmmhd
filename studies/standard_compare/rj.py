"""Apply the existing RJ2a tube states and Rankine-Hugoniot solution in planar CT."""
from pathlib import Path
import sys
import warnings
from unittest.mock import patch
import numpy as np
import movingmesh
from movingmesh.mesh import build
from movingmesh import mhd
from movingmesh.ct import Field
from movingmesh.benchmarks.standard_mhd import tube_states, rj_solution
from movingmesh.benchmarks import validate_mhd as suite

mode = sys.argv[1]
base = Path("output/standard_compare").resolve()
package = base/'old' if mode == 'old' else Path.cwd()
assert Path(movingmesh.__file__).resolve().parents[1] == package
print(movingmesh.__file__, flush=True)
out = base/mode/'output/rj'
out.mkdir(parents=True,exist_ok=True)
q0, gamma, t, L = tube_states("rj2a")
plateaus, speeds = rj_solution()


def planar(case,n):
    shape = (n,n//4)
    sites = np.indices(shape).reshape(2,-1).T
    sites = (sites+.5+np.random.default_rng(71).uniform(-.05,.05,sites.shape))/shape
    m = build(sites)
    x = m.centroid[:,0]%1
    state = q0[((x<.25)|(x>=.75)).astype(int)]
    x = m.points[:,0]
    ramp = np.where(x<.25,x,np.where(x<.75,.5-x,x-1))
    mean = q0[:,5:7].mean(axis=0)
    f = Field(m, ramp*(q0[0,6]-mean[1]),mean)
    return f,mhd.conserved(f,state[:,[0,1,2,3,4,7]],gamma),gamma,t/(2*L)


def error(case,field,q,reference):
    x = field.mesh.centroid[:,0]%1
    keep = x >= .5
    exact = plateaus[np.searchsorted(t*speeds,(x[keep]-.75)*2*L)]
    return np.average(abs(q[keep]-exact),axis=0,weights=field.mesh.volume[keep])


with patch.multiple(suite,ROOT=out,initial=planar,errors=error):
    rows = []
    for n in (32,64,128,256):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            row = suite.run("rj2a",n)
        assert all("local first-order HLLE" in str(w.message) for w in caught)
        row["fallbacks"] = len(caught)
        rows.append(row)
        suite.write_rows("rj.csv",rows)
    assert np.all(np.diff([r["max_L1"] for r in rows]) < 0.)
