"""Compare two piecewise constant solutions on the exact intersections of their rings."""
import csv

import numpy as np
import shapely as sh

from movingmesh.cylmesh import Mesh
from movingmesh.benchmarks.validate_fast_rz import ROOT


def state(filename):
    with np.load(filename) as d:
        m = Mesh.sphere(d['points'],5.,128,incremental=not filename.stem.endswith('_ref'))
        np.testing.assert_allclose(m.volume,d['volume'],atol=1.e-14,rtol=1.e-8)
        cells = m.polygons
        rings = sh.linearrings(np.vstack(cells),indices=np.repeat(np.arange(len(cells)),list(map(len,cells))))
        polygons = sh.polygons(rings)
        assert np.all(sh.is_valid(polygons))
        return polygons, d['q'], d['volume']


def differences(a,b):
    left, x, v = state(a)
    right, y, w = state(b)
    i,j = sh.STRtree(right).query(left)
    # Snap roundoff-separated shared edges before forming GEOS intersections.
    intersection = sh.intersection(left[i],right[j],grid_size=10.*2.**-46)
    area = sh.area(intersection)
    keep = area>0.
    i,j = i[keep],j[keep]
    volume = 2*np.pi*area[keep]*sh.get_x(sh.centroid(intersection[keep]))
    assert np.all(volume>0)
    miss = 0.
    for ids, expected in ((i,v),(j,w)):
        actual = np.bincount(ids,weights=volume,minlength=len(expected))
        miss = max(miss,abs(expected-actual).sum()/expected.sum())
        np.testing.assert_allclose(actual,expected,rtol=1.e-8,atol=1.e-13)
    assert miss < 1.e-11
    result = dict(volume_error=miss)
    for name,key in [('density',0),('pressure',4),('velocity',slice(1,4)),('magnetic',slice(5,8)),('Bphi',6)]:
        if x.shape[1]==5 and name in ('magnetic','Bphi'):
            continue
        norm = abs if isinstance(key,int) else lambda z: np.linalg.norm(z,axis=1)
        scale = v@norm(x[:,key])
        if scale > 0.:
            result[name] = volume@norm(x[i,key]-y[j,key])/scale
    return result


def record(case,n,left,right):
    def path(mode):
        folder = "far" if mode.startswith("far") else "rz"
        return ROOT/f"{folder}/{case}_{n}_{mode}.npz"
    if not path(right).exists() or not path(left).exists():
        return
    row = dict(case=case,n=n,left=left,right=right,**differences(path(left),path(right)))
    rows.append(row)
    print(case,n,left,right,*(f"{k}={v:.5g}" for k,v in list(row.items())[4:]),flush=True)


if __name__ == '__main__':
    rows = []
    for n in (16,32,64):
        for case in ("magblast","torsion"):
            for other in ("mesh","jax"):
                record(case,n,"ref",other)
    for n in (16,32,64,128):
        for case in ("blast","adaptive"):
            for other in ("ref","jax","five"):
                record(case,n,"global",other)
            if n>=32:
                record(case,n,"global","farfive")
    with (ROOT/'overlap.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
