"""Exploit the length/time similarity of source-free Euler to move only the cut.

Halve L and t, so the fixed r=2 clock threshold is at 4 in the original
coordinates. Crossing times and the mesh in units of the blast radius agree.
Verify this by repeating the corresponding global runs from scratch.
"""
import csv
from itertools import product
from unittest.mock import patch
import numpy as np
from movingmesh.benchmarks import validate_fast_rz as v
from shells import compare

out = v.ROOT/'far'
out.mkdir(parents=True, exist_ok=True)
ref = v.ROOT/'new/output/cylindrical/sphere_8192.npz'
rows = []
for n, case in product((32,64,128), ("blast","adaptive")):
    for mode in ('global','five'):
        with (patch.multiple(v, RADIUS=2.5, SCALE=5.), patch.dict(v.END, {case:.35}),
              patch.object(v.driver, "TCIRC", v.driver.TCIRC/2)):
            row = v.run(case,n,mode,out,ref)
        # Convert the saved output back into the units of the main experiment.
        source = out/f"{case}_{n}_{mode}.npz"
        with np.load(source) as d:
            data = {k:d[k] for k in d.files}
        for k in ['points','initial_sites','centroid']:
            data[k] *= 2.
        for k in ['volume','U','initial_U','transfer']:
            data[k] *= 8.
        # The angular momentum vanishes everywhere.
        assert np.all(data['U'][:,2] == 0.)
        with np.load(v.ROOT/f"rz/{case}_{n}_global.npz") as d:
            np.testing.assert_array_equal(data['initial_sites'],d['initial_sites'])
            np.testing.assert_allclose(data['initial_U'],d['initial_U'],rtol=1.e-12)
            if mode == 'global':
                for key in ("initial_U","points","U","volume","clocks"):
                    np.testing.assert_array_equal(data[key],d[key])
                print(case,n,"rescaled global run matches exactly",flush=True)
        dest = out/f"{case}_{n}_far{mode}.npz"
        np.savez_compressed(dest,**data)
        result = compare(dest,True)
        rows.append({**row,**result,'t':2*row['t'],'cut_r':2*row['cut_r']})
        with (out/'summary.csv').open('w',newline='') as f:
            table = csv.DictWriter(f, fieldnames=rows[0])
            table.writeheader()
            table.writerows(rows)
