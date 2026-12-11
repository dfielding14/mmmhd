"""Check the blast norms against a third, twice-finer independent spherical calculation."""
import csv
from pathlib import Path
from unittest.mock import patch

import numpy as np
from movingmesh.benchmarks import validate_cylindrical as radial
from movingmesh.cylmesh import Mesh
from movingmesh.benchmarks.validate_fast_rz import SCALE, RADIUS, ROOT
from compare import shells, read

HERE = Path("output/moving_interface")
ref = HERE/"radial"
ref.mkdir(parents=True, exist_ok=True)

if __name__=="__main__":
    with patch.object(radial,"ROOT",ref):
        summary = radial.sphere(16384)
        assert summary["min_pressure"]>0 and summary["energy_residual"]<1.e-11
        print(summary,flush=True)
    rows = []
    for n in (128,256):
        for case in ("blast","adaptive"):
            for mode in ("global","five"):
                filename = HERE/"rz"/f"{case}_{n}_{mode}.npz"
                rec = read(filename.with_suffix(".csv"))
                with np.load(filename) as data:
                    mesh = Mesh.sphere(data["points"],RADIUS,128,incremental=True)
                    mass = data["U"][:,0]
                geom = shells.edge_moments(mesh)
                row = dict(case=case,n=n,mode=mode)
                for count in (4096,8192,16384):
                    folder = ref if count==16384 else ROOT/"new/output/cylindrical"
                    with np.load(folder/f"sphere_{count}.npz") as d:
                        assert float(d["time"])==radial.BLAST_TIME
                        projection = shells.project(mesh,geom,SCALE*d["edges"],d["rho"])
                        momentum = d["U"][:,1].sum()
                    np.testing.assert_allclose(projection.sum(),mesh.volume.sum(),rtol=3.e-12)
                    row[f"L1_{count}"] = abs(mass-projection).sum()/projection.sum()
                    row[f"momentum_{count}"] = float(rec["momentum"])/momentum-1.
                print(case,n,mode,*[float(row[f"L1_{k}"]) for k in (4096,8192,16384)],flush=True)
                rows.append(row)
    with (ref/"summary.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
