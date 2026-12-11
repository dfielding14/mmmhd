"""Record complete numerical states in the standard hydro suite as per-step hashes."""
import csv
import hashlib
from pathlib import Path
import sys

import movingmesh
import numpy as np
from movingmesh.benchmarks import validation

folder = Path("output/standard_compare").resolve()/sys.argv[1]
expected = folder if sys.argv[1] == 'old' else Path.cwd()
assert Path(movingmesh.__file__).resolve().parents[1] == expected
print(movingmesh.__file__)
step = validation.step
with (folder/"hydro_steps.csv").open('w', newline='') as f:
    table = csv.writer(f)
    table.writerow(("cells","geometry","dt","points","volume","U"))
    def checked(mesh, U, dt, *args, **kwargs):
        new, V = step(mesh, U, dt, *args, **kwargs)
        assert np.isfinite(V).all()
        digests = [hashlib.sha256(np.asarray(x).tobytes()).hexdigest() for x in (new.points,new.volume,V)]
        table.writerow((len(V),type(new).__name__,float(dt).hex(),*digests))
        return new, V
    validation.step = checked
    validation.main()
