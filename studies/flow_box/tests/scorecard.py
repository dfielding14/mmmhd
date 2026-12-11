"""Compare trial costs and actual cell cuts for the matched short hot runs."""
import numpy as np
from movingmesh.analysis.flow_interface import ROOT, case_folder, cut_statistics, face_statistics, snapshot, vertical_cuts
from movingmesh.analysis.flow_waves import write_table
from movingmesh.problems.rotating_flow import checkpoints
from movingmesh.cgm import TCIRC, Flow

names = ("coarse", "mass15", "mass3", "thermal", "exposed", "capped")
rows = []
baseline = None
for name in names:
    folder = case_folder(ROOT, "tests/"+name, .1)
    h = np.genfromtxt(folder/"history.csv", names=True, delimiter=",")
    with np.load(folder/"initial.npz") as z:
        if baseline is None:
            baseline = (z["points"], z["U"], h[-1]["updates"])
        np.testing.assert_array_equal(z["points"], baseline[0])
        np.testing.assert_array_equal(z["U"], baseline[1])
    f = Flow(.1)
    assert h[-1]["time"] == 2.5*TCIRC
    cuts, surface = [], []
    for snap in checkpoints(folder)[2:]:
        mesh, q, age = snapshot(snap)
        cuts.extend(vertical_cuts(mesh, q))
        surface.append(face_statistics(mesh, q))
    a, b = h[128], h[-1]
    sink = (b["mass_star"]-a["mass_star"])/(b["time"]-a["time"])/f.mdot
    row = dict(run=name, first=1., last=2.5, sink=sink, cells=int(b["cells"]), steps=int(b["step"]),
               updates=int(b["updates"]), cost=b["updates"]/baseline[2], seconds=b["seconds"],
               splits=int(b["splits"]), merges=int(b["merges"]),
               max_budget=max(abs(h[k+"_error"]).max() for k in ("mass","angular","energy")),
               **cut_statistics(cuts),
               **{k: np.mean([x[k] for x in surface]) for k in surface[0]})
    rows.append(row)
    print(name,*(f"{k}={row[k]:.4g}" for k in ("cost","sink","h_hot","h_cold","coverage","direct","direct_area")))
write_table(ROOT/"diagnostics"/"pilot_targets.csv",rows)
