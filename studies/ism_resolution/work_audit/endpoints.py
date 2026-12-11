"""Compare the tracer-weighted energy decomposition and instantaneous face powers."""
import csv
from pathlib import Path
import numpy as np

from replay import OUT, powers
from movingmesh import hydro
from movingmesh.superbubble import build, weights


def endpoint(path):
    with np.load(path / "final.npz") as s:
        mesh = build(s["points"])
        U = np.column_stack((s["U"], s["tag"]))
        f = U[:, 4] / U[:, 0]
        e = U[:, 3]
        k = .5 * np.sum(U[:, 1:3]**2, axis=1) / U[:, 0]
        # Instantaneous face geometry at the snapshot, without the finite-step GCL correction.
        motion, _, _ = hydro._motion(mesh, U, s["gamma"])
        p = np.asarray(powers(U / mesh.volume[:, None], s["gamma"], mesh.i, mesh.j,
                              *mesh.face_vectors(), mesh.normal, mesh.area, mesh.speed(motion)))
        return np.array([s["pressure_work"], (1-f)@e, (1-f)@k, (1-f)@(e-k), f@e,
                         f@weights(mesh), *p])


rows = []
for n, root in [(96, "superbubble_ism96_work"), (192, "superbubble_ism192")]:
    for scheme in ("mass", "thermal"):
        directory = Path("output") / root / scheme
        a = endpoint(directory/"driven") - endpoint(directory/"control")
        assert abs(a[1]-a[2]-a[3]) < 1e-12
        rows.append([n, scheme, *a])
OUT.mkdir(parents=True, exist_ok=True)
with (OUT/"endpoints.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow("n scheme W_f ambient_dE ambient_dK ambient_dU tag_E source_f "
                    "power_f power_capped_f power_T10 power_T30 power_T100".split())
    writer.writerows(rows)
