from pathlib import Path
from time import perf_counter
import numpy as np
from movingmesh.problems.rotating_flow import refine
from movingmesh.cylmesh import Mesh
from movingmesh.cgm import Flow, potential, GAMMA
from movingmesh.cylindrical import primitive



def ledger(mesh, U):
    result = U.copy()
    result[:, 4] += potential(*mesh.centroid.T) * U[:, 0]
    return result.sum(0)


def run(m, U, **kw):
    counters = dict(remap=0, deferred=0)
    t = perf_counter()
    n, V, s, r = refine(flow, m, U, counters=counters, **kw)
    total = perf_counter() - t
    print(
        "  t",
        round(total * 1e3, 2),
        "s+m",
        s,
        r,
        "c",
        counters,
        "err",
        np.max(abs((ledger(n, V) - ledger(m, U)) / np.abs(U).sum(0))),
        "minp",
        primitive(n, V, GAMMA)[:, 4].min(),
    )
    return n, V


flow = Flow(0.1)
for folder in ("returnmix", "heat_only", "mass_six"):
    for f in (24,):
        path = next((Path("output/subsonic") / folder).rglob(f"half_orbit_{f}.npz"))
        with np.load(path) as data:
            U = data["U"]
            args = data["points"], float(data["outer"]), int(data["segments"])
            kw = dict(
                resolution=int(data["resolution"]),
                shell_cap=int(data["shell_cap"]),
                thermal_weight=float(data["thermal_weight"]),
                thermal_radius=float(data["thermal_radius"]),
            )
            print(path, len(U))
            r = Mesh.sphere(*args)
            m = Mesh.sphere(*args, incremental=True)
            a, A = run(r, U, **kw)
            b, B = run(m, U, **kw)
            print(
                "  points",
                abs(a.points - b.points).max(),
                "state maxrel",
                (abs(A - B) / np.maximum(abs(A), abs(A[:, :1]) * 1e-2)).max(0),
                "abs l1",
                abs(A - B).sum(0) / abs(A).sum(0),
            )
            print(
                "  max_abs_by_field",
                abs(A - B).max(0),
                "num_changed",
                (np.max(abs(A - B), axis=1) > 1.0e-10).sum(),
            )
