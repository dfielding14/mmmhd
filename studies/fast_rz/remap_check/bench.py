from pathlib import Path
from time import perf_counter
from statistics import median
import numpy as np
from movingmesh.cylmesh import Mesh
from movingmesh.cgm import Flow
from movingmesh.problems.rotating_flow import refine
import cProfile
import pstats

flow = Flow(0.1)
for folder in ("returnmix", "heat_only", "mass_six"):
    path = next((Path("output/subsonic") / folder).rglob("half_orbit_24.npz"))
    with np.load(path) as data:
        U = data["U"]
        args = data["points"], float(data["outer"]), int(data["segments"])
        kw = dict(
            resolution=int(data["resolution"]),
            shell_cap=int(data["shell_cap"]),
            thermal_weight=float(data["thermal_weight"]),
            thermal_radius=float(data["thermal_radius"]),
        )
        m = Mesh.sphere(*args, incremental=True)
        rebuild = m.rebuild
        cache = {}

        def remember(points, *, old_index):
            if len(points) not in cache:
                cache[len(points)] = rebuild(points, old_index=old_index)
            else:
                assert np.array_equal(points, cache[len(points)].points)
            return cache[len(points)]

        m.rebuild = remember
        times = []
        for i in range(31):
            t = perf_counter()
            a, A, s, r = refine(flow, m, U, **kw)
            times.append(1e3 * (perf_counter() - t))
        print(folder, len(U), s, r, "ms excluding geometry", median(times[1:]))
        if folder == "returnmix":
            with cProfile.Profile() as prof:
                for i in range(15):
                    a, A, s, r = refine(flow, m, U, **kw)
            pstats.Stats(prof).strip_dirs().sort_stats("tottime").print_stats(24)
