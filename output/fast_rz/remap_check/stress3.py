"""Isolate the effect of degenerate GEOS line fragments on reference centroids."""

from unittest.mock import patch
import numpy as np
from movingmesh import cylindrical as cyl
from movingmesh.cylmesh import Mesh
from movingmesh.cgm import GAMMA
from tests.test_local_remap import totals, phi
from movingmesh import adapt
import shapely

missed = []
orig = adapt._ring_centers


def corrected(polygons, centers):
    mask = shapely.get_type_id(polygons) != 3
    polys = polygons.copy()
    for j in np.flatnonzero(mask):
        coll = shapely.get_parts(polygons[j])
        pieces = coll[shapely.area(coll) > 0]
        missed.append(len(pieces))
        assert len(pieces) == 1
        polys[j] = pieces[0]
    return orig(polys, centers)


rng = np.random.default_rng(179)
peak = [0, 0, 0, 0]
ncheck = 0
for rep in range(30):
    n = rng.integers(80, 381)
    pts = rng.uniform([0, -0.96], [0.96, 0.96], (n, 2))
    pts = pts[np.linalg.norm(pts, axis=1) < 0.96]
    m = Mesh.sphere(pts, 1.0, 32, incremental=True)
    for it in range(8):
        n = len(m.points)
        q = np.column_stack(
            (rng.uniform(0.1, 5, n), rng.normal(0, 0.25, (n, 3)), rng.uniform(1, 8, n))
        )
        U = cyl.conserved(m, q, GAMMA)
        vals = rng.choice([0.1, 0.2, 1, 3], n)
        prot = rng.random(n) < 0.1
        kw = dict(remap_order=2, protected=prot, potential=phi)
        a, A, s, r = cyl.adapt(m, U, lambda _: vals, 1.0, **kw)
        err = max(abs(totals(a, A) - totals(m, U)) / np.maximum(1.0, abs(U).sum(0)))
        assert err < 1.0e-13
        peak[0] = max(peak[0], err)
        if it == 0:
            m2 = Mesh.sphere(m.points, 1.0, 32)
            b, B, s2, r2 = cyl.adapt(m2, U, lambda _: vals, 1.0, **kw)
            assert (s, r) == (s2, r2)
            peak[1] = max(peak[1], abs(a.points - b.points).max())
            peak[2] = max(peak[2], abs(A - B).max())
            with patch.object(adapt, "_ring_centers", corrected):
                _, checked, _, _ = cyl.adapt(m2, U, lambda _: vals, 1.0, **kw)
            peak[3] = max(peak[3], abs(A - checked).max())
        m = a
        ncheck += 1
print(
    "sweeps",
    ncheck,
    "peak (scaled_budget, coordinate, unmodified_reference, polygon_only_reference)",
    peak,
)

print("malformed", len(missed), "max distinct polygons", max(missed, default=0))
