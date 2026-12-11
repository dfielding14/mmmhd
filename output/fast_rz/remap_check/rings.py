from pathlib import Path
import numpy as np
from movingmesh.cylmesh import Mesh
from movingmesh import cylindrical as cyl
from movingmesh.cgm import GAMMA


def exercise(label, p, radius, segments, rounds):
    rng = np.random.default_rng(730)
    m = Mesh.sphere(p, radius, segments, incremental=True)
    f = m.length[m.inside]
    q = np.array([1.2, 0.1, 0.7, -0.2, 0.001])
    U = cyl.conserved(m, np.tile(q, (len(m.points), 1)), GAMMA)
    ledger = U.sum(0)
    print(
        label,
        "size",
        len(U),
        "shortest",
        min(f),
        "edges <1.e-10",
        np.count_nonzero(f < 1e-10),
    )
    total = 0
    fallbacks = int(m.geometry_fallback)
    peak_err = peak_q = 0.0
    for i in range(rounds):
        n = len(U)
        scores = np.ones(n)
        kk = rng.choice(n, size=n // 4 if i % 2 else 6, replace=False)
        scores[kk[::2]] = 2.5
        scores[kk[1::2]] = 0.125
        a, A, s, r = cyl.adapt(m, U, lambda _: scores, 1.0, remap_order=2)
        total += s + r
        assert len(A) == n + s - r
        err = np.max(abs(A.sum(0) / ledger - 1))
        qerr = np.max(abs(cyl.primitive(a, A, GAMMA) - q))
        peak_err = max(peak_err, err)
        peak_q = max(peak_q, qerr)
        fallbacks += int(a.geometry_fallback)
        m, U = a, A
    print(
        "rounds",
        rounds,
        "operations",
        total,
        "peak ledger",
        peak_err,
        "peak primitive",
        peak_q,
        "fallbacks",
        fallbacks,
    )
    assert peak_err < 5e-14 and peak_q < 4e-12


for jitter in (0.0, 1.0e-10):
    th = (np.arange(24) + 0.5) * np.pi / 24 - np.pi / 2
    r = np.geomspace(0.01, 0.95, 24)
    p = (
        r[:, None, None] * np.column_stack((np.cos(th), np.sin(th)))[None, :, :]
    ).reshape(-1, 2)
    p[::5, 0] += jitter
    exercise(f"concentric {jitter}", p, 1.0, 96, 24)
for folder in ("returnmix", "heat_only"):
    path = next((Path("output/subsonic") / folder).rglob("initial.npz"))
    with np.load(path) as data:
        exercise(
            folder, data["points"], float(data["outer"]), int(data["segments"]), 10
        )
