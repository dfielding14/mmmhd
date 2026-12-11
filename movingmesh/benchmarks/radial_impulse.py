"""Replay the matched radial winds to integrate pressure force independently."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.integrate import cumulative_trapezoid

from movingmesh import superbubble as wind
from movingmesh.benchmarks.radial_convergence import END, GAMMA, ROOT, conductivity


def replay(folder, n, scheme):
    history = []

    def sample(t, mesh, U):
        m, p, E, tag = U.T
        P = (GAMMA - 1) * (E - 0.5 * p * p / m) / mesh.volume
        # The wave has not reached the wall. Its pressure cancels the
        # force of the unperturbed medium across the full radial domain.
        assert abs(P[-1] - 1.0) < 1.0e-9 and abs(p[-1] / m[-1]) < 1.0e-9
        force = np.diff(mesh.area) @ (P - 1.0)
        ambient = (1.0 - tag / m) * p
        outside = mesh.centroid[:, 0] >= 0.3
        history.append((t, force, p.sum(), (tag / m) @ p, ambient[outside].sum(), ambient[~outside].sum()))

    source = ROOT / "order2" / str(n) / scheme
    wind.run(
        scheme,
        n=n,
        radial=True,
        end=END,
        conductivity=conductivity,
        remap_order=2,
        output=folder,
        observe=sample,
    )
    with (
        np.load(folder / scheme / "driven" / "final.npz") as replayed,
        np.load(source / "driven" / "final.npz") as old,
    ):
        for key in ("points", "volume", "U", "tag", "time", "initial_id", "pressure_work"):
            np.testing.assert_array_equal(old[key], replayed[key])
    t, F, p, ej, outer, inner = np.array(history).T
    np.testing.assert_allclose(inner + outer + ej, p, rtol=0.0, atol=2.0e-15)
    impulse = cumulative_trapezoid(F, t, initial=0.0)
    assert t[0] == 0 and t[-1] == END and np.all(np.diff(t) > 0)
    with np.load(source / "control" / "final.npz") as ctrl:
        assert np.sum(abs(ctrl["U"][:, 1])) < 1.0e-10
    np.savez_compressed(
        ROOT / f"impulse_{scheme}.npz",
        time=t,
        force=F,
        impulse=impulse,
        total=p,
        ejecta=ej,
        ambient_outside=outer,
        ambient_inside=inner,
    )
    return dict(
        scheme=scheme,
        n=n,
        pressure_impulse=impulse[-1],
        radial_momentum=p[-1],
        ejecta=ej[-1],
        ambient_outside=outer[-1],
        ambient_inside=inner[-1],
        relative_error=impulse[-1] / p[-1] - 1.0,
        peak_error=max(abs(impulse - p)) / p[-1],
    )


if __name__ == "__main__":
    with (ROOT / "matched.csv").open() as f:
        cases = [(int(r["n"]), r["scheme"]) for r in csv.DictReader(f)]
    assert [s for n, s in cases] == list(wind.SCHEMES)
    with TemporaryDirectory() as tmp:
        rows = [replay(Path(tmp), n, s) for n, s in cases]
    with (ROOT / "impulse.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
