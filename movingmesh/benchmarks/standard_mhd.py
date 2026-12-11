"""Standard nonlinear MHD problems on fully three-dimensional moving meshes."""

import argparse
import csv
from pathlib import Path

import numpy as np

from movingmesh import mhd
from movingmesh.mesh import build
from movingmesh.benchmarks.validate_3d import GAMMA, evolve, mesh3d
from movingmesh.benchmarks.validate_mhd import rotating_profile

ROOT = Path("output/mhd_benchmarks")
SPATIAL = ROOT / "spatial"
AXIS = np.array([-1.0, 0.0, 1.0]) / np.sqrt(2)
RADIUS = 0.3
B0 = 1.0e-3


def loop_radius(x):
    # The cylinder winds once in both x and z. Its nearest image is unique for R < 1/sqrt(8).
    u = ((x[:, 0] + x[:, 2] + 0.5) % 1 - 0.5) / np.sqrt(2)
    v = x[:, 1] % 1 - 0.5
    return np.hypot(u, v)


def tube_states(case):
    """Return (rho, vx, vy, vz, p, Bx, By, Bz), gamma, final time and length of a single tube."""
    if case == "brio":
        return np.array([[1, 0, 0, 0, 1, 0.75, 1, 0], [0.125, 0, 0, 0, 0.1, 0.75, -1, 0]]), 2.0, 0.1, 1.0
    q = np.array([[1.08, 1.2, 0.01, 0.5, 0.95, 2, 3.6, 2], [1.0, 0.0, 0.0, 0.0, 1.0, 2.0, 4.0, 2.0]])
    q[:, 5:] /= np.sqrt(4 * np.pi)
    return q, GAMMA, 0.2, 1.5


def rj_solution():
    """Solve the seven Rankine-Hugoniot jumps for the two-shock-pair branch of RJ2a."""
    from scipy.optimize import root

    ends, gamma, _, _ = tube_states("rj2a")
    bx = ends[0, 5]
    # Approximate plateaus and speeds from a separate 1D HLL run select the shock branch.
    middle = np.array(
        [
            [1.490, 0.606, 0.112, 0.557, 1.656, 1.438, 0.799],
            [1.491, 0.606, 0.220, 0.300, 1.658, 1.571, 0.486],
            [1.634, 0.575, 0.048, 0.247, 1.932, 1.412, 0.438],
            [1.473, 0.575, 0.048, 0.247, 1.932, 1.412, 0.438],
            [1.309, 0.534, -0.183, 0.176, 1.586, 1.610, 0.499],
            [1.309, 0.534, -0.095, -0.047, 1.584, 1.508, 0.754],
        ]
    )
    guess = np.r_[middle.ravel(), -0.959, 0.144, 0.257, 0.572, 0.905, 1.028, 2.264]

    def unpack(x):
        inside = np.insert(x[:-7].reshape(6, 7), 5, bx, axis=1)
        return np.vstack((ends[0], inside, ends[1])), x[-7:]

    def residual(x):
        q, speeds = unpack(x)
        rho, u, v, w, p, _, by, bz = q.T
        pm = 0.5 * (bx**2 + by**2 + bz**2)
        e = p / (gamma - 1) + pm + 0.5 * rho * (u**2 + v**2 + w**2)
        U = np.array([rho, rho * u, rho * v, rho * w, e, by, bz])
        F = np.array(
            [
                rho * u,
                rho * u * u + p + pm - bx**2,
                rho * u * v - bx * by,
                rho * u * w - bx * bz,
                (e + p + pm) * u - bx * (bx * u + by * v + bz * w),
                u * by - bx * v,
                u * bz - bx * w,
            ]
        )
        return (np.diff(F) - speeds * np.diff(U)).ravel()

    solution = root(residual, guess, tol=1.0e-12)
    q, speeds = unpack(solution.x)
    assert solution.success and abs(residual(solution.x)).max() < 1.0e-12
    assert np.all(np.diff(speeds) > 0) and q[:, [0, 4]].min() > 0
    # Check the Lax inequalities on all four shocks and both sided speeds on the other waves.
    rho, u, p = q[:, [0, 1, 4]].T
    a2 = gamma * p / rho
    ca = bx / np.sqrt(rho)
    d = a2 + (q[:, 5:] ** 2).sum(1) / rho
    cf = np.sqrt(0.5 * (d + np.sqrt(d**2 - 4 * a2 * ca**2)))
    cs = np.sqrt(a2) * ca / cf
    characteristics = u + np.array([-cf, -ca, -cs, np.zeros_like(u), cs, ca, cf])
    left, right = np.diag(characteristics), np.diag(characteristics, 1)
    assert np.all(left[::2] > speeds[::2]) and np.all(right[::2] < speeds[::2])
    for values in (left, right):
        np.testing.assert_allclose(values[1::2], speeds[1::2], rtol=0.0, atol=1.0e-11)
    return q, speeds


def initial(case, n, *, stretched=False, seed=71, tube_jitter=0.05):
    if case in ("brio", "rj2a"):
        assert n % 4 == 0
        cross = n // 4 if stretched else 4
        shape = (n, cross, cross)
        grid = np.indices(shape).reshape(3, -1).T
        jitter = np.random.default_rng(seed).uniform(-tube_jitter, tube_jitter, grid.shape)
        # Keep four active transverse layers on each axis. Shrinking the
        # periodic cross section with dx keeps the cell shapes nearly cubic.
        mesh = (
            build((grid + 0.5 + jitter) / shape)
            if stretched
            else build((grid + 0.5 + jitter) / n, np.array(shape) / n)
        )
        states, gamma, time, length = tube_states(case)
        x = mesh.centroid[:, 0] % 1
        q = states[((x < 0.25) | (x >= 0.75)).astype(int), :5]
        # A second interface closes the periodic box. Score only the one at x = 3/4.
        X = mesh.points[:, 0]
        ramp = np.where(X < 0.25, X, np.where(X < 0.75, 0.5 - X, X - 1.0))
        mean = states[:, 5:].mean(0)
        a = ramp[:, None] * np.cross([1.0, 0.0, 0.0], states[0, 5:] - mean)
        end = time / (2 * length)
    else:
        mesh = mesh3d(n, seed)
        a, mean = np.zeros_like(mesh.points), np.zeros(3)
        if case == "loop":
            q = np.tile([1.0, 1.0, 1.0, 2.0, 1.0], (len(a), 1))
            a = B0 * np.maximum(RADIUS - loop_radius(mesh.points), 0.0)[:, None] * AXIS
            gamma, end = GAMMA, 1.0
        else:
            q, a[:, 2], mean[0], gamma, end = rotating_profile(case, mesh.points, mesh.centroid)
    field = mhd.Field3D(mesh, a, mean)
    return field, mhd.conserved(field, q, gamma), gamma, end


def run(case, n, folder, *, stretched=False):
    field, U, gamma, end = initial(case, n, stretched=stretched)
    row = evolve(case, n, field, U, gamma, end, folder)
    del row["error"], row["worst_error"]
    with np.load(folder / f"{case}_{n}.npz") as z:
        h = z["history"]
        assert h[-1, 0] == end and np.all(h[:, [4, 6]] > 0)
        row.update(cells=len(U), min_density=h[:, 6].min(), magnetic_ratio=h[-1, 7] / h[0, 7])
    return row


def sweep(n):
    """Repeat the magnetic reversal on independently perturbed 4:1 meshes."""
    folder = ROOT / "stretched" / "sweep"
    folder.mkdir(exist_ok=True, parents=True)
    with (folder / f"summary_{n}.csv").open("w", newline="") as f:
        writer = None
        for jitter in (5, 10, 15, 20):
            for seed in range(20):
                field, U, gamma, end = initial(
                    "brio", n, stretched=True, seed=seed, tube_jitter=jitter / 100
                )
                name = f"jitter{jitter:02}_seed{seed:02}"
                row = evolve(name, n, field, U, gamma, end, folder)
                del row["error"], row["worst_error"]
                row.update(seed=seed, jitter=jitter / 100, initial_max_By=abs(field.B[:, 1]).max())
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
                f.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("brio", "rj2a", "rotor", "vortex", "loop", "sweep"))
    parser.add_argument("n", type=int, nargs="+")
    parser.add_argument("--stretched", action="store_true", help="4:1 cell stress test for shock tubes")
    args = parser.parse_args()
    if args.case == "sweep":
        for n in args.n:
            sweep(n)
        raise SystemExit
    tube = args.case in ("brio", "rj2a")
    if args.stretched and not tube:
        parser.error("--stretched requires a shock tube")
    folder = ROOT / ("stretched" if args.stretched else "tubes") if tube else SPATIAL
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / f"{args.case}.csv"
    rows = {}
    if path.exists():
        with path.open() as f:
            rows = {int(r["n"]): r for r in csv.DictReader(f)}
    for n in args.n:
        rows[n] = run(args.case, n, folder, stretched=args.stretched)
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[n])
            writer.writeheader()
            writer.writerows(rows[k] for k in sorted(rows))
