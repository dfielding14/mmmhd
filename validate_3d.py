"""Oriented edge and face checks, wave convergence and nonlinear 3D MHD tests."""

import argparse
import csv
import warnings
from math import fsum
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix

from movingmesh import hydro, mhd
from movingmesh.mesh import build
from movingmesh.riemann import conserved, primitive

ROOT = Path("output/ct3d_validation")
EPS = np.finfo(float).eps
GAMMA = 5 / 3
OBLIQUE = ("linear_fast", "linear_alfven", "slow", "entropy")


def audit(data):
    """Rebuild the discrete curl and divergence directly from the snapshot."""
    i, j = data["face_i"], data["face_j"]
    f, e, sign = data["segment_face"], data["segment_edge"], data["segment_sign"]
    a, b = data["edge_start"], data["edge_end"]
    v, phi = data["volume"], data["face_flux"]
    ne = len(a)
    assert len(sign) == len(f) == len(e) and np.all(abs(sign) == 1)
    faces = np.arange(len(i))
    D = coo_matrix(
        (np.repeat([1, -1], len(i)), (np.r_[i, j], np.tile(faces, 2))), shape=(len(v), len(i))
    ).tocsr()
    C = coo_matrix((sign, (f, e)), shape=(len(i), ne)).tocsr()
    ends = coo_matrix(
        (np.repeat([-1, 1], ne), (np.tile(np.arange(ne), 2), np.r_[a, b])), shape=(ne, len(data["vertex"]))
    ).tocsr()
    assert (D @ C).nnz == (C @ ends).nnz == 0
    np.testing.assert_array_equal(C @ data["edge_winding"], 0.0)
    xyz, L = data["vertex"], np.asarray(data["box"])
    np.testing.assert_allclose(v.sum(), np.prod(np.broadcast_to(L, 3)), rtol=2.0e-13)
    p = xyz[a[e]] + data["segment_lift"] * L
    q = xyz[b[e]] + (data["segment_lift"] + data["edge_winding"][e]) * L
    base = np.flatnonzero(np.r_[True, np.diff(f) != 0])
    center = p[base][f]
    area = 0.5 * np.add.reduceat(sign[:, None] * np.cross(p - center, q - center), base, axis=0)
    np.testing.assert_allclose(area, data["face_area"][:, None] * data["face_normal"], atol=1.0e-13)
    np.testing.assert_allclose(D @ area, 0.0, atol=1.0e-13)
    flux = C @ data["edge_integral"] + area @ data["mean_field"]
    scale = abs(C) @ abs(data["edge_integral"]) + abs(area) @ abs(data["mean_field"])
    # The independent chart subtracts lifted coordinates in a different order.
    tol = 64 * EPS * (scale + L.max() * np.linalg.norm(data["mean_field"]) * np.sqrt(data["face_area"]))
    assert np.all(abs(phi - flux) <= tol)
    pieces = np.split(phi[D.indices] * D.data, D.indptr[1:-1])
    balance = np.array([fsum(entry) for entry in pieces])
    unsigned = np.array([fsum(abs(entry)) for entry in pieces])
    assert np.all(abs(balance) <= 64 * EPS * unsigned)
    np.testing.assert_allclose(v @ data["B"], v.sum() * data["mean_field"], rtol=2.0e-13, atol=2.0e-13)
    return np.divide(abs(balance), unsigned, out=np.zeros(len(v)), where=unsigned > 0).max()


def wave(x, time=0.0):
    # Circular polarization along the (1,1,1) body diagonal.
    n = np.ones(3) / np.sqrt(3)
    u = np.array([1.0, -1.0, 0.0]) / np.sqrt(2)
    phase = 2 * np.pi * (x.sum(1) - np.sqrt(3) * time)
    return 0.1 * (np.cos(phase)[:, None] * u + np.sin(phase)[:, None] * np.cross(n, u))


def oblique_mode(case, x, time=0.0):
    """All eight primitives and a periodic potential for a diagonal linear eigenmode."""
    normal = np.ones(3) / np.sqrt(3)
    u = np.array([1.0, -1.0, 0.0]) / np.sqrt(2)
    transverse = np.sqrt(2) * u + 0.5 * np.cross(normal, u)
    background = np.r_[1.0, np.zeros(3), 1 / GAMMA, normal + transverse]
    if case in ("slow", "linear_fast"):
        # a = B_n = 1, |B_t| = 1.5 gives c_fast = 2 and c_slow = 0.5.
        speed = 0.5 if case == "slow" else 2.0
        dB = transverse * speed**2 / (speed**2 - 1.0)
        delta = np.r_[1.0, speed * normal - dB / speed, 1.0, dB]
        if case == "linear_fast":
            delta /= 2.0  # unit normal velocity and transverse field amplitudes
    elif case == "linear_alfven":
        speed = 1.0
        dB = np.cross(normal, transverse) / 1.5
        delta = np.r_[0.0, -dB, 0.0, dB]
    elif case == "entropy":
        speed = 1.0
        background[1:4] = normal
        delta = np.r_[1.0, np.zeros(7)]
    else:
        raise ValueError(case)
    k = 2 * np.pi * np.sqrt(3)
    phase = k * (x @ normal - speed * time)
    q = background + 1.0e-5 * np.cos(phase[:, None]) * delta
    a = -1.0e-5 / k * np.sin(phase[:, None]) * np.cross(normal, delta[5:])
    return q, a, background[5:], 2 * np.pi / (k * speed)


def mode_coefficient(case, x, q, volume):
    """Volume-weighted cosine and sine fit at the current cell centroids."""
    crests = oblique_mode(case, np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]))[0]
    mode = (crests[0] - crests[1]) / 2
    signal = (q - crests.mean(0)) @ mode / (mode @ mode)
    phase = 2 * np.pi * x.sum(1)
    basis = np.column_stack((np.ones(len(x)), np.cos(phase), np.sin(phase)))
    w = np.sqrt(volume)
    _, c, s = np.linalg.lstsq(w[:, None] * basis, w * signal, rcond=None)[0]
    return c + 1j * s


def conduction(n):
    """Project the thermal operator onto an oblique Fourier mode on a skewed grid."""
    field, _, _ = initial("fast", n)
    m = field.mesh
    mode = np.array([1.0, 1.0, 0.0])
    T = 1.0 + 0.2 * np.sin(2 * np.pi * (m.centroid @ mode))
    q = np.zeros((len(T), 5))
    q[:, 0], q[:, 4] = 1.0 / T, 1.0
    amplitude = T - m.volume @ T
    scale = (2 * np.pi) ** 2 * (mode @ mode) * (m.volume @ amplitude**2)
    w = np.zeros_like(m.points)
    row = dict(case="conduction", n=n)
    for name, B in (("along", mode), ("oblique", [1.0, 0.0, 0.0]), ("across", [1.0, -1.0, 0.0])):
        f = mhd.Field3D(m, w, B, geometry=field.geometry)
        U = mhd.conserved(f, q, GAMMA)
        face, rate = mhd._transport(f, U, m.volume, GAMMA, 0.0, 0.0, 1.0)
        dt = 0.8 / rate
        args = (f, U, mhd.primitive(f, U, GAMMA), w, GAMMA, m.speed(w))
        rhs = mhd._rhs(*args, face, None, dt)[0] - mhd._rhs(*args, None, None, dt)[0]
        np.testing.assert_allclose(rhs.sum(0), 0.0, atol=2.0e-12)
        updated = T + dt * (GAMMA - 1) * rhs[:, 4] / U[:, 0]
        assert updated.max() <= T.max() + 1.0e-13 and updated.min() >= T.min() - 1.0e-13
        row[name] = float(-(amplitude @ rhs[:, 4]) / scale)
    print(row, flush=True)
    return row


def mesh3d(n, seed=71):
    ijk = np.indices((n, n, n)).reshape(3, -1).T
    points = (ijk + 0.5 + np.random.default_rng(seed).uniform(-0.19, 0.19, ijk.shape)) / n
    return build(points)


def gauge(n):
    """A pure continuum gradient isolates spurious curl from interpolation."""
    mesh = mesh3d(n)
    k = 2 * np.pi * np.ones(3)
    a = np.cos(mesh.points @ k)[:, None] * k / (k @ k)
    field = mhd.Field3D(mesh, a)
    rms = np.sqrt(mesh.volume @ (field.B**2).sum(1))
    _, relative = field.divergence()
    assert np.isfinite(rms) and relative.max() <= 64 * EPS
    independent = audit(dict(**field.snapshot(), volume=mesh.volume, box=mesh.box))
    row = dict(case="gauge", n=n, rms_B=rms, peak_relative=relative.max(), independent=independent)
    print(row, flush=True)
    return row


def acoustic(n):
    """One period of a linear sound wave along the body diagonal."""
    mesh = mesh3d(n)
    amplitude = 1.0e-5
    end = 1.0 / np.sqrt(3.0)

    def exact(mesh):
        delta = amplitude * np.cos(2 * np.pi * mesh.centroid.sum(1))
        return np.column_stack(
            (1.0 + delta, np.tile(delta[:, None] / np.sqrt(3.0), (1, 3)), 1 / GAMMA + delta)
        )

    U = np.asarray(conserved(exact(mesh), GAMMA)) * mesh.volume[:, None]
    total = U.sum(0)
    t = steps = 0
    while t < end:
        dt = min(end - t, hydro.timestep(mesh, U, GAMMA))
        mesh, U = hydro.step(mesh, U, dt, GAMMA)
        t += dt
        steps += 1
    np.testing.assert_allclose(U.sum(0), total, rtol=0.0, atol=1.0e-12)
    q = np.asarray(primitive(U / mesh.volume[:, None], GAMMA))
    err = (mesh.volume @ abs(q - exact(mesh))).max() / amplitude
    row = dict(case="acoustic", n=n, time=t, steps=steps, error=err)
    print(row, flush=True)
    return row


def initial(case, n, seed=71):
    mesh = mesh3d(n, seed)
    points = mesh.points
    q = np.tile([1.0, 0.0, 0.0, 0.0, 1.0], (len(points), 1))
    a = np.zeros_like(points)
    mean = np.zeros(3)
    if case == "alfven":
        mean[:] = 1.0 / np.sqrt(3)
        a = -wave(points) / (2 * np.pi * np.sqrt(3))
        q[:, 1:4] = -wave(mesh.centroid)
        q[:, 4] = 0.3
        end = 1.0 / np.sqrt(3)
    elif case == "fast":
        mean[1] = 1.0
        delta = 1.0e-5 * np.cos(2 * np.pi * mesh.centroid[:, 0])
        q[:, 0] += delta
        q[:, 1] = np.sqrt(2) * delta
        q[:, 4] = 1 / GAMMA + delta
        a[:, 2] = -1.0e-5 * np.sin(2 * np.pi * points[:, 0]) / (2 * np.pi)
        end = 1.0 / np.sqrt(2)
    elif case in OBLIQUE:
        _, a, mean, end = oblique_mode(case, points)
        q = oblique_mode(case, mesh.centroid)[0][:, :5]
    elif case == "blast":
        q[:, 4] = np.where(np.linalg.norm(mesh.centroid - 0.5, axis=1) < 0.18, 10.0, 0.1)
        mean[:] = [1.0, 0.5, 0.25]
        end = 0.05
    else:
        raise ValueError(case)
    field = mhd.Field3D(mesh, a, mean)
    return field, mhd.conserved(field, q, GAMMA), end


def errors(case, field, q, t):
    x = field.mesh.centroid
    if case == "alfven":
        b = wave(x, t)
        diff = np.column_stack((q[:, 5:] - field.mean - b, q[:, 1:4] + b, q[:, 0] - 1.0)) / 0.1
    elif case == "fast":
        d = 1.0e-5 * np.cos(2 * np.pi * (x[:, 0] - np.sqrt(2) * t))
        diff = np.column_stack((q[:, 0] - 1.0 - d, q[:, 1] - np.sqrt(2) * d, q[:, 6] - 1.0 - d)) / 1.0e-5
    elif case in OBLIQUE:
        diff = (q - oblique_mode(case, x, t)[0]) / 1.0e-5
    else:
        return 0.0
    return np.max(field.mesh.volume @ abs(diff))


def remap_cycle(n):
    """Change neighbors twice in each direction with no physical time evolution."""
    field, U, _ = initial("alfven", n)
    total = U.sum(0)
    splits = merges = 0
    peak = 0.0
    row = dict(case="remap", n=n)
    for index, scale in enumerate((None, 0.25, 5.0, 0.25, 5.0)):
        if scale is not None:
            field, U, s, d = mhd.adapt(field, U, "mass", scale / n**3, remap_order=2)
            assert (s if scale < 1 else d) > 0
            splits += s
            merges += d
        m = field.mesh
        np.testing.assert_allclose(U.sum(0), total, atol=2.0e-13, rtol=0.0)
        peak = max(peak, audit(dict(**mhd.snapshot(field, U), volume=m.volume, box=m.box)))
        if index in (0, 4):
            stage = "initial" if index == 0 else "final"
            perturbation = field.B - field.mean
            row[stage + "_error"] = np.max(m.volume @ abs(perturbation - wave(m.centroid))) / 0.1
            row[stage + "_power"] = m.volume @ (perturbation**2).sum(1) / 0.01
    row.update(splits=splits, merges=merges, peak_relative=peak)
    print(row, flush=True)
    return row


def run(case, n):
    field, U, end = initial(case, n)
    return evolve(case, n, field, U, GAMMA, end, ROOT)


def evolve(case, n, field, U, gamma, end, folder):
    """Advance an unforced periodic problem and audit the saved edge/face graph."""
    orig = U.T.copy().sum(1)
    t = 0.0
    history = []
    retries = 0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        while True:
            div, rel = field.divergence()
            residual = np.max(abs(U.T.copy().sum(1) - orig))
            q = mhd.primitive(field, U, gamma)
            err = errors(case, field, q, t)
            magnetic = mhd.magnetic_energy(field, U).sum()
            history.append(
                [t, max(abs(div)), max(rel), residual, q[:, 4].min(), err, q[:, 0].min(), magnetic]
            )
            assert (
                residual < 1.0e-11 * field.mesh.box_volume and max(rel) < 64 * EPS and np.isfinite(q).all()
            )
            if t >= end:
                break
            dt = min(mhd.timestep(field, U, gamma), end - t)
            for k in range(10):
                try:
                    field, U = mhd.step(field, U, dt, gamma)
                    break
                except FloatingPointError:
                    if k == 9:
                        raise
                    retries += 1
                    dt *= 0.5
            t += dt
    assert all("local first-order HLLE" in str(w.message) for w in caught)
    mesh = field.mesh
    history = np.array(history)
    path = folder / f"{case}_{n}.npz"
    np.savez_compressed(
        path,
        **mhd.snapshot(field, U),
        points=mesh.points,
        volume=mesh.volume,
        centroid=mesh.centroid,
        box=mesh.box,
        gamma=gamma,
        q=q,
        time=t,
        history=history,
    )
    with np.load(path) as data:
        check = audit(data)
    row = dict(
        case=case,
        n=n,
        time=t,
        steps=len(history) - 1,
        retries=retries,
        fallbacks=len(caught),
        min_pressure=history[:, 4].min(),
        peak_divB=history[:, 1].max(),
        peak_relative=history[:, 2].max(),
        independent=check,
        conservation=history[:, 3].max(),
        error=history[-1, 5],
        worst_error=history[:, 5].max(),
    )
    print(row, flush=True)
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "case",
        choices=("fast", "alfven", *OBLIQUE, "blast", "conduction", "acoustic", "remap", "gauge"),
    )
    parser.add_argument("n", type=int, nargs="+")
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True, parents=True)
    table = ROOT / f"{args.case}.csv"
    rows = {}
    if table.exists():
        with table.open() as f:
            rows = {int(row["n"]): row for row in csv.DictReader(f)}
    for n in args.n:
        if args.case == "conduction":
            rows[n] = conduction(n)
        elif args.case == "acoustic":
            rows[n] = acoustic(n)
        elif args.case == "remap":
            rows[n] = remap_cycle(n)
        elif args.case == "gauge":
            rows[n] = gauge(n)
        else:
            rows[n] = run(args.case, n)
        with table.open("w") as f:
            w = csv.DictWriter(f, fieldnames=rows[n])
            w.writeheader()
            w.writerows(rows[k] for k in sorted(rows))
