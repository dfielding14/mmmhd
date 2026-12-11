"""Reproducible moving-mesh CT benchmarks and independent face-flux audits."""

import argparse
import csv
import warnings
from math import fsum
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from movingmesh import mhd
from movingmesh.ct import Field
from movingmesh.mesh import build

ROOT = Path("output/mhd_validation")
EPS = np.finfo(float).eps


def audit(data):
    """Use the serialized orientation, fluxes and volumes, independently of Field."""
    v, phi = data["volume"], data["face_flux"]
    i, j = data["face_i"], data["face_j"]
    p, q = data["face_start"], data["face_end"]
    mean = data["mean_field"]
    length = float(data["box"]) if "box" in data else 1.
    assert len(i) == len(j) == len(phi) == len(p) == len(q)
    assert np.isfinite(phi).all() and np.isfinite(v).all() and np.all(v > 0)
    # Check the incidence identity for every (cell, vertex), even at B = 0.
    # The cell–vertex key exceeds signed int32 above 32,768 planar cells.
    nv = np.int64(len(data["vertex"]))
    assert min(i.min(), j.min(), p.min(), q.min()) >= 0
    assert max(i.max(), j.max()) < len(v) and max(p.max(), q.max()) < nv
    starts = np.r_[i*nv+p, j*nv+q]
    ends = np.r_[i*nv+q, j*nv+p]
    np.testing.assert_array_equal(np.sort(starts), np.sort(ends))
    winding = data["face_winding"]
    np.testing.assert_array_equal(winding, np.rint(winding))
    for shift in winding.T:
        np.testing.assert_array_equal(np.bincount(i, shift, len(v)), np.bincount(j, shift, len(v)))
    ds = data["vertex"][q] - data["vertex"][p] + length*winding
    expected = data["vertex_a"][q]-data["vertex_a"][p] + ds @ [-mean[1], mean[0]]
    scale = max(abs(data["vertex_a"]).max(), length*abs(mean).max())
    np.testing.assert_allclose(phi, expected, rtol=0., atol=16*EPS*scale)
    np.testing.assert_allclose(v.sum(), length**2, rtol=2e-13)
    np.testing.assert_allclose(v @ data["Bxy"], mean*length**2, atol=2e-13, rtol=2e-13)
    cells, oriented = np.r_[i, j], np.r_[phi, -phi]
    # Sum individual outward fluxes with a different reduction than the solver.
    faces = np.split(oriented[np.argsort(cells)], np.cumsum(np.bincount(cells))[:-1])
    net = np.array([fsum(f) for f in faces])
    unsigned = np.array([fsum(abs(f)) for f in faces])
    assert np.all(abs(net) <= 64*EPS*unsigned)
    rel = np.divide(abs(net), unsigned, out=np.zeros_like(net), where=unsigned > 0)
    return max(abs(net)/v), rel.max()


def brio_reference(n=4096):
    """Independent 1D Eulerian, minmod PLM, two-wave HLL, outflow boundaries."""
    bx = .75
    x = (np.arange(n)+.5)/n
    left = x < .5
    rho, p, by = np.where(left, 1., .125), np.where(left, 1., .1), np.where(left, 1., -1.)
    initial = jnp.array([rho, 0*x, 0*x, p+.5*(bx**2+by**2), by])

    def primitives(u):
        d, mx, my, e, b = u
        p = e-.5*((mx*mx+my*my)/d + bx*bx+b*b)
        return jnp.stack((d, mx/d, my/d, p, b))

    def flux(q):
        d, vx, vy, p, b = q
        pm = .5*(bx*bx+b*b)
        e = p + .5*d*(vx**2+vy**2) + pm
        U = jnp.stack((d, d*vx, d*vy, e, b))
        F = jnp.stack((d*vx, d*vx**2+p+pm-bx*bx, d*vx*vy-bx*b,
                       (e+p+pm)*vx-bx*(vx*bx+vy*b), vx*b-vy*bx))
        return U, F, jnp.sqrt(2*(p+pm)/d)

    def rhs(u):
        q = jnp.pad(primitives(u), ((0, 0), (1, 1)), mode="edge")
        jump = jnp.diff(q, axis=1)
        a, b = jump[:, :-1], jump[:, 1:]
        slope = .5*(jnp.sign(a)+jnp.sign(b))*jnp.minimum(abs(a), abs(b))
        slope = jnp.pad(slope, ((0, 0), (1, 1)))
        l, r = (q+.5*slope)[:, :-1], (q-.5*slope)[:, 1:]
        ul, fl, cl = flux(l)
        ur, fr, cr = flux(r)
        sl = jnp.minimum(0., jnp.minimum(l[1]-cl, r[1]-cr))
        sr = jnp.maximum(0., jnp.maximum(l[1]+cl, r[1]+cr))
        F = (sr*fl-sl*fr+sl*sr*(ur-ul))/(sr-sl)
        return -n*jnp.diff(F, axis=1), jnp.maximum(-sl, sr).max()

    def advance(state):
        t, u = state
        k1, speed = rhs(u)
        dt = jnp.minimum(.4/(n*speed), .1-t)
        k2, _ = rhs(u+dt*k1)
        return t+dt, u+.5*dt*(k1+k2)

    _, u = jax.lax.while_loop(lambda state: state[0] < .1, advance, (0., initial))
    q = np.asarray(primitives(u))
    assert np.isfinite(q).all() and q[[0, 3]].min() > 0
    return x, q


def rotating_profile(case, points, centroid):
    """Shared planar data for the rotor and Orszag–Tang tests, including 3D extrusions."""
    x, y = centroid[:, :2].T
    X, Y = points[:, :2].T
    q = np.zeros((len(x), 5))
    if case == "vortex":
        k = 2*np.pi
        q[:, 0], q[:, 4] = 25/(36*np.pi), 5/(12*np.pi)
        q[:, 1], q[:, 2] = -np.sin(k*y), np.sin(k*x)
        az = (np.cos(k*Y)+.5*np.cos(2*k*X))/(k*np.sqrt(4*np.pi))
        return q, az, 0., 5/3, .5
    radius = np.hypot(x-.5, y-.5)
    taper = np.clip((.115-radius)/.015, 0., 1.)
    q[:, 0], q[:, 4] = 1.+9*taper, 1.
    spin = 2*taper/np.maximum(radius, .1)
    q[:, 1], q[:, 2] = -spin*(y-.5), spin*(x-.5)
    return q, np.zeros(len(x)), 5/np.sqrt(4*np.pi), 1.4, .15


def initial(case, n, jitter=None, seed=472):
    """The shock tube uses two mirrored waves so the square stays periodic."""
    shape = (n, n//4 if case == "brio" else n) if np.isscalar(n) else n
    sites = np.indices(shape).reshape(2, -1).T
    if jitter is None:
        jitter = dict(alfven=.18, vortex=.18, rotor=.18, blast=.15).get(case, 0.)
    sites = (sites+.5+np.random.default_rng(seed).uniform(-jitter, jitter, sites.shape))/shape
    mesh = build(sites)
    x, y = mesh.centroid.T
    X, Y = mesh.points.T
    k = 2*np.pi
    q = np.zeros((len(x), 6))
    q[:, 0] = q[:, 4] = 1.
    gamma = 5/3
    if case == "alfven":
        # Circular polarization, propagation along the box diagonal, one period.
        d = np.array([1., 1.])/np.sqrt(2)
        phase = k*(x+y)
        q[:, 1:3] = .1*np.cos(phase[:, None])*d*[1., -1.]
        q[:, 3] = -.1*np.sin(phase)
        q[:, 4] = .3
        q[:, 5] = -q[:, 3]
        field = Field(mesh, -.1*np.sin(k*(X+Y))/(k*np.sqrt(2)), d)
        end = 1/np.sqrt(2)
    elif case == "fast":
        delta = 1.e-5*np.cos(k*x)
        q[:, 0] += delta
        q[:, 1] = np.sqrt(2)*delta
        q[:, 4] = 1/gamma+delta
        field = Field(mesh, -1.e-5*np.sin(k*X)/k, (0., 1.))
        end = 1/np.sqrt(2)
    elif case == "loop":
        q[:, 1:3] = [2., 1.]
        field = Field(mesh, 1.e-3*np.maximum(.25-np.hypot(X-.5, Y-.5), 0.))
        end = 1.
    elif case == "brio":
        gamma = 2.
        left = (x >= .25) & (x < .75)
        q[:, 0], q[:, 4] = np.where(left, 1., .125), np.where(left, 1., .1)
        a = np.where(X < .25, X, np.where(X < .75, .5-X, X-1.))
        field = Field(mesh, a, (.75, 0.))
        end = .05
    elif case in ("vortex", "rotor"):
        q[:, :5], az, bx, gamma, end = rotating_profile(case, mesh.points, mesh.centroid)
        field = Field(mesh, az, (bx, 0.))
    elif case == "blast":
        gamma = 1.4
        q[:, 4] = np.where(np.hypot(x-.5, y-.5) < .1, 100., .1)
        field = Field(mesh, np.zeros(len(x)), (1., 1.))
        end = .02
    else:
        raise ValueError(case)
    return field, mhd.conserved(field, q, gamma), gamma, end


def errors(case, field, q, reference):
    """Volume-weighted L1 errors in individual primitives, scaled by wave amplitude."""
    mesh = field.mesh
    x, y = mesh.centroid.T
    if case == "alfven":
        phase = 2*np.pi*(x+y)
        c, s = .1*np.cos(phase), .1*np.sin(phase)
        diff = [(q[:, 6]-q[:, 5])/np.sqrt(2)-c, q[:, 7]-s,
                (q[:, 2]-q[:, 1])/np.sqrt(2)+c, q[:, 3]+s, q[:, 0]-1.]
        return np.abs(diff) @ mesh.volume/.1
    if case == "fast":
        d = 1.e-5*np.cos(2*np.pi*x)
        return np.abs([q[:, 0]-1.-d, q[:, 6]-1.-d, q[:, 1]-np.sqrt(2)*d]) @ mesh.volume/1.e-5
    if case == "brio":
        xr, qr = reference
        scaled = 2*(x % 1 - .5)
        keep = scaled >= 0
        weight = mesh.volume[keep]
        return np.array([np.average(abs(q[keep, c]-np.interp(scaled[keep], xr, truth)), weights=weight)
                         for c, truth in zip((0, 1, 2, 4, 6), qr)])
    return np.empty(0)


def run(case, n, reference=None):
    field, U, gamma, end = initial(case, n)
    start = U.T.copy().sum(axis=1)
    initial_magnetic = mhd.magnetic_energy(field, U).sum()
    first_points = field.mesh.points
    t, steps, retries = 0., 0, 0
    history = []
    while True:
        div, rel = field.divergence()
        change = abs(U.T.copy().sum(axis=1)-start).max()
        q = mhd.primitive(field, U, gamma)
        history.append([t, abs(div).max(), rel.max(), change, q[:, 4].min(),
                        mhd.magnetic_energy(field, U).sum()/initial_magnetic])
        assert rel.max() <= 64*EPS and change < 1e-11 and q[:, 4].min() > 0
        if t >= end:
            break
        dt = min(end-t, mhd.timestep(field, U, gamma))
        for attempt in range(10):
            try:
                field, U = mhd.step(field, U, dt, gamma)
                break
            except FloatingPointError:
                if attempt == 9:
                    raise
                dt *= .5
                retries += 1
        t += dt
        steps += 1

    err = errors(case, field, q, reference)
    mesh = field.mesh
    path = ROOT/f"{case}_{n}.npz"
    history = np.asarray(history)
    np.savez_compressed(path, **mhd.snapshot(field, U), box=mesh.box, points=mesh.points,
                        initial_points=first_points, volume=mesh.volume, centroid=mesh.centroid,
                        q=q, gamma=gamma, time=t, errors=err, history=history)
    with np.load(path) as disk:
        _, independent = audit(disk)
    row = dict(case=case, n=n, time=t, steps=steps, retries=retries, min_p=history[:, 4].min(),
               peak_abs_divB=history[:, 1].max(), peak_rel_divB=history[:, 2].max(),
               final_independent_rel=independent, max_conservation_error=history[:, 3].max(),
               magnetic_ratio=history[-1, 5], max_L1=err.max() if err.size else "")
    print(case, n, steps, "steps, peak relative divB %.3g, errors"%(row["peak_rel_divB"]),
          np.round(err, 7), flush=True)
    return row


def benchmarks(fine=False):
    if fine:
        # Compare the 3D extrusions to planar runs at equal spacing and
        # to a finer 2D solution. The basic suite already has vortex_96.
        cases = (("rotor", (12, 16, 24, 32, 96, 192)), ("vortex", (12, 16, 24, 32, 192)))
        for n in (8192, 16384):
            x, q = brio_reference(n)
            np.savez(ROOT/f"reference_{n}.npz", x=x, q=q)
        ref = None
    else:
        cases = (("fast", (12, 24, 48, 96)), ("alfven", (12, 24, 48, 96)),
                 ("brio", (32, 64, 128)), ("loop", (32,)), ("rotor", (48,)),
                 ("blast", (48,)), ("vortex", (96,)))
        ref = brio_reference()
        np.savez(ROOT/"reference.npz", x=ref[0], q=ref[1])
    rows = []
    for case, sizes in cases:
        group = []
        for n in sizes:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                row = run(case, n, ref)
            assert all("local first-order HLLE" in str(w.message) for w in caught)
            row["fallbacks"] = len(caught)
            group.append(row)
        rows.extend(group)
        if case in ("fast", "alfven", "brio"):
            assert np.all(np.diff([r["max_L1"] for r in group]) < 0.)
            assert group[-1]["max_L1"] < (.1 if case == "brio" else .02)
        if case == "loop":
            assert abs(group[-1]["magnetic_ratio"]-1.) < .01
        if case == "blast":
            assert group[-1]["min_p"] > .02
    write_rows("fine.csv" if fine else "benchmarks.csv", rows)


def write_rows(name, rows):
    with (ROOT/name).open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)


def blasts():
    """Count the faces switched to first-order HLLE on accepted RK stages."""
    from unittest.mock import patch

    rhs, step = mhd._rhs, mhd.step
    stages, accepted = [], []

    def counted_rhs(field, U, q, w, gamma, speed, transport, troubled, dt, potential=None):
        m = field.mesh
        count = 0 if troubled is None else np.count_nonzero(troubled[m.i] | troubled[m.j])
        stages.append((count, len(m.i)))
        return rhs(field, U, q, w, gamma, speed, transport, troubled, dt, potential)

    def counted_step(*args):
        stages.clear()
        result = step(*args)
        # A rejected timestep contributes no stages. A local retry replaces
        # the entire previous predictor/corrector pair with its last two calls.
        accepted.extend(stages[-2:])
        return result

    rows = []
    with patch.object(mhd, "_rhs", counted_rhs), patch.object(mhd, "step", counted_step):
        for n in (48, 96, 192):
            accepted.clear()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                row = run("blast", n)
            assert all("local first-order HLLE" in str(w.message) for w in caught)
            assert len(accepted) == 2*row["steps"]
            local, total = np.asarray(accepted).T
            row.update(fallbacks=len(caught), affected_steps=np.count_nonzero(local.reshape(-1, 2).sum(1)),
                       local_faces=local.sum(), total_faces=total.sum(), max_fraction=(local/total).max())
            rows.append(row)
            write_rows("blasts.csv", rows)


def shocks():
    """Repeat the magnetic reversal on square and stretched, perturbed meshes."""
    rows = []
    for nx, ny in ((32, 8), (32, 16), (32, 32), (64, 16)):
        for jitter in (.05, .1, .15, .2):
            for seed in range(20):
                f, U, g, end = initial("brio", (nx, ny), jitter, seed)
                total = U.sum(axis=0)
                t = peak = residual = 0.
                min_p = .1
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    while t < end:
                        dt = min(mhd.timestep(f, U, g), end-t)
                        f, U = mhd.step(f, U, dt, g)
                        t += dt
                        peak = max(peak, f.divergence()[1].max())
                        residual = max(residual, abs(U.sum(axis=0)-total).max())
                        min_p = min(min_p, mhd.primitive(f, U, g)[:, 4].min())
                assert all("local first-order HLLE" in str(w.message) for w in caught)
                assert min_p > 0. and peak < 64*EPS and residual < 1.e-12
                rows.append(dict(nx=nx, ny=ny, jitter=jitter, seed=seed, min_p=min_p,
                                 peak_rel_divB=peak, max_conservation_error=residual, fallbacks=len(caught)))
            print(nx, ny, jitter, "20 seeds passed", flush=True)
    write_rows("stretched_shocks.csv", rows)


def drivers():
    """Pass a magnetized turbulent ISM through all four matched wind pairs."""
    from movingmesh import box, superbubble
    from movingmesh.problems.prepare_ism import prepare

    n = 48
    transport = dict(conductivity=1.e-4, viscosity=1.e-4)
    folder, ism = ROOT/"turbulence", ROOT/"ism48"
    rows = []

    def record(path, residual):
        with np.load(path/"final.npz") as data:
            _, rel = audit(data)
            if "initial_id" in data:
                assert data["initial_id"] == digest
        h = np.genfromtxt(path/"history.csv", names=True, delimiter=",")
        assert h["divB_relative"].max() <= 64*EPS and abs(h[residual]).max() < 1.e-12
        np.testing.assert_allclose(h["Bz_integral"], .1, rtol=0., atol=1.e-12)
        inserted = 0
        if "inserted" in h.dtype.names:
            inserted = int(h["inserted"][-1])
            assert inserted > 0
            np.testing.assert_allclose(h["mass"]-h["mass"][0], h["tag"], atol=1.e-12, rtol=0.)
            for key in ("px", "py", "pz"):
                np.testing.assert_allclose(h[key], h[key][0], atol=1.e-12, rtol=0.)
        rows.append(dict(run=str(path.relative_to(ROOT)), steps=len(h)-1, splits=int(h["splits"][-1]),
                         merges=int(h["merges"][-1]), inserted=inserted, peak_abs_divB=h["divB_max"].max(),
                         peak_rel_divB=h["divB_relative"].max(), final_independent_rel=rel,
                         max_energy_residual=abs(h[residual]).max()))

    box.run(n=n, end=.6, seed=7, magnetic_field=(.25, .07, .1), output=folder, **transport)
    record(folder, "energy_residual")
    prepare(folder/"final.npz", ism, n=n)
    with np.load(ism/"initial.npz") as data:
        audit(data)
        digest = superbubble.initial_id(*superbubble.ism_state(data))
    for scheme in superbubble.SCHEMES:
        for control in (False, True):
            superbubble.run(scheme, n=n, end=.05, control=control, ism=ism/"initial.npz",
                            source_mesh="insert", **transport)
            record(ism/"insert"/scheme/("control" if control else "driven"), "residual")
    write_rows("drivers.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT, help="directory for tables and snapshots")
    suite = parser.add_mutually_exclusive_group()
    suite.add_argument("--drivers", action="store_true", help="run the turbulence and wind suite instead")
    suite.add_argument("--shocks", action="store_true", help="run the randomized shock sweep instead")
    suite.add_argument("--fine", action="store_true", help="run the fine rotor, vortex and Brio references")
    suite.add_argument("--blasts", action="store_true", help="measure first-order face use in 2D blasts")
    args = parser.parse_args()
    ROOT = args.output
    ROOT.mkdir(exist_ok=True, parents=True)
    if args.drivers:
        drivers()
    elif args.shocks:
        shocks()
    elif args.blasts:
        blasts()
    else:
        benchmarks(args.fine)
