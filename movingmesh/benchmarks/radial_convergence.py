"""Fixed-grid spherical reference and matched adaptive wind convergence study."""

import argparse
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from movingmesh import superbubble as wind
from movingmesh.box import GAMMA

ROOT = Path("output/radial_convergence")
CHI = 1.0e-4
END = 0.05


def conductivity(rho, temperature):
    """Hold thermal diffusivity fixed, with T = P/rho."""
    return rho * CHI / (GAMMA - 1)


def _fixed_rate(q, r, edges, area, volume):
    """Independent Eulerian reference. Monotonized central slopes and HLLE."""
    left = jnp.diff(q[:, :3], axis=0) / jnp.diff(r)[:, None]
    central = (q[2:, :3] - q[:-2, :3]) / (r[2:] - r[:-2])[:, None]
    a, b = left[:-1], left[1:]
    slope = jnp.where(
        a * b > 0, jnp.sign(a) * jnp.minimum(abs(central), 1.5 * jnp.minimum(abs(a), abs(b))), 0.0
    )
    slope = jnp.pad(slope, ((1, 1), (0, 0)))
    lo = q[:, :3] + slope * (edges[:-1] - r)[:, None]
    hi = q[:, :3] + slope * (edges[1:] - r)[:, None]
    mirror = jnp.array([1.0, -1.0, 1.0])

    def physical(state):
        d, v, p = state.T
        e = p / (GAMMA - 1) + 0.5 * d * v**2
        U = jnp.stack((d, d * v, e), axis=1)
        F = jnp.stack((d * v, d * v * v + p, (e + p) * v), axis=1)
        c = jnp.sqrt(GAMMA * p / d)
        return U, F, v - c, v + c

    ul, fl, al, bl = physical(jnp.vstack((mirror * lo[0], hi)))
    ur, fr, ar, br = physical(jnp.vstack((lo, mirror * hi[-1])))
    sl, sr = jnp.minimum(0.0, jnp.minimum(al, ar)), jnp.maximum(0.0, jnp.maximum(bl, br))
    F = (sr[:, None] * fl - sl[:, None] * fr + (sl * sr)[:, None] * (ur - ul)) / (sr - sl)[:, None]
    tag = jnp.pad(q[:, 3], 1, mode="edge")
    flux = area[:, None] * jnp.column_stack((F, F[:, 0] * jnp.where(F[:, 0] > 0, tag[:-1], tag[1:])))
    force = jnp.diff(area) * q[:, 2] + (2 * volume - r * jnp.diff(area)) * slope[:, 2]
    return (-jnp.diff(flux, axis=0)).at[:, 1].add(force)


@jax.jit
def _integrate(U, r, edges, area, V, shares, power, end, chi, cfl):
    # Carry both losses and gains through the same source split as the moving solver.
    def source(U, dt):
        return wind._source(U, V, (power * dt) * shares, dt, wind.COOLING, 0.025)

    def state(U):
        mass, mom, energy, tag = U.T
        v = mom / mass
        p = (GAMMA - 1) * (energy - 0.5 * mom * v) / V
        rho = mass / V
        return jnp.stack((rho, v, p, tag / mass), axis=1)

    def rate(q):
        k = q[:, 0] / (GAMMA - 1) * chi
        face = area[1:-1] / ((edges[1:-1] - r[:-1]) / k[:-1] + (r[1:] - edges[1:-1]) / k[1:])
        heat = jnp.pad(face * jnp.diff(q[:, 2] / q[:, 0]), 1)
        return _fixed_rate(q, r, edges, area, V).at[:, 2].add(jnp.diff(heat))

    def advance(args):
        t, step, U, loss, gain, minimum = args
        q = state(U)
        signal = jnp.abs(q[:, 1]) + jnp.sqrt(GAMMA * q[:, 2] / q[:, 0])
        h = jnp.diff(edges)
        dt = jnp.minimum(end - t, cfl / jnp.max(1.5 * signal / h + 6 * chi / h**2))
        first, l1 = source(U, 0.5 * dt)
        qa = state(first)
        k1 = rate(qa)
        qb = state(first + dt * k1)
        result, l2 = source(first + 0.5 * dt * (k1 + rate(qb)), 0.5 * dt)
        limit = jnp.minimum(jnp.min(qa[:, ::2]), jnp.min(qb[:, ::2]))
        return (
            t + dt,
            step + 1,
            result,
            loss + jnp.maximum(l1, 0.0) + jnp.maximum(l2, 0.0),
            gain + jnp.maximum(-l1, 0.0) + jnp.maximum(-l2, 0.0),
            jnp.minimum(minimum, limit),
        )

    init = (0.0, 0, U, jnp.zeros_like(V), jnp.zeros_like(V), 1.0)
    return jax.lax.while_loop(lambda a: (a[0] < end) & (a[-1] > 0), advance, init)


def reference(n, *, power=wind.POWER, end=END, chi=CHI, cfl=0.6):
    if n < 16 or chi <= 0 or not 0 < cfl <= 0.8 or end <= 0:
        raise ValueError("Require n >= 16, positive chi, duration and 0 < cfl <= 0.8")
    mesh, U = wind.initial(n, radial=True)
    E0 = U[:, 2].sum()
    start = perf_counter()
    result = _integrate(
        U, mesh.centroid[:, 0], mesh.edges, mesh.area, mesh.volume, wind.weights(mesh), power, end, chi, cfl
    )
    t, steps, U, loss, gain, minimum = map(np.asarray, result)
    wall = perf_counter() - start
    assert t == end and minimum > 0 and np.isfinite(U).all() and U[:, 0].min() > 0
    assert np.all(U[:, 2] > 0.5 * U[:, 1] ** 2 / U[:, 0])
    assert U[:, -1].min() >= -1.0e-15 and np.all(U[:, -1] <= U[:, 0] + 1.0e-15)
    residual = U[:, 2].sum() - E0 - power * end + loss.sum() - gain.sum()
    assert abs(residual) < 2.0e-11
    np.testing.assert_allclose(U[:, -1].sum(), power * end * (GAMMA - 1) / wind.WIND_T, atol=1.0e-13)
    np.testing.assert_allclose((U[:, 0] - U[:, -1]).sum(), mesh.volume.sum(), atol=1.0e-12, rtol=0.0)
    p = wind.ambient_response(mesh.centroid, U)[0]
    print(
        f"Eulerian {n:6d}  {int(steps)} steps  p={p:.9g}  E={U[:, 2].sum() - E0:.9g}  "
        f"residual={residual:.2e}  {wall:.1f} s",
        flush=True,
    )
    return dict(
        points=mesh.points,
        centroid=mesh.centroid,
        volume=mesh.volume,
        U=U[:, :-1],
        tag=U[:, -1],
        gamma=GAMMA,
        n=n,
        power=power,
        time=t,
        steps=steps,
        chi=chi,
        ambient_pr=p,
        retained=U[:, 2].sum() - E0,
        residual=residual,
        radiated=loss,
        heating=gain,
        cfl=cfl,
        wall_s=wall,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=int, nargs="+")
    parser.add_argument("--moving", type=int, nargs="+")
    parser.add_argument("--schemes", choices=wind.SCHEMES, nargs="+", default=wind.SCHEMES)
    parser.add_argument("--orders", type=int, choices=(1, 2), nargs="+", default=(1, 2))
    parser.add_argument("--source-mesh", choices=wind.SOURCE_MESHES, default="standard")
    parser.add_argument(
        "--t-star", type=float, default=wind.T_STAR, help="Crossover temperature for the mixed criteria"
    )
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    for n in args.reference or ():
        np.savez(ROOT / f"reference{n}.npz", **reference(n))
    for n in args.moving or ():
        for scheme in args.schemes:
            for order in args.orders:
                for control in (False, True):
                    wind.run(
                        scheme,
                        n=n,
                        radial=True,
                        end=END,
                        remap_order=order,
                        source_mesh=args.source_mesh,
                        control=control,
                        conductivity=conductivity,
                        t_star=args.t_star,
                        output=ROOT / f"order{order}" / str(n),
                    )
