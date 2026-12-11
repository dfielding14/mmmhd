"""Run a periodic 2D or 3D driven box from a perturbed unstable equilibrium."""

import argparse
import csv
from functools import partial
from pathlib import Path

import numpy as np

from . import mhd
from .adapt import adapt, measure
from .hydro import step, timestep
from .mesh import build
from .riemann import conserved
from .sources import MODES, MODES3D, advance_ou, kick
from .transport import label

GAMMA = 5 / 3


def initial(n, rng, dim=2):
    if dim not in (2, 3):
        raise ValueError("Periodic boxes require two or three dimensions")
    grid = np.indices((n,) * dim).reshape(dim, -1).T
    mesh = build((grid + 0.5 + rng.uniform(-0.1, 0.1, grid.shape)) / n)
    q = np.zeros((n**dim, dim + 2))
    q[:, 0] = np.exp(0.05 * rng.normal(size=n**dim))
    q[:, 0] /= mesh.volume @ q[:, 0]
    q[:, -1] = 1
    return mesh, np.asarray(conserved(q, GAMMA)) * mesh.volume[:, None]


def run(n=24, end=0.6, criterion="thermal", target=None, drive=2., correlation=0.2,
        cooling_time=0.025, seed=7, output=None, conductivity=0., viscosity=0., magnetic_field=None,
        remap_order=1, dim=2, parallel_conductivity=0.):
    """Evolve in a unit box. The refinement target stays fixed throughout."""
    if magnetic_field is None and parallel_conductivity != 0:
        raise ValueError("Field-aligned conduction requires a magnetic field")
    if remap_order not in (1, 2):
        raise ValueError("Remap order must be 1 or 2")
    if (n < 4 or not 0 < end < np.inf or not 0 < correlation < np.inf
            or not cooling_time > 0 or not 0 <= drive < np.inf):
        raise ValueError("Require n >= 4, positive times and finite nonnegative driving")
    ic_seed, drive_seed = np.random.SeedSequence(seed).spawn(2)
    mesh, U = initial(n, np.random.default_rng(ic_seed), dim)
    # A common physical clock keeps the driving realization independent of CFL steps.
    rng = np.random.default_rng(drive_seed)
    interval = correlation / 32
    tick = 1
    coeff = rng.normal(size=(2, len(MODES3D if dim == 3 else MODES)))
    name = "custom" if callable(criterion) else criterion
    magnetic = magnetic_field is not None
    if magnetic:
        grid, U = mhd.magnetize(mesh, U, magnetic_field)
        limit_dt, evolve, refine = mhd.timestep, mhd.step, mhd.adapt
        source = partial(mhd.apply_source, kick)
    else:
        grid = mesh
        limit_dt, evolve, refine, source = timestep, step, adapt, kick
    initial_values = measure(mhd.gas(grid, U) if magnetic else U, criterion)
    if target is None:
        target = initial_values.mean()
    if not np.isfinite(target) or target <= 0:
        raise ValueError("Refinement target must be finite and positive")
    root = "output/mhd" if magnetic else "output"
    if dim == 3:
        root += "/3d"
    folder = Path(output) if output is not None else Path(root) / name
    folder.mkdir(parents=True, exist_ok=True)
    t = work = heat = 0.
    count = splits = merges = 0
    energy_col = 4 if magnetic else -1
    energy0 = U[:, energy_col].sum()
    transport = dict(conductivity=conductivity, viscosity=viscosity)
    if magnetic:
        transport["parallel_conductivity"] = parallel_conductivity
    limit = limit_dt(grid, U, GAMMA, **transport)

    with (folder / "history.csv").open("w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["step", "time", "cells", "mass", "px", "py", "energy", "thermal",
                      "work", "net_heat", "energy_residual", "splits", "merges"]
                     + (mhd.HISTORY if magnetic else ["pz"] if dim == 3 else []))
        while True:
            energy = U[:, energy_col].sum()
            fluid = mhd.gas(grid, U) if magnetic else U
            total = U.sum(axis=0)
            extra = mhd.diagnostics(grid, U) if magnetic else total[3:dim+1]
            log.writerow([count, t, len(U), *total[:3], total[energy_col], measure(fluid, "thermal").sum(),
                          work, heat, energy - energy0 - work - heat, splits, merges, *extra])
            if t >= end:
                break
            if t >= tick * interval:
                coeff = advance_ou(coeff, interval, correlation, rng)
                tick += 1
            if count:
                limit = limit_dt(grid, U, GAMMA, **transport)
            dt = min(limit, cooling_time / 4, min(end, tick * interval) - t)
            # Retry a failed hydro predictor or corrector without consuming random draws.
            for attempt in range(9):
                first, w1, h1 = source(grid, U, coeff, dt / 2, GAMMA, drive, cooling_time)
                try:
                    grid, U = evolve(grid, first, dt, GAMMA, **transport)
                    break
                except FloatingPointError:
                    if attempt == 8:
                        raise
                    dt *= 0.5
            U, w2, h2 = source(grid, U, coeff, dt / 2, GAMMA, drive, cooling_time)
            work += w1 + w2
            heat += h1 + h2
            t += dt
            count += 1
            if count % 5 == 0:
                grid, U, ns, nm = refine(grid, U, criterion, target, remap_order=remap_order)
                splits += ns
                merges += nm

    mesh = grid.mesh if magnetic else grid
    np.savez(folder / "final.npz", points=mesh.points, volume=mesh.volume, centroid=mesh.centroid,
             U=fluid, time=t, gamma=GAMMA, box=mesh.box, target=target, criterion=name,
             n=n, dim=dim, seed=seed, drive=drive, cooling_time=cooling_time, correlation=correlation,
             parallel_conductivity=label(parallel_conductivity),
             conductivity=label(conductivity), viscosity=label(viscosity), remap_order=remap_order,
             **(mhd.snapshot(grid, U) if magnetic else {}))
    print(f"{name}  t={t:.4f}  {count} steps  {len(U)} cells  "
          f"{splits} splits  {merges} merges  energy residual={energy-energy0-work-heat:.2e}")
    return grid, U


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=24, help="initial cells along each side")
    parser.add_argument("--dim", type=int, choices=(2, 3), default=2)
    parser.add_argument("--end", type=float, default=0.6, help="final time")
    parser.add_argument("--criterion", choices=["thermal", "mass"], default="thermal")
    parser.add_argument("--remap-order", type=int, choices=(1, 2), default=1)
    parser.add_argument("--target", type=float, help="fixed per-cell target (default is the initial mean)")
    parser.add_argument("--drive", type=float, default=2., help="ensemble rms acceleration")
    parser.add_argument("--correlation", type=float, default=0.2, help="driving correlation time")
    parser.add_argument("--cooling-time", type=float, default=0.025, help="temperature relaxation time")
    parser.add_argument("--conductivity", type=float, default=0., help="Fourier thermal conductivity")
    parser.add_argument("--parallel-conductivity", type=float, default=0.,
                        help="additional conductivity along the magnetic field")
    parser.add_argument("--viscosity", type=float, default=0., help="dynamic shear viscosity")
    parser.add_argument("--magnetic-field", type=float, nargs=3, metavar=("BX", "BY", "BZ"),
                        help="uniform initial field in units with magnetic permeability one")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path, help="directory for history.csv and final.npz")
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
