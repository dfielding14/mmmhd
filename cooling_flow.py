"""A rotating R-z atmosphere in a cored logarithmic halo, with a cooling-off control."""

import argparse
import csv
from functools import partial
from pathlib import Path

import numpy as np

from movingmesh import cylindrical as cyl
from movingmesh.transport import label

GAMMA = 5/3
CORE = .2
T0 = .4
TMIN = .04
ROOT = Path("output/cooling_flow")
CASES = ("control", "cooling", "free_control", "free_cooling")


def potential(R, z):
    """Static Phi in units with asymptotic circular speed one."""
    return .5*np.log1p((R*R+z*z)/CORE**2)


def atmosphere(R, z, rotation=.6):
    """Isothermal equilibrium. Rotation is a fraction of midplane circular speed."""
    vphi = rotation*R/np.sqrt(CORE**2+R**2)
    rho = np.exp((rotation**2*potential(R, 0.)-potential(R, z))/T0)
    return rho, vphi, T0*rho


def initial(n, rotation, bz):
    m = cyl.Mesh.rz(n, 2*n, rmax=1., zlim=(-1., 1.))
    rho, vphi, p = atmosphere(*m.centroid.T, rotation)
    q = np.column_stack((rho, 0*rho, vphi, 0*rho, p))
    grid = m
    if bz != 0.:
        grid = cyl.Field(m, np.full(len(rho), bz))
        q = np.column_stack((q, np.zeros_like(rho)))
    return grid, cyl.conserved(grid, q, GAMMA)


def cool(grid, U, duration, cooling_time):
    """Exact fixed-density loss proportional to rho^2 sqrt(T/T0), stopped at Tmin."""
    if np.isinf(cooling_time):
        return U, 0.
    q = cyl.primitive(grid, U, GAMMA)
    rho = q[:, 0]
    T = q[:, 4]/rho
    # d sqrt(T/T0)/dt = -rho/(2 t_cool,0). Never heat gas already below Tmin.
    root = np.maximum(np.sqrt(TMIN/T0), np.sqrt(T/T0)-.5*duration*rho/cooling_time)
    loss = U[:, 0]*np.maximum(0., T - T0*root**2)/(GAMMA-1)
    updated = U.copy()
    updated[:, 4] -= loss
    return updated, loss.sum()


def diagnostics(grid, U):
    magnetic = isinstance(grid, cyl.Field)
    m = grid.mesh if magnetic else grid
    q = cyl.primitive(grid, U, GAMMA)
    R, z = m.centroid.T
    r = np.hypot(R, z)
    vr = (R*q[:, 1]+z*q[:, 3])/r
    weight = np.exp(-.5*(r/CORE)**2)
    mass = U[:, 0]
    grav = mass @ potential(R, z)
    return dict(mass=mass.sum(), angular=U[:, 2].sum(), total=U[:, 4].sum()+grav, gravity=grav,
                core_density=mass@weight/(m.volume@weight),
                core_temperature=np.average(q[:, 4]/q[:, 0], weights=weight*mass),
                core_vr=np.average(vr, weights=weight*mass),
                peak_density=q[:, 0].max(), min_temperature=(q[:, 4]/q[:, 0]).min(),
                max_meridional=np.hypot(q[:, 1], q[:, 3]).max(),
                relative_divB=grid.divergence()[1].max() if magnetic else 0.)


def run(n, case, *, end=.6, cooling_time=.8, rotation=.6, bz=0., output=ROOT,
        criterion=None, target=None, conductivity=0., viscosity=0., parallel_conductivity=0.):
    """Evolve one case. The free cases omit the supplied equilibrium in the fluxes."""
    if case not in CASES or not 0 < end < np.inf or not 0 < cooling_time < np.inf:
        raise ValueError("Choose a known case, a positive end time and a positive cooling time")
    if criterion not in (None, "mass", "thermal") or (target is not None and
            (criterion is None or not 0 < target < np.inf)):
        raise ValueError("Choose mass or thermal refinement to set a positive finite target")
    grid, U = initial(n, rotation, bz)
    equilibrium = None if case.startswith("free_") else partial(atmosphere, rotation=rotation)
    tc = cooling_time if case.endswith("cooling") else np.inf
    transport = dict(conductivity=conductivity, viscosity=viscosity, parallel_conductivity=parallel_conductivity)
    model = "hydro" if bz == 0 else f"bz{bz:g}"
    if criterion:
        model = f"{criterion}_{model}"
        # Initially T is uniform, so both criteria select the same initial cells.
        if target is None:
            target = U[:, 0].mean() * (1. if criterion == "mass" else T0/(GAMMA-1))
    directory = Path(output)/model/str(n)/case
    directory.mkdir(parents=True, exist_ok=True)
    state0 = U.copy()
    first = diagnostics(grid, U)
    t = radiated = mass_out = angular_out = energy_out = 0.
    step = splits = merges = 0
    with (directory/"history.csv").open("w", newline="") as f:
        while True:
            d = diagnostics(grid, U)
            row = dict(step=step, time=t, cells=len(U), splits=splits, merges=merges,
                       **d, radiated=radiated, mass_out=mass_out,
                       angular_out=angular_out, energy_out=energy_out,
                       mass_error=(d["mass"]+mass_out-first["mass"])/first["mass"],
                       angular_error=(d["angular"]+angular_out-first["angular"])/first["mass"],
                       energy_error=(d["total"]+radiated+energy_out-first["total"])/first["total"])
            if step == 0:
                writer = csv.DictWriter(f, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            if t >= end:
                break
            dt = min(cyl.timestep(grid, U, GAMMA, potential=potential, **transport), end-t)
            # Strang split. Both half-steps act on gas internal energy only.
            before, loss1 = cool(grid, U, dt/2, tc)
            grid, state, b = cyl.step(grid, before, dt, GAMMA, potential=potential,
                                      equilibrium=equilibrium, budget=True, **transport)
            U, loss2 = cool(grid, state, dt/2, tc)
            radiated += loss1+loss2
            mass_out += b["mass_out"]
            angular_out += b["angular_out"]
            energy_out += b["energy_out"]
            t += dt
            step += 1
            if criterion and step % 5 == 0:
                grid, U, ns, nm = cyl.adapt(grid, U, criterion, target, potential=potential, remap_order=2)
                splits += ns
                merges += nm
    m = grid.mesh if bz != 0 else grid
    np.savez_compressed(directory/"final.npz", points=m.points, volume=m.volume,
                        centroid=m.centroid, U=U, U0=state0, q=cyl.primitive(grid, U, GAMMA),
                        case=case, time=t, rotation=rotation, gamma=GAMMA, core=CORE, T0=T0,
                        Tmin=TMIN, cooling_time=tc, bz=bz, phi=potential(*m.centroid.T),
                        criterion=criterion or "none", target=target or 0.,
                        **{k: label(v) for k, v in transport.items()},
                        **(grid.snapshot() if bz != 0 else {}))
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=32, help="N radial by 2N vertical generators")
    parser.add_argument("--end", type=float, default=.6)
    parser.add_argument("--cooling-time", type=float, default=.8, help="Initial central cooling time")
    parser.add_argument("--rotation", type=float, default=.6, help="Signed fraction of circular speed")
    parser.add_argument("--bz", type=float, default=0., help="Uniform initial Bz, zero selects hydro")
    parser.add_argument("--criterion", choices=("mass", "thermal"), help="Split and merge every five steps")
    parser.add_argument("--target", type=float, help="Fixed per-cell target, defaults to the initial mean")
    parser.add_argument("--conductivity", type=float, default=0.)
    parser.add_argument("--parallel-conductivity", type=float, default=0.)
    parser.add_argument("--viscosity", type=float, default=0., help="Dynamic shear viscosity")
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=["control", "cooling"])
    args = vars(parser.parse_args())
    for name in args.pop("cases"):
        result = run(case=name, **args)
        print(name, " ".join(f"{k}={v:.7g}" for k, v in result.items()), flush=True)
