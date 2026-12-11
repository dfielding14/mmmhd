"""Cylindrical verification problems. All quantities are in code units."""

import argparse
import csv
from math import fsum
from pathlib import Path

import numpy as np

from movingmesh import cylindrical as cyl, hydro
from movingmesh.radial import Shells

ROOT = Path("output/cylindrical")
GAMMA = 5/3
AMPLITUDE = 1.e-5
BLAST_RADIUS = .125
BLAST_TIME = .07
CASES = ("collapse", "sphere", "blast", "torsion", "kepler", "cold_disk", "loop")


def collapse(n):
    """Homologous infall in Phi=r^2/2 before a signal from the wall reaches r=.5."""
    def phi(r):
        return .5*r*r

    m = Shells(((np.arange(n)+.5)/n)[:, None], 1.)
    U = m.volume[:, None]*[1., 0., .04/(GAMMA-1)]
    energy = U[:, 2].sum()+U[:, 0] @ phi(m.centroid[:, 0])
    t, steps, worst = 0., 0, 0.
    while t < .5:
        dt = min(hydro.timestep(m, U, GAMMA, potential=phi), .5-t)
        m, U = hydro.step(m, U, dt, GAMMA, potential=phi)
        total = U[:, 2].sum()+U[:, 0] @ phi(m.centroid[:, 0])
        worst = max(worst, abs(total/energy-1))
        t += dt
        steps += 1
    r = m.centroid[:, 0]
    rho, v = U[:, 0]/m.volume, U[:, 1]/U[:, 0]
    p = (GAMMA-1)*(U[:, 2]/m.volume-.5*rho*v**2)
    a = np.cos(t)
    weight = m.volume*(r < .5)
    def error(q, exact):
        return (weight@abs(q-exact))/np.sum(weight*abs(exact))
    np.savez_compressed(ROOT/f"collapse_{n}.npz", r=r, edges=m.edges, volume=m.volume,
                        rho=rho, v=v, p=p, U=U, time=t)
    return dict(n=n, steps=steps, rho_error=error(rho, a**-3), v_error=error(v, -r*np.tan(t)),
                p_error=error(p, .04*a**(-3*GAMMA)), energy_residual=worst)


def sphere(n):
    """Spherical reference for the meridional blast, with no angular momentum."""
    m = Shells(((np.arange(n)+.5)/n)[:, None], 1.)
    p = .1+9.9*np.diff(np.minimum(m.edges, BLAST_RADIUS)**3)/np.diff(m.edges**3)
    U = np.column_stack((m.volume, 0*p, m.volume*p/(GAMMA-1)))
    E = U[:, 2].sum()
    t, steps = 0., 0
    while t < BLAST_TIME:
        dt = min(hydro.timestep(m, U, GAMMA), BLAST_TIME-t)
        m, U = hydro.step(m, U, dt, GAMMA)
        t += dt
        steps += 1
    rho, v = U[:, 0]/m.volume, U[:, 1]/U[:, 0]
    p = (GAMMA-1)*(U[:, 2]/m.volume-.5*rho*v**2)
    np.savez_compressed(ROOT/f"sphere_{n}.npz", r=m.centroid[:, 0], edges=m.edges,
                        volume=m.volume, rho=rho, v=v, p=p, U=U, time=t)
    return dict(n=n, steps=steps, momentum=U[:, 1].sum(), min_pressure=p.min(),
                energy_residual=abs(U[:, 2].sum()/E-1))


def blast_pressure(m, n):
    """Exact volume cut of the initial sphere through each rectangular ring."""
    R, z = m.points.T

    def integral(edge):
        a2 = np.maximum(0., BLAST_RADIUS**2-edge**2)
        a = np.sqrt(a2)
        left, right = (np.clip(z+dz, -a, a) for dz in (-.5/n, .5/n))
        return np.pi*(a2*(right-left)-(right**3-left**3)/3.)

    fraction = (integral(R-.5/n)-integral(R+.5/n))/m.volume
    np.testing.assert_allclose(m.volume@fraction, 4*np.pi*BLAST_RADIUS**3/3, rtol=1.e-13)
    return .1+9.9*fraction


def kepler(R, phi):
    return -1./R


def harmonic(R, phi):
    return .5*R**2


def spot(R, phi):
    """Smooth loop centered on (x,y)=(1,0) with a 0.12 radial scale."""
    return np.exp(-((R-1)**2+2*R*(1-np.cos(phi)))/(2*.12**2))


def initial(case, n):
    if case == "blast":
        m = cyl.Mesh.rz(n, 2*n, zlim=(-1., 1.))
        R = m.radius
        q = np.column_stack((np.ones_like(R), 0*R, 0*R, 0*R, blast_pressure(m, n)))
        return m, q, BLAST_TIME, None
    if case == "torsion":
        m = cyl.Mesh.rz(n//2, n, rmax=.5, periodic=True)
        R, z = m.centroid.T
        v = AMPLITUDE*R*np.cos(2*np.pi*z)
        q = np.column_stack((np.ones_like(R), 0*R, v, 0*R, np.ones_like(R), -v))
        return cyl.Field(m, np.ones_like(R)), q, 1., None
    m = cyl.Mesh.rphi(n, 6*n, rmin=.6, rmax=1.4)
    R, phi = m.centroid.T
    if case in ("kepler", "cold_disk"):
        p = 1.e-3 if case == "cold_disk" else .1
        q = np.column_stack((np.ones_like(R), 0*R, 1./np.sqrt(R), 0*R, p+0*R))
        if case == "cold_disk":
            # Bphi = C/R has zero curl on this annulus. Rotation and gravity
            # should balance even when magnetic and gas pressures are comparable.
            field = cyl.Field(m, -.03*np.log(m.points[:, 0]))
            return field, np.column_stack((q, 0*R)), 2*np.pi, kepler
        return m, q, 2*np.pi, kepler
    q = np.column_stack((1.+.6*spot(R, phi), 0*R, R, 0*R, .2+0*R, 0*R))
    return cyl.Field(m, AMPLITUDE*spot(*m.points.T)), q, 2*np.pi, harmonic


def audit(data):
    """Check cell boundary chains as integers and independently resum stored flux."""
    i, j = data["face_i"], data["face_j"]
    interior = data["face_kind"] == 0
    start, end, v = data["face_start"], data["face_end"], data["vertex_a"]
    f = data["face_flux"]
    reconstructed = v[end]-v[start]+data["radial_flux"]*data["winding"]
    np.testing.assert_allclose(f, reconstructed, atol=1.e-15, rtol=1.e-14)
    cell = np.r_[i, j[interior]]
    a, b = np.r_[start, end[interior]], np.r_[end, start[interior]]
    key = cell.astype(np.int64)*len(v)
    np.testing.assert_array_equal(np.sort(key+a), np.sort(key+b))
    flux = np.r_[f, -f[interior]]
    cells = np.split(flux[np.argsort(cell)], np.cumsum(np.bincount(cell))[:-1])
    error = max(abs(fsum(row))/fsum(abs(row)) if np.any(row) else 0. for row in cells)
    assert error <= 64*np.finfo(float).eps
    return error


def integrals(m, U, potential):
    total = U[:, [0, 2, 4]].sum(axis=0)
    if potential is not None:
        total[2] += U[:, 0] @ potential(*m.centroid.T)
    return total


def errors(case, m, q, U, t, magnetic0, reference):
    R, s = m.centroid.T
    V = m.volume
    if case == "blast":
        r = np.hypot(R, s)
        radial = (R*U[:, 1]+s*U[:, 3])/r
        transverse = (s*U[:, 1]-R*U[:, 3])/r
        with np.load(ROOT/f"sphere_{reference}.npz") as ref:
            assert t == float(ref["time"])
            sample = np.interp(r, ref["r"], ref["rho"])
            momentum = ref["U"][:, 1].sum()
        weight = V*(r < .5)
        return dict(reference=reference, momentum=radial.sum(),
                    momentum_error=radial.sum()/momentum-1,
                    rho_error=weight@abs(q[:, 0]-sample)/(weight@sample),
                    transverse_fraction=abs(transverse).sum()/abs(radial).sum())
    if case == "torsion":
        exact = AMPLITUDE*R*np.cos(2*np.pi*(s-t))
        return dict(vphi_rel_L2=np.sqrt(V@(q[:, 2]-exact)**2/(V@exact**2)),
                    Bphi_rel_L2=np.sqrt(V@(q[:, 6]+exact)**2/(V@exact**2)),
                    amplitude=(V*exact)@q[:, 2]/(V@exact**2))
    if case in ("kepler", "cold_disk"):
        stats = dict(rho_error=V@abs(q[:, 0]-1)/V.sum(), vr_rms=np.sqrt(V@q[:, 1]**2/V.sum()),
                     vphi_error=V@abs(q[:, 2]-1/np.sqrt(R))/(V@(1/np.sqrt(R))))
        if case == "cold_disk":
            stats["pressure_error"] = V@abs(q[:, 4]/1.e-3-1)/V.sum()
            stats["Bphi_error"] = (V@abs(q[:, 6]-.03/R))/(V@(.03/R))
        return stats
    exact = AMPLITUDE*spot(R, s-t)
    br = -exact*np.sin(s-t)/.12**2
    bp = exact*(R-np.cos(s-t))/.12**2
    energy = .5*V@(q[:, 5:]**2).sum(axis=1)
    return dict(magnetic_retained=energy/magnetic0,
                field_error=np.sqrt(V@((q[:, 5]-br)**2+(q[:, 6]-bp)**2)/(V@(br**2+bp**2))),
                spot_error=V@abs(q[:, 0]-1.-.6*spot(R, s-t))/(V@(.6*spot(R, s-t))))


def run(case, n, reference=8192):
    if case == "collapse":
        return collapse(n)
    if case == "sphere":
        return sphere(n)
    grid, q0, end, potential = initial(case, n)
    magnetic = isinstance(grid, cyl.Field)
    m = grid.mesh if magnetic else grid
    U = cyl.conserved(grid, q0, GAMMA)
    initial_totals = integrals(m, U, potential)
    magnetic0 = .5*m.volume@(grid.B**2).sum(axis=1) if magnetic else 0.
    t, steps = 0., 0
    transfer = np.zeros(3)
    worst = np.zeros(3)
    min_p = q0[:, 4].min()
    peak = peak_abs = 0.
    while True:
        if magnetic:
            div, rel = grid.divergence()
            peak, peak_abs = max(peak, rel.max()), max(peak_abs, abs(div).max())
        if t >= end:
            break
        dt = min(cyl.timestep(grid, U, GAMMA, potential=potential), end-t)
        grid, U, b = cyl.step(grid, U, dt, GAMMA, potential=potential, budget=True)
        t += dt
        steps += 1
        m = grid.mesh if magnetic else grid
        q = cyl.primitive(grid, U, GAMMA)
        min_p = min(min_p, q[:, 4].min())
        transfer += [b["mass_out"], b["angular_out"]-b["torque"], b["energy_out"]]
        residual = integrals(m, U, potential) + transfer - initial_totals
        worst = np.maximum(worst, abs(residual)/np.maximum(1., abs(initial_totals)))
    path = ROOT/f"{case}_{n}.npz"
    np.savez_compressed(path, points=m.points, centroid=m.centroid, volume=m.volume, U=U, q=q,
                        time=t, steps=steps, transfer=transfer, initial=initial_totals,
                        **(grid.snapshot() if magnetic else {}))
    independent = 0.
    if magnetic:
        with np.load(path) as data:
            independent = audit(data)
    assert peak <= 64*np.finfo(float).eps and worst.max() < 1.e-10
    return dict(n=n, cells=len(q), steps=steps, min_pressure=min_p, mass_loss=transfer[0]/initial_totals[0],
                max_mass=worst[0], max_angular=worst[1], max_energy=worst[2], peak_divB=peak_abs,
                peak_relative=peak, independent=independent,
                **errors(case, m, q, U, t, magnetic0, reference))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("n", type=int, nargs="+")
    parser.add_argument("--reference", type=int, default=8192)
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True, parents=True)
    path = ROOT / f"{args.case}.csv"
    rows = {}
    if path.exists():
        with path.open() as f:
            rows = {int(r["n"]): r for r in csv.DictReader(f)}
    for n in args.n:
        rows[n] = run(args.case, n, args.reference)
        print(args.case, rows[n], flush=True)
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[n])
            writer.writeheader()
            writer.writerows(rows[k] for k in sorted(rows))
