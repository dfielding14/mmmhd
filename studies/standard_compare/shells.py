"""Integrate the piecewise constant radial reference over the actual Voronoi rings."""
import csv
import sys
import numpy as np
from movingmesh.cylmesh import Mesh
from movingmesh.benchmarks.validate_fast_rz import RADIUS, ROOT, SCALE

OUT = ROOT/"profiles"
OUT.mkdir(parents=True, exist_ok=True)


def edge_moments(m):
    # Parameterize each oriented segment by x(t) = mid + t*delta, |t| <= 1/2.
    # Write |x|^2 = b^2 + L^2*(t-u)^2 relative to closest approach.
    L2 = (m.delta**2).sum(axis=1)
    safe = np.where(L2 > 0, L2, 1.)
    u = -(m.mid*m.delta).sum(axis=1)/safe
    b2 = ((m.mid + u[:, None]*m.delta)**2).sum(axis=1)
    z = -np.pi*m.delta[:, 1]
    return L2, u, b2, z


def partial(E, L2, u, b2):
    """Integral of (E - |x|^2)_+ along the segment, in parameter space."""
    d = np.sqrt(np.maximum(0., E-b2)/np.where(L2 > 0, L2, 1.))
    left, right = np.clip(u-d, -.5, .5), np.clip(u+d, -.5, .5)
    h = right-left
    return h*(E-b2-L2*((.5*(left+right)-u)**2+h*h/12))


def project(m, geom, r, rho):
    # d/dR [-pi (s^2-R^2-z^2)_+] = 2 pi R * 1_{r<s}. Each radial jump
    # therefore contributes the flux of this primitive through oriented edges.
    L2, u, b2, z = geom
    jump = rho[:-1]-rho[1:]
    E = r[1:-1]**2
    E, jump = E[jump != 0], jump[jump != 0]
    a = np.r_[np.cumsum(jump[::-1])[::-1], 0.]
    b = np.r_[np.cumsum((jump*E)[::-1])[::-1], 0.]
    low = np.searchsorted(E, b2+L2*(np.clip(u, -.5, .5)-u)**2, side="right")
    high = np.searchsorted(E, b2+L2*(abs(u)+.5)**2, side="right")
    # Shells covering a whole segment can be summed together.
    value = b[high]-a[high]*(b2+L2*(u*u+1/12))
    for start in range(0, len(z), 2048):
        rows = np.arange(start, min(start+2048, len(z)))
        count = high[rows]-low[rows]
        i = np.repeat(rows, count)
        j = low[i]+np.arange(len(i))-np.repeat(np.cumsum(count)-count, count)
        flux = partial(E[j], L2[i], u[i], b2[i])*jump[j]
        value[rows] += np.bincount(i-start, weights=flux, minlength=len(rows))
    return rho[-1]*m.volume+m.net(z*value)


def compare(path, save_profile):
    with np.load(path) as d:
        xy, U, V = d["points"], d["U"], d["volume"]
    m = Mesh.sphere(xy, RADIUS, 128, incremental=not path.stem.endswith("_ref"))
    geom = edge_moments(m)
    np.testing.assert_allclose(m.volume, V, rtol=1.e-8, atol=1.e-14)
    name, n, mode = path.stem.split("_")
    row = dict(case=name, n=int(n), mode=mode)
    for ref in (4096, 8192):
        with np.load(ROOT/f"new/output/cylindrical/sphere_{ref}.npz") as d:
            edges, rho = d["edges"]*SCALE, d["rho"]
        exact = project(m, geom, edges, rho)
        np.testing.assert_allclose(exact.sum(), V.sum(), rtol=3.e-12)
        assert np.all(exact > 0.)
        row[f"L1_{ref}"] = abs(U[:, 0]-exact).sum()/exact.sum()
    row["fraction_inside"] = np.sum(abs(U[:, 0]-exact)[np.linalg.norm(m.centroid, axis=1)<2.])/abs(U[:, 0]-exact).sum()
    row["max_volume_disagreement"] = abs(m.volume/V-1).max()
    if save_profile:
        # Spheres safely inside the faceted outer wall. Check the volume of
        # every sphere against the analytic expression before differencing.
        shells = np.linspace(.5, 3.5, 301)
        mass = []
        density = U[:, 0]/V
        L2, u, b2, z = geom
        for s in shells:
            volume = m.net(z*partial(s*s, L2, u, b2))
            np.testing.assert_allclose(volume.sum(), (4*np.pi/3)*s**3, rtol=1.e-12)
            mass.append(volume@density)
        shell_vol = (4*np.pi/3)*np.diff(shells**3)
        exact_mass = np.interp(shells**3, edges**3, np.r_[0., np.cumsum((4*np.pi/3)*np.diff(edges**3)*rho)])
        row["shell_L1"] = abs(np.diff(mass)-np.diff(exact_mass)).sum()/np.diff(exact_mass).sum()
        data = np.column_stack((.5*(shells[1:]+shells[:-1]), np.diff(mass)/shell_vol, np.diff(exact_mass)/shell_vol))
        np.savetxt(OUT/f"{path.stem}.csv", data, delimiter=",", comments="", header="r,rho,reference")
    print(path.stem, *(f"{v:.8g}" for v in list(row.values())[3:]), flush=True)
    return row


if __name__ == "__main__":
    paths = sorted(p for p in (ROOT/"rz").glob("*.npz") if p.name.startswith(("adaptive_", "blast_")))
    paths += sorted(p for p in (ROOT/"replay").glob("*.npz") if "five" not in p.name)
    rows = []
    for path in paths:
        if sys.argv[1:] and path.stem not in sys.argv[1:]:
            continue
        rows.append(compare(path, path.stem.split("_")[2] not in {"ref","mesh","jax"}))
    with (OUT/"summary.csv").open("w",newline="") as f:
        table = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        table.writeheader()
        table.writerows(rows)
