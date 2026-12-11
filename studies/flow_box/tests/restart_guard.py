"""Recreate both trajectories at the first changed sample of the cold N=256 overlap."""

from pathlib import Path
from unittest.mock import patch

import numpy as np

from movingmesh import cylindrical as cyl
from movingmesh.cgm import Flow, GAMMA, potential
from movingmesh.problems.rotating_flow import advance, refine

ROOT = Path("output/flow_box")
ARCHIVE = ROOT/"tests/interrupted"
CONTINUED = ROOT/"tests/continued"
RUN = Path("fine/n256_cap3072")
PATH = ARCHIVE/RUN/"rs10"
guarded = cyl._motion


def earlier(m, q, gamma):
    """Spherical R-z mesh velocity before the close-pair change."""
    fast = np.sqrt((gamma*q[:, 4]+(q[:, 5:]**2).sum(axis=1))/q[:, 0])
    v = q[:, [1, 3]]
    w = v.copy()
    w[:, 0] *= m.sites[:, 0]/m.radius
    speed = np.linalg.norm(w, axis=1)
    w *= (fast/np.maximum(fast, speed))[:, None]
    w += (np.maximum(fast, speed)/m.h)[:, None]*(m.area_center-m.sites)
    r = np.linalg.norm(m.sites, axis=1)
    w /= (1+(2*m.h/r)**2)[:, None]
    w[m.i[m.kind == cyl.SPHERE]] = 0.
    return w, v, fast


def replay(use_guard):
    folder = CONTINUED if (CONTINUED/RUN/"rs10").exists() else ROOT
    root = folder if use_guard else ARCHIVE
    flow = Flow(10.)
    h = np.genfromtxt(PATH/"history.csv", names=True, delimiter=",")
    with np.load(PATH/"half_orbit_9.npz") as z:
        mesh = cyl.Mesh.sphere(z["points"], 100., int(z["segments"]))
        U, t = z["U"], float(z["time"])
    step = int(h["step"][576])
    first = None

    def motion(m, q, gamma):
        nonlocal first
        if first is None:
            ratio = m.distance/np.minimum(m.h[m.i], m.h[m.j])
            indices = np.flatnonzero(m.inside & (ratio < .005))
            if len(indices):
                first = step
                print("Guard", use_guard, "step", step, "time", t, "ratio", ratio[indices],
                      "face", m.mid[indices], flush=True)
        return (guarded if use_guard else earlier)(m, q, gamma)

    with patch.object(cyl, "_motion", motion):
        for i in range(577, len(h)):
            while t < 2*np.pi*i/128:
                dt = cyl.timestep(mesh, U, GAMMA, potential=potential)
                mesh, U, *_ = advance(flow, mesh, U, dt)
                step += 1
                t += dt
                if step % 5 == 0:
                    mesh, U, *_ = refine(flow, mesh, U, 256, 3072)
            with np.load(root/RUN/"movies/frames/rs10"/f"{i:04d}.npz") as z:
                assert step == z["step"] and t == z["time"]
                np.testing.assert_array_equal(mesh.points, z["points"])
                np.testing.assert_array_equal(mesh.centroid, z["centroid"])
                np.testing.assert_array_equal(cyl.primitive(mesh, U, GAMMA), z["q"])
    assert first == 17654
    print("Guard", use_guard, "matched all", len(h)-577, "overlapping samples", flush=True)


if __name__ == "__main__":
    replay(False)
    replay(True)
