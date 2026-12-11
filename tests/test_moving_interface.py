"""A moving clock boundary, with and without a physical reservoir crossing."""

import numpy as np
import pytest
from scipy.spatial import cKDTree

from movingmesh import cylindrical as cyl
from movingmesh.cylmesh import SPHERE

for name in ("_voronoi", "_gcl", "_rz_flux"):
    pytest.importorskip(f"movingmesh.{name}")
from movingmesh import multirate as mr  # noqa: E402
from movingmesh.benchmarks.validate_fast_rz import sites, zero  # noqa: E402


@pytest.mark.parametrize("reservoir", [False, True])
@pytest.mark.parametrize("native", [True, False], ids=["compiled", "jax"])
def test_cut_trajectory_and_flux_budget(monkeypatch, reservoir, native):
    initial = cyl.Mesh.sphere(sites("torsion", 24), 5., 128, incremental=True)
    gamma = 5/3
    gas = np.array([1., 0., 0., .35, .6])
    trace = np.array([.9, -.06, .13, .1, .55]) if reservoir else gas
    U0 = cyl.conserved(initial, np.tile(gas, (len(initial.points), 1)), gamma)
    H = .02
    h = H/5

    def clocks(m, *args, **kwargs):
        # A second fast patch touches the real surface in one of the tests.
        fast = np.linalg.norm(m.centroid, axis=1) < 2.
        if reservoir:
            fast |= m.centroid[:, 1] > 3.25
        return np.where(fast, h, H)

    def boundary(m, q, wall):
        return np.broadcast_to(trace, (wall.sum(), 5))

    monkeypatch.setattr(mr, "potential", zero)
    monkeypatch.setattr(mr, "cool", lambda m, U, h, active: (U, 0.))
    monkeypatch.setattr(mr.rz_flux, "local_timestep", clocks)
    # Prescribe different axial speeds at different radii. A fine mesh and
    # its slow ghosts must both follow these paths, including new neighbors.
    x = initial.points
    w = np.zeros_like(x)
    w[:, 1] = (.45+.4*np.cos(3*x[:, 0]))*np.clip(4.5-np.linalg.norm(x, axis=1), 0., 1.)
    order = np.argsort(x[:, 0])
    def motion(m, q, gamma):
        ids = order[np.searchsorted(x[order, 0], m.points[:, 0])]
        return w[ids].copy(), None, None
    monkeypatch.setattr(cyl, "_motion", motion)
    exterior = np.zeros(3)
    cuts = changes = 0
    active_wall = False
    ids = None

    def advance(mesh, U, dt, region):
        nonlocal cuts, changes, active_wall, ids
        new, V, b = cyl.step(mesh, U, dt, gamma, boundary=boundary, potential=zero,
                             _region=region, budget=True)
        exterior[:] += [b["mass_out"], b["angular_out"], b["energy_out"]]
        assert region.active is not None
        if region.incoming is None:
            if ids is None:
                ids = cKDTree(x).query(mesh.points)[1]
            cuts += 1
            wall = region.active[new.i[new.kind == SPHERE]]
            assert np.all(wall == reservoir)
            active_wall |= wall.any()
            def pairs(m):
                use = region.active[m.i] != region.active[m.j]
                return set(zip(m.i[use], m.j[use]))
            changes += len(pairs(mesh)^pairs(new))
            np.testing.assert_allclose(new.points, x[ids]+cuts*h*w[ids], rtol=0., atol=2.e-14)
            # Reconstruct the entire moving domain independently. Both
            # rings used by PLM must match, including after a face flip.
            full = initial.rebuild(x+cuts*h*w)
            use = mr._grow(new, region.active, 2)
            np.testing.assert_allclose(new.volume[use], full.volume[ids[use]], rtol=2.e-13)
            np.testing.assert_allclose(new.center[use], full.center[ids[use]], atol=1.e-13)
        if not reservoir:
            np.testing.assert_allclose(cyl.primitive(new, V, gamma)[region.active],
                                       np.tile(gas, (region.active.sum(), 1)), atol=2.e-13, rtol=0.)
        return new, V

    new, U, dt, k = mr.cycle(initial, U0, H, 5, native, boundary, advance)
    assert cuts == k == 5 and changes > 0 and dt == H and active_wall == reservoir
    np.testing.assert_allclose(new.points, x+H*w, rtol=0., atol=2.e-14)
    # Integrate independently on the entire stationary reservoir. This
    # catches both missed and doubly counted physical boundary segments.
    wall = initial.kind == SPHERE
    rho, vr, vp, vz, p = trace
    flux = rho*initial.area[wall]*(initial.normal[wall]@[vr, vz])
    enthalpy = gamma*p/((gamma-1)*rho)+.5*(vr**2+vp**2+vz**2)
    exact = H*np.array([flux.sum(), vp*(flux@initial.face[wall, 0]), enthalpy*flux.sum()])
    np.testing.assert_allclose(exterior, exact, atol=3.e-14, rtol=1.e-13)
    np.testing.assert_allclose((U-U0)[:, [0, 2, 4]].sum(axis=0), -exact, atol=2.e-13, rtol=0.)
