"""Independent work, force, equilibrium and potential-zero checks."""

import numpy as np
import pytest

from movingmesh import hydro, mhd
from movingmesh.mesh import build
from movingmesh.radial import Shells

GAMMA = 5 / 3


def sphere(n=64):
    return Shells(((np.arange(n) + .5) / n)[:, None], 1.)


def well(r):
    return .5 * np.log1p((r / .2)**2)


def test_spherical_isothermal_equilibrium_and_free_fall_limit():
    mesh = sphere()
    rho = np.exp(-well(mesh.centroid[:, 0]) / .35)
    U = (rho * mesh.volume)[:, None] * [1., 0., .35 / (GAMMA-1), .2]
    initial = U.copy()
    for _ in range(32):
        dt = hydro.timestep(mesh, U, GAMMA, potential=well)
        mesh, U = hydro.step(mesh, U, dt, GAMMA, potential=well)
    np.testing.assert_allclose(U / initial[:, :1], initial / initial[:, :1], rtol=0, atol=5.e-13)
    U[:, 2] *= 1.e-6
    dt = hydro.timestep(mesh, U, GAMMA, potential=well)
    assert dt < .01 * hydro.timestep(mesh, U, GAMMA)
    # Even when the pressure scale height is unresolved the force is finite.
    r = mesh.centroid[:, 0]
    _, V = hydro.step(mesh, U, 1.e-7, GAMMA, potential=well)
    a = (V[:, 1] - U[:, 1]) / (1.e-7 * U[:, 0])
    np.testing.assert_allclose(a[1:-1], -r[1:-1] / (.04 + r[1:-1]**2), rtol=3.e-5)


def test_moving_spherical_work_and_potential_offset():
    mesh = sphere(47)
    r = mesh.centroid[:, 0]
    mass = mesh.volume * (1. + r**2)
    v = -.24 * np.sin(np.pi * r)
    U = np.column_stack((mass, mass*v, mass*(.8 + .5*v*v), .4*mass))
    energy = U[:, 2].sum() + mass @ well(r)
    dt = hydro.timestep(mesh, U, GAMMA, potential=well)
    _, shifted = hydro.step(mesh, U, dt, GAMMA, potential=lambda x: well(x) + 20.)
    new, V = hydro.step(mesh, U, dt, GAMMA, potential=well)
    np.testing.assert_allclose(shifted, V, rtol=1.e-12, atol=1.e-15)
    for _ in range(30):
        dt = hydro.timestep(new, V, GAMMA, potential=well)
        new, V = hydro.step(new, V, dt, GAMMA, potential=well)
    assert np.max(abs(new.points-mesh.points)) > .01
    np.testing.assert_allclose(V[:, 2].sum()+V[:, 0] @ well(new.centroid[:, 0]), energy, rtol=3.e-14)
    np.testing.assert_allclose(V.sum(axis=0)[[0, 3]], U.sum(axis=0)[[0, 3]], rtol=2.e-14)


@pytest.mark.parametrize("magnetic", [False, True])
def test_planar_periodic_gravity(magnetic):
    def phi(x, y):
        return .3 * np.cos(2*np.pi*x) - .2 * np.sin(2*np.pi*y)

    grid = build((np.indices((9, 9)).reshape(2, -1).T + .5)/9.)
    U = grid.volume[:, None] * [1., .37, .21, 2., .4]
    solver = hydro
    if magnetic:
        grid, U = mhd.magnetize(grid, U, [.17, .51, .82])
        solver = mhd
    mesh = grid.mesh if magnetic else grid
    e = 4 if magnetic else 3
    x, y = mesh.centroid.T
    energy = U[:, e].sum() + U[:, 0] @ phi(x, y)
    dt = 1.e-7
    _, V = solver.step(grid, U, dt, GAMMA, potential=phi)
    accel = (V[:, 1:3]-U[:, 1:3]) / (dt*U[:, :1])
    exact = 2*np.pi*np.column_stack((.3*np.sin(2*np.pi*x), .2*np.cos(2*np.pi*y)))
    np.testing.assert_allclose(accel, exact, atol=2.e-6)
    for _ in range(12):
        dt = solver.timestep(grid, U, GAMMA, potential=phi)
        grid, U = solver.step(grid, U, dt, GAMMA, potential=phi)
    mesh = grid.mesh if magnetic else grid
    np.testing.assert_allclose(U[:, e].sum()+U[:, 0] @ phi(*mesh.centroid.T), energy, rtol=2.e-14)
    np.testing.assert_allclose(U[:, -1], .4*U[:, 0], atol=1.e-14)
    if magnetic:
        assert grid.divergence()[1].max() < 1.e-14


def test_bad_potential():
    m = sphere(8)
    U = m.volume[:, None] * [1., 0., 1.]
    for law in (lambda r: r[:, None], lambda r: np.inf):
        with pytest.raises(ValueError, match="Potential"):
            hydro.timestep(m, U, GAMMA, potential=law)


@pytest.mark.parametrize("order", [1, 2])
def test_refinement_transfers_potential_energy(order):
    from movingmesh.adapt import adapt
    for m, phi in ((sphere(37), well),
                   (build((np.indices((12, 12)).reshape(2, -1).T+.5)/12),
                    lambda x,y: .2*np.cos(2*np.pi*x))):
        dim = m.points.shape[1]
        mass = m.volume*np.where(m.centroid[:, 0] < .5, 4., .25)
        U = np.column_stack((mass, np.zeros_like(m.points), 4*mass))
        other, V, split, merge = adapt(m, U, "mass", mass.mean()*.6, remap_order=order, potential=phi)
        assert split and merge
        np.testing.assert_allclose(V[:, 0].sum(), mass.sum(), rtol=1.e-14)
        total = U[:, dim+1].sum()+mass@phi(*m.centroid.T)
        np.testing.assert_allclose(V[:, dim+1].sum()+V[:, 0]@phi(*other.centroid.T), total, rtol=1.e-14)
