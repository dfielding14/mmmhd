"""Quantitative checks for periodic 2D and spherical 1D hydrodynamics."""

import numpy as np
from scipy.linalg import expm
from scipy.special import spherical_jn

from movingmesh.hydro import step, timestep
from movingmesh.mesh import build
from movingmesh.radial import Shells
from movingmesh.riemann import conserved, primitive

GAMMA = 1.4


def evolve(nx, ny, initial, stop):
    x, y = np.meshgrid((np.arange(nx) + 0.5) / nx, (np.arange(ny) + 0.5) / ny)
    mesh = build(np.column_stack((x.ravel(), y.ravel())))
    q = initial(mesh.centroid[:, 0] % 1)
    U = np.asarray(conserved(q, GAMMA)) * mesh.volume[:, None]
    total = U.sum(axis=0)
    t = 0.0
    while t < stop:
        dt = min(timestep(mesh, U, GAMMA), stop - t)
        assert np.isfinite(dt) and dt > 0
        mesh, U = step(mesh, U, dt, GAMMA)
        t += dt
    np.testing.assert_allclose(U.sum(axis=0), total, rtol=1e-10, atol=1e-12)
    q = np.asarray(primitive(U / mesh.volume[:, None], GAMMA))
    return mesh, q[:, 0]


def sod_initial(x):
    left = (x >= 0.25) & (x < 0.75)
    return np.column_stack((np.where(left, 1.0, 0.125), 0*x, 0*x,
                            np.where(left, 1.0, 0.1)))


def sod_density(x, t):
    # Reflect the two periodic interfaces onto the right-moving Riemann problem.
    s = (np.abs(x % 1 - 0.5) - 0.25) / t
    a = np.sqrt(GAMMA)
    pstar, ustar = 0.303130178050647, 0.927452620048950
    left = pstar ** (1 / GAMMA)
    tail = ustar - np.sqrt(GAMMA * pstar / left)
    fan = np.maximum(0, (2 - (GAMMA - 1) * s / a) / (GAMMA + 1))
    return np.select([s < -a, s < tail, s < ustar, s < 1.75215573203],
                     [1.0, fan ** (2 / (GAMMA - 1)), left, 0.265573711705], 0.125)


def acoustic(x):
    amplitude = 1e-6
    dr = amplitude * np.sin(2 * np.pi * x)
    return np.column_stack((1 + dr, dr, 0*x, 1 / GAMMA + dr))


def radial_checks():
    gamma = 5/3

    def advance(mesh, U, t, stop):
        totals = U.sum(axis=0)[[0, 2]]
        while t < stop:
            dt = min(timestep(mesh, U, gamma), stop-t)
            mesh, U = step(mesh, U, dt, gamma)
            t += dt
        np.testing.assert_allclose(U.sum(axis=0)[[0, 2]], totals, rtol=1e-12)
        return mesh, U

    # Shell average of sin(kr)/(kr) in a unit sphere with zero wall velocity.
    k = 4.493409457909064  # first positive root of tan(k) = k

    def mode(mesh):
        x = k * mesh.edges
        return 4*np.pi/k**3 * np.diff(np.sin(x) - x*np.cos(x)) / mesh.volume

    previous = None
    for n in (32, 64, 128, 256):
        mesh = Shells((np.arange(n)[:, None] + .5)/n, 1.)
        drho = 1e-6 * mode(mesh)
        U = np.column_stack((1+drho, 0*drho, (1/gamma+drho)/(gamma-1))) * mesh.volume[:, None]
        mesh, U = advance(mesh, U, 0., .35)
        exact = 1 + 1e-6 * mode(mesh) * np.cos(.35*k)
        error = np.average(abs(U[:, 0]/mesh.volume - exact), weights=mesh.volume)
        order = np.log2(previous/error) if previous is not None else None
        label = f"{order:.2f}" if previous is not None else "  -"
        print(f"spherical {n:4d}        {error:9.3e}       {label}")
        if previous is not None:
            assert order > 1.8, order
        previous = error

    # A strong adiabatic explosion should approach R proportional to t^(2/5).
    n = 512
    mesh = Shells((np.arange(n)[:, None] + .5) * (.5/n))
    U = mesh.volume[:, None] * np.array([1., 0., 1e-4/(gamma-1)])
    U[:, 2] += .01 * np.diff(np.minimum(mesh.edges/.02, 1.)**3)
    t, radii = 0., []
    for stop in (.015, .03, .06):
        mesh, U = advance(mesh, U, t, stop)
        t = stop
        rho = U[:, 0] / mesh.volume
        radii.append(mesh.centroid[rho.argmax(), 0])
    exponent = np.log(radii[-1]/radii[0]) / np.log(4.)
    print(f"Spherical blast, density peak radii {np.round(radii, 6)}, exponent {exponent:.4f}")
    assert abs(exponent-.4) < .015 and 3.5 < rho.max() < 4.2


def transport_error(n, radial):
    """Linear thermal and acoustic modes, plus a transverse shear wave in 2D."""
    gamma, rho, kappa, mu = 5/3, 1.5, .3, .1
    amplitude, stop = 1.e-5, .08
    k = 4.493409457909064 if radial else 2*np.pi
    if radial:
        mesh = Shells((np.arange(n)[:, None] + .5)/n, 1.)
    else:
        shape = (n, n//4)
        mesh = build((np.indices(shape).reshape(2, -1).T + .5)/shape)

    def modes(mesh):
        x = k * mesh.centroid[:, 0]
        if radial:
            return spherical_jn(0, x), spherical_jn(1, x)
        return np.cos(x), np.sin(x)

    scalar, vector = modes(mesh)
    velocity = 0*vector if radial else np.column_stack((0*vector, amplitude*vector))
    q = np.column_stack((rho+0*scalar, velocity, rho*(1+amplitude*scalar)))
    U = np.asarray(conserved(q, gamma)) * mesh.volume[:, None]
    transport = dict(conductivity=kappa, viscosity=mu)
    t = 0.
    while t < stop:
        dt = min(timestep(mesh, U, gamma, **transport), stop-t)
        mesh, U = step(mesh, U, dt, gamma, **transport)
        t += dt

    # The linearized (density, longitudinal velocity, temperature) system at T=1.
    matrix = np.array([[0, -rho*k, 0], [k/rho, -4*mu*k*k/(3*rho), k],
                       [0, -(gamma-1)*k, -(gamma-1)*kappa*k*k/rho]])
    drho, dv, dT = expm(stop*matrix)[:, 2]
    scalar, vector = modes(mesh)
    q = np.asarray(primitive(U / mesh.volume[:, None], gamma))
    errors = [(q[:, 0]-rho)/amplitude - drho*scalar, q[:, 1]/amplitude - dv*vector,
              (q[:, -1]/q[:, 0]-1)/amplitude - dT*scalar]
    if not radial:
        errors.append(q[:, 2]/amplitude - np.exp(-mu*k*k*stop/rho)*vector)
    return np.max(np.average(np.abs(errors), axis=1, weights=mesh.volume))


def main():
    print("case       grid       density L1       order")
    t = 0.08
    mesh, rho = evolve(64, 64, sod_initial, t)
    # Planar motion preserves rectangular cells of height 1/64.
    offsets = (np.arange(64) + 0.5) / 64 - 0.5
    x = mesh.centroid[:, :1] + (64 * mesh.volume[:, None]) * offsets
    error = np.dot(mesh.volume, abs(rho - sod_density(x, t).mean(axis=1)))
    print(f"Sod       64x64       {error:9.3e}")
    assert error < 0.03, error

    previous = None
    t = 0.2
    for n in (8, 16, 32):
        # Initialize and compare cell averages of the linear right-going wave.
        def initial(x):
            q = acoustic(x)
            base = np.array([1, 0, 0, 1 / GAMMA])
            return base + (q - base) * np.sinc(1 / n)

        mesh, rho = evolve(n, n, initial, t)
        exact = 1 + (acoustic(mesh.centroid[:, 0] - t)[:, 0] - 1) * np.sinc(n * mesh.volume)
        error = np.dot(mesh.volume, abs(rho - exact))
        order = np.log2(previous / error) if previous is not None else None
        label = f"{order:.2f}" if order is not None else "  -"
        print(f"acoustic  {n:2}x{n:<2}       {error:9.3e}       {label}")
        if previous is not None:
            assert order > 1.2, order
        previous = error
    assert error < 4e-8, error
    radial_checks()
    print("transport   grid     max L1 / amplitude    order")
    for radial, sizes in ((False, (12, 24, 48)), (True, (16, 32, 64, 128, 256))):
        previous = None
        for n in sizes:
            error = transport_error(n, radial)
            grid = f"{n} shells" if radial else f"{n}x{n//4}"
            order = np.log2(previous/error) if previous is not None else None
            label = f"{order:.2f}" if order is not None else "  -"
            print(f"            {grid:10}    {error:9.3e}       {label}")
            if previous is not None:
                assert error < previous, error
            previous = error
        assert order > 1.7, order
        assert error < 1.e-3, error


if __name__ == "__main__":
    main()
