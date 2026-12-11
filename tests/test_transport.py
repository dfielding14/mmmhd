import numpy as np
import pytest

from movingmesh import box, superbubble
from movingmesh.hydro import _rhs, step, timestep
from movingmesh.mesh import build
from movingmesh.radial import Shells, _transport
from movingmesh.riemann import conserved
from movingmesh.transport import conductances

GAMMA = 5/3


def square(n):
    return build((np.indices((n, n)).reshape(2, -1).T + .5)/n)


def transport_rate(mesh, q, kappa, mu):
    gas = np.asarray(conserved(q, GAMMA))
    u = np.column_stack((gas, gas[:, 0] * np.linspace(0, 1, len(q))))
    face, _ = conductances(mesh, u*mesh.volume[:, None], mesh.volume, GAMMA, kappa, mu)
    speed = np.zeros(len(mesh.i))
    hydro, work = _rhs(mesh, u, speed, GAMMA)
    full, new_work = _rhs(mesh, u, speed, GAMMA, face)
    assert new_work == work
    np.testing.assert_array_equal(hydro[:, [0, -1]], full[:, [0, -1]])
    return full - hydro


def test_periodic_fourier_mode_and_viscous_heating():
    n = 16
    mesh = square(n)
    x = 2*np.pi*mesh.centroid[:, 0]
    q = np.column_stack((2+0*x, np.sin(x), np.cos(x), 2+.4*np.cos(x)))
    eigenvalue = -4*n**2*np.sin(np.pi/n)**2
    heat = transport_rate(mesh, q, .3, 0.)
    np.testing.assert_allclose(heat[:, 3]/mesh.volume, .3*eigenvalue*.2*np.cos(x), atol=1e-12)
    visc = transport_rate(mesh, q, 0., .1)
    expected = .1 * eigenvalue * q[:, 1:3] * [4./3., 1.]
    np.testing.assert_allclose(visc[:, 1:3]/mesh.volume[:, None], expected, atol=1e-12)
    np.testing.assert_allclose(visc.sum(axis=0), 0., atol=1e-13)
    internal = visc[:, 3] - (q[:, 1:3]*visc[:, 1:3]).sum(axis=1)
    assert np.all(internal > 0)


def test_stress_includes_cross_derivatives():
    n = 12
    mesh = square(n)
    mode = np.sin(2*np.pi*mesh.centroid.sum(axis=1))
    q = np.column_stack((1+0*mode, 0*mode, mode, 1+0*mode))
    visc = transport_rate(mesh, q, 0., 1.)
    # For v_y(x+y), the x force is mu/3 times the mixed derivative.
    mixed = -(n*np.sin(2*np.pi/n))**2 * mode
    np.testing.assert_allclose(visc[:, 1]/mesh.volume, mixed/3, atol=1e-12)


def test_harmonic_face_coefficients_and_insulating_material():
    mesh = square(8)
    rho = np.where(mesh.centroid[:, 0] < .5, 1., 3.)
    q = np.column_stack((rho, 0*rho, 0*rho, 1+0*rho))
    U = np.asarray(conserved(q, GAMMA))*mesh.volume[:, None]
    face, _ = conductances(mesh, U, mesh.volume, GAMMA, lambda r, T: r, lambda r, T: 1/T)
    crossing = rho[mesh.i] != rho[mesh.j]
    np.testing.assert_allclose(face[crossing], 1.5)
    rate = transport_rate(mesh, q, lambda r, T: np.where(r > 1, 0., 1.), 0.)
    np.testing.assert_allclose(rate, 0., atol=1e-14)


def test_heat_flows_down_a_sharp_jump_on_skewed_cells():
    mesh = build(np.random.default_rng(891).random((192, 2)))
    cold = mesh.centroid[:, 0] % 1 < .5
    T = np.where(cold, 1., 1000.)
    q = np.column_stack((1/T, 0*T, 0*T, 1+0*T))
    heat = transport_rate(mesh, q, .03, 0.)[:, 3]
    assert np.all(heat[cold] >= -1e-13) and np.all(heat[~cold] <= 1e-13)
    assert heat[cold].sum() > 0.
    np.testing.assert_allclose(heat.sum(), 0., atol=1e-12)


def test_viscous_work_transforms_with_the_lab_velocity():
    mesh = build(np.random.default_rng(891).random((192, 2)))
    x, y = 2*np.pi*mesh.centroid.T
    q = np.column_stack((1+.2*np.sin(x), np.sin(x), np.cos(y), 1+.3*np.cos(y)))
    boost = np.array([2.3, -1.2])
    before = transport_rate(mesh, q, .02, .01)
    q[:, 1:3] += boost
    after = transport_rate(mesh, q, .02, .01)
    np.testing.assert_allclose(after[:, 1:3], before[:, 1:3], atol=1e-13)
    np.testing.assert_allclose(after[:, 3]-before[:, 3], before[:, 1:3] @ boost, atol=1e-13)


def test_spherical_stress_and_insulating_wall():
    mesh, U = superbubble.initial(96, radial=True)
    r = mesh.centroid[:, 0]
    q = np.column_stack((1+0*r, .7*r, 1+r))
    face, _ = conductances(mesh, U, mesh.volume, GAMMA, .2, .3)
    force, energy = _transport(q, mesh.edges, r, face)
    # Homologous velocity has zero shear except at the fixed outer wall.
    np.testing.assert_allclose(force[:-1], 0., atol=1e-13)
    assert force[-1] < 0
    expected = .2 * mesh.area.copy()
    expected[-1] = 0.
    np.testing.assert_allclose(energy, np.diff(expected), atol=1e-13)
    np.testing.assert_allclose(energy.sum(), 0., atol=1e-14)
    q[:, 1] = r**3
    force, energy = _transport(q, mesh.edges, r, face)
    # div(tau)_r = (40/3) mu r for v = r^3, away from the reflecting wall.
    np.testing.assert_allclose(force[20:-1]/mesh.volume[20:-1], 4*r[20:-1], rtol=.003)
    np.testing.assert_allclose(energy.sum(), 0., atol=1e-14)
    assert force @ q[:, 1] < 0


@pytest.mark.parametrize("radial", [False, True])
def test_both_stages_recompute_laws_and_preserve_budgets(radial):
    rng = np.random.default_rng(14)
    mesh = Shells(np.sort(rng.uniform(.001, .499, (32, 1)), axis=0)) if radial else build(rng.random((64, 2)))
    q = np.column_stack((rng.uniform(.5, 1.5, len(mesh.volume)), rng.normal(0, .1, mesh.points.shape),
                         rng.uniform(.7, 1.3, len(mesh.volume))))
    U = np.asarray(conserved(q, GAMMA))*mesh.volume[:, None]
    U = np.column_stack((U, U[:, 0]*rng.random(len(U))))
    seen = []

    def kappa(rho, T):
        seen.append(T.copy())
        return .001*rho*T**2

    laws = dict(conductivity=kappa, viscosity=lambda rho, T: .002)
    dt = timestep(mesh, U, GAMMA, **laws)
    seen.clear()
    _, V = step(mesh, U, dt, GAMMA, **laws)
    assert len(seen) == 2 and not np.array_equal(*seen)
    np.testing.assert_allclose(seen[0], q[:, -1]/q[:, 0])
    columns = [0, 2, 3] if radial else [0, 1, 2, 3, 4]
    np.testing.assert_allclose(V.sum(axis=0)[columns], U.sum(axis=0)[columns], atol=1e-13)


@pytest.mark.parametrize("parameter", ["conductivity", "viscosity"])
@pytest.mark.parametrize("radial", [False, True])
def test_parabolic_timestep_and_rejection(parameter, radial):
    limits = []
    for n in (16, 32):
        mesh = superbubble.initial(n, radial=True)[0] if radial else square(n)
        U = mesh.volume[:, None] * ([1., 0., 1.5] if radial else [1., 0., 0., 1.5])
        laws = {parameter: 100.}
        limits.append(timestep(mesh, U, GAMMA, **laws))
        with pytest.raises(FloatingPointError, match="diffusion"):
            step(mesh, U, timestep(mesh, U, GAMMA), GAMMA, **laws)
    assert limits[0]/limits[1] == pytest.approx(4., rel=.03)


def test_predictor_can_tighten_the_diffusion_limit():
    mesh = square(8)
    T = np.where(mesh.centroid[:, 0] < .5, 1., 2.)
    U = mesh.volume[:, None] * np.column_stack((1/T, 0*T, 0*T, 1.5+0*T))

    def conductivity(rho, T):
        return np.where((T > 1.00001) & (T < 1.99999), 1.e3, .01)

    dt = .001
    assert dt < timestep(mesh, U, GAMMA, conductivity=conductivity)
    with pytest.raises(FloatingPointError, match="diffusion"):
        step(mesh, U, dt, GAMMA, conductivity=conductivity)


@pytest.mark.parametrize("bad", [-1., np.inf, np.nan, lambda r, T: -r, lambda r, T: T[:, None]])
def test_invalid_coefficient_rejected(bad):
    mesh, U = superbubble.initial(16, radial=True)
    with pytest.raises(ValueError, match="viscosity"):
        timestep(mesh, U, GAMMA, viscosity=bad)


def test_run_metadata_and_adaptive_transport(tmp_path):
    def viscosity(rho, T):
        return 1.e-4*rho

    box.run(n=8, end=.02, conductivity=.001, viscosity=viscosity, output=tmp_path)
    with np.load(tmp_path/"final.npz") as data:
        assert data["conductivity"] == .001 and data["viscosity"] == viscosity.__qualname__
    superbubble.run("mass", n=64, end=.004, radial=True, source_mesh="insert",
                    conductivity=.0001, viscosity=.0001, output=tmp_path)
    path = tmp_path/"insert"/"mass"/"driven"
    h = np.genfromtxt(path/"history.csv", names=True, delimiter=",")
    assert h["merges"][-1] > 0 and h["inserted"][-1] > 0
    np.testing.assert_allclose(h["residual"], 0., atol=1e-13)
    np.testing.assert_allclose(h["mass"]-h["mass"][0], h["tag"], atol=1e-13)
