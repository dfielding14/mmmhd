"""Geometry, shared fluxes, force balance and open-domain budgets."""

import numpy as np
import pytest

from movingmesh import cylindrical as cyl
from movingmesh.hydro import _face_speeds, _volume_rate

GAMMA = 5 / 3


def make_mesh(mode):
    if mode == "rphi":
        return cyl.Mesh.rphi(7, 29, rmin=.65, rmax=1.75)
    return cyl.Mesh.rz(11, 13, zlim=(-.7, 1.1), periodic=mode=="periodic")


def perturb(m, seed=50):
    rng = np.random.default_rng(seed)
    shift = rng.uniform(-.18, .18, m.points.shape)*np.sqrt(m.cross_section)[:, None]
    return m.rebuild(m.points + shift/m.units)


def check_flux(field):
    # Reassemble from the saved incidence data, once for a boundary face and
    # with both signs for an interior face. Verify the winding independently.
    d = field.snapshot()
    f, v = d["face_flux"], d["vertex_a"]
    np.testing.assert_allclose(f, v[d["face_end"]]-v[d["face_start"]]+d["winding"]*d["radial_flux"],
                               rtol=0., atol=3.e-15)
    n = len(d["a"])
    total, scale = np.zeros(n), np.zeros(n)
    for cell, sign, mask in ((d["face_i"], 1, slice(None)), (d["face_j"], -1, d["face_kind"] == 0)):
        np.add.at(total, cell[mask], sign*f[mask])
        np.add.at(scale, cell[mask], abs(f[mask]))
    assert np.all(abs(total) <= 32*np.finfo(float).eps*scale)
    assert field.divergence()[1].max() < 5.e-15


@pytest.mark.parametrize("mode", ["rz", "periodic", "rphi"])
def test_volume_moments_area_vectors_and_swept_volume(mode):
    m = perturb(make_mesh(mode))
    ri, ro = m.low[0], m.high[0]
    height = m.period if m.axisymmetric else 1.
    np.testing.assert_allclose(m.volume.sum(), np.pi*(ro**2-ri**2)*height, rtol=1.e-14)
    np.testing.assert_allclose(m.volume@m.radius, 2*np.pi*(ro**3-ri**3)*height/3, rtol=1.e-14)
    np.testing.assert_allclose(m.net(m.normal[:, 0]*m.area), m.factor*m.cross_section, atol=2.e-15)
    np.testing.assert_allclose(m.net(m.normal[:, 1]*m.area), 0., atol=2.e-15)
    w = np.random.default_rng(382).uniform(-.12, .12, m.points.shape)
    dt = 1.e-6
    lo, hi = (m.rebuild(m.points+s*dt*w/m.units) for s in (-1, 1))
    measured = (hi.volume-lo.volume)/(2*dt)
    np.testing.assert_allclose(_volume_rate(m, m.speed(w)), measured, atol=4.e-9)
    dt = .13
    new = m.rebuild(m.points+dt*w/m.units)
    a, b = _face_speeds(m, new, w, dt)
    change = .5*dt*(_volume_rate(m, a)+_volume_rate(new, b))
    np.testing.assert_allclose(change, new.volume-m.volume, atol=2.e-15)
    assert np.all(a[~m.inside] == 0)


@pytest.mark.parametrize("mode", ["rz", "periodic", "rphi"])
def test_ct_exact_fields_on_irregular_mesh(mode):
    m = perturb(make_mesh(mode))
    if m.axisymmetric:
        f = cyl.Field(m, np.full(len(m.points), 1.3))
        np.testing.assert_allclose(f.B, np.zeros_like(f.B)+[0., 1.3], atol=1.e-13, rtol=0.)
        assert np.all(f.flux[m.kind==1] == 0.)
    else:
        f = cyl.Field(m, .7*m.points[:, 0], radial_flux=3*np.pi)
        np.testing.assert_allclose(f.B[:, 0], 1.5*m.cross_section/(m.volume*m.scale), atol=1.e-10)
        np.testing.assert_allclose(f.B[:, 1], -.7, atol=1.e-10)
        np.testing.assert_allclose(f.flux[m.kind==1].sum(), -3*np.pi, atol=1.e-13)
        np.testing.assert_allclose(f.flux[m.kind==2].sum(), 3*np.pi, atol=1.e-13)
    check_flux(f)
    check_flux(cyl.Field(m, np.random.default_rng(10).normal(size=len(m.points))))


@pytest.mark.parametrize("mode", ["rz", "periodic", "rphi"])
@pytest.mark.parametrize("magnetic", [False, True])
def test_moving_uniform_gas_and_vertical_field(mode, magnetic):
    m = perturb(make_mesh(mode))
    n = len(m.points)
    q = np.tile([1., 0., 0., 0., .6], (n, 1))
    if magnetic:
        q = np.column_stack((q, np.full(n, 0. if m.axisymmetric else .3)))
        grid = cyl.Field(m, np.full(n, .3 if m.axisymmetric else 0.))
    else:
        grid = m
    U = cyl.conserved(grid, q, GAMMA)
    start = cyl.primitive(grid, U, GAMMA)
    for _ in range(5):
        dt = cyl.timestep(grid, U, GAMMA)
        grid, U = cyl.step(grid, U, dt, GAMMA)
    end = grid.mesh if magnetic else grid
    assert np.max(abs(m.points-end.points)) > .001
    np.testing.assert_allclose(cyl.primitive(grid, U, GAMMA), start, rtol=0., atol=1.e-12)
    if magnetic:
        check_flux(grid)


@pytest.mark.parametrize("periodic", [False, True])
def test_rigid_rotation_and_toroidal_pinch(periodic):
    m = cyl.Mesh.rz(10, 10, periodic=periodic)
    r = m.radius
    omega, k = .8, .32
    p = .6 + (.5*omega**2 - k**2)*r**2
    q = np.column_stack((np.ones_like(r), 0*r, omega*r, 0*r, p, k*r))
    f = cyl.Field(m, np.full(len(r), .3))
    U = cyl.conserved(f, q, GAMMA)
    start = cyl.primitive(f, U, GAMMA)
    for _ in range(10):
        f, U = cyl.step(f, U, cyl.timestep(f, U, GAMMA), GAMMA)
    np.testing.assert_allclose(cyl.primitive(f, U, GAMMA), start, rtol=0., atol=2.e-12)
    check_flux(f)


@pytest.mark.parametrize("mode", ["periodic", "rphi"])
def test_gravitating_circular_orbit_without_reference(mode):
    m = make_mesh(mode)
    r, omega = m.radius, 1.7
    def phi(R, s):
        return .5*(omega*R)**2
    q = np.column_stack((np.ones_like(r), 0*r, omega*r, 0*r, .2+0*r))
    U = cyl.conserved(m, q, GAMMA)
    L0 = U[:, 2].sum()
    x = m.points.copy()
    time = 0.
    for _ in range(12):
        dt = cyl.timestep(m, U, GAMMA, potential=phi)
        m, U = cyl.step(m, U, dt, GAMMA, potential=phi)
        time += dt
    np.testing.assert_allclose(cyl.primitive(m, U, GAMMA), q, rtol=0., atol=1.e-10)
    np.testing.assert_allclose(U[:, 2].sum(), L0, rtol=1.e-12)
    if mode == "rphi":
        error = m.points[:, 1]-x[:, 1]-omega*time
        np.testing.assert_allclose(np.exp(1j*error), 1., atol=1.e-11)


@pytest.mark.parametrize("mode", ["rz", "periodic", "rphi"])
@pytest.mark.parametrize("magnetic", [False, True])
def test_open_fluxes_pressure_work_and_torque(mode, magnetic):
    m = perturb(make_mesh(mode))
    r, s = m.centroid.T
    def phi(R, y):
        return .25*R**2 + (.18*np.cos(y) if mode=="rphi" else 0.)

    rho = 1.+.3*(np.sin(s) if mode=="rphi" else r)
    q = np.column_stack((rho, .26*r, .4*r, .2*s if mode=="rz" else 0*s, .4*rho))
    if magnetic:
        R, y = m.points.T
        a = .1+.03*R**2 if m.axisymmetric else .03*R*np.sin(y)
        grid = cyl.Field(m, a)
        q = np.column_stack((q, .04*r))
    else:
        grid = m
    U = cyl.conserved(grid, q, GAMMA)
    def integrals(m, U):
        return U[:, [0, 2, 4]].sum(axis=0)+[0., 0., U[:, 0]@phi(*m.centroid.T)]
    initial = integrals(m, U)
    transfer = np.zeros(3)
    torque = 0.
    for _ in range(6):
        dt = cyl.timestep(grid, U, GAMMA, potential=phi)
        grid, U, b = cyl.step(grid, U, dt, GAMMA, potential=phi, budget=True)
        transfer += [b["mass_out"], b["angular_out"]-b["torque"], b["energy_out"]]
        torque += b["torque"]
        if magnetic:
            check_flux(grid)
    assert np.all(transfer > 0.)
    if mode=="rphi":
        assert torque > 0.
    else:
        assert torque == 0.
    m = grid.mesh if magnetic else grid
    np.testing.assert_allclose(integrals(m, U) + transfer, initial, rtol=2.e-14, atol=3.e-14)


def test_cylindrical_inputs():
    with pytest.raises(ValueError, match="radius"):
        cyl.Mesh.rphi(6, 16, rmin=0.)
    m = cyl.Mesh.rz(6, 6)
    with pytest.raises(ValueError, match="axis"):
        cyl.Field(m, np.zeros(36), radial_flux=1.)
    with pytest.raises(ValueError, match="positive"):
        cyl.conserved(m, np.zeros((36, 5)), GAMMA)
    with pytest.raises(ValueError, match="inside"):
        m.rebuild(m.points + [-.1, 0.])


def diffusion(m, q, *, field=None, **laws):
    """Subtract the identical ideal Riemann update to isolate stress and heat."""
    grid = m if field is None else field
    U = cyl.conserved(grid, q, GAMMA)
    full = cyl.primitive(grid, U, GAMMA)
    args = (grid, U, full, np.zeros_like(m.points), GAMMA, np.zeros_like(m.i, float), None, None)
    coeffs = tuple(laws.get(k, 0.) for k in ("conductivity", "viscosity", "parallel_conductivity"))
    return (cyl._rhs(*args, coeffs, 1.e-6)[0] - cyl._rhs(*args, (0., 0., 0.), 1.e-6)[0])


def test_axial_conduction_and_torsional_viscosity():
    n = 16
    m = cyl.Mesh.rz(8, n, periodic=True, rmax=.5)
    r, z = m.centroid.T
    mode = np.cos(2*np.pi*z)
    q = np.column_stack((np.ones_like(r), 0*r, r*mode, 0*r, 1.+.1*mode, 0*r))
    eig = -4*(n*np.sin(np.pi/n))**2
    grid = cyl.Field(m, np.full(len(r), .3))
    heat = diffusion(m, q, field=grid, conductivity=.02, parallel_conductivity=lambda rho, T: .03*rho)
    np.testing.assert_allclose(heat[:, 4], .05*eig*.1*mode*m.volume, atol=1.e-15)
    visc = diffusion(m, q, field=grid, viscosity=lambda rho, T: .02)
    # Average R^2 with the face-area measure R dR.
    r2 = ((m.points[:, 0])**2+.25/n**2)
    np.testing.assert_allclose(visc[:, 2], .02*eig*mode*m.volume*r2, atol=1.e-15)
    np.testing.assert_allclose(visc.sum(axis=0), 0., atol=1.e-14)
    U = cyl.conserved(grid, q, GAMMA)
    laws = dict(conductivity=lambda rho,T: .1/T, viscosity=.01, parallel_conductivity=.05)
    dt = cyl.timestep(grid, U, GAMMA, **laws)
    assert dt < cyl.timestep(grid, U, GAMMA)
    _, V, b = cyl.step(grid, U, dt, GAMMA, budget=True, **laws)
    np.testing.assert_allclose(V[:, 4].sum()+b["energy_out"], U[:, 4].sum(), rtol=1.e-14)
    with pytest.raises(FloatingPointError, match="diffusion"):
        cyl.step(grid, U, 100*dt, GAMMA, **laws)


def test_disk_torque_and_solid_body_shear():
    m = cyl.Mesh.rphi(9, 36, rmin=.7, rmax=1.6)
    r = m.radius
    q = np.column_stack((np.ones_like(r), 0*r, 2*r, 0*r, 1.+r))
    visc = diffusion(m, q, viscosity=.3)
    np.testing.assert_allclose(visc, 0., atol=1.e-14)
    q[:, 2] = r*r
    visc = diffusion(m, q, viscosity=.3)
    a = m.points[:, 0]-.05
    b = a+.1
    torque = .3*(2*np.pi/36)*(np.where(b > 1.59, 0., b**3)-np.where(a < .71, 0., a**3))
    np.testing.assert_allclose(visc[:, 2], torque, rtol=1.e-11, atol=1.e-15)
    np.testing.assert_allclose(visc.sum(axis=0), 0., atol=1.e-13)
    U = cyl.conserved(m, q, GAMMA)
    with pytest.raises(ValueError, match="magnetic"):
        cyl.timestep(m, U, GAMMA, parallel_conductivity=1.)
    with pytest.raises(ValueError, match="viscosity"):
        cyl.timestep(m, U, GAMMA, viscosity=-1.)


def test_spherical_expansion_has_zero_deviatoric_stress():
    m = perturb(make_mesh("rz"))
    r, z = m.centroid.T
    q = np.column_stack((np.ones_like(r), .3*r, .15*r, .3*z, 1+0*r))
    np.testing.assert_allclose(diffusion(m, q, viscosity=1.), 0., atol=5.e-14)


@pytest.mark.parametrize("mode", ["rz", "periodic", "rphi"])
@pytest.mark.parametrize("order", [1, 2])
def test_weighted_overlaps_and_adaptive_ct(mode, order):
    from movingmesh.adapt import remap

    m = perturb(make_mesh(mode))
    other = perturb(make_mesh(mode), seed=3389)
    r, y = m.centroid.T
    q = np.column_stack((np.ones_like(r), 0*r, 0*r, 0*r, np.ones_like(r)))
    U = cyl.conserved(m, q, GAMMA)
    V = remap(m, other, U, order=order)
    np.testing.assert_allclose(cyl.primitive(other, V, GAMMA), q, rtol=2.e-11, atol=1.e-14)

    # A large azimuthal kinetic energy and a uniform vertical field must
    # not enter the thermal target. Force both splits and merges in one pass.
    q[:, 2] = .4*r
    q[:, 4] = np.where(y < np.median(y), .4, 4.)
    field = cyl.Field(m, np.full(len(r), .6 if m.axisymmetric else 0.))
    U = cyl.conserved(field, np.column_stack((q, 0*r if m.axisymmetric else .6+0*r)), GAMMA)
    def phi(x, y):
        return .3*x**2
    score = q[:, 4]*m.volume/(GAMMA-1)
    changed, V, splits, merges = cyl.adapt(field, U, "thermal", score.mean()*.7, potential=phi,
                                          remap_order=order)
    assert splits and merges and len(V)==len(U)+splits-merges
    check_flux(changed)
    np.testing.assert_allclose(V.sum(axis=0)[[0, 1, 2, 3, 5]], U.sum(axis=0)[[0, 1, 2, 3, 5]], atol=1.e-13)
    np.testing.assert_allclose(V[:, 4].sum()+V[:, 0]@phi(*changed.mesh.centroid.T),
                               U[:, 4].sum()+U[:, 0]@phi(*m.centroid.T), rtol=1.e-14)
    np.testing.assert_allclose(V[:, 0], changed.mesh.volume, rtol=2.e-11)
    dt = cyl.timestep(changed, V, GAMMA, potential=phi)
    final, _ = cyl.step(changed, V, dt, GAMMA, potential=phi)
    check_flux(final)


@pytest.mark.parametrize("mode", ["periodic", "rphi"])
def test_angular_momentum_and_magnetic_energy_do_not_bias_the_thermal_score(mode):
    m = make_mesh(mode)
    r = m.radius
    f = cyl.Field(m, .8+0*r if m.axisymmetric else -.8*r)
    q = np.column_stack((np.ones_like(r), 0*r, 2*r, 0*r, 1/m.volume, 1.5*r))
    U = cyl.conserved(f, q, GAMMA)
    for criterion in ("thermal", lambda gas: gas[:, 4]-.5*(gas[:, 1:4]**2).sum(1)/gas[:, 0]):
        grid, V, splits, merges = cyl.adapt(f, U, criterion, 1./(GAMMA-1), lower=.999, upper=1.001)
        assert grid is f and V is U and splits==merges==0


@pytest.mark.parametrize("mode", ["rz", "rphi"])
def test_differential_rotation_winds_a_poloidal_field(mode):
    """At t=0, dBphi/dt = R (B dot grad) Omega. Check sign and magnitude."""
    rz = mode == "rz"
    m = cyl.Mesh.rz(16, 16) if rz else cyl.Mesh.rphi(16, 80)
    r, z = m.centroid.T
    omega0, shear, b = .4, .2, .3
    omega = omega0 + shear*(z if rz else r)
    q = np.column_stack((1+0*r, 0*r, omega*r, 0*r, 1+0*r, 0*r))
    if rz:
        field = cyl.Field(m, b+0*r)
        rate = r*b*shear
        inner = abs(z) < .25
    else:
        # The harmonic field B_R = b/R winds even though periodic A_z starts at zero.
        field = cyl.Field(m, 0*r, radial_flux=2*np.pi*b)
        rate = b*shear+0*r
        inner = abs(r-1) < .25

    def circular(R, phi):
        return .5*omega0**2*R**2 + (2/3)*omega0*shear*R**3 + .25*shear**2*R**4

    U = cyl.conserved(field, q, GAMMA)
    dt = 1.e-5
    new, V = cyl.step(field, U, dt, GAMMA, potential=None if rz else circular)
    bphi = cyl.primitive(new, V, GAMMA)[:, 6]
    np.testing.assert_allclose(bphi[inner]/dt, rate[inner], rtol=1.e-6 if rz else 5.e-4)
    check_flux(new)


def test_azimuthal_force_and_torque_in_a_lopsided_annulus():
    """Check the physical 1/R in acceleration and its cancellation in torque."""
    lo, hi = .45, 1.85
    m = cyl.Mesh.rphi(8, 48, rmin=lo, rmax=hi)
    R, phi = m.centroid.T
    amplitude, asymmetry = .24, .34

    def potential(r, angle):
        return amplitude*np.cos(angle)

    rho = 1+asymmetry*np.sin(phi)
    q = np.column_stack((rho, 0*R, 0*R, 0*R, .2+0*R))
    U = cyl.conserved(m, q, GAMMA)
    dt = 1.e-7
    new, V, b = cyl.step(m, U, dt, GAMMA, potential=potential, budget=True)
    aphi = cyl.primitive(new, V, GAMMA)[:, 2]/dt
    np.testing.assert_allclose(aphi, amplitude*np.sin(phi)/R, rtol=2.e-6, atol=1.e-8)
    exact = .5*np.pi*(hi**2-lo**2)*asymmetry*amplitude
    np.testing.assert_allclose(b["torque"]/dt, exact, rtol=1.e-9)
    np.testing.assert_allclose(V[:, 2].sum()/dt, exact, rtol=1.e-9)


def test_force_free_field_on_a_cold_keplerian_disk():
    """A current-free Bphi should not drive appreciable flow across the open ends."""
    from movingmesh.benchmarks.validate_cylindrical import initial

    grid, q, _, phi = initial("cold_disk", 12)
    U = cyl.conserved(grid, q, GAMMA)
    dt = cyl.timestep(grid, U, GAMMA, potential=phi)
    grid, V, budget = cyl.step(grid, U, dt, GAMMA, potential=phi, budget=True)
    vr = cyl.primitive(grid, V, GAMMA)[:, 1]
    assert np.sqrt(np.average(vr**2, weights=grid.mesh.volume)) < 1.e-5
    assert abs(budget["mass_out"]) < 1.e-6*U[:, 0].sum()
    check_flux(grid)


def test_azimuthal_conduction_uses_arc_length_and_field_direction():
    nphi = 32
    m = cyl.Mesh.rphi(7, nphi, rmin=.8, rmax=2.2)
    r, phi = m.points.T
    mode = .1*np.cos(2*phi)
    q = np.column_stack((np.ones_like(r), 0*r, 0*r, 0*r, 1.+mode, 0*r))
    dphi = 2*np.pi/nphi
    laplacian = -4*np.sin(dphi)**2/(r*dphi)**2
    expected = .04*laplacian*mode*m.volume

    for toroidal in (True, False):
        field = cyl.Field(m, -.3*r if toroidal else 0*r)
        q[:, 5] = 0. if toroidal else .3
        added = diffusion(m, q, field=field, parallel_conductivity=.04)
        np.testing.assert_allclose(added[:, 4], expected if toroidal else 0., atol=1.e-14)
