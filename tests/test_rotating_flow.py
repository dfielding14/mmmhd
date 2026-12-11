"""The reference solution, finite-volume boundary, local sources and open budgets."""

import numpy as np
import pytest

from movingmesh import cylindrical as cyl
from movingmesh.cgm import CORE, GAMMA, OUTER, TCIRC, TCUT, TSTAR, TVIR, Flow, cool, potential, star_formation, totals
from movingmesh.cylmesh import SPHERE
from movingmesh.problems.rotating_flow import advance, cell_scores, inflow, initial, refine, refinement_score, run, target_mass


@pytest.fixture(scope="module", params=[.1, 10.])
def flow(request):
    return Flow(request.param)


def test_truncated_isothermal_force():
    radius = np.array([0., .002, .03, 10., 99., 150.])
    eps = 1.e-7
    slope = (potential(radius+eps, 0.)-potential(radius-eps, 0.))/(2*eps)
    np.testing.assert_allclose(radius*slope, [0., .04, 1., 1., 1., 2/3], atol=2.e-7)
    assert potential(OUTER, 0.) == -1.
    assert potential(0., 0.) == pytest.approx(np.log(CORE/OUTER)-1.5)


def test_sonic_solution(flow):
    s = flow.sonic
    rho, u, T = flow.spherical(np.array([s*.99, s, s*1.01, OUTER]))
    mach = u/np.sqrt(GAMMA*T)
    assert mach[0] > 1 > mach[2]
    assert mach[1] == pytest.approx(1., abs=1.e-13)
    assert GAMMA*T[-1] == pytest.approx(1., abs=1.e-12)
    q = (GAMMA-1)*rho[1]*np.sqrt(TVIR)*s/(u[1]*T[1]**1.5)
    assert q == pytest.approx(GAMMA*(2-1/u[1]**2), abs=1.e-12)
    # Independent dimensioned CGM_ICs shooting, converted back to code units.
    expected = {.1: 1.0768883415527046, 10.: 104.3308976929532}
    assert flow.mdot == pytest.approx(expected[s], rel=1.e-7)
    assert flow.spherical(.9*flow.cutoff)[2] == pytest.approx(TCUT)
    assert flow.spherical(1.01*flow.cutoff)[2] > TCUT


def test_spherical_steady_equations(flow):
    r = np.geomspace(flow.cutoff*1.12, .99*OUTER, 121)
    r = r[abs(np.log(r/flow.sonic)) > .002]
    rho, u, T = flow.spherical(r)
    np.testing.assert_allclose(4*np.pi*r**2*rho*u, flow.mdot, rtol=5.e-16)
    h = 2.e-5
    a, b, c = flow.spherical(r*np.exp(h))
    d, e, f = flow.spherical(r*np.exp(-h))
    momentum = u*(b-e)/(2*h) + (a*c-d*f)/(2*h*rho)
    entropy = (np.log(c/a**(GAMMA-1))-np.log(f/d**(GAMMA-1)))/(2*h)
    expected = (GAMMA-1)*rho*np.sqrt(TVIR)*r/(u*T**1.5)
    np.testing.assert_allclose(momentum, -1., atol=2.e-7)
    np.testing.assert_allclose(entropy, expected, rtol=2.e-7)


def test_rotation_regular_axis_and_interior(flow):
    x = np.array([[0., 0.], [.002, 0.], [0., 5.], [1., 0.], [2., 0.], [3., 4.]])
    q = flow.initial(x)
    np.testing.assert_allclose(q[:, 2], [0., .2, 0., 1., .5, .12])
    np.testing.assert_allclose(q[:1, 1:4], 0.)
    np.testing.assert_allclose(x[3:, 0]*q[3:, 2], [1., 1., .36])
    assert q[3, 1] < 0 and q[5, 3] < 0


def test_rotating_start_fluxes_axis_and_symmetry(flow):
    b = 1/max(1., flow.spherical(1.)[1])
    mu, weights = np.polynomial.legendre.leggauss(32)
    ray = np.column_stack((np.sqrt(1-mu**2), mu))
    for r in (.01, .3, 1., 2., 5., 12., 30., 99.):
        x = r*ray
        q = flow.initial(x, "rotating")
        assert (q[:, [0, 4]] > 0.).all()
        np.testing.assert_allclose(q, q[::-1]*[1, 1, 1, -1, 1])
        dmdot = -2*np.pi*r**2*weights*q[:, 0]*(ray*q[:, [1, 3]]).sum(axis=1)
        assert (dmdot > 0.).all()
        f = r/(b**4+r**4)**.25
        np.testing.assert_allclose(dmdot.sum(), flow.mdot*f**3, rtol=3.e-15)
        np.testing.assert_allclose(dmdot @ (x[:, 0]*q[:, 2]), flow.mdot*2/3*f**5, rtol=3.e-15)
        if flow.cutoff > r/f:
            np.testing.assert_allclose(q[:, 4]/q[:, 0], TCUT)
    axis = flow.initial(np.array([[0., 0.], [0., .1], [0., 10.]]), "rotating")
    np.testing.assert_array_equal(axis[:, 1:3], 0.)
    assert np.isfinite(axis).all() and axis[0, 3] == 0.


def test_rotating_start_reduces_acceleration(flow):
    # Eulerian time derivative of meridional velocity, in units of gravity.
    r = 4. if flow.sonic < 1 else 2.
    mu, w = np.polynomial.legendre.leggauss(32)
    x = r*np.column_stack((np.sqrt(1-mu**2), mu))
    residual = []
    for ic in ("legacy", "rotating"):
        q = flow.initial(x, ic)
        a = -x/r**2
        a[:, 0] += q[:, 2]**2/x[:, 0]
        for j in range(2):
            dx = np.eye(2)[j]*1.e-5*r
            dq = (flow.initial(x+dx, ic)-flow.initial(x-dx, ic))/(2.e-5*r)
            a -= q[:, [1+2*j]]*dq[:, [1, 3]]
            a[:, j] -= dq[:, 4]/q[:, 0]
        residual.append(r*np.sqrt(.5*w @ (a*a).sum(axis=1)))
    # Differentiating the dense output of the cold radial ODE contributes
    # about 2e-7 relative error at r=2.
    np.testing.assert_allclose(residual[0], np.sqrt(2/3)/r**2, rtol=5.e-7)
    assert residual[1] < .12*residual[0]


def test_confined_disk_column_pressure_and_rotation():
    from scipy.integrate import trapezoid

    hot = Flow(.1)
    R, sigma, height, B = hot.disk
    np.testing.assert_allclose(trapezoid(2*np.pi*R*sigma, R), hot.mdot*TSTAR)
    assert (np.diff(R**3*B(R, 1)) > 0).all()  # monotone squared angular momentum
    # Reintegrate the actual primitive fields with independent quadrature.
    k = np.arange(20, 1800, 23)
    r, h = R[k], height[k]
    u, w = np.polynomial.legendre.leggauss(64)
    points = np.column_stack((np.repeat(r, len(u)), (.5*h[:, None]*(1+u)).ravel()))
    q = hot.initial(points, "disk")
    np.testing.assert_allclose(q[:, 4]/q[:, 0], TCUT)
    np.testing.assert_allclose(h*(q[:, 0].reshape(len(k), -1) @ w), sigma[k], rtol=1.e-9)
    below = hot.initial(np.column_stack((r, h*(1-1.e-7))), "disk")
    above = hot.initial(np.column_stack((r, h*(1+1.e-7))), "disk")
    np.testing.assert_allclose(below[:, 4], above[:, 4], rtol=2.e-6)
    assert (above[:, 0] < .1*below[:, 0]).all()
    np.testing.assert_array_equal(above, hot.initial(np.column_stack((r, h*(1+1.e-7))), "rotating"))
    # Check the interior Euler equations without using the spline derivative.
    points = np.column_stack((r, .4*h))
    q = hot.initial(points, "disk")
    a = -points/(points**2).sum(axis=1)[:, None]
    a[:, 0] += q[:, 2]**2/r
    for j in range(2):
        dx = 1.e-6*r[:, None]*np.eye(2)[j]
        dp = hot.initial(points+dx, "disk")[:, 4]-hot.initial(points-dx, "disk")[:, 4]
        a[:, j] -= dp/(2.e-6*r*q[:, 0])
    np.testing.assert_allclose(r[:, None]*a, 0., atol=1.e-7)
    axis = hot.initial(np.array([[0., 0.], [0., 1.]]), "disk")
    assert np.isfinite(axis).all()
    np.testing.assert_array_equal(axis[:, 2], 0.)
    with pytest.raises(ValueError, match="hot flow"):
        Flow(10.).initial(points, "disk")


def test_disk_and_control_share_a_resolved_mesh():
    hot = Flow(.1)
    mesh, U = initial(hot, 32, 384, "disk")
    other, V = initial(hot, 32, 384, "rotating", disk_mesh=True)
    np.testing.assert_array_equal(mesh.points, other.points)
    q = cyl.primitive(mesh, U, GAMMA)
    cold = q[:, 4] < 2*TCUT*q[:, 0]
    np.testing.assert_array_equal(U[~cold], V[~cold])
    assert (q[cold, 0] > 10*hot.rho_ref).all()
    assert U[cold, 0].sum()/(hot.mdot*TSTAR) == pytest.approx(1., abs=.02)
    assert U[cold, 2].sum()/U[cold, 0].sum() == pytest.approx(2/3, abs=.02)
    assert U[cold, 0].max() < 4*hot.mdot/32


def test_local_thermal_target_subtracts_all_kinetic_energy():
    r = np.array([.2, .5, 1., 1.5, 2., 12.])
    v = np.array([-.7, 2., -.4])
    T = TCUT*np.array([1., .5, 9., 9., 9., 9.])
    gas = 2*np.column_stack((np.ones(len(T)), np.tile(v, (len(T), 1)), T/(GAMMA-1)+.5*v@v))
    target = np.full_like(T, 2.)
    np.testing.assert_array_equal(refinement_score(gas, r, target, 0.), 1.)
    np.testing.assert_allclose(refinement_score(gas, r, target, 1.), [1, .5, 9, 5, 1, 1])
    np.testing.assert_allclose(refinement_score(gas, r, target, .25), [1, .875, 3, 2, 1, 1])
    np.testing.assert_allclose(refinement_score(gas, 5*r, target, .25, thermal_radius=5.),
                               [1, .875, 3, 2, 1, 1])


def test_hybrid_adaptation_preserves_open_system_totals():
    flow = Flow(.1)
    mesh, U = initial(flow, 32, 384, "rotating")
    q = cyl.primitive(mesh, U, GAMMA)
    r = np.linalg.norm(mesh.centroid, axis=1)
    score = cell_scores(flow, mesh.centroid, U, 32, 384, .25)
    pure = U[:, 0]/target_mass(flow, r, 32, 384)
    expected = pure*(.75+.25*q[:, 4]/(q[:, 0]*TCUT))
    np.testing.assert_allclose(score[r < 1], expected[r < 1])
    np.testing.assert_allclose(score[r > 2], pure[r > 2])
    new, V, splits, _ = refine(flow, mesh, U, 32, 384, thermal_weight=.25)
    assert splits > 0
    np.testing.assert_allclose(totals(new, V), totals(mesh, U), rtol=3.e-14)
    assert (cyl.primitive(new, V, GAMMA)[:, 4] > 0.).all()


def test_converging_generators_separate_without_rotating_the_face():
    # Two finite-area cells can have nearly coincident sites in a cold,
    # converging flow. The gas velocities must survive the mesh correction.
    R, z = np.meshgrid(np.arange(1, 8)*.1, np.arange(-3, 4)*.1)
    x = np.column_stack((R.ravel(), z.ravel()))
    i, j = len(x)//2, len(x)
    x = np.vstack((x, x[i]+[1.e-5, 0.]))
    m = cyl.Mesh.sphere(x, 1., 32)
    q = np.tile([1., 0., 1., 0., TCUT], (len(x), 1))
    q[[i, j], 1] = [.25, -.25]
    q[[i, j], 3] = [.08, -.08]
    w, v, fast = cyl._motion(m, q, GAMMA)
    assert w[i, 0] < w[j, 0]
    assert w[i, 1] == w[j, 1]
    np.testing.assert_array_equal(v, q[:, [1, 3]])
    np.testing.assert_array_equal(w[m.i[m.kind == SPHERE]], 0.)
    face = (m.i == i) & (m.j == j)
    assert face.sum() == 1 and abs(m.speed(w)[face][0]) < fast[i]
    dt = cyl.timestep(m, cyl.conserved(m, q, GAMMA), GAMMA)
    new = m.rebuild(m.points + dt*w)
    assert new.points[j, 0]-new.points[i, 0] > x[j, 0]-x[i, 0]
    np.testing.assert_allclose(new.volume.sum(), m.box_volume, rtol=2.e-15)


def test_spherical_volume_and_boundary_characteristics(flow):
    m, U = initial(flow, 32, 128)
    exact = 4*np.pi/3*OUTER**3
    np.testing.assert_allclose(m.volume.sum(), m.box_volume, rtol=2.e-15)
    assert abs(m.box_volume/exact-1) < 1.6e-4
    np.testing.assert_allclose(m.net(m.normal[:, 0]*m.area), 2*np.pi*m.cross_section, atol=3.e-11)
    np.testing.assert_allclose(m.net(m.normal[:, 1]*m.area), 0., atol=3.e-11)
    q = cyl.primitive(m, U, GAMMA)
    k = m.kind == SPHERE
    normal, cells = m.normal[k], m.i[k]
    base = flow.reservoir(m, q, k)
    vn = (normal*base[:, [1, 3]]).sum(axis=1)
    inward = -m.area[k]*base[:, 0]*vn
    assert inward.sum()/flow.mdot == pytest.approx(1., abs=8.e-5)
    assert (inward @ (m.face[k, 0]*base[:, 2]))/inward.sum() == pytest.approx(2/3, abs=2.e-5)
    # A small interior wave changes J+ at the surface but not entropy or J-.
    q[:, 3] += .01
    wave = flow.reservoir(m, q, k)
    dv = (normal*(wave[:, [1, 3]]-base[:, [1, 3]])).sum(axis=1)
    dc = np.sqrt(GAMMA*wave[:, 4]/wave[:, 0])-1.
    np.testing.assert_allclose(dv-2*dc/(GAMMA-1), 0., atol=3.e-15)
    np.testing.assert_allclose(dv+2*dc/(GAMMA-1), .01*normal[:, 1], atol=3.e-15)
    np.testing.assert_allclose(wave[:, 4]/wave[:, 0]**GAMMA, base[:, 4]/base[:, 0]**GAMMA)
    np.testing.assert_allclose(wave[:, 2], base[:, 2])
    assert len(np.unique(cells)) > 1


def test_cooling_cutoff_and_star_sink(flow):
    m, _ = initial(flow, 32, 128)
    q = flow.initial(m.centroid)
    q[:, 0] = 20*flow.rho_ref
    T = np.resize([TCUT/2, TCUT, 1.5*TCUT, 1.], len(q))
    q[:, 4] = q[:, 0]*T
    U = cyl.conserved(m, q, GAMMA)
    dt = .01
    V, loss = cool(m, U, dt)
    expected = np.minimum(T, np.maximum(T**1.5-q[:, 0]*np.sqrt(TVIR)*dt, TCUT**1.5)**(2/3))
    np.testing.assert_allclose(cyl.primitive(m, V, GAMMA)[:, 4]/q[:, 0], expected)
    np.testing.assert_array_equal(V[:, :4], U[:, :4])
    np.testing.assert_allclose((U[:, 4]-V[:, 4]).sum(), loss)
    selected = (np.linalg.norm(m.centroid, axis=1) < 2.) & (T < 2*TCUT)
    assert selected.any()
    V, removed = star_formation(m, U, flow.rho_ref, TSTAR)
    np.testing.assert_allclose(V[selected], U[selected]/np.e)
    np.testing.assert_array_equal(V[~selected], U[~selected])
    np.testing.assert_allclose(V+removed, U)
    np.testing.assert_allclose(cyl.primitive(m, V, GAMMA)[:, 1:4], q[:, 1:4])
    np.testing.assert_array_equal(star_formation(m, U, 3*flow.rho_ref, TSTAR)[0], U)


def test_moving_open_budget_and_mass_refinement(flow):
    m, U = initial(flow, 32, 128)
    start = totals(m, U)
    positions = m.points.copy()
    dt = .01
    m, U, out, stars, loss, *_ = advance(flow, m, U, dt)
    assert out[0] < 0 and out[1] < 0 and loss > 0
    np.testing.assert_allclose(positions[m.i[m.kind == SPHERE]], m.points[m.i[m.kind == SPHERE]])
    assert np.max(abs(positions-m.points)) > 1.e-4
    m, U, split, merge = refine(flow, m, U, 128, 128)
    assert split > 0
    assert m.segments == 128
    np.testing.assert_allclose(totals(m, U)+out+stars+[0., 0., loss], start, rtol=3.e-14)
    target = target_mass(flow, np.array([.1, 2., 90.]), 128)
    np.testing.assert_array_equal(target, flow.mdot/128)


def test_halo_coarsening_keeps_the_same_inner_mass_target(flow):
    r = np.array([.01, 1., 2., 50., 100.])
    mass = target_mass(flow, r, 64, 768)
    np.testing.assert_array_equal(mass[:3], flow.mdot/64)
    rho = flow.spherical(r[3:])[0]
    np.testing.assert_allclose(4*np.pi*r[3:]**3*rho/mass[3:], 768.)


def test_overweight_surface_cell_spawns_a_new_site_without_a_second_mass_source():
    m, U = initial(Flow(.1), 32, 128)
    U /= U[:, :1].copy()
    surface = m.i[m.kind == SPHERE]
    cell = surface[np.argmax(m.radius[surface])]
    U[cell] *= 2.1
    before = totals(m, U)
    new, V, split, merge = cyl.adapt(m, U, "mass", 1., potential=potential, remap_order=2)
    assert (split, merge) == (1, 0)
    assert len(new.points) == len(m.points)+1
    assert np.any(new.i[new.kind == SPHERE] >= len(m.points)-1)
    np.testing.assert_allclose(new.volume.sum(), m.volume.sum(), rtol=2.e-15)
    np.testing.assert_allclose(totals(new, V), before, rtol=2.e-14)


def test_surface_diagnostic_separates_gross_and_net_inflow():
    # A uniform vertical stream crosses each hemisphere at pi r^2 rho v.
    mesh = cyl.Mesh.sphere(np.array([[1., 0.], [2., 0.], [.5, 1.], [.5, -1.]]), 4., 32)
    q = np.tile([1., 0., 1., -1., TCUT], (len(mesh.points), 1))
    q[:, 2] /= mesh.radius
    rates, dT, dj = inflow(mesh, q)
    assert abs(rates["net_r2"]) < 1.e-12
    assert abs(rates["angular_r2"]) < 1.e-12
    np.testing.assert_allclose([rates["inward_r2"], rates["cold_r2"], dT.sum(), dj.sum()], 4*np.pi)
    q[:, 2] *= -1.
    rates, _, dj = inflow(mesh, q)
    assert dj.sum() == 0. and rates["retrograde_r2"] == pytest.approx(4*np.pi)


def test_hlle_retry_is_local_to_flagged_faces():
    from movingmesh.riemann import hllc

    # A stationary contact has zero HLLC mass flux. The HLLE replacement
    # has diffusive mass flux c_max (rho_L-rho_R)/2 on the flagged face.
    left = np.tile([2., 0., 0., 1.], (2, 1))
    right = np.tile([1., 0., 0., 1.], (2, 1))
    normal = np.tile([1., 0.], (2, 1))
    flux = hllc(left, right, normal, 0., GAMMA, force_hlle=np.array([False, True]))
    np.testing.assert_allclose(flux[:, 0], [0., .5*np.sqrt(GAMMA)], atol=1.e-14)
    np.testing.assert_allclose(flux[:, 1], 1.)


def test_supersonic_characteristics(flow):
    mesh, U = initial(flow, 32, 128)
    k = mesh.kind == SPHERE
    cells = mesh.i[k]
    q = cyl.primitive(mesh, U, GAMMA)
    directions = mesh.centroid/np.linalg.norm(mesh.centroid, axis=1)[:, None]
    q[:, [1, 3]] = 3*directions
    np.testing.assert_allclose(flow.reservoir(mesh, q, k), q[cells])
    q[:, [1, 3]] *= -1
    x = mesh.face[k]
    ref = flow.initial(OUTER*x/np.linalg.norm(x, axis=1)[:, None])
    np.testing.assert_allclose(flow.reservoir(mesh, q, k), ref, atol=2.e-15)


def test_cold_split_uses_intersection_lever_arms():
    """A constant physical v_phi should survive independent radial splits."""
    from movingmesh.adapt import remap

    old = cyl.Mesh.sphere(np.array([[.1, 0.], [.48, 0.], [.85, 0.],
                                    [.18, .6], [.18, -.6], [.55, .6], [.55, -.6]]), 1., 32)
    new = old.rebuild(np.vstack((np.delete(old.points, 1, axis=0), [.37, 0.], [.59, 0.])))
    q = np.tile([1., -.25, 1., .1, TCUT], (len(old.points), 1))
    U = cyl.conserved(old, q, GAMMA)
    V = remap(old, new, U, order=2)
    np.testing.assert_allclose(V.sum(axis=0), U.sum(axis=0), atol=3.e-14)
    np.testing.assert_allclose(cyl.primitive(new, V, GAMMA), np.tile(q[0], (len(V), 1)), atol=3.e-12)


def test_local_pressure_recovery_moves_only_heat():
    R, z = np.meshgrid(np.arange(1, 8)*.1, np.arange(-3, 4)*.1)
    m = cyl.Mesh.sphere(np.column_stack((R.ravel(), z.ravel())), 1., 32)
    q = np.tile([1., -.3, .5, -.1, TCUT], (len(m.points), 1))
    cell = len(q)//2
    thermal = m.volume*TCUT/(GAMMA-1)
    faces = (m.i == cell) | (m.j == cell)
    neighbors = m.i[faces]+m.j[faces]-cell
    for factor in (.01, 1.2):
        deficit = factor*thermal[neighbors].sum()
        U = cyl.conserved(m, q, GAMMA)
        U[cell, 4] -= thermal[cell]+deficit
        old = U.copy()
        if factor > 1.:
            reject = np.zeros(len(U), bool)
            assert cyl._share_heat(m, U, reject=reject) == (0., 0.)
            np.testing.assert_array_equal(np.flatnonzero(reject), [cell])
            np.testing.assert_array_equal(U, old)
        moved, extended = cyl._share_heat(m, U)
        assert moved > deficit
        assert extended == (moved if factor > 1. else 0.)
        np.testing.assert_array_equal(U[:, :4], old[:, :4])
        np.testing.assert_allclose(U.sum(axis=0), old.sum(axis=0), atol=2.e-15)
        assert (cyl.primitive(m, U, GAMMA)[:, 4] > 0).all()

    U[cell, 4] -= 2*thermal.sum()
    with pytest.raises(FloatingPointError, match="Insufficient nearby"):
        cyl._share_heat(m, U)


def test_depleted_disk_patch_recovers_without_changing_angular_momentum():
    """A cold ring with the nearest useful heat reservoir six faces away."""
    R, z = np.meshgrid(np.arange(1, 16)*.05, np.arange(-7, 8)*.05)
    mesh = cyl.Mesh.sphere(np.column_stack((R.ravel(), z.ravel())), 1., 64)
    center = len(mesh.points)//2
    near = np.arange(len(mesh.points)) == center
    for _ in range(5):
        edges = near[mesh.i] | near[mesh.j]
        near[mesh.i[edges]] = near[mesh.j[edges]] = True
    q = np.tile([1., .3, 1.5, -.1, TCUT], (len(near), 1))
    q[near, 4] = 1.e-8
    U = cyl.conserved(mesh, q, GAMMA)
    U[center, 4] -= .01*mesh.volume[center]
    before = U.copy()
    for depth in (4, 5):
        with pytest.raises(FloatingPointError, match="Insufficient nearby"):
            cyl._share_heat(mesh, U.copy(), max_layers=depth)
    reject = np.zeros(len(U), bool)
    cyl._share_heat(mesh, U, reject=reject)
    assert reject[center]
    np.testing.assert_array_equal(U, before)
    moved, extended = cyl._share_heat(mesh, U)
    assert moved == extended > 0.
    np.testing.assert_array_equal(U[:, :4], before[:, :4])
    np.testing.assert_allclose(U[:, 4].sum(), before[:, 4].sum(), rtol=1.e-15)
    assert (cyl.primitive(mesh, U, GAMMA)[:, 4] > 0.).all()


def test_short_driver_records_fluxes_and_budget(tmp_path):
    result = run(10., resolution=32, shell_cap=128, end=.25, output=tmp_path)
    assert result["time"] == .25
    assert result["splits"]+result["merges"] > 0
    assert result["mass_out"] < 0 and result["angular_out"] < 0
    assert max(abs(result[key+"_error"]) for key in ("mass", "angular", "energy")) < 1.e-12
    folder = tmp_path/"n32_cap128"/"rs10"
    history = np.genfromtxt(folder/"history.csv", names=True, delimiter=",")
    with np.load(folder/"rates.npz") as data:
        np.testing.assert_array_equal(data["time"], history["time"])
        np.testing.assert_allclose(data["inward_T"].sum(axis=1), history["inward_r2"])
        assert data["formed_R"][-1].sum() == pytest.approx(result["mass_star"])
    with np.load(folder/"final.npz") as data:
        assert data["time"] == .25 and len(data["U"]) == result["cells"]


def test_resume_rotating_run(tmp_path):
    params = dict(sonic=10., resolution=16, shell_cap=192, ic="rotating", thermal_weight=.125,
                  thermal_radius=5.,
                  end=.5*TCIRC+.15, frames=True)
    run(**params, output=tmp_path/"full")
    rel = "n16_cap192/rs10"
    first, second = (tmp_path/name/rel for name in ("full", "resumed"))
    state = first/"half_orbit_1.npz"
    for mismatch in (dict(ic="legacy"), dict(thermal_weight=0.), dict(thermal_radius=1.)):
        with pytest.raises(ValueError, match="Restart parameters"):
            run(**(params | mismatch), output=tmp_path/"bad", restart=state)
    run(**params, output=tmp_path/"resumed", restart=state)
    for filename in ("rates.npz", "final.npz"):
        with np.load(first/filename) as a, np.load(second/filename) as b:
            for key in a.files:
                np.testing.assert_array_equal(a[key], b[key])
    a, b = (np.genfromtxt(p/"history.csv", names=True, delimiter=",") for p in (first, second))
    for key in a.dtype.names:
        if key != "seconds":
            np.testing.assert_array_equal(a[key], b[key])
    frames = second.parent/"movies"/"frames"/second.name
    assert len(list(frames.glob("*.npz"))) == len(b)
    for i in (0, 64, len(b)-1):
        with np.load(frames/f"{i:04d}.npz") as z:
            assert z["step"] == b["step"][i] and z["time"] == b["time"][i]
