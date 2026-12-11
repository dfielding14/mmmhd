"""Parity and conservative partitioning tests for the compiled R-z solver."""

from copy import copy

import numpy as np
import pytest

from movingmesh import cylindrical as cyl
from movingmesh.cgm import Flow, GAMMA, potential
from movingmesh.cylmesh import SPHERE
from movingmesh.problems.rotating_flow import initial

pytest.importorskip("movingmesh._rz_flux")
from movingmesh import rz_flux  # noqa: E402


@pytest.fixture(scope="module")
def flow_state():
    flow = Flow(.1)
    m, U = initial(flow, 4, 48, ic="rotating")
    q = cyl.primitive(m, U, GAMMA)
    rng = np.random.default_rng(732)
    q[:, [0, 4]] *= np.exp(rng.normal(0., .45, (len(q), 2)))
    q[:, 1:4] += rng.normal(0., .06, (len(q), 3))
    U = cyl.conserved(m, q, GAMMA)
    w, _, _ = cyl._motion(m, q, GAMMA)
    return flow, m, U, q, w


@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("taper", [0., 1/8])
def test_partitioned_rhs(flow_state, fallback, taper):
    flow, m, U, q, w = flow_state
    speed = m.speed(w)
    active = np.linalg.norm(m.centroid, axis=1) < 6.
    active[m.i[m.kind == SPHERE][0]] = True
    cut = active[m.i] != active[m.j]
    troubled = np.zeros(len(U), bool)
    if fallback:
        # Even an inactive donor can force a shared HLLE solve across the cut.
        troubled[np.where(active[m.i[cut]], m.j[cut], m.i[cut])] = True

    reference = m, U, q, w, GAMMA, speed, potential, None, (0., 0., 0.), 1.e-3, flow.reservoir, troubled
    ref, _, out = cyl._rhs(*reference, taper=taper)
    args = m, U, q, GAMMA, speed, potential, flow.reservoir, troubled
    full, _, budget, flux = rz_flux.rhs(*args, return_flux=True, taper=taper)
    fine, _, b1, f1 = rz_flux.rhs(*args, active=active, return_flux=True, taper=taper)
    coarse, _, b2, f2 = rz_flux.rhs(*args, active=~active, skip_cut=True, return_flux=True, taper=taper)
    for mask, skip, rate, boundary in ((active, False, fine, b1), (~active, True, coarse, b2)):
        expected, _, expected_out = cyl._rhs(*reference, active=mask, skip_cut=skip, taper=taper)
        np.testing.assert_allclose(rate, expected, rtol=3.e-13, atol=3.e-14)
        np.testing.assert_allclose(boundary, expected_out, rtol=3.e-14, atol=3.e-14)
    for rate in (full, fine + coarse):
        assert rate.dtype == np.float64
        np.testing.assert_allclose(rate, ref, rtol=3.e-13, atol=3.e-14)
    np.testing.assert_allclose(budget, out, rtol=3.e-14, atol=3.e-14)
    np.testing.assert_allclose(b1+b2, out, rtol=3.e-14, atol=3.e-14)
    np.testing.assert_array_equal(fine[active], full[active])
    np.testing.assert_array_equal(f1 + f2, flux)
    np.testing.assert_array_equal(f2[cut], 0.)
    np.testing.assert_array_equal(f1[cut], flux[cut])

    # Check the actual inactive register, including its cell potential.
    phi = potential(*m.centroid.T)
    saved = fine[~active].copy()
    saved[:, 4] += phi[~active]*saved[:, 0]
    np.testing.assert_allclose(saved, -np.column_stack([m.net(f) for f in f1.T])[~active],
                               rtol=5.e-13, atol=5.e-14)
    balance = fine[:, [0, 2, 4]].sum(axis=0)
    balance[2] += phi @ fine[:, 0]
    np.testing.assert_allclose(balance + b1[:3], 0., atol=2.e-13)


def test_local_timestep(flow_state):
    _, m, U, _, w = flow_state
    dt = rz_flux.local_timestep(m, U, GAMMA, potential=potential)
    expected = cyl.timestep(m, U, GAMMA, potential=potential)
    np.testing.assert_allclose(dt.min(), expected, rtol=2.e-15)
    w = w.copy()
    w[::2] = 0.  # Fixed generators in the buffer.
    q = cyl.primitive(m, U, GAMMA)
    speed = m.speed(w)
    sound = np.sqrt(GAMMA*q[:, 4]/q[:, 0])

    def signal(a):
        return sound[a] + abs((q[a][:, [1, 3]]*m.normal).sum(axis=1) - speed)

    rate = m.area*np.maximum(signal(m.i), signal(m.j))
    strain = np.linalg.norm(w[m.i] - w[m.j], axis=1)/m.distance
    total = np.zeros(len(q))
    shear = np.zeros(len(q))
    np.add.at(total, m.i, rate)
    np.add.at(total, m.j[m.inside], rate[m.inside])
    np.maximum.at(shear, m.i, strain)
    np.maximum.at(shear, m.j, strain)
    accel = cyl._force(m, potential)
    accel[:, 0] += q[:, 2]**2/m.radius
    gravity = np.sqrt(.5*np.linalg.norm(accel, axis=1)/m.h)
    expected = .27/np.maximum.reduce([total/(2*m.volume), shear, abs(q[:, 2])/m.radius, gravity])
    actual = rz_flux.local_timestep(m, U, GAMMA, cfl=.27, potential=potential, w=w)
    np.testing.assert_allclose(actual, expected, rtol=2.e-15)


def test_local_timestep_rejects_mismatched_arrays(flow_state):
    _, mesh, U, _, w = flow_state
    with pytest.raises(ValueError, match="state per cell"):
        rz_flux.local_timestep(mesh, U[:-1], GAMMA, potential=potential, w=w)
    with pytest.raises(ValueError, match="velocity per cell"):
        rz_flux.local_timestep(mesh, U, GAMMA, potential=potential, w=w[:-1])
    m = copy(mesh)
    m.j = mesh.j.copy()
    m.j[0] = len(U)
    with pytest.raises(ValueError, match="face endpoint"):
        rz_flux.local_timestep(m, U, GAMMA, potential=potential, w=w)
    m.j = mesh.j[:-1]
    with pytest.raises(ValueError, match="array shapes"):
        rz_flux.local_timestep(m, U, GAMMA, potential=potential, w=w)


@pytest.mark.parametrize("skip_cut", [False, True])
def test_sparse_two_cell_stencil(flow_state, skip_cut):
    flow, m, U, q, w = flow_state
    speed = m.speed(w)
    active = np.zeros(len(U), bool)
    f = np.flatnonzero(m.inside)[-1]
    active[[m.i[f], m.j[f]]] = True
    args = m, U, q, GAMMA, speed, potential, flow.reservoir, np.zeros(len(U), bool)
    full, _, _, flux = rz_flux.rhs(*args, return_flux=True)
    rate, _, _, resolved = rz_flux.rhs(*args, active=active, skip_cut=skip_cut, return_flux=True)
    keep = active[m.i] & active[m.j] if skip_cut else active[m.i] | active[m.j]
    np.testing.assert_array_equal(resolved[keep], flux[keep])
    np.testing.assert_array_equal(resolved[~keep], 0.)
    if not skip_cut:
        np.testing.assert_array_equal(rate[active], full[active])


def test_flux_rejects_bad_connectivity(flow_state):
    flow, mesh, U, q, _ = flow_state
    m = copy(mesh)
    m.i = m.i.copy()
    m.i[0] = -1
    with pytest.raises(ValueError, match="face endpoint"):
        rz_flux.rhs(m, U, q, GAMMA, np.zeros_like(m.area), potential, flow.reservoir, None)
    m.i = mesh.i
    m.link = m.link[:-1]
    with pytest.raises(ValueError, match="flux arrays"):
        rz_flux.rhs(m, U, q, GAMMA, np.zeros_like(m.area), potential, flow.reservoir, None)


def test_vanishing_diagonal_does_not_jump_other_fluxes():
    from movingmesh.multirate import PLM_TAPER
    from movingmesh.benchmarks.validate_fast_rz import sites, zero

    x = sites("blast", 16)
    site = np.argmin(np.linalg.norm(x-[1.42, .16], axis=1))
    q = np.tile([1., .2, 0., .4, .6], (len(x), 1))
    q += np.random.default_rng(614).uniform(-.1, .1, q.shape)

    def trace(mesh, gas, wall):
        return np.broadcast_to([1., 0., 0., 0., .6], (wall.sum(), 5))

    def rate(offset, taper):
        points = x.copy()
        points[site, 1] += offset
        m = cyl.Mesh.sphere(points, 5., incremental=True)
        k, _, _ = rz_flux.rhs(m, cyl.conserved(m, q, GAMMA), q, GAMMA, np.zeros_like(m.area),
                              zero, trace, None, taper=taper)
        return set(zip(m.i, m.j)), k

    def jump(epsilon, taper):
        left, a = rate(-epsilon, taper)
        right, b = rate(epsilon, taper)
        assert len(left^right) == 8
        return np.max(abs(a-b))

    # Four diagonals flip, with no change to the primitive values. The old
    # cell-wide limiter jumps even for an arbitrarily tiny displacement.
    assert jump(1.e-10, 0.) > .1
    assert jump(1.e-10, PLM_TAPER) < 1.e-8
    assert jump(1.e-8, PLM_TAPER)/jump(1.e-10, PLM_TAPER) == pytest.approx(100., rel=.001)
