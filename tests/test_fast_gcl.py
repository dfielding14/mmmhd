"""Volume closure for the fast two-stage meridional mesh correction."""

import numpy as np
import pytest

from movingmesh import cylindrical as cyl, gcl
from movingmesh.cylmesh import SPHERE
from movingmesh.hydro import _face_speeds, _volume_rate


def sphere():
    rng = np.random.default_rng(528)
    r = np.geomspace(1.e-4, .945, 35)[:, None]
    theta = (np.arange(16)+.5+rng.uniform(-.06, .06, (len(r), 16)))*np.pi/16
    r = r*(1+rng.uniform(-.025, .025, theta.shape))
    x = np.column_stack(((r*np.sin(theta)).ravel(), (r*np.cos(theta)).ravel()))
    m = cyl.Mesh.sphere(x, 1., 64)
    w = m.h[:, None]*rng.uniform(-1., 1., x.shape)
    w[m.i[m.kind == SPHERE]] = 0.
    return m, w


def check_projection(m, new, w, dt, active, reference):
    a, b = gcl.face_speeds(m, new, w, dt, active=active)
    for grid, speed in ((m, a), (new, b)):
        assert speed.dtype == np.float64
        assert np.all(speed[~(grid.inside & active[grid.i] & active[grid.j])] == 0.)
    change = .5*dt*(_volume_rate(m, a)+_volume_rate(new, b))
    error = abs(change-(new.volume-m.volume))/new.volume
    assert np.max(error[active]) < 1.e-13

    # The exact minimizer is orthogonal to the difference of two feasible
    # corrections. A 1% relative error costs at most 0.01% in squared norm.
    area = np.r_[m.area, new.area]
    raw = np.r_[m.speed(w), new.speed(w)]
    exact = np.concatenate(reference)-raw
    fast = np.r_[a, b]-raw
    scale = area @ (exact**2)
    assert area @ ((exact-fast)**2) <= 1.e-4*scale
    assert area @ (fast**2) <= 1.0001*scale
    for first, repeat in zip((a, b), gcl.face_speeds(m, new, w, dt, active=active)):
        np.testing.assert_array_equal(first, repeat)


@pytest.mark.parametrize("dt", [.14, 1.e-8])
def test_topology_flips_and_roundoff_dominated_motion(dt, monkeypatch):
    m, w = sphere()
    new = m.rebuild(m.points+dt*w)
    assert m.volume.max()/m.volume.min() > 1.e12
    if dt > .1:
        assert len(set(zip(new.i, new.j))-set(zip(m.i, m.j))) > 100
    if gcl._gcl is not None:
        # A silent fallback would not test the compiled iteration or residual lift.
        monkeypatch.setattr(gcl, "_direct", lambda *args: pytest.fail("Unexpected direct solve"))
    check_projection(m, new, w, dt, np.ones(len(w), bool), _face_speeds(m, new, w, dt))


@pytest.mark.parametrize("direct", [False, True])
def test_disconnected_active_regions_and_fixed_cuts(direct, monkeypatch):
    m = cyl.Mesh.rz(17, 31)
    rng = np.random.default_rng(75)
    m = m.rebuild(m.points+rng.uniform(-.01, .01, m.points.shape))
    w = m.h[:, None]*rng.uniform(-1., 1., m.points.shape)
    active = abs(m.points[:, 1]) > .14
    # Two moving caps and a stationary singleton with no usable edge.
    active[np.argmin(np.linalg.norm(m.points-[.5, 0.], axis=1))] = True
    w[abs(m.points[:, 1]) < .26] = 0.
    dt = .11
    new = m.rebuild(m.points+dt*w)
    reference = gcl._direct(m, new, w, dt, active)
    if direct:
        monkeypatch.setattr(gcl, "_gcl", None)
    check_projection(m, new, w, dt, active, reference)
    # A singleton that changed volume cannot be closed through a fixed seam.
    bad = np.zeros_like(active)
    bad[np.argmax(abs(m.volume-new.volume))] = True
    with pytest.raises(FloatingPointError, match="fixed mesh interface"):
        gcl.face_speeds(m, new, w, dt, active=bad)


def test_uniform_gas_on_the_moving_sphere(monkeypatch):
    monkeypatch.setattr(cyl, "_face_speeds", gcl.face_speeds)
    m, _ = sphere()
    gamma = 5/3
    q = np.tile([1., 0., 0., 0., .6], (len(m.points), 1))
    U = cyl.conserved(m, q, gamma)
    start = m.points.copy()
    for _ in range(3):
        m, U = cyl.step(m, U, cyl.timestep(m, U, gamma), gamma)
    assert np.max(abs(m.points-start)) > 0.
    np.testing.assert_allclose(cyl.primitive(m, U, gamma), q, rtol=0., atol=2.e-13)


def test_open_patch_and_prescribed_sweep(monkeypatch):
    # Two fast islands share one connected slow exterior. Their boundaries
    # deform, exchange volume and change the set of neighbors during the step.
    m = cyl.Mesh.rz(27, 51)
    rng = np.random.default_rng(47)
    m = m.rebuild(m.points+rng.uniform(-.005, .005, m.points.shape))
    w = m.h[:, None]*rng.uniform(-1., 1., m.points.shape)
    w[m.i[~m.inside]] = 0.
    fast = np.hypot(abs(m.points[:, 0]-.5)-.22, m.points[:, 1]) < .16
    h = .126
    new = m.rebuild(m.points+h*w)

    def cut(mesh):
        faces = fast[mesh.i] != fast[mesh.j]
        return set(zip(mesh.i[faces], mesh.j[faces]))

    assert len(cut(m)^cut(new)) > 10
    reference = gcl._direct(m, new, w, h, fast, open_cut=True)
    if gcl._gcl is not None:
        with monkeypatch.context() as mp:
            mp.setattr(gcl, "_direct", lambda *args: pytest.fail("Unexpected direct solve"))
            a, b = gcl.face_speeds(m, new, w, h, active=fast, open_cut=True)
        area = np.r_[m.area, new.area]
        raw = np.r_[m.speed(w), new.speed(w)]
        exact = np.concatenate(reference)
        live = np.r_[fast[m.i] | fast[m.j], fast[new.i] | fast[new.j]]
        assert area@((np.r_[a, b]-exact)**2) < 1.e-4*(area@((exact-raw)**2*live))
    else:
        a, b = reference
    swept = .5*h*(_volume_rate(m, a)+_volume_rate(new, b))
    assert np.max(abs(swept[~fast])) > 1.e-5
    assert abs(swept[fast].sum()) > 1.e-6
    for native in (True, False):
        if not native:
            monkeypatch.setattr(gcl, "_gcl", None)
        c, d = gcl.face_speeds(m, new, w, h, active=~fast, cut_volume=np.where(fast, 0., swept))
        net = swept+.5*h*(_volume_rate(m, c)+_volume_rate(new, d))
        assert np.max(abs(m.volume+net-new.volume)/new.volume) < 1.e-13
    with pytest.raises(FloatingPointError, match="Unbalanced"):
        gcl.face_speeds(m, new, w, h, active=~fast, cut_volume=.99*swept)
