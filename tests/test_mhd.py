import numpy as np
import pytest

from movingmesh import box, hydro, mhd, superbubble
from movingmesh.adapt import measure, remap
from movingmesh.ct import Field
from movingmesh.mesh import build
from movingmesh.problems.prepare_ism import prepare
from movingmesh.benchmarks.validate_mhd import audit, initial

GAMMA = 5/3


@pytest.mark.parametrize("case", ["fast", "alfven"])
def test_quarter_period_wave_phase(case):
    f, U, g, period = initial(case, 16)
    t, end = 0., period/4
    while t < end:
        dt = min(mhd.timestep(f, U, g), end-t)
        f, U = mhd.step(f, U, dt, g)
        t += dt
    q = mhd.primitive(f, U, g)
    x, y = f.mesh.centroid.T
    if case == "fast":
        error = (q[:, 6]-1.)/1.e-5 - np.sin(2*np.pi*x)
    else:
        error = q[:, 7]/.1 + np.cos(2*np.pi*(x+y))
    assert abs(error) @ f.mesh.volume < .06


def test_out_of_plane_viscous_shear():
    f, _, g, _ = initial("fast", 16)
    f = Field(f.mesh, np.zeros_like(f.a))
    q = np.tile([1., 0., 0., 0., 1., .4], (len(f.a), 1))
    k, mu, end = 2*np.pi, .05, .05
    q[:, 3] = 1.e-4*np.cos(k*f.mesh.centroid[:, 0])
    U = mhd.conserved(f, q, g)
    t = 0.
    while t < end:
        dt = min(mhd.timestep(f, U, g, viscosity=mu), end-t)
        f, U = mhd.step(f, U, dt, g, viscosity=mu)
        t += dt
    vz = mhd.primitive(f, U, g)[:, 3]
    np.testing.assert_allclose(vz, q[:, 3]*np.exp(-mu*k*k*end), atol=2.e-7)


def test_custom_gas_criterion_sees_the_same_columns_from_initialization(tmp_path):
    seen = []

    def criterion(U):
        seen.append(U.shape[1])
        return U[:, 4]

    box.run(n=12, end=.05, criterion=criterion, magnetic_field=(.4, -.3, .1), output=tmp_path)
    assert len(seen) > 1 and set(seen) == {5}


def test_freestream_through_flips_and_a_seam():
    rng = np.random.default_rng(34)
    grid = np.indices((8, 8)).reshape(2, -1).T
    m = build((grid+rng.uniform(-.4, .4, grid.shape))/8)
    f = Field(m, np.zeros(len(grid)), [.4, .3])
    q = np.tile([1., 3., 2., -1., 1., .23], (len(grid), 1))
    U = mhd.conserved(f, q, GAMMA)
    for _ in range(8):
        f, U = mhd.step(f, U, mhd.timestep(f, U, GAMMA), GAMMA)
        assert max(f.divergence()[1]) < 64*np.finfo(float).eps
    assert set(zip(m.i, m.j)) != set(zip(f.mesh.i, f.mesh.j))
    assert np.max(abs(f.mesh.points-m.points)) > .5
    np.testing.assert_allclose(mhd.primitive(f, U, GAMMA)[:, [0, 1, 2, 3, 4, 7]], q,
                               rtol=0., atol=1e-13)
    np.testing.assert_allclose(f.B, np.tile(f.mean, (len(q), 1)), atol=1e-13)


def test_galilean_boost_changes_only_position_and_velocity():
    f, U, g, _ = initial("alfven", 12)
    q = mhd.primitive(f, U, g)[:, [0, 1, 2, 3, 4, 7]]
    boost = np.array([3., -2.])
    q[:, 1:3] += boost
    b, V = f, mhd.conserved(f, q, g)
    for _ in range(8):
        f, U = mhd.step(f, U, .003, g)
        b, V = mhd.step(b, V, .003, g)
    shift = (b.mesh.points-f.mesh.points-.024*boost+.5) % 1.-.5
    np.testing.assert_allclose(shift, 0., atol=1e-13)
    boosted = mhd.primitive(b, V, g)
    boosted[:, 1:3] -= boost
    np.testing.assert_allclose(boosted, mhd.primitive(f, U, g), atol=1e-12)
    np.testing.assert_allclose(b.a, f.a, atol=1e-13)


def test_unmagnetized_limit_and_fast_timestep():
    m, gas = box.initial(12, np.random.default_rng(21))
    f, U = mhd.magnetize(m, gas, [0., 0., 0.])
    strong, V = mhd.magnetize(m, gas, [10., 3., 1.])
    dt = mhd.timestep(f, U, GAMMA)
    assert mhd.timestep(strong, V, GAMMA) < dt/5
    new, expected = hydro.step(m, gas, dt, GAMMA)
    f, U = mhd.step(f, U, dt, GAMMA)
    np.testing.assert_allclose(new.points, f.mesh.points, atol=1e-14)
    np.testing.assert_allclose(U[:, [0, 1, 2, 4]], expected, atol=1e-14)
    np.testing.assert_array_equal(f.flux, 0.)


def test_magnetize_rejects_incompatible_input():
    m, gas = box.initial(8, np.random.default_rng(21))
    with pytest.raises(ValueError, match="field"):
        mhd.magnetize(m, gas, [0., 1.])
    with pytest.raises(ValueError, match="Euler"):
        mhd.magnetize(m, gas[:, :3], [0., 1., 0.])
    with pytest.raises(ValueError, match="planar"):
        mhd.magnetize(*superbubble.initial(32, radial=True), [1., 0., 0.])


def test_adaptation_and_insertion_conserve_mhd_and_tracer():
    f, U, g, _ = initial("vortex", 16)
    U = np.column_stack((U, U[:, 0]*np.linspace(0., 1., len(U))))
    total = U.sum(axis=0)
    f, U, splits, _ = mhd.adapt(f, U, "thermal", measure(mhd.gas(f, U)[:, :-1], "thermal").mean()/3)
    assert splits > 0
    f, U, _, merges = mhd.adapt(f, U, "mass", 4*U[:, 0].mean())
    assert merges > 0
    f, U, count = mhd.accept_remap(f, U, superbubble.insert_generators(f.mesh, U, 32))
    assert count > 0
    opts = dict(viscosity=lambda rho, T: 1.e-4*rho, conductivity=1.e-4)
    f, U, work = mhd.step(f, U, mhd.timestep(f, U, g, **opts), g, pressure_work=True, **opts)
    assert np.isfinite(work)
    np.testing.assert_allclose(U.sum(axis=0), total, atol=1e-13)
    assert np.all((U[:, 6] >= 0) & (U[:, 6] <= U[:, 0]))
    audit(dict(**f.snapshot(), volume=f.mesh.volume))


def test_unsafe_remap_is_vetoed_without_energy_floors():
    f, U, _, _ = initial("vortex", 8)
    new = build(f.mesh.points[:-1])
    proposed = remap(f.mesh, new, U)
    proposed[0, 4] = 0.
    with pytest.warns(RuntimeWarning, match="remesh rejected"):
        old, V, split, merge = mhd.accept_remap(f, U, (new, proposed, 0, 1))
    assert old is f and V is U and split == merge == 0


def test_checkerboard_mode():
    f, U, g, _ = initial("fast", 12)
    f = Field(f.mesh, (-1.)**np.arange(len(U))*1.e-4, f.mean)
    rms = f.a.std()
    f, U = mhd.step(f, U, mhd.timestep(f, U, g), g)
    assert f.a.std() < .95*rms


@pytest.mark.parametrize("jitter", [0., .05, .15])
@pytest.mark.filterwarnings("ignore:Retrying MHD step with local first-order HLLE fluxes:RuntimeWarning")
def test_stretched_shock_tube(jitter):
    f, U, g, end = initial("brio", 32, jitter)
    t = 0.
    while t < end:
        dt = min(mhd.timestep(f, U, g), end-t)
        f, U = mhd.step(f, U, dt, g)
        assert mhd.primitive(f, U, g)[:, 4].min() > .02
        t += dt
    q = mhd.primitive(f, U, g)
    assert q[:, 4].min() > .05 and np.max(abs(q[:, 2])) > .5


def test_local_flux_fallback_conserves_energy_and_ct():
    f, U, g, end = initial("brio", 64, jitter=.2, seed=8)
    total = U.sum(axis=0)
    t = 0.
    with pytest.warns(RuntimeWarning, match="local first-order HLLE"):
        while t < end:
            dt = min(mhd.timestep(f, U, g), end-t)
            f, U = mhd.step(f, U, dt, g)
            t += dt
            np.testing.assert_allclose(U.sum(axis=0), total, rtol=0., atol=1.e-13)
            assert f.divergence()[1].max() < 64*np.finfo(float).eps
            assert mhd.primitive(f, U, g)[:, 4].min() > .02


def test_magnetized_driving_cooling_and_wind(tmp_path):
    background = [.25, .07, .1]
    box.run(n=12, end=.06, output=tmp_path/"box", magnetic_field=background)
    prepare(tmp_path/"box"/"final.npz", tmp_path, n=32)
    with np.load(tmp_path/"initial.npz") as data:
        expected = superbubble.initial_id(*superbubble.ism_state(data))
        audit(data)
    for control in (False, True):
        superbubble.run("tracer", n=32, end=.001, ism=tmp_path/"initial.npz",
                        source_mesh="insert", control=control, output=tmp_path)
        folder = tmp_path/"insert"/"tracer"/("control" if control else "driven")
        h = np.genfromtxt(folder/"history.csv", names=True, delimiter=",")
        assert h["inserted"][-1] > 0 and h["divB_relative"].max() < 64*np.finfo(float).eps
        np.testing.assert_allclose(h["residual"], 0., atol=1e-13)
        np.testing.assert_allclose(h["Bz_integral"], background[2], atol=1e-13)
        np.testing.assert_allclose(h["mass"]-h["mass"][0], h["tag"], atol=1e-13)
        with np.load(folder/"final.npz") as d:
            assert d["initial_id"] == expected
            audit(d)
            np.testing.assert_allclose(measure(d["U"], "thermal").sum(), h["thermal"][-1])
            np.testing.assert_allclose(d["U"][:, -1].sum()+h["magnetic"][-1], h["energy"][-1])
    with pytest.raises(ValueError, match="spherical"):
        superbubble.run("mass", radial=True, magnetic_field=background, output=tmp_path)
    with pytest.raises(ValueError, match="already"):
        superbubble.run("mass", n=32, ism=tmp_path/"initial.npz", magnetic_field=background, output=tmp_path)
