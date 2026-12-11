"""Geometry and wave measurements used by the rotating cooling-flow experiment."""

import numpy as np
import pytest

from movingmesh import cylindrical as cyl
from movingmesh.cgm import Flow, GAMMA, TCUT, TVIR, cool
from movingmesh.cylmesh import Mesh

pytest.importorskip("dbfplot")
from movingmesh.analysis.flow_interface import cut_statistics, face_statistics, radial_cuts, vertical_cuts
from movingmesh.analysis.flow_phase_budget import split_loss
from movingmesh.analysis.flow_waves import acceleration, characteristics, window


def test_vertical_cells_and_face_weights():
    # Exact horizontal faces at |z|=0.15, 0.25 and 0.35 on this part of the grid.
    R, z = np.meshgrid(.05+.1*np.arange(15), .1*np.arange(-12, 13))
    m = Mesh.sphere(np.column_stack((R.ravel(), z.ravel())), 3., 64)
    q = np.zeros((len(m.points), 5))
    q[:, 0] = 1.
    height = abs(m.points[:, 1])
    q[:, 4] = np.where(height < .15, TCUT, np.where(height < .35, .2*TVIR, TVIR))
    data = cut_statistics(vertical_cuts(m, q))
    assert data["coverage"] == 1 and data["direct"] == 0
    assert data["n_mid"] == data["n_cold"] == 2
    np.testing.assert_allclose([data[k] for k in ("z_cold", "z_hot", "width", "h_cold", "h_hot")],
                               [.15, .35, .2, .1, .1])
    np.testing.assert_allclose([data["cold_surface_density"], data["cold_z_rms"],
                                data["cold_T"], data["cold_vz2_over_T"]],
                               [.30, .15/np.sqrt(3), TCUT, 0.])
    q[:, 3] = -.2
    moving = cut_statistics(vertical_cuts(m, q))
    assert moving["cold_vz2_over_T"] == pytest.approx(.04/TCUT)
    assert moving["stress_hot"] == pytest.approx(TVIR+.04)
    surface = face_statistics(m, q)
    np.testing.assert_allclose(surface["area"], 2*np.pi*(1-.2**2))
    assert surface["direct_area"] == 0
    q[height > .15, 4] = TVIR
    assert face_statistics(m, q)["direct_area"] == 1
    assert cut_statistics(vertical_cuts(m, q))["direct"] == 1
    q[:, 4] = TCUT
    cold = cut_statistics(vertical_cuts(m, q))
    assert cold["coverage"] == 0 and np.isnan(cold["direct"])
    assert cold["cold_z_rms"] == pytest.approx(1/np.sqrt(3))
    q[:, 4] = TVIR
    hot = cut_statistics(vertical_cuts(m, q))
    assert hot["cold_surface_density"] == 0 and np.isnan(hot["cold_z_rms"])


def test_acoustic_directions_and_window_limits():
    r = np.linspace(1., 100., 601)
    hot = Flow(.1)
    out, incoming = characteristics(hot, r)
    assert out[0] == incoming[-1] == 0
    assert (np.diff(out) > 0.).all() and (np.diff(incoming) < 0.).all()
    assert out[-1] > incoming[0] > 0.
    cold = Flow(10.)
    outside, cold_in = characteristics(cold, r)
    assert np.isnan(outside).all()
    for flow, travel in ((hot, incoming), (cold, cold_in)):
        _, u, temperature = flow.spherical(r)
        slow = 1/(np.sqrt(GAMMA*temperature)+u)
        np.testing.assert_allclose(-np.diff(travel), .5*(slow[1:]+slow[:-1])*np.diff(r))
    t = np.array([0., .35, .45, .93, 1.])
    samples, values = window(t, 2*t-1, .2, .8)
    np.testing.assert_allclose(samples, [.2, .35, .45, .8])
    np.testing.assert_allclose(values, 2*samples-1)
    radii = np.array([1.5, 2., 4., 8., 12.])
    np.testing.assert_allclose(acceleration(hot, "legacy", radii), np.sqrt(2/3)/radii**2, rtol=1.e-5)


def test_radial_cooling_front_on_a_known_mesh():
    R, z = np.meshgrid(np.arange(1., 10.), [-1., 0., 1.])
    m = Mesh.sphere(np.column_stack((R.ravel(), z.ravel())), 12., 64)
    q = np.zeros((len(m.points), 5))
    q[:, 0] = 1.
    q[:, 4] = np.where(R.ravel() <= 3., TCUT, np.where(R.ravel() <= 5., .2*TVIR, TVIR))
    ray, = radial_cuts(m, q, nmu=1)
    assert ray["n_mid"] == 2
    np.testing.assert_allclose([ray["r_cold"], ray["r_hot"], ray["h_hot"]], [3.5, 5.5, 1.])


def test_cooling_losses_count_only_the_crossed_temperature_intervals():
    m = Mesh.rz(10, 4, rmax=2.)
    q = np.tile([1., -.2, .5, .1, TVIR], (len(m.points), 1))
    U = cyl.conserved(m, q, GAMMA)
    V, total = cool(m, U, 1.)
    before, after, loss, disk, warm, hot, subcell, several = split_loss(m, U, V)
    assert before == 0.
    np.testing.assert_allclose([after, loss], [m.volume.sum(), total])
    # This grid has faces at R=0.2 and R=1, and is one unit tall.
    scale = np.pi*(1-.2**2)/(GAMMA-1)
    np.testing.assert_allclose([disk, warm, hot, disk-warm-hot],
                               scale*np.array([TVIR-TCUT, .5*TVIR-2*TCUT, .5*TVIR, TCUT]))
    assert subcell == pytest.approx(warm) and several == 0.


def test_cooling_resolution_changes_during_one_source_step():
    m = Mesh.rz(10, 4, rmax=2.)
    # On this mesh, choose rho to make c_s t_cool equal to h at T=0.1.
    density = np.sqrt(GAMMA)*.1**2/((GAMMA-1)*np.sqrt(TVIR)*np.sqrt(.2*.25))
    q = np.tile([density, 0., 0., 0., density*TVIR], (len(m.points), 1))
    U = cyl.conserved(m, q, GAMMA)
    V, _ = cool(m, U, 10.)
    _, _, _, _, warm, _, subcell, several = split_loss(m, U, V)
    width = .5*TVIR-2*TCUT
    np.testing.assert_allclose([subcell/warm, several/warm],
                               [(.1-2*TCUT)/width, (.5*TVIR-np.sqrt(3)*.1)/width])
