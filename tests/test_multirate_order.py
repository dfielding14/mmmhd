"""Temporal convergence of the two-rate R-z solver at a stationary interface."""

from types import SimpleNamespace

import numpy as np
import pytest

from movingmesh.problems import rotating_flow
from movingmesh import cylindrical as cyl
from movingmesh.cgm import GAMMA, TVIR

pytest.importorskip("movingmesh._voronoi")
pytest.importorskip("movingmesh._gcl")
pytest.importorskip("movingmesh._rz_flux")
from movingmesh import multirate, rz_flux  # noqa: E402


def test_second_order_across_cut(monkeypatch):
    # Keep the spatial operator fixed while varying both clocks. The gas
    # contracts and rotates in a smooth harmonic potential while cooling.
    sites = .5*(np.indices((12, 24)).reshape(2, -1).T + [.5, -11.5])
    sites += np.random.default_rng(157).uniform(-.05, .05, sites.shape)
    m = cyl.Mesh.sphere(sites[np.linalg.norm(sites, axis=1) < 5.9], 6., 32, incremental=True)

    def phi(R, z):
        return .01*(R*R + z*z)

    def gas(R, z):
        return np.column_stack((.2 + .01*z + .002*R**2, -.045*R, .04*R,
                                .037 - .04*z, .15 + .006*z + .0015*R**2))

    def boundary(mesh, q, wall):
        return gas(*mesh.face[wall].T)

    flow = SimpleNamespace(rho_ref=1., reservoir=boundary)
    monkeypatch.setattr(rotating_flow, "potential", phi)
    monkeypatch.setattr(multirate, "potential", phi)
    monkeypatch.setattr(cyl, "_motion", lambda mesh, q, gamma: (np.zeros_like(mesh.points), None, None))
    initial = cyl.conserved(m, gas(*m.centroid.T), GAMMA)
    end = 1/16

    # Use full-domain RK4 with unsplit cooling as the time reference.
    # The hot gas stays above the cooling cutoff and the sink is inactive.
    def derivative(U):
        q = cyl.primitive(m, U, GAMMA)
        rate, _, _ = rz_flux.rhs(m, U, q, GAMMA, np.zeros_like(m.area), phi, boundary, None,
                                 taper=multirate.PLM_TAPER)
        rate[:, 4] -= U[:, 0]*q[:, 0]*np.sqrt(TVIR*q[:, 0]/q[:, 4])
        return rate

    reference = initial.copy()
    h = end/128
    for _ in range(128):
        a = derivative(reference)
        b = derivative(reference + .5*h*a)
        c = derivative(reference + .5*h*b)
        d = derivative(reference + h*c)
        reference += (h/6)*(a + 2*b + 2*c + d)

    inner = np.linalg.norm(m.centroid, axis=1) < 2.
    fine = inner.copy()
    fine[m.j[inner[m.i]]] = True
    fine[m.i[inner[m.j]]] = True
    cut = fine[m.i] != fine[m.j]
    owners = np.zeros(len(initial), bool)
    owners[m.i[cut]] = owners[m.j[cut]] = True

    def take(mesh, U, dt, region):
        if len(U) == len(initial):
            np.testing.assert_array_equal(region.active, ~fine)
        return rotating_flow.advance(flow, mesh, U, dt, region=region)[:2]

    errors = []
    for intervals in (4, 8, 16):
        H = end/intervals

        def clocks(mesh, *args, **kwargs):
            return np.where(np.linalg.norm(mesh.centroid, axis=1) < 2., H/4, H)

        monkeypatch.setattr(rz_flux, "local_timestep", clocks)
        mesh, U = m, initial
        for _ in range(intervals):
            mesh, U, dt, n = multirate.cycle(mesh, U, H, 4, True, boundary, take)
            assert n == 4 and dt == H
        assert U[fine, 0].sum() > 1.005*initial[fine, 0].sum()
        error = abs(U-reference)
        errors.append([error.sum(), error[owners & fine].sum(), error[owners & ~fine].sum()])
    ratios = np.array(errors[:-1])/errors[1:]
    # Require near-quadratic convergence separately on both sides of the cut.
    assert np.all((ratios > 3.3) & (ratios < 5.6)), ratios
