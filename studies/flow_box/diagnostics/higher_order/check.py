"""Static checks for docs/ROTATING_ICS_HIGHER_ORDER.tex. No time evolution.

From the project root run
  PYTHONPATH=. .venv/bin/python studies/flow_box/diagnostics/higher_order/check.py
"""
from pathlib import Path
import csv

import numpy as np
from scipy.integrate import simpson

from movingmesh.cgm import Flow, GAMMA, TVIR

HERE = Path("output/flow_box/diagnostics/higher_order")
hot = Flow(0.1)


def state(points, terms, taper):
    """Evaluate log-pressure, log-density and the streamline map, then velocities."""
    R, z = points.T
    r = np.hypot(R, z)
    mu, sine = z/r, R/r
    s = (1+r**4)**0.25 if taper else r
    f = r/s
    rho, u, T = hot.spherical(s)
    # The whole test is outside the hot sonic switch. Derivatives are d/d ln r.
    alpha, theta = hot.outer(np.log(s/hot.sonic), nu=1)*f**4
    e = r**2/s**4
    de = (2-4*f**4)*e
    a, da = u**2, 2*alpha*u**2
    x = mu**2
    p, d = 1/8-3*x/4, 31/24-11*x/4
    # Each term adds weight * (P coefficient, density coefficient, mu*(1-x)*B).
    # Supply dB/dx separately for F = dY/dmu.
    pieces = [(e, de, p, d, 5/18, 0)]
    if 'rotation' in terms:
        pieces.append((e**2, 2*e*de, 7649/19680-7*x/8+7*x*x/6,
                       37613/19680-371*x/72+97*x*x/18,
                       (10309-12861*x)/3240, -12861/3240))
    if 'inflow' in terms:
        pieces.append((e*a, de*a+e*da, (409+474*x)/1104,
                       (-1535+6954*x)/1104, 79/23, 0))
    if 'boundary' in terms:
        h, dh = 1.5*T-1+6*a/23, 1.5*T*theta+6*da/23
        lam = (3*np.sqrt(105)-15)/20
        ph = 3*x/4-257/436+21*np.sqrt(105)/872
        pieces.append((e*h, de*h+e*dh, ph, ((7-2*lam)*ph+4*p)/3,
                       5*(np.sqrt(105)-9)/9, 0))
    L, D, Y, F, G = 0., 0., mu, 1., 0.
    for weight, derivative, pressure, density, B, Bx in pieces:
        L = L+weight*pressure
        D = D+weight*density
        Y = Y+weight*mu*(1-x)*B
        F = F+weight*((1-3*x)*B+2*x*(1-x)*Bx)
        G = G+derivative*mu*(1-x)*B
    vr = -u*f*np.exp(-D)*F
    vt = -u*f*np.exp(-D)*G/sine
    vp = f*f*(1-Y**2)/R
    return np.column_stack((rho*np.exp(D), vr*sine+vt*mu, vp,
                            vr*mu-vt*sine, rho*T*np.exp(L)))


def check(terms, taper, radii, nmu, step):
    """Differentiate in cylindrical R,z independently of the spherical derivation."""
    mu, weights = np.polynomial.legendre.leggauss(nmu)
    rays = np.column_stack((np.sqrt(1-mu**2), mu))
    points = (radii[:, None, None]*rays).reshape(-1, 2)
    R, z = points.T
    r = np.hypot(R, z)

    def fields(pos):
        return state(pos, terms, taper)

    def mean(values):
        return values.reshape(-1, nmu) @ (weights/2)

    q = fields(points)
    if taper and not terms:
        np.testing.assert_allclose(q, hot.initial(points, "rotating"), atol=2.e-14, rtol=2.e-13)
    rho, vR, vphi, vz, P = q.T
    rate = (GAMMA-1)*rho**2*(P/rho/TVIR)**(-0.5)/P
    acc = -points/r[:, None]**2
    acc[:, 0] += vphi**2/R
    divv = vR/R
    entropy = rate.copy()
    dlogP = -rate
    for j, v in enumerate([vR, vz]):
        dx = (step*r)[:, None]*np.eye(2)[j]
        dq = (fields(points+dx)-fields(points-dx))/(2*step*r[:, None])
        acc -= v[:, None]*dq[:, [1, 3]]
        acc[:, j] -= dq[:, 4]/rho
        divv += dq[:, 1+2*j]
        entropy += v*(dq[:, 4]/P-GAMMA*dq[:, 0]/rho)
        dlogP -= v*dq[:, 4]/P
    dlogP -= GAMMA*divv
    ar = (points*acc).sum(axis=1)/r
    plus = 0.5*r*(ar+np.sqrt(P/(rho*GAMMA))*dlogP)
    flux = -4*np.pi*r*r*rho*(R*vR+z*vz)/(r*hot.mdot)
    f = radii/(1+radii**4)**0.25 if taper else np.ones_like(radii)
    np.testing.assert_allclose(mean(flux), f**3, rtol=2.e-13)
    np.testing.assert_allclose(mean(flux*R*vphi), 2*f**5/3, rtol=2.e-13)
    assert flux.min() > 0
    return np.column_stack((np.sqrt(mean(r*r*(acc**2).sum(axis=1))),
                            np.sqrt(mean((entropy/rate)**2)), np.sqrt(mean(plus**2)), mean(plus)))


def main():
    HERE.mkdir(parents=True, exist_ok=True)
    with (HERE/"hot.csv").open("w", newline="") as out:
        table = csv.writer(out)
        table.writerow(["continuation", "added_terms", "r", "rms_acc_over_g",
                        "rms_entropy_over_loss", "rms_dt_Aplus_over_g", "mean_dt_Aplus_over_g"])
        for taper in (True, False):
            radii = np.array([1., 1.5, 2., 3., 4., 6., 8., 12., 16.] if taper
                             else [2., 3., 4., 6., 8., 12., 16.])
            for terms in ((), ("rotation",), ("inflow",), ("rotation", "inflow"),
                          ("rotation", "inflow", "boundary")):
                result = check(terms, taper, radii, 96, 1.e-5)
                coarse = check(terms, taper, radii, 48, 2.e-5)
                np.testing.assert_allclose(result, coarse, atol=2.e-9, rtol=0.)
                for r, row in zip(radii, result):
                    table.writerow(["current" if taper else "none", "+".join(terms) or "none", r, *row])
    cold = Flow(10.)
    with (HERE/"cold.csv").open("w", newline="") as out:
        table = csv.writer(out)
        table.writerow(["r", "equatorial_F_leading", "equatorial_F_next", "equatorial_F_orbit"])
        for r in [0.5, 0.75, 1., 1.5, 2., 3.]:
            y = np.geomspace(r, cold.cutoff, 2049)
            u = cold.spherical(y)[1]
            H = (y**-2-cold.cutoff**-2)/u**2
            W = 1/(y*y*u)
            I, J = simpson(W, x=y), simpson(W*H, x=y)
            psi = simpson(W/np.sqrt(1-H), x=y)
            A, C = I*I/2, I**4/24-I*J/2
            table.writerow([r, 1+A, 1+A+A*A-C, 1/np.cos(psi)])


if __name__ == "__main__":
    main()
