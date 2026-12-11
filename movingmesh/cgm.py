"""Dimensionless transonic cooling flow in a truncated isothermal sphere.

R_circ = v_c = Lambda_0 = 1, T = P/rho. The regular sonic conditions
follow CGM_ICs/pysrc/solve_ode.py at 0983e12f. Solve the subsonic branch
as a boundary value problem to impose c_s(r_out) without unstable shooting.
"""

from functools import cached_property

import numpy as np
from scipy.integrate import cumulative_trapezoid, solve_bvp, solve_ivp, trapezoid
from scipy.interpolate import CubicSpline
from scipy.special import i0e

from . import cylindrical as cyl

GAMMA = 5/3
CORE = .01
OUTER = 100.
TVIR = .5
TCUT = TVIR*10**-1.5
TCIRC = 2*np.pi  # circular orbit at R_circ = v_c = 1
TSTAR = TCIRC


def potential(R, z):
    """Continuous potential and force, harmonic core and Keplerian exterior."""
    r = np.hypot(R, z)
    x = np.clip(r, CORE, OUTER)
    return np.log(x/OUTER) + .5*((np.minimum(r, CORE)/CORE)**2-1) - OUTER/np.maximum(r, OUTER)


def _sonic(x):
    """x = v_c^2/(2 c_s^2). Select the root with decreasing Mach number."""
    s = 1-x
    T = .5/(GAMMA*x)
    u = np.sqrt(GAMMA*T)
    b, c = 12-30*s, 30*s*s-34*s+8
    dlnT = (-b+np.sqrt(b*b-24*c))/12
    dlnu = 5*s-2-1.5*dlnT
    return np.log([u, T]), np.array([dlnu, dlnT])


def _slopes(logr, y, p):
    """Derivatives of log(inward speed) and log(T) in log(r/r_sonic)."""
    sonic, _ = _sonic(p[0])
    u, T = y
    q = 2*GAMMA*(1-p[0])*np.exp(-logr + 2*(sonic[0]-u) + 1.5*(sonic[1]-T))
    mach2 = np.exp(2*u-T)/GAMMA
    dlnrho = (2*mach2-np.exp(-T)/GAMMA-q/GAMMA)/(1-mach2)
    return np.array([-2-dlnrho, q+(GAMMA-1)*dlnrho])


class Flow:
    """Nonrotating steady reference and its rotating extension in the R-z plane."""

    def __init__(self, sonic):
        if not CORE < sonic < OUTER:
            raise ValueError("The reference sonic point must be in the flat rotation curve")
        self.sonic = sonic
        eps = self.eps = 1.e-4  # logarithmic offset from the critical point
        end = np.log(OUTER/sonic)
        z = np.linspace(eps, end, 160)

        def conditions(a, b, p):
            ys, slope = _sonic(p[0])
            return np.r_[a-ys-eps*slope, b[1]+np.log(GAMMA)]

        # Near the subsonic similarity solution u ~ r^-1/2 and T ~ 2/3.
        y0, _ = _sonic(.6)
        guess = np.array([y0[0]-.5*z-.04*(1-np.exp(-z)),
                          np.log(2/3)+(y0[1]-np.log(2/3))*np.exp(-z)
                          + np.log(.9)*np.expm1(z)/np.expm1(end)])
        outer = solve_bvp(_slopes, conditions, z, guess, p=[.6], tol=1.e-8, max_nodes=4000)
        if not outer.success:
            raise RuntimeError(outer.message)
        self.outer = outer.sol
        self.ys, self.slope = _sonic(outer.p[0])
        u, T = np.exp(self.ys)
        q = 2*GAMMA*(1-outer.p[0])
        rho = q*u*T**1.5/((GAMMA-1)*sonic*np.sqrt(TVIR))
        self.mdot = 4*np.pi*sonic**2*rho*u
        self.rho_ref = self.mdot/(4*np.pi)

        def reaches_cutoff(z, y):
            return y[1]-np.log(TCUT)

        reaches_cutoff.terminal = True
        inner = solve_ivp(lambda z, y: _slopes(z, y, outer.p), (-eps, np.log(CORE/sonic)),
                          self.ys-eps*self.slope, method="DOP853", events=reaches_cutoff,
                          dense_output=True, rtol=1.e-10, atol=1.e-12)
        if not inner.success:
            raise RuntimeError(inner.message)
        self.inner = inner.sol
        self.cutoff = sonic*np.exp(inner.t[-1]) if inner.status == 1 else 0.
        if self.cutoff > CORE:
            # The limiting cold branch radiates compressional heating at T_cut.
            def cold(z, y):
                return (2*TCUT-1)/(np.exp(2*y)-TCUT)

            infall = solve_ivp(cold, (inner.t[-1], np.log(CORE/sonic)), inner.y[:1, -1],
                               dense_output=True, rtol=1.e-10, atol=1.e-12)
            if not infall.success:
                raise RuntimeError(infall.message)
            self.cold = infall.sol

    def spherical(self, r):
        """rho, positive inward speed and temperature for CORE <= r <= OUTER."""
        r = np.asarray(r, dtype=float)
        if np.any((r < CORE) | (r > OUTER)):
            raise ValueError("Reference radius outside the flat rotation curve")
        z = np.log(r.ravel()/self.sonic)
        y = self.ys[:, None] + z*self.slope[:, None]
        for mask, solution in ((z > self.eps, self.outer),
                               ((z < -self.eps) & (r.ravel() > self.cutoff), self.inner)):
            if mask.any():
                y[:, mask] = solution(z[mask])
        cold = r.ravel() <= self.cutoff
        if cold.any():
            y[0, cold] = self.cold(z[cold])[0]
            y[1, cold] = np.log(TCUT)
        u, T = np.exp(y).reshape((2,)+r.shape)
        return self.rho_ref/(r*r*u), u, T

    @cached_property
    def disk(self):
        """Pressure-confined isothermal disk for the subsonic halo (R_circ = 1)."""
        if self.sonic != .1:
            raise ValueError("The seeded disk is defined for the hot flow with --sonic 0.1")

        # Each equal interval of incoming mu deposits equal mass at R0=1-mu^2.
        # Convolve each ring with a planar Gaussian of half the free scale
        # height at R=1. i0e includes exp(-R*R0/width^2) for stable evaluation.
        width = .5*np.sqrt(TCUT)
        R = np.linspace(0., 1+4*width, 2049)
        mu, w = np.polynomial.legendre.leggauss(96)
        R0 = 1-((mu+1)/2)**2
        rings = np.exp(-.5*((R[:, None]-R0)/width)**2)*i0e(R[:, None]*R0/width**2)
        sigma = (rings @ (.5*w))/(2*np.pi*width**2)
        taper = np.clip((R[-1]-R)/width, 0., 1.)
        sigma *= taper**2*(3-2*taper)
        sigma *= self.mdot*TSTAR/trapezoid(2*np.pi*R*sigma, R)

        # B = Phi + T_cut ln P is constant vertically. For each trial disk
        # height set the surface pressure to the ambient thermal pressure,
        # then integrate the confined column on both sides of the plane.
        def surface(z):
            pressure = self.initial(np.column_stack((R, z)), "rotating")[:, 4]
            return potential(R, z)+TCUT*np.log(pressure)

        nodes, weights = np.polynomial.legendre.leggauss(32)
        lo, hi = np.zeros_like(R), np.maximum(R, CORE)
        for _ in range(43):
            height = .5*(lo+hi)
            phi = potential(R[:, None], height[:, None]*(1+nodes)/2)
            rho = np.exp((surface(height)[:, None]-phi)/TCUT)/TCUT
            small = height*(rho @ weights) < sigma
            lo, hi = np.where(small, height, lo), np.where(small, hi, height)
        height = .5*(lo+hi)
        B = CubicSpline(R, surface(height), bc_type=("clamped", "not-a-knot"))
        return R, sigma, height, B

    def initial(self, points, ic="legacy"):
        """Use the original spherical start or the rotating construction in ROTATING_ICS.tex."""
        R, z = points.T
        r = np.hypot(R, z)
        if ic == "disk":
            radii, _, _, B = self.disk
            q = self.initial(points, "rotating")
            phi = potential(R, z)
            # Use the pressure crossing itself to place the contact. Keep
            # the incoming halo unchanged, including its normal velocity.
            cold = (R < radii[-1]) & (B(np.minimum(R, radii[-1])) > phi+TCUT*np.log(q[:, 4]))
            x = R[cold]
            pressure = np.exp((B(x)-phi[cold])/TCUT)
            q[cold, 0] = pressure/TCUT
            q[cold, 1:4] = 0.
            q[cold, 2] = np.sqrt(x*B(x, 1))  # radial equilibrium at every z
            q[cold, 4] = pressure
            return q
        if ic == "legacy":
            outer = np.maximum(1., r)
            rho, u, T = self.spherical(np.minimum(outer, OUTER))
            vphi = R/(np.maximum(CORE, r)*outer)
            return np.column_stack((rho, -u*R/outer, vphi, -u*z/outer, rho*T))
        # Impact scale j_max / max(v_c, u_s(R_circ)). Fast cold gas can
        # penetrate inside the circular orbit before its trajectory bends.
        b = 1/max(1., self.spherical(1.)[1])
        s = (b**4+r**4)**.25
        rho, u, T = self.spherical(np.minimum(s, OUTER))
        if ic == "smooth":
            return np.column_stack((rho, -u*R/s, R/s**2, -u*z/s, rho*T))
        if ic != "rotating":
            raise ValueError(f"Unknown cooling-flow initial condition {ic!r}")

        # The slow-rotation expansion assumes pressure support. Switch it
        # off through the sonic transition of the spherical solution.
        x = np.clip(s/self.sonic-1, 0., 1.)
        window = x*x*(3-2*x)
        slope = (r/s)**4
        dwindow = 6*x*(1-x)*(s/self.sonic)*slope
        eps = r**2/s**4*window
        deps = eps*(2-4*slope) + r**2/s**4*dwindow  # d eps / d ln r
        sine = np.divide(R, r, out=np.zeros_like(r), where=r > 0)
        mu = np.divide(z, r, out=np.zeros_like(r), where=r > 0)
        B = (5/18)*eps
        dB = (5/18)*deps
        D = np.exp(eps*(11/4*sine**2-35/24))
        P = np.exp(eps*(3/4*sine**2-5/8))

        # Where the reference has already cooled, approximate pressureless
        # orbits. Integrate the turning angle per unit angular momentum
        # along the unperturbed plunge. This region is absent in the hot run.
        if self.cutoff > b:
            x = np.geomspace(self.cutoff, b, 8193)
            turn = cumulative_trapezoid(-1/(x*self.spherical(x)[1]), np.log(x), initial=0.)
            angle = np.interp(s, x[::-1], turn[::-1])
            B += .5*(r/s)**2*angle**2
            dB += (r/s)**2*((1-slope)*angle**2-angle*slope/(s*u))
            mu0 = mu+B*mu*sine**2
            delta = (r/s)**2*np.maximum(1/s**2-1/self.cutoff**2, 0.)
            speed = np.sqrt(1-delta*(1-mu0**2)/u**2)
            compression = np.where(s < self.cutoff, (1+B*(1-3*mu**2))/speed, 1.)
            D *= compression
            P *= compression

        # Uniform mass flux in the asymptotic streamline coordinate
        # mu_0 = mu + B mu (1 - mu^2). Taper only its total at small r.
        F = 1+B*(1-3*mu**2)
        vr = -u*r/s*F/D
        vt = -u*r/s*dB*mu*sine/D
        vphi = R/s**2*(1-2*B*mu**2-(B*mu*sine)**2)
        return np.column_stack((rho*D, vr*sine+vt*mu, vphi, vr*mu-vt*sine, rho*T*P))

    def reservoir(self, mesh, q, mask):
        """Incoming characteristics from the CGM, outgoing perturbations from the gas."""
        cells = mesh.i[mask]
        normal = mesh.normal[mask]
        points = mesh.face[mask]
        radial = points/np.linalg.norm(points, axis=1)[:, None]
        rho0, u0, T0 = self.spherical(OUTER)
        # Keep the external reservoir and the reference for the outgoing
        # characteristic identical in all initial-condition experiments.
        ref = self.initial(mesh.centroid[cells])
        gas = q[cells]

        def outgoing(state):
            return ((state[:, [1, 3]]*normal).sum(axis=1)
                    + 2*np.sqrt(GAMMA*state[:, 4]/state[:, 0])/(GAMMA-1))

        # Reconstruct the outgoing invariant relative to the stratified solution.
        # Incoming J_minus stays fixed. The radial reference has c_s(out) = 1.
        shift = .5*(outgoing(gas)-outgoing(ref))
        velocity = -u0*radial + shift[:, None]*normal
        vn = (velocity*normal).sum(axis=1)
        sound = np.sqrt(GAMMA*T0) + .5*(GAMMA-1)*shift
        incoming = vn < 0.
        entropy = np.where(incoming, T0*rho0**(1-GAMMA), gas[:, 4]/gas[:, 0]**GAMMA)
        rho = (sound**2/(GAMMA*entropy))**(1/(GAMMA-1))
        # Entropy, meridional tangential velocity and j_z travel with the mass.
        tangent = gas[:, [1, 3]]-((gas[:, [1, 3]]*normal).sum(axis=1)-vn)[:, None]*normal
        velocity = np.where(incoming[:, None], velocity, tangent)
        j = np.where(incoming, radial[:, 0]**2, mesh.radius[cells]*gas[:, 2])
        trace = np.column_stack((rho, velocity[:, 0], j/points[:, 0], velocity[:, 1],
                                 rho*sound**2/GAMMA))
        # If the flow becomes supersonic, all characteristics travel together.
        gas_sound = np.sqrt(GAMMA*gas[:, 4]/gas[:, 0])
        gas_normal = (gas[:, [1, 3]]*normal).sum(axis=1)
        outward = (vn >= sound) | (gas_normal >= gas_sound)
        trace[outward] = gas[outward]
        inward = ((vn <= -sound) | (gas_normal <= -gas_sound)) & ~outward
        if inward.any():
            trace[inward] = self.initial(OUTER*radial[inward])
        return trace


def cool(mesh, U, dt, *, active=None):
    """Exact isochoric loss for Lambda = (T/Tvir)^(-1/2). Never heat gas."""
    q = cyl.primitive(mesh, U, GAMMA)
    rho = q[:, 0]
    T = q[:, 4]/rho
    power = T**1.5 - 1.5*(GAMMA-1)*rho*np.sqrt(TVIR)*dt
    final = np.maximum(power, TCUT**1.5)**(2/3)
    loss = U[:, 0]*np.maximum(T-final, 0.)/(GAMMA-1)
    if active is not None:
        loss[~active] = 0.
    updated = U.copy()
    updated[:, 4] -= loss
    return updated, loss.sum()


def star_formation(mesh, U, rho_ref, dt, *, active=None):
    """Remove the same fraction of every extensive variable in eligible gas."""
    q = cyl.primitive(mesh, U, GAMMA)
    dense = q[:, 0] > 10*rho_ref
    cold = q[:, 4] < 2*TCUT*q[:, 0]
    central = np.linalg.norm(mesh.centroid, axis=1) < 2.
    if active is not None:
        central &= active
    removed = -np.expm1(-dt/TSTAR)*U*(dense & cold & central)[:, None]
    return U-removed, removed


def totals(mesh, U):
    """Gas mass, axial angular momentum, and energy including the static potential."""
    phi = potential(*mesh.centroid.T)
    return np.array([U[:, 0].sum(), U[:, 2].sum(), U[:, 4].sum() + U[:, 0]@phi])
