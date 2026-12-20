"""Spherical atmosphere and thermal sources. T = P/rho in code units."""

import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import solve_bvp

GAMMA = 5. / 3.


def potential(r, vc, rt):
    """Truncated singular isothermal sphere, Phi(infinity) = 0. Require r > 0."""
    if isinstance(vc, (float, int)) and vc == 0.:
        return jnp.zeros_like(r, dtype=float)
    return vc**2 * (jnp.log(jnp.minimum(r / rt, 1.)) - rt / jnp.maximum(r, rt))


class Cooling:
    """Positive log-linear table. Cut off at the first T and extend the last slope."""

    def __init__(self, temperature, rate):
        t, f = np.asarray(temperature, float), np.asarray(rate, float)
        if (t.ndim != 1 or t.shape != f.shape or len(t) < 2 or not np.all(np.diff(t) > 0)
                or not np.all((t > 0) & (f > 0) & np.isfinite(t) & np.isfinite(f))):
            raise ValueError("Need increasing positive temperatures and positive finite cooling rates")
        self.t, self.rate = t, f
        self.slope = np.diff(np.log(f)) / np.diff(np.log(t))

    @classmethod
    def power_law(cls, amplitude, exponent, cutoff):
        t = np.array([cutoff, 2. * cutoff], dtype=float)
        return cls(t, amplitude * t**float(exponent))

    def __call__(self, temperature):
        """Lambda for the steady-state calculation."""
        return np.where(temperature > self.t[0], self.rate_at(temperature, np), 0.)

    def rate_at(self, temperature, xp=jnp):
        """Positive cooling-side rate for mesh length estimates."""
        t, rates, slopes = map(xp.asarray, (self.t, self.rate, self.slope))
        i = xp.clip(xp.searchsorted(t, temperature)-1, 0, len(slopes)-1)
        return rates[i]*(xp.maximum(temperature, t[0])/t[i])**slopes[i]

    def cooled(self, temperature, rho, dt):
        """Integrate dT/dt = -(gamma-1) rho Lambda(T) exactly across table breaks."""
        knots, rates, slopes = map(jnp.asarray, (self.t[:-1], self.rate[:-1], self.slope))

        def segment(state):
            t, remaining = state
            i = jnp.maximum(jnp.searchsorted(knots, t, side="left") - 1, 0)
            low, a = knots[i], 1. - slopes[i]
            # Work downward from T to avoid subtracting nearly equal cooling times.
            y = jnp.log(jnp.maximum(t / low, 1.))
            tau = low / rates[i] * jnp.exp(a * y)
            crossing = tau * jnp.where(a == 0., y, -jnp.expm1(-a * y) / a)
            fraction = jnp.minimum(remaining, crossing) / tau
            change = jnp.where(a == 0., -fraction, jnp.log1p(-a * fraction) / a)
            new = jnp.where(remaining >= crossing, low, t * jnp.exp(change))
            return jnp.minimum(t, new), jnp.maximum(0., remaining - crossing)

        state = jnp.broadcast_arrays(jnp.asarray(temperature, float), (GAMMA - 1) * rho * dt)
        if len(self.slope) == 1:
            if self.slope[0] == 0.:
                t, amount = state
                return jnp.minimum(t, jnp.maximum(self.t[0], t - self.rate[0] * amount))
            return segment(state)[0]
        return jax.lax.while_loop(lambda s: jnp.any((s[1] > 0.) & (s[0] > knots[0])), segment, tuple(state))[0]


def cooling_flow(rin, rout, vc, mdot, cooling):
    """Hot subsonic steady inflow, before wind injection and conduction."""
    t0 = 2. * vc**2 / 3.
    if mdot <= 0 or vc <= 0 or cooling is None or cooling(t0) <= 0:
        raise ValueError("A cooling inflow needs positive mdot, vc and cooling at 2 vc^2/3")
    density_scale = np.sqrt(mdot * vc**2 / (4 * np.pi * cooling(t0)))

    def slopes(x, y):
        u, t = np.exp(y)
        rho = mdot / (4 * np.pi * np.exp(2*x) * u)
        q = (GAMMA - 1) * np.exp(x) * rho * cooling(t) / (u * t)
        d = (2*u**2 - vc**2 - q*t) / (GAMMA*t - u**2)
        return np.array([-2. - d, q + (GAMMA - 1)*d])

    def boundary(inner, outer):
        return np.array([slopes(np.log(rin), inner)[1], outer[1] - np.log(t0)])

    radius = np.geomspace(rin, rout, 128)
    speed = mdot / (4 * np.pi * density_scale * np.sqrt(radius))
    guess = np.log([speed, np.full_like(speed, t0)])
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        sol = solve_bvp(slopes, boundary, np.log(radius), guess, tol=1.e-7, max_nodes=4000)
    u, t = np.exp(sol.y)
    if not sol.success or not np.all((u**2 < GAMMA*t) & (t > cooling.t[0])):
        raise ValueError("No hot subsonic solution found. Check inflow rate, cooling law and inner radius")

    def profile(r):
        speed, temp = np.exp(sol.sol(np.log(r)))
        rho = mdot / (4 * np.pi * r**2 * speed)
        return np.stack((rho, -speed, rho*temp), axis=-1)

    return profile, density_scale


def face_links(k, edges, centers):
    """Spherical conductance of the two half cells in series."""
    r = edges[1:-1]
    k = jnp.broadcast_to(k, centers.shape)
    safe = jnp.where(k > 0., k, 1.)
    resistance = (r-centers[:-1])/safe[:-1] + (centers[1:]-r)/safe[1:]
    link = jnp.where((k[:-1] > 0.) & (k[1:] > 0.), 4*jnp.pi*r**2/resistance, 0.)
    return jnp.where(jnp.all(jnp.isfinite(k) & (k >= 0)), link, jnp.nan)


def implicit(values, capacity, link):
    left, right = jnp.pad(link, (1, 0)), jnp.pad(link, (0, 1))
    rhs = capacity[:, None]*values.reshape(len(capacity), -1)
    return jax.lax.linalg.tridiagonal_solve(-left, capacity+left+right, -right, rhs).reshape(values.shape)


def diffuse(values, capacity, link, dt):
    """SDIRK2 with fixed face conductances and insulated ends."""
    a = 1 - np.sqrt(.5)
    stage = (a*dt)*link
    first = implicit(values, capacity, stage)
    return implicit(values + ((1-a)/a)*(first-values), capacity, stage)


def conduct(t, velocity, mass, edges, centers, dt, conductivity, extra=0.):
    cv = mass/(GAMMA-1)

    def links(temp):
        k = conductivity(temp, velocity, centers) if callable(conductivity) else conductivity
        return face_links(k, edges, centers)+extra

    # A midpoint predictor keeps the two-stage SDIRK solve second order for k(T).
    mid = implicit(t, cv, .5*dt*links(t)) if callable(conductivity) else t
    return diffuse(t, cv, links(mid), dt)
