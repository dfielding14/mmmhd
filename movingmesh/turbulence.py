"""One-equation model for unresolved motions in a spherical wind shell."""

from collections import namedtuple

import jax.numpy as jnp

from .physics import GAMMA, diffuse, face_links, implicit
from .radial import centers, mechanical


Turbulence = namedtuple("Turbulence", "shock_fraction eddy_fraction reference rsrc edge buoyancy",
                        defaults=(None, None))


def shell_forcing(model, slope, U, x, gravity, a, b, shock, dt):
    """Thin-shell estimate of acceleration in excess of free fall, once per sync."""
    rho, v, p = mechanical(U, x, gravity)[:, :3].T
    i = jnp.arange(len(rho))
    cold = (i >= a) & (i < b)
    dm = jnp.where(cold, U[:, 0], 0.)
    formed = (a > 0) & (b > a) & (shock < len(rho))
    speed = (dm @ v)/jnp.where(formed, dm.sum(), 1.)
    outside = jnp.minimum(shock+3, len(rho)-1)
    relative = speed-v[outside]
    ram = p[outside]+rho[outside]*relative**2
    width = jnp.where(formed, x[shock]-x[a], 1.)
    column = jnp.where((i >= a) & (i < shock), rho*jnp.diff(x), 0.).sum()
    column = jnp.where(formed, column, 1.)
    accel = jnp.where(formed & (relative > 0.), (p[a-1]-ram)/column, 0.)

    # A decelerating pressure-driven layer grows corrugations with q ~ 1/width.
    rate = (p[a-1]*jnp.maximum(-accel, 0.)/(column*width**2))**.25
    # Exact logistic growth of the squared slope up to unit saturation.
    new = slope/jnp.sqrt(slope**2+(1.-slope**2)*jnp.exp(-2*rate*dt))
    efficiency = model.shock_fraction*.5*(slope**2+new**2)

    # The opposite sign drives buoyant motions at the inner cold edge.
    inside = jnp.maximum(0, jnp.searchsorted(x, x[a]*(1.-model.eddy_fraction))-1)
    dense = jnp.where(cold, rho, 0.).max()
    atwood = jnp.maximum(0., (dense-rho[inside])/(dense+rho[inside]))
    return model._replace(shock_fraction=efficiency, edge=x[a],
                          buoyancy=atwood*jnp.maximum(accel, 0.)), new


def entropies(U, x, gravity):
    """Carry k and total internal energy adiabatically through the hydro step."""
    q = mechanical(U, x, gravity)
    rho, _, pressure = q[:, :3].T
    energy = U[:, 0]*pressure/((GAMMA-1)*rho)
    return jnp.column_stack((U, U[:, 4]/rho**(GAMMA-1), energy/rho**(GAMMA-1)))


def partition(state, x, gravity, model, dt):
    """Assign a share of excess heating in the forward shock to turbulent energy."""
    q = mechanical(state, x, gravity)
    rho, v, pressure, wind = q[:, :4].T
    internal = state[:, 0]*pressure/((GAMMA-1)*rho)
    kt, total = (state[:, 5:]*rho[:, None]**(GAMMA-1)).T
    r = centers(x)
    rho0 = model.reference(r) if callable(model.reference) else model.reference
    i = jnp.arange(len(r))
    ambient = (r > model.rsrc) & (wind < .5)
    front = jnp.where(ambient & (rho > 1.1*rho0), i+1, 0).max()
    # Require compression and an outward pressure drop near the leading edge.
    jump = (v[:-1] > v[1:]) & (pressure[:-1] > 1.1*pressure[1:])
    shock = ambient & (front > 0) & (front < len(r)) & (i >= front-4) & (i <= front)
    shock &= jnp.r_[jump, False] | jnp.r_[False, jump]
    drive = jnp.where(shock, model.shock_fraction*jnp.maximum(internal-total, 0.), 0.)
    # If entropy advection overshoots, preserve the adiabatic energy ratio.
    adiabatic = kt*jnp.minimum(1., internal/jnp.where(total > 0., total, 1.))
    work = adiabatic-state[:, 4]
    turbulent = adiabatic+drive
    # Integrate d(sqrt(2k))/dt = A g across one eddy width, even from k=0.
    rt = jnp.zeros_like(drive)
    if model.buoyancy is not None:
        radius = model.edge
        half = .5*model.eddy_fraction*radius
        overlap = jnp.minimum(x[1:], radius+half)-jnp.maximum(x[:-1], radius-half)
        dv = dt*model.buoyancy*jnp.maximum(0., overlap)/jnp.diff(x)
        rt = state[:, 0]*dv*(jnp.sqrt(2*turbulent/state[:, 0])+.5*dv)
    gas = state[:, :5].at[:, 4].set(turbulent+rt)
    return gas, drive, work, rt


def decay(k, length, dt):
    """Exact dk/dt = -k^(3/2)/L at fixed physical length."""
    return k/(1.+.5*dt*jnp.sqrt(k)/length)**2


def mix(k, wind, rho, mass, x, r, length, dt):
    """Diffuse k and wind fraction together and return turbulent heat conductance."""
    # Average D across each face so turbulence can spread into quiescent cells.
    geometry = face_links(rho, x, r)

    def links(energy):
        # A steep k front limits the size of the eddies transporting all three fields.
        kf = .5*(energy[1:]+energy[:-1])
        gradient = abs(jnp.diff(energy))/jnp.diff(r)
        scale = .5*(length[1:]+length[:-1])
        scale = jnp.minimum(scale, kf/jnp.where(gradient > 0., gradient, jnp.finfo(kf.dtype).tiny))
        return geometry*.1*scale*jnp.sqrt(kf)

    mid = implicit(k, mass, .5*dt*links(k))
    link = links(mid)
    k, wind = diffuse(jnp.column_stack((k, wind)), mass, link, dt).T
    return k, wind, GAMMA/(GAMMA-1)*link
