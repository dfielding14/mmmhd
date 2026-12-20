"""Conservative two-level time integration on moving spherical shells."""

from collections import namedtuple

import jax
import jax.numpy as jnp

from .history import record
from .mesh import shell_bounds
from .physics import GAMMA, conduct, potential
from .radial import centers, mechanical, primitives, rate
from .turbulence import decay, entropies, mix, partition, shell_forcing


State = namedtuple("State", "t x U ledger out force steps substeps retries peaks caps fraction slope")


def thermal_step(U, x, dt, gravity, cooling, conductivity, model, *, cool_first):
    rho, velocity, p, wind = primitives(U, x, gravity).T
    temp = p/rho
    mass = U[:, 0]
    cv = mass/(GAMMA-1)
    r = centers(x)

    def cool(t):
        return t if cooling is None else cooling.cooled(t, rho, dt)

    # Reverse the order of all thermal operations after the hydro step.
    t = cool(temp) if cool_first else temp
    before, cooled = temp, t
    extra = 0.
    if model:
        length = model.eddy_fraction*r
        k = U[:, 4]/mass
        initial = decay(k, length, dt) if cool_first else k
        t += (GAMMA-1)*(k-initial)
        mixed, wind, extra = mix(initial, wind, rho, mass, x, r, length, dt)
        final = mixed if cool_first else decay(mixed, length, dt)
        dissipated = (k-initial)+(mixed-final)
        U = U.at[:, 3].set(mass*wind).at[:, 4].set(mass*final)
        U = U.at[:, 2].add(mass*(mixed-initial))

    conducted = t
    if model or callable(conductivity) or conductivity != 0:
        conducted = conduct(t, velocity, mass, x, r, dt, conductivity, extra)
    heat = abs(conducted-t)/t
    if model:
        U = U.at[:, 2].add(cv*(conducted-t))
        heat = jnp.maximum(heat, abs(mixed-initial)/(initial+t/(GAMMA-1)))
        heating = (GAMMA-1)*dissipated
        change_decay = heating/(t-heating if cool_first else conducted)
        conducted += (GAMMA-1)*(mixed-final)
    if not cool_first:
        before, cooled = conducted, cool(conducted)
    loss = cv*(before-cooled)
    change = [(before-cooled)/before, heat]
    if model:
        change.append(change_decay)
        return U.at[:, 2].add(-loss), loss, jnp.stack(change), mass*dissipated
    final = conducted if cool_first else cooled
    return U.at[:, 2].add(cv*(final-temp)), loss, jnp.stack(change), 0.


def valid(q):
    return (jnp.all(jnp.isfinite(q)) & jnp.all(q[:, :3:2] > 0.)
            & jnp.all((q[:, 3] >= -1.e-10) & (q[:, 3] <= 1.+1.e-10))
            & jnp.all(q[:, 4:] >= 0.))


def hydro_step(U, x, xn, dt, gravity, reservoir, src, model):
    """RK2 with the exact swept volume of each moving spherical face."""
    area = (4*jnp.pi/3)*(x*x+x*xn+xn*xn)
    speed = (xn-x)/dt

    def rhs(state, edges):
        q = mechanical(state, edges, gravity)
        du, flux, force = rate(q, edges, area, speed, gravity, reservoir)
        du = du.at[:, :4].add(src) if model else du+src
        return dt*du, dt*flux[:, :U.shape[1]], dt*force, valid(q)

    state = entropies(U, x, gravity) if model else U
    a, fa, ga, ok0 = rhs(state, x)
    b, fb, gb, ok1 = rhs(state+a, xn)
    gas = .5*(state+(state+a+b))
    drive = work = rt = 0.
    if model:
        gas, drive, work, rt = partition(gas, xn, gravity, model, dt)
    return gas, .5*(fa+fb), .5*(ga+gb), ok0 & ok1, drive, work, rt


def physical(U, x, gravity):
    return valid(primitives(U, x, gravity)) & jnp.all(U[:, 4:] >= 0.)


def split_step(U, x, xn, dt, src, cooling, conductivity, gravity, reservoir, model):
    """Both clocks use the same symmetric thermal and hydro update."""
    first, l1, p1, d1 = thermal_step(U, x, .5*dt, gravity, cooling, conductivity, model, cool_first=True)
    gas, flux, force, ok, drive, work, rt = hydro_step(first, x, xn, dt, gravity, reservoir, src, model)
    final, l2, p2, d2 = thermal_step(gas, xn, .5*dt, gravity, cooling, conductivity, model, cool_first=False)
    ok &= physical(gas, xn, gravity) & physical(final, xn, gravity) & jnp.all(jnp.diff(xn) > 0.)
    # Remove local sources before summing diffusion across subcycle boundaries.
    transport = (first[:, 2:]-U[:, 2:]) + (final[:, 2:]-gas[:, 2:])
    transport = transport.at[:, 0].add(l1+l2)
    loss = (l1+l2)[:, None]
    if model:
        transport = transport.at[:, 2].add(d1+d2)
        loss = jnp.column_stack((l1+l2, drive, d1+d2, work, rt))
        if model.buoyancy is not None:
            rho, _, p, _ = primitives(gas, xn, gravity).T
            before = gas[:, 0]*p/((GAMMA-1)*rho)+rt
            p2 = p2.at[2].max(rt/before)
    return final, flux, force, loss, transport, jnp.maximum(p1, p2), ok


def wave_limits(U, x, w, cfl, gravity):
    q = mechanical(U, x, gravity)
    v = q[:, 1]
    signal = jnp.sqrt(GAMMA*q[:, 2]/q[:, 0]) + jnp.maximum(abs(v-w[1:]), abs(v-w[:-1]))
    return cfl*jnp.diff(x)/signal


def span(array, start, size):
    return jax.lax.dynamic_slice_in_dim(array, start, size)


def cuts(flux, transport, lo, hi):
    # Insulated ends make each prefix sum the net diffusive flux at the cut.
    i = jnp.arange(len(transport))[:, None]
    left = -jnp.where(i < lo, transport, 0.).sum(0)
    right = jnp.where(i >= hi, transport, 0.).sum(0)
    return jnp.stack((flux[lo], flux[hi])).at[:, 2:].add(jnp.stack((left, right)))


def timestepper(motion, src, vmax, gravity, reservoir, cooling, conductivity, cfl, reference, width, model):
    """Choose one moving interval from the current wave and thermal limits."""
    n = len(src)
    g = 5  # Two RK2 reconstruction stencils and one conduction guard.
    size = width+2*g
    source_end = int(jnp.count_nonzero(src[:, 0]))
    fits = n >= source_end+4*g+width
    index = jnp.arange(n)

    def step(state, stop, rows, used):
        t, x, U, ledger, out, force, count, fine, retries, peaks, caps, fraction, slope = state
        q = primitives(U, x, gravity)
        w, horizon, move = motion(t, x, q)
        limits = jnp.minimum(wave_limits(U, x, w, cfl, gravity), caps)
        limits = limits.at[0].min(cfl*(x[1]-x[0])/vmax)
        short = limits.min()
        # Keep a radiative shell together, even if only its inner edge limits dt.
        needed = limits < 2*short
        if cooling is not None:
            ambient = reference(centers(x)) if callable(reference) else reference
            swept, inner, outer_edge, shock = shell_bounds(q, ambient, cooling.t[0], source_end)
            contact = index == jnp.where(q[:, 3] >= .5, index, -1).max()
            needed |= (outer_edge > inner) & (swept | contact)
        first = jnp.where(needed, index, n).min()
        last = jnp.where(needed, index, -1).max()
        a = jnp.clip((first+last+1-width)//2, source_end+2*g, n-width-2*g)
        b = a+width
        slow = jnp.where((index < a) | (index >= b), limits, jnp.inf).min()
        remaining = jnp.minimum(stop-t, horizon)
        large = jnp.minimum(remaining, jnp.minimum(slow, 16*short))
        local = fits & (first >= a) & (last < b) & (large >= 3*short) & (fraction == 1.)
        dt = jnp.where(local, large, fraction*jnp.minimum(remaining, short))
        xn = move(dt)
        forcing = model
        if slope is not None:
            forcing, slope = shell_forcing(model, slope, U, x, gravity, inner, outer_edge, shock, dt)

        def single():
            final, flux, impulse, loss, _, change, ok = split_step(
                U, x, xn, dt, src, cooling, conductivity, gravity, reservoir, forcing)
            cap = .045*dt/change.max(0)
            return final, loss, flux[-1]-flux[0], impulse.sum(), change.max(1), cap, 0, 0, ok, rows

        def subcycle():
            # Collapse the interior in the predictor only. The cuts lie in
            # unchanged overlap cells on either side of the collapsed cell.
            left, right = a-g, b+g
            cut = left+2*g+1
            # Map coarse faces to the full grid, then full cells back to the predictor.
            keep = jnp.arange(n-width+2)
            keep += jnp.where(keep > a, width-1, 0)
            xc = x[keep]
            core = span(U, a, width)
            merged = core.sum(0)
            if gravity[0]:
                # Preserve gas energy in the proxy cell despite its different potential.
                phi = potential(span(centers(x), a, width), *gravity)
                merged = merged.at[2].add(merged[0]*potential(centers(xc)[a], *gravity)-core[:, 0]@phi)
            coarse = U[keep[:-1]].at[a].set(merged)
            pred, flux, impulse, loss, heat, change, good = split_step(
                coarse, xc, xn[keep], dt, src[keep[:-1]], cooling, conductivity, gravity, reservoir, forcing)
            outer = (index < left) | (index >= right)
            ci = index-jnp.clip(index-a, 0, width-1)
            outside = jnp.where(outer, change[:, ci], 0.)
            pc = outside.max(1)
            good &= pc.max() <= .05
            coarse_flux = cuts(flux, heat, left, cut)

            guards = jnp.stack([left-g+jnp.arange(g), cut+jnp.arange(g)])
            old, new = coarse[guards], pred[guards]
            xf = span(x, left-g, size+2*g+1)
            wf = (span(xn, left-g, size+2*g+1)-xf)/dt

            def substep(s):
                tau, u, losses, F, push, peak, cap, steps, rejected, shrink, buf = s
                ghost = old+(tau/dt)*(new-old)
                full = jnp.concatenate((ghost[0], u, ghost[1]))
                start = xf+tau*wf
                wave = wave_limits(full, start, wf, cfl, gravity).min()
                h = shrink*jnp.minimum(dt-tau, jnp.minimum(cap.min(), wave))
                end = xf+(tau+h)*wf
                updated, ff, dp, dl, dh, change, ok = split_step(
                    full, start, end, h, 0., cooling, conductivity, gravity, None, forcing)
                pk = change[:, g:-g]
                ok &= (pk.max() <= .05) & (tau+h > tau)
                take = (tau+h, updated[g:-g], losses+dl[g:-g], F+cuts(ff, dh, g, g+size),
                        push+dp[g:-g].sum(), jnp.maximum(peak, pk.max(1)), .045*h/pk.max(0),
                        steps+1, rejected, 1.)
                retry = (tau, u, losses, F, push, peak, cap, steps, rejected+1, shrink*.5)
                if buf is not None:
                    buf = record(buf, used+steps, t+(tau+h), h, 1, updated[g:-g], end[g:-g],
                                 dl[g:-g], cooling, gravity, reference, left)
                return (*jax.lax.cond(ok, lambda: take, lambda: retry), buf)

            patch = (0., span(U, left, size), jnp.zeros_like(ledger[:size]), jnp.zeros((2, U.shape[1])),
                     0., jnp.zeros_like(peaks), span(caps, left, size), 0, 0, 1., rows)
            tau, uf, lf, Ff, df, pf, cf, steps, rejected, _, buf = jax.lax.while_loop(
                lambda s: good & (s[0] < dt) & (s[-2] > 2.**-20), substep, patch)

            # Replace both approximate interface transports by the accepted fine integrals.
            delta = Ff-coarse_flux
            pred = pred.at[left-1].add(-delta[0]).at[cut].add(delta[1])
            final = jax.lax.dynamic_update_slice_in_dim(pred[ci], uf, left, axis=0)
            losses = jax.lax.dynamic_update_slice_in_dim(loss[ci], lf, left, axis=0)
            cap = jax.lax.dynamic_update_slice_in_dim(.045*dt/outside.max(0), cf, left, axis=0)
            push = jnp.where(outer, impulse[ci], 0.).sum()+df
            ok = good & (tau == dt) & physical(final, xn, gravity)
            return final, losses, flux[-1]-flux[0], push, jnp.maximum(pc, pf), cap, steps, rejected, ok, buf

        result = jax.lax.cond(local, subcycle, single) if fits else single()
        final, loss, flux, push, peak, cap, steps, rejected, ok, rows = result
        ok &= (t+dt > t) & (peak.max() <= .05)
        take = State(t+dt, xn, final, ledger+loss, out+flux, force+push, count+1, fine+steps,
                     retries+rejected, jnp.maximum(peaks, peak), cap, 1., slope)
        retry = state._replace(retries=retries+rejected+1, fraction=fraction*.5)
        if rows is not None:
            rows = record(rows, used+steps, t+dt, dt, 0, final, xn, loss, cooling, gravity, reference,
                          source_end=source_end)
            used += jnp.where(ok, steps+1, 0)
        return jax.lax.cond(ok, lambda: take, lambda: retry), rows, used

    return step
