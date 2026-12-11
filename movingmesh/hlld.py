"""Ideal MHD in the moving face frame, following Miyoshi & Kusano (2005)."""

import jax.numpy as jnp


def dot(a, b):
    return jnp.sum(a*b, axis=-1)


def hlld(left, right, normal, speed, bn, gamma, *, force_hlle=None):
    """PLM states (rho, v_xyz, p, B_xyz) with one CT normal field.

    In 2D return the ALE flux including Bz, the tangential induction flux
    and sampled Bt. In 3D return the five fluid fluxes, lab v x B and B.
    The last two outputs are gas pressure work and the fast speed.
    """
    speed, bn = jnp.asarray(speed), jnp.asarray(bn)
    spatial = normal.shape[-1] == 3
    if spatial:
        # Avoid a nearly parallel pivot even for faces aligned with an axis.
        axis = jnp.eye(3)[jnp.argmin(abs(normal), axis=-1)]
        tangent = jnp.cross(normal, axis)
        tangent /= jnp.maximum(jnp.linalg.norm(tangent, axis=-1, keepdims=True), 1.e-30)
        other = jnp.cross(normal, tangent)
    else:
        tangent = jnp.stack((-normal[..., 1], normal[..., 0]), axis=-1)
    bn2 = bn*bn

    def pack(d, u, v, e, b):
        return jnp.concatenate((d[..., None], (d*u)[..., None], d[..., None]*v,
                                e[..., None], b), axis=-1)

    def state(q):
        d, p = q[..., 0], q[..., 4]
        if spatial:
            u = dot(q[..., 1:4], normal)-speed
            v = jnp.stack((dot(q[..., 1:4],tangent),dot(q[..., 1:4],other)), axis=-1)
            b = jnp.stack((dot(q[..., 5:],tangent),dot(q[..., 5:],other)), axis=-1)
        else:
            u = dot(q[..., 1:3], normal) - speed
            v = jnp.stack((dot(q[..., 1:3], tangent), q[..., 3]), axis=-1)
            b = jnp.stack((dot(q[..., 5:7], tangent), q[..., 7]), axis=-1)
        b2 = dot(b, b)
        pt = p + .5*(bn2+b2)
        e = p/(gamma-1) + .5*(d*(u*u+dot(v, v)) + bn2+b2)
        U = pack(d, u, v, e, b)
        mass = d*u
        F = jnp.concatenate((mass[..., None], (mass*u+pt-bn2)[..., None],
                             mass[..., None]*v-bn[..., None]*b,
                             ((e+pt)*u-bn*(u*bn+dot(v, b)))[..., None],
                             u[..., None]*b-bn[..., None]*v), axis=-1)
        sound = gamma*p
        disc = jnp.sqrt((sound-bn2-b2)**2 + 4*sound*b2)
        cf = jnp.sqrt(.5*(sound+bn2+b2+disc)/d)
        return U, F, u, v, b, pt, cf

    L, R = state(left), state(right)
    ul, ur = L[2], R[2]
    cf = jnp.maximum(L[-1], R[-1])
    sl, sr = jnp.minimum(ul-L[-1], ur-R[-1]), jnp.maximum(ul+L[-1], ur+R[-1])
    al, ar = left[..., 0]*(sl-ul), right[..., 0]*(sr-ur)
    sm = (ar*ur-al*ul+L[5]-R[5]) / (ar-al)
    pt = L[5] + al*(sm-ul)

    def star(side, s, a):
        U, F, u, v, b, p, _ = side
        gap = s-sm
        denom = a*gap-bn2
        valid = jnp.abs(denom) > 1e-10*(jnp.abs(a*gap)+bn2)
        denom = jnp.where(valid, denom, 1.)
        gap = jnp.where(gap != 0, gap, 1.)
        d = a/gap
        vs = v - (bn*(sm-u)/denom)[..., None]*b
        bs = ((a*(s-u)-bn2)/denom)[..., None]*b
        vb = bn*(u-sm) + dot(v, b) - dot(vs, bs)
        e = ((s-u)*U[..., 4] - p*u + pt*sm + bn*vb) / gap
        Us = pack(d, sm, vs, e, bs)
        Fs = F + s[..., None]*(Us-U)
        return Us, Fs, vs, bs, jnp.sqrt(jnp.where(d > 0, d, 1.)), valid & (d > 0)

    ls, rs = star(L, sl, al), star(R, sr, ar)
    vl, bl, dl = ls[2:5]
    vr, br, dr = rs[2:5]
    sign = jnp.sign(bn)
    sal, sar = sm - abs(bn)/dl, sm + abs(bn)/dr
    vs = (dl[..., None]*vl + dr[..., None]*vr + sign[..., None]*(br-bl))/(dl+dr)[..., None]
    bs = (dl[..., None]*br + dr[..., None]*bl + (dl*dr*sign)[..., None]*(vr-vl))/(dl+dr)[..., None]

    def double_star(single, sa, direction):
        U, F, v, b, root, _ = single
        e = U[..., 4] + direction*root*sign*(dot(v, b)-dot(vs, bs))
        Ud = pack(U[..., 0], sm, vs, e, bs)
        return Ud, F + sa[..., None]*(Ud-U)

    ld, rd = double_star(ls, sal, -1.), double_star(rs, sar, 1.)

    def gas_pressure(U):
        d = jnp.where(U[..., 0] > 0, U[..., 0], 1.)
        return (gamma-1)*(U[..., 4] - .5*(dot(U[..., 1:4], U[..., 1:4])/d
                                         + bn2 + dot(U[..., 5:], U[..., 5:])))

    # Use a two-wave fan when the multi-state construction is singular or unphysical.
    valid = (ls[-1] & rs[-1] & (sl < sm) & (sm < sr) & (sl <= sal) & (sar <= sr))
    if force_hlle is not None:
        valid &= ~force_hlle
    for intermediate in (ls, rs, ld, rd):
        B = intermediate[0][..., 5:]
        valid &= (gas_pressure(intermediate[0]) > 0) & (pt > .5*(bn2+dot(B, B)))
    HL = ((sr[..., None]*R[0] - sl[..., None]*L[0] + L[1]-R[1])/(sr-sl)[..., None],
          (sr[..., None]*L[1] - sl[..., None]*R[1]
           + (sl*sr)[..., None]*(R[0]-L[0]))/(sr-sl)[..., None])

    def sample(k):
        inside = jnp.where((sm >= 0)[..., None], ld[k], rd[k])
        inside = jnp.where((sal >= 0)[..., None], ls[k],
                           jnp.where((sar <= 0)[..., None], rs[k], inside))
        inside = jnp.where(valid[..., None], inside, HL[k])
        return jnp.where((sl >= 0)[..., None], L[k],
                         jnp.where((sr <= 0)[..., None], R[k], inside))

    U, F = sample(0), sample(1)
    # Undo the normal Galilean boost. Bz and the tangential induction flux
    # in this frame already include the mesh advection term.
    fn = F[..., 1] + speed*F[..., 0]
    momentum = fn[..., None]*normal + F[..., 2:3]*tangent
    energy = F[..., 4] + speed*(F[..., 1] + .5*speed*F[..., 0])
    pstar = pt - .5*(bn2 + dot(U[..., 5:], U[..., 5:]))
    pressure = jnp.where((sl < 0) & (sr > 0) & valid, pstar, gas_pressure(U))
    work = pressure*(U[..., 1]/U[..., 0] + speed)
    if spatial:
        momentum += F[..., 3:4]*other
        flux = jnp.concatenate((F[..., :1], momentum, energy[..., None]), axis=-1)
        field = bn[..., None]*normal + U[..., 5:6]*tangent + U[..., 6:7]*other
        # The flux determines the two tangential components of v x B. Its
        # normal component uses the sampled tangential velocity and field.
        cross_n = (U[..., 2]*U[..., 6]-U[..., 3]*U[..., 5])/U[..., 0]
        emf = (F[..., 5:6]*other - F[..., 6:7]*tangent + cross_n[..., None]*normal
               + speed[..., None]*jnp.cross(normal, field))
        return flux, emf, field, work, cf
    flux = jnp.concatenate((F[..., :1], momentum, F[..., 3:4], energy[..., None], F[..., 6:7]), axis=-1)
    return flux, F[..., 5], U[..., 5], work, cf
