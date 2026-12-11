import jax
import numpy as np

from movingmesh.hlld import hlld
from movingmesh.riemann import hllc

GAMMA = 5/3
solve = jax.jit(hlld)


def physical(q, n, s):
    """Independent lab-frame ideal flux minus the swept conserved state."""
    rho, v, p, B = q[:, :1], q[:, 1:4], q[:, 4:5], q[:, 5:]
    n = np.column_stack((n, np.zeros(len(n))))
    un = (v*n).sum(axis=1, keepdims=True)
    bn = (B*n).sum(axis=1, keepdims=True)
    pm = .5*(B**2).sum(axis=1, keepdims=True)
    energy = p/(GAMMA-1) + pm + .5*rho*(v**2).sum(axis=1, keepdims=True)
    relative = un-s[:, None]
    mb = relative*B-bn*v
    flux = np.column_stack((rho*relative, rho*relative*v+(p+pm)*n-bn*B,
                            energy*relative+(p+pm)*un-bn*(v*B).sum(axis=1, keepdims=True), mb[:, 2]))
    return flux, mb[:, 1]*n[:, 0]-mb[:, 0]*n[:, 1], (p*un).ravel()


def test_uniform_rotated_ale_flux_and_single_normal_field():
    rng = np.random.default_rng(7)
    q = rng.normal(size=(100, 8))
    q[:, [0, 4]] = np.exp(q[:, [0, 4]])
    theta, speed = rng.uniform(0., 6., 100), rng.normal(size=100)*4.
    n = np.column_stack((np.cos(theta), np.sin(theta)))
    bn = (q[:, 5:7]*n).sum(axis=1)
    left, right = q.copy(), q.copy()
    left[:, 5:7] += 2*n
    right[:, 5:7] -= n
    flux, emf, bt, pv, _ = solve(left, right, n, speed, bn, GAMMA)
    expected, e, work = physical(q, n, speed)
    np.testing.assert_allclose(flux, expected, atol=5e-14)
    np.testing.assert_allclose(emf, e, atol=5e-14)
    np.testing.assert_allclose(bt, q[:, 6]*n[:, 0]-q[:, 5]*n[:, 1], atol=5e-14)
    np.testing.assert_allclose(pv, work, atol=5e-14)


def test_hydro_limit_and_reversal():
    n = np.array([[.6, .8], [1., 0.]])
    left = np.array([[1., .2, .1, .1, 1., 0., 0., 0.], [1., -10., 0., 0., 1., 0., 0., 0.]])
    right = np.array([[2., -.1, .1, 0., 1., 0., 0., 0.], [1., 10., 0., 0., 1., 0., 0., 0.]])
    speed = np.array([.2, .0])
    bn = np.zeros(2)
    flux, emf, *_ = solve(left, right, n, speed, bn, GAMMA)
    expected = hllc(left[:, :5], right[:, :5], np.column_stack((n, bn)), speed, GAMMA)
    np.testing.assert_allclose(flux[:, :5], expected, atol=1e-13)
    np.testing.assert_allclose(emf, 0.)
    left[:, 5:] = [.75, 1., .1]
    right[:, 5:] = [.75, -1., -.1]
    bn = np.array([.1, .75])
    f, e, bt, pv, _ = solve(left, right, n, speed, bn, GAMMA)
    r, re, rbt, rpv, _ = solve(right, left, -n, -speed, -bn, GAMMA)
    np.testing.assert_allclose(f, -r, atol=1e-13)
    np.testing.assert_allclose(e, re, atol=1e-13)
    np.testing.assert_allclose(bt, -rbt, atol=1e-13)
    np.testing.assert_allclose(pv, -rpv, atol=1e-13)


def test_contact_and_rotational_discontinuity():
    n = np.array([[1., 0.], [1., 0.]])
    left = np.array([[1., .3, 0., 0., 1., 0., .5, 0.], [1., 0., -.2, 0., 1., 1., .2, 0.]])
    right = left.copy()
    right[0, 0] = 10.
    # Exact right-moving Alfven discontinuity of unit speed, constant |Bt|.
    right[1, [2, 3, 6, 7]] = [0., -.2, 0., .2]
    for s, ref in ((.5, left), (1.1, right)):
        speed = np.array([.3, s])
        f, e, *_ = solve(left, right, n, speed, left[:, 5], GAMMA)
        exact, emf, _ = physical(ref, n, speed)
        np.testing.assert_allclose(f, exact, atol=1e-13)
        np.testing.assert_allclose(e, emf, atol=1e-13)


def test_parallel_field_singular_star_uses_hlle():
    left = np.array([[1., 0., 0., 0., .1, 3., 0., 0.]])
    right = left.copy()
    right[0, 0] = 2.
    flux, emf, bt, work, _ = solve(left, right, np.array([[1., 0.]]),
                                  np.zeros(1), np.array([3.]), GAMMA)
    # The outer waves have speeds +/-3 and the HLLD star denominator is zero.
    np.testing.assert_allclose(flux[0], [-1.5, -4.4, 0., 0., 0., 0.], atol=1e-13)
    np.testing.assert_allclose([emf, bt, work], 0., atol=1e-13)
