"""Solenoidal Ornstein-Uhlenbeck driving and a dimensionless bistable gas."""

import jax
import jax.numpy as jnp
import numpy as np

from .hydro import batch_size

MODES = np.array([[1, 0], [0, 1], [1, 1], [1, -1], [2, 0], [0, 2]])
TRANSVERSE = MODES[:, ::-1] * [-1, 1] / np.linalg.norm(MODES, axis=1)[:, None]


def _modes3d():
    # One representative of each ±k pair, with two independent polarizations.
    k = np.indices((5, 5, 5)).reshape(3, -1).T - 2
    k = k[(k @ [25, 5, 1] > 0) & ((k*k).sum(1) <= 4)]
    normal = k / np.linalg.norm(k, axis=1)[:, None]
    e1 = np.cross(normal, np.eye(3)[np.argmin(abs(k), axis=1)])
    e1 /= np.linalg.norm(e1, axis=1)[:, None]
    return np.vstack((k, k)), np.vstack((e1, np.cross(normal, e1)))


MODES3D, TRANSVERSE3D = _modes3d()


def advance_ou(coeff, dt, correlation, rng):
    """Exact OU transition for unit-variance cosine and sine coefficients."""
    decay = np.exp(-dt / correlation)
    return decay * coeff + np.sqrt(-np.expm1(-2 * dt / correlation)) * rng.normal(size=coeff.shape)


@jax.jit
def _kick(U, volume, x, n, coeff, dt, gamma, drive, cooling_time):
    mass, momentum = U[:, 0], U[:, 1:-1]
    kinetic = 0.5 * (momentum**2).sum(axis=1) / mass
    equilibrium = jnp.clip((volume / mass)**2, 0.25, 4.0)
    heat = (mass * equilibrium / (gamma - 1) - (U[:, -1] - kinetic)) * -jnp.expm1(-dt / cooling_time)

    modes, transverse = (MODES3D, TRANSVERSE3D) if x.shape[1] == 3 else (MODES, TRANSVERSE)
    phase = 2 * jnp.pi * (x @ modes.T)
    amplitude = jnp.cos(phase) * coeff[0] + jnp.sin(phase) * coeff[1]
    acceleration = (drive / jnp.sqrt(len(modes))) * (amplitude @ transverse)
    if momentum.shape[1] == 3 and x.shape[1] == 2:
        acceleration = jnp.pad(acceleration, ((0, 0), (0, 1)))
    active = jnp.arange(len(U)) < n
    mean = jnp.average(acceleration, axis=0, weights=mass * active)
    dv = dt * (acceleration - mean)
    dp = mass[:, None] * dv
    work = ((momentum + 0.5 * dp) * dv).sum(axis=1)
    updated = U.at[:, 1:-1].add(dp).at[:, -1].add(work + heat)
    return updated, jnp.sum(work * active), jnp.sum(heat * active)


def kick(mesh, U, coeff, dt, gamma, drive, cooling_time):
    """Apply exact fixed-cell sources, returning U, driving work and net heat."""
    n = len(U)
    index = np.minimum(np.arange(batch_size(n)), n - 1)
    updated, work, heat = _kick(U[index], mesh.volume[index], mesh.centroid[index] / mesh.box,
                                n, coeff, dt, gamma, drive, cooling_time)
    return np.asarray(updated)[:n], float(work), float(heat)
