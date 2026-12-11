"""Time-independent external potentials. All inputs and outputs are in code units."""

import numpy as np


def values(potential, points):
    """Evaluate a vectorized Phi(r), Phi(x,y), Phi(R,z) or Phi(R,phi)."""
    phi = np.asarray(potential(*points.T), dtype=float)
    if phi.shape not in ((), (len(points),)) or not np.isfinite(phi).all():
        raise ValueError("Potential must return one finite value per position or a scalar")
    return np.broadcast_to(phi, (len(points),))


def force(potential, points, width):
    """Return -dPhi/dq in native coordinates, hence specific torque for phi.

    A short centered difference also accepts NumPy functions and interpolants.
    The scale is local so the stencil stays inside the domain at a regular axis.
    """
    delta = 1.e-4 * np.asarray(width)
    result = np.empty_like(points)
    for k in range(points.shape[1]):
        d = np.zeros_like(points)
        d[:, k] = delta if delta.ndim == 1 else delta[:, k]
        lo, hi = points - d, points + d
        result[:, k] = (values(potential, lo) - values(potential, hi)) / (hi[:, k] - lo[:, k])
    return result


def limit(accel, h, cfl):
    """Bound the displacement from acceleration within one step."""
    rate = np.max(np.linalg.norm(accel, axis=1) / h)
    return cfl * np.sqrt(2. / rate) if rate > 0 else np.inf


def timestep(mesh, potential, cfl):
    if potential is None:
        return np.inf
    if mesh.points.shape[1] == 1:
        h = np.diff(mesh.edges)
        x = mesh.centroid
    elif mesh.points.shape[1] == 2:
        h = np.sqrt(mesh.volume)
        x = mesh.centroid % mesh.box
    else:
        raise ValueError("External gravity is available in 1D and 2D")
    return limit(force(potential, x, h), h, cfl)


def planar_source(mesh, potential, mass, capacity, pad_face):
    """Padded forces and potential drops from each Cartesian cell to its faces."""
    if potential is None:
        return None
    if mesh.points.shape[1] != 2:
        raise ValueError("Cartesian gravity requires a 2D periodic mesh")
    x = mesh.centroid % mesh.box
    xf = (mesh.centroid[mesh.i] + mesh.face_vectors()[0]) % mesh.box
    phi, face = values(potential, x), values(potential, xf)
    dp = mass[:, None] * force(potential, x, np.sqrt(mesh.volume))
    return (np.pad(dp, ((0, capacity-len(x)), (0, 0))),
            pad_face(face-phi[mesh.i]), pad_face(face-phi[mesh.j]))


def add_planar(rate, source, i, j, mass_flux, energy):
    if source is None:
        return rate
    dp, left, right = source
    rate = rate.at[:, 1:3].add(dp)
    return rate.at[i, energy].add(-mass_flux * left).at[j, energy].add(mass_flux * right)


def displacement(old, new, potential):
    """Change of cell potential between the two moving RK meshes."""
    x, y = old.centroid, new.centroid
    if x.shape[1] == 2:
        x, y = x % old.box, y % new.box
    return values(potential, y) - values(potential, x)


def move_energy(state, index, dphi, old=None, predicted=None):
    """Recover gas energy after advancing E + m Phi with a common face flux.

    Each stage already removes the local Phi times its mass rate. The remaining
    term is -m* dPhi in the predictor and -(m0 + m*) dPhi/2 in the corrector.
    """
    mass = state[:, 0] if old is None else .5 * (old[:, 0] + predicted[:, 0])
    state[:, index] -= mass * dphi
