"""Put one driven box on the common superbubble mesh and clear the launch cavity."""

import argparse
from pathlib import Path

import numpy as np

from movingmesh import mhd
from movingmesh.adapt import remap
from movingmesh.mesh import build
from movingmesh.superbubble import CAVITY, GAMMA, cavity_state, initial, weights


def prepare(snapshot, folder, n=None, remap_order=1, keep_mesh=False):
    with np.load(snapshot) as box:
        if box["gamma"] != GAMMA or box["box"] != 1 or not 0 < box["cooling_time"] < np.inf:
            raise ValueError("Expected a unit-box snapshot with the same gamma and finite relaxation")
        if n is None:
            n = int(box["n"])
        if n < 4:
            raise ValueError("Require at least four cells along each side")
        old = build(box["points"])
        dim = old.points.shape[1]
        magnetic = "mhd_U" in box
        state = box["mhd_U"] if magnetic else box["U"]
        if keep_mesh:
            if n != int(box["n"]):
                raise ValueError("Cannot change the resolution when keeping the evolved mesh")
            mesh, U = old, cavity_state(old)
            ambient = state.copy()
        else:
            mesh, U = initial(n, dim=dim)
            ambient = remap(old, mesh, state, order=remap_order)
        np.testing.assert_allclose(ambient.sum(axis=0), state.sum(axis=0), atol=1e-12)
        outside = np.linalg.norm(mesh.centroid - .5, axis=1) >= CAVITY
        if np.any(weights(mesh)[outside] > 0):
            raise ValueError("Resolve the cavity with more cells before injecting the wind")
        extra = {}
        if magnetic:
            # Clear the gas as in hydro, leaving the remapped field threading the cavity.
            field = mhd.restore_field(old, box)
            if not keep_mesh:
                field = field.remap(mesh)
            inside = ~outside
            ambient[inside, :3] = U[inside, :3]
            ambient[inside, 3] = 0.
            ambient[inside, 4] = U[inside, -2] + mhd.magnetic_energy(field, ambient)[inside]
            mhd.primitive(field, ambient, GAMMA)
            extra = mhd.snapshot(field, ambient)
            fluid = mhd.gas(field, ambient)
        else:
            fluid = U[:, :-1]
            fluid[outside] = ambient[outside]
        folder.mkdir(parents=True, exist_ok=True)
        np.savez(folder / "initial.npz", points=mesh.points, volume=mesh.volume, U=fluid,
                 gamma=GAMMA, n=n, dim=dim, box=mesh.box, time=0., seed=7, ambient_time=box["cooling_time"],
                 box_n=box["n"], box_time=box["time"], box_seed=box["seed"], box_criterion=box["criterion"],
                 snapshot=str(snapshot), cavity=CAVITY, keep_mesh=keep_mesh, remap_order=remap_order, **extra)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--remap-order", type=int, choices=(1, 2), default=1)
    parser.add_argument("--keep-mesh", action="store_true", help="clear the cavity on the evolved mesh")
    parser.add_argument("--n", type=int, help="target cells per side (default: source resolution)")
    args = parser.parse_args()
    prepare(**vars(args))
