"""Short tests of two other targets on the same mesh as the N=32 mass run.

Run from the project root with PYTHONPATH=. No change to the hydro solver.
"""
from pathlib import Path
from unittest.mock import patch

import numpy as np

from movingmesh.problems import rotating_flow as driver
from movingmesh import cylindrical as cyl
from movingmesh.adapt import measure
from movingmesh.cgm import GAMMA, TCIRC, TCUT, TVIR, potential


def refine(flow, mesh, U, resolution, shell_cap, counters, thermal_weight, thermal_radius=1.):
    r = np.linalg.norm(mesh.centroid, axis=1)
    target = driver.target_mass(flow, r, resolution, shell_cap)
    weight = .5*thermal_weight*(1+np.cos(np.pi*np.clip(r/thermal_radius-1., 0., 1.)))

    def score(gas):
        theta = measure(gas, "thermal")*((GAMMA-1)/TCUT)/gas[:, 0]
        if mode == "capped":
            # Thermal up to the geometric mean of the hot and cold scales,
            # then a fixed mass target. Keep the original cold mass target.
            theta = np.clip(theta, 1., np.sqrt(TVIR/TCUT))
        if mode == "exposed":
            # Keep recently cooled material resolved next to hot gas.
            # Use the positive temperature jump, weighted by true face area.
            i, j, area = mesh.i[mesh.inside], mesh.j[mesh.inside], mesh.area[mesh.inside]
            jump = theta[j]-theta[i]
            total = np.bincount(i, area, len(r))+np.bincount(j, area, len(r))
            extra = np.bincount(i, area*jump.clip(min=0.), len(r))
            extra += np.bincount(j, area*(-jump).clip(min=0.), len(r))
            theta += extra/total
        return (gas[:, 0]/target)*(1+weight*(theta-1))

    return cyl.adapt(mesh, U, score, 1., potential=potential, remap_order=2, corrections=counters)


if __name__ == "__main__":
    for mode, beta in (("exposed", .25), ("capped", 1.)):
        path = Path("output/flow_box/tests")/mode
        print(mode, flush=True)
        with patch.object(driver, "refine", refine):
            driver.run(.1, 32, 384, end=2.5*TCIRC, output=path, frames=True, thermal_weight=beta)
