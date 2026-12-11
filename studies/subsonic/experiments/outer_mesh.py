"""From the same 24-orbit state refine only the exterior, leaving its flux prescription alone."""
from pathlib import Path
from unittest.mock import patch

import numpy as np

from movingmesh.problems import rotating_flow as flow
from movingmesh.cgm import TCIRC

root = Path("output/subsonic")
original = flow.target_mass


def outer_mass(model, r, resolution, cap):
    # Spend up to eight times as many cells per unit log r in the outer shell.
    w = np.clip((r-75.)/15., 0., 1.)
    return original(model, r, resolution, cap)/(1+7*w*w*(3-2*w))


if __name__ == '__main__':
    with patch.object(flow, 'target_mass', outer_mass):
        flow.run(.1, 64, 768, end=36*TCIRC, ic="rotating", frames=True,
                 restart=root/"return64/n64_cap768/rs0.1/half_orbit_48.npz", output=root/"edge64")
