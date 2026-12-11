"""Early spin-amplitude control. Run from the project root with PYTHONPATH=."""
from pathlib import Path
from unittest.mock import patch

from movingmesh.problems import rotating_flow as driver
from movingmesh.cgm import Flow, TCIRC


class SpinControl(Flow):
    def initial(self, points, ic="legacy"):
        q = super().initial(points, ic)
        q[:, 2] *= spin
        return q

    def reservoir(self, mesh, q, mask):
        trace = super().reservoir(mesh, q, mask)
        # The distant reservoir remains in subsonic inflow throughout this test.
        trace[:, 2] *= spin
        return trace


if __name__ == "__main__":
    for spin in (0., .5, .75, 1.):
        path = Path("output/flow_box/tests")/f"spin_{spin:g}"
        with patch.object(driver, "Flow", SpinControl):
            driver.run(.1, 64, 768, end=.30*TCIRC, output=path, frames=True)
