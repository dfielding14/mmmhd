"""Compare pressure recovery on the same saved moving-mesh RK stage."""
from functools import partial
from pathlib import Path
from unittest.mock import patch
import numpy as np
from movingmesh import cylindrical as cyl
from movingmesh.cgm import Flow, GAMMA, totals
from movingmesh.problems.rotating_flow import advance

root = Path("output/subsonic/experiments")
flow = Flow(.1)
for step in [36337, 36342, 36354]:
    with np.load(root/f"failure/step_{step}.npz") as state:
        m = cyl.Mesh.sphere(state["points"], 100., 128)
        U, dt = state["U"], float(state["dt"])
    with patch.object(cyl, "_share_heat", partial(cyl._share_heat, max_layers=4)):
        for divisor in ([1, 8, 512] if step == 36354 else [1]):
            try:
                advance(flow, m, U, dt/divisor)
            except FloatingPointError as exc:
                assert "Insufficient nearby" in str(exc)
            else:
                raise AssertionError("The original pressure failure was not reproduced")
    new, V, flux, stars, loss, *_ = advance(flow, m, U, dt)
    T = cyl.primitive(new, V, GAMMA)
    residual = abs(totals(new, V)+flux+stars+[0, 0, loss]-totals(m,U))/abs(totals(m,U))
    assert residual.max() < 2.e-13 and T[:,4].min() > 0
    print(step, "full dt",dt,"minimum pressure",T[:,4].min(),"relative errors",residual)
