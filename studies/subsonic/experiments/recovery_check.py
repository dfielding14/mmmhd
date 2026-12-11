"""Regression for the exact state that exhausted all ten thermal-only attempts."""
from pathlib import Path
import numpy as np

from movingmesh import cylindrical as cyl
from movingmesh.cgm import Flow, GAMMA, totals
from movingmesh.problems.rotating_flow import advance

here = Path("output/subsonic/experiments")
with np.load(here/"failure/step_36354.npz") as state:
    mesh = cyl.Mesh.sphere(state["points"], 100., 128)
    U = state["U"]
    dt = float(state["dt"])
flow = Flow(.1)
for i in (0, 3, 9):
    try:
        advance(flow, mesh, U, dt/2**i)
    except FloatingPointError as exc:
        assert "Insufficient nearby thermal energy" in str(exc)
    else:
        raise AssertionError("The original failure was not reproduced")
    print(f"Thermal-only attempt at dt/{2**i} rejected as expected.")
counts = dict.fromkeys(("shared_heat", "predictor_heat", "extended_heat", "predictor_extended_heat", "hlle_cells"), 0.)
new, V, flux, stars, loss, *_ = advance(flow, mesh, U, dt/8, counts, retry=3)
initial = totals(mesh, U)
error = abs(totals(new, V)+flux+stars+[0, 0, loss]-initial)/abs(initial)
q = cyl.primitive(new, V, GAMMA)
assert np.all(q[:, [0,4]]>0) and error.max() < 2.e-13
assert counts['shear_count'] == counts['predictor_shear_count'] == 1
print("Positive pressure after retry, residuals", error)
print("Corrections", counts)
