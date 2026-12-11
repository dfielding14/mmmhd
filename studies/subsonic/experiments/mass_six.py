"""Matched heat-only control for the N=256 mass case, from before the first retry."""
from pathlib import Path
from movingmesh.cgm import TCIRC
from movingmesh.problems import rotating_flow as driver

root = Path("output/subsonic")
p = root/"fine/n256_cap3072/rs0.1"
driver.run(.1, 256, 3072, 16*TCIRC, root/"mass_six", restart=p/"half_orbit_16.npz",
           thermal_weight=0., ic="rotating", frames=True)
