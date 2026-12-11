"""Reproduce calibration and cost estimates. No hydro trajectory is advanced."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.integrate import trapezoid
from scipy.optimize import brentq

from movingmesh import cgm
from rotating_flow import ROOT, target_mass

folder = Path(__file__).parent
fig1 = np.genfromtxt(folder/"fig1_unmasked.csv", names=True, delimiter=",")
profile = np.genfromtxt(folder/"profile.csv", names=True, delimiter=",")
production = np.genfromtxt(ROOT/"n128_cap1536/summary.csv", names=True, delimiter=",")
print("Match the nonrotating Figure 1 velocity with the power-law reference.")
# Only extend the auxiliary shooting problem. No change to the evolved potential.
with patch.object(cgm, "CORE", .0005):
    for r0 in (1., 5., 3.):
        target = fig1["spherical_kms"][fig1["r_kpc"] == 15*r0][0]/200.
        sonic = brentq(lambda s: cgm.Flow(s).spherical(r0)[1]-target, .002, .02)
        print(f"r={r0:g}  u/vc={target:.6f}  nominal Rs/Rcirc={sonic:.7f}")
    flow = cgm.Flow(sonic)
    rho, u, T = flow.spherical(3.)
    tcool = T**1.5/((cgm.GAMMA-1)*np.sqrt(cgm.TVIR)*rho)
    print("Mdot, tcool(3)/tcirc, minimum C/N at r=2", flow.mdot, tcool/cgm.TCIRC, 2/flow.spherical(2.)[1])
    r = np.geomspace(.001, 100., 16385)
    rho = flow.spherical(np.maximum(r, 1.))[0]
    for n, c in ((128, 1536), (32, 1536), (64, 3072), (128, 6144)):
        dN = 4*np.pi*r**3*rho/target_mass(flow, r, n, c)
        print("N, C, initial cells, grading starts", n, c, round(trapezoid(dN, np.log(r))),
              r[np.argmax(dN >= c-1.e-8)])

for run in production:
    d = profile[profile["sonic"] == run["sonic"]]
    late = d[(d["N"] == 128) & (d["start_orbit"] > 0)]
    early = d[d["start_orbit"] == 0.]
    step = late["seconds"].sum()/late["steps"].sum()
    startup = early["seconds"]/early["steps"]
    ratio = startup/startup[early["N"] == 128][0]
    print("Global four-orbit projection for Rs/Rcirc =", run["sonic"])
    for n, scale in zip(early["N"], ratio):
        if n > 128:
            hours = scale*np.sqrt(n/128.)*np.array([run["steps"]*step, run["seconds"]])/3600.
            print("N, hours from warm replay and original throughput", n, hours)
    if run["sonic"] == .1:
        mean_cells = run["cell_updates"]/run["steps"]
        baseline = run["steps"]/4.
        warm = late["seconds"].sum()/late["updates"].sum()
        original = run["seconds"]/run["cell_updates"]

print("Illustrative cap on the existing hot run. Patch area = 0.44 Rcirc^2.")
for dx in (480, 240, 120, 60):
    h = dx/15000.
    patch_cells = .44/h**2
    band_cells = np.deg2rad(20)*(1.2**2-.8**2)/(dx/1000.)**2
    hours = [4*max(baseline, cgm.TCIRC/(c*h))*(mean_cells+patch_cells)*cost/3600.
             for c, cost in [(.1, warm), (.05, original)]]
    print("pc, patch cells, 1-kpc cone cells, hours", dx, round(patch_cells), round(band_cells, 1),
          np.round(hours, 3))

