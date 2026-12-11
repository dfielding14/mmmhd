"""Package a 32-orbit restart and verify the unpacked copy against the 36-orbit run."""
from pathlib import Path
from shutil import copyfile, make_archive, unpack_archive
import sys
from tempfile import TemporaryDirectory

import numpy as np
from movingmesh.analysis.compare_rotating_flow import check
from movingmesh.cgm import TCIRC
from movingmesh.problems.rotating_flow import run

root = Path("output/subsonic")
name = sys.argv[1]
beta = {"return128": 0., "returnmix": 1/16}[name]
location = Path("n128_cap1536/rs0.1")
source = root/name/location
tag = "mass" if beta == 0. else "blend"
archive = root/f"settled_{tag}_N128"
count = 32*128+1

with TemporaryDirectory(dir=root) as tmp:
    tmp = Path(tmp)
    bundle = tmp/"start"/location
    bundle.mkdir(parents=True)
    copyfile(source/"initial.npz", bundle/"initial.npz")
    for k in range(1,65):
        key = f"half_orbit_{k}.npz"
        copyfile(source/key, bundle/(key if k < 64 else "final.npz"))
    lines = (source/"history.csv").read_bytes().splitlines(keepends=True)
    (bundle/"history.csv").write_bytes(b"".join(lines[:count+1]))
    with np.load(source/"rates.npz") as data:
        rates = dict(data)
    for key in ["time", "inward_T", "inward_j", "formed_R"]:
        rates[key] = rates[key][:count]
    np.savez_compressed(bundle/"rates.npz", **rates)
    notes = f"""First-order subsonic rotating cooling flow.  N=128, beta={beta}.
The final state is the first accepted step at or after 32 t_circ.
It retains the evolved gas, moving sites, full budgets and adaptation phase.
Unzip into a fresh directory named 'start' in the project. From the project root run

.venv/bin/python -m movingmesh.problems.rotating_flow --ic rotating --sonic 0.1 --resolution 128 --shell-cap 1536 --thermal-weight {beta} --restart start/n128_cap1536/rs0.1/final.npz --end {36*TCIRC} --output continuation_{tag}

Use a fresh output directory. The example ends at 36 t_circ, using absolute time in R_circ/v_c.
The archive includes all half-orbit snapshots through the restart and omits movie frames.
To reproduce a continuous movie use the original full run directory as the restart source.
"""
    (tmp/"start/README.txt").write_text(notes)
    zipfile = make_archive(str(archive), "zip", tmp/"start")
    unpack_archive(zipfile, tmp/"extracted")
    prior = tmp/"extracted"/location
    data, h, _, error = check(prior)
    assert data['time'] == h[-1]['time'] == rates['time'][-1]
    print(f"Unpacked archive validated at {data['time']/TCIRC:.8f} orbits, max budget error {max(error):.3g}")
    # End slightly beyond the test snapshot so the last step lands naturally.
    run(.1, 128, 1536, 32.51*TCIRC, tmp/"verify", restart=prior/"final.npz",
        ic="rotating", thermal_weight=beta)
    result = tmp/"verify"/location
    with np.load(result/"half_orbit_65.npz") as a, np.load(source/"half_orbit_65.npz") as b:
        for key in b:
            np.testing.assert_array_equal(a[key], b[key])
    for file in ["rates.npz", "history.csv"]:
        if file.endswith("csv"):
            a,b = [np.genfromtxt(p/file, names=True, delimiter=",") for p in (source, result)]
            keys = [k for k in a.dtype.names if k != 'seconds']
        else:
            a,b = [np.load(p/file) for p in (source, result)]
            keys = ["time", "inward_T", "inward_j", "formed_R"]
        for key in keys:
            np.testing.assert_array_equal(a[key][:count+64], b[key][:count+64])
    print(f"PASS {tag} orbit 32 to 32.5 reproduces every saved array and every non-timing history field exactly.")
