"""Run the saved pinned scheduler on the current geometry and flux kernels."""
import argparse
from functools import partial
import importlib.util
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from movingmesh import multirate as mr, rz_flux
from movingmesh.benchmarks.validate_fast_rz import ROOT, run

folder = Path(__file__).parent
spec = importlib.util.spec_from_file_location("movingmesh.pinned", folder/"baseline/pinned.py")
old = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = old
spec.loader.exec_module(old)
old.Region.cut_rate = 0.  # A pinned interface sweeps zero volume.


def fixed(*args):
    # Mirror the adiabatic test setup inside the saved scheduler.
    with patch.multiple(old, GAMMA=mr.GAMMA, potential=mr.potential, cool=mr.cool):
        return old.cycle(*args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n", type=int, nargs="+")
    parser.add_argument("--case", choices=["blast","adaptive"], default="blast")
    args = parser.parse_args()
    for n in args.n:
        for mode, taper in (("classic",0.),("tapered",mr.PLM_TAPER)):
            out = Path("output/moving_interface/fixed")/mode
            out.mkdir(parents=True,exist_ok=True)
            with patch.multiple(mr, cycle=fixed, PLM_TAPER=taper), \
                    patch.object(rz_flux,"rhs", partial(rz_flux.rhs,taper=taper)):
                result = run(args.case,n,"five",out,ROOT/"new/output/cylindrical/sphere_8192.npz")
            reference = ROOT/f"rz/{args.case}_{n}_five.npz"
            with np.load(out/reference.name) as a, np.load(reference) as b:
                for k in ("initial_sites","initial_U"):
                    np.testing.assert_array_equal(a[k],b[k])
                print(mode,"same final arrays as archive",
                      all(np.array_equal(a[k],b[k]) for k in ("points","U")),flush=True)
