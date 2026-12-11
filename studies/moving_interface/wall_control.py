"""Repeat the Mach-one contact with the original abrupt stop at the outer wall."""
from pathlib import Path

from movingmesh.benchmarks.validate_fast_rz import run

if __name__ == "__main__":
    out = Path("output/moving_interface")/"rim/raw"
    out.mkdir(parents=True,exist_ok=True)
    for n in (16,32):
        for mode in ("global","five"):
            r = run("contact",n,mode,out,None,ease_contact_wall=False)
            print(n,mode,r["pressure_error"],r["velocity_error"],r["contact_pairs"],flush=True)
