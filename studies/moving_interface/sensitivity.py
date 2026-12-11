"""Bracket the small-face transition width on a sheared wave and a shock."""
import csv
from pathlib import Path
from unittest.mock import patch

from movingmesh import multirate as mr
from movingmesh.benchmarks.validate_fast_rz import ROOT, run
from compare import projected
from moving_order import experiment

out = Path("output/moving_interface")/"sensitivity"
reference = ROOT/"new/output/cylindrical/sphere_8192.npz"

if __name__ == "__main__":
    rows = []
    for divisor in (16,8,4):
        folder = out/f"width_{divisor}"
        folder.mkdir(parents=True,exist_ok=True)
        with patch.object(mr,"PLM_TAPER",1/divisor):
            experiment(24,.35,[8,16,32,64],2048,folder/"order.csv")
            with (folder/"order.csv").open() as stream:
                tests = list(csv.DictReader(stream))
            for mode, ratio in (("global","1"),("five","5")):
                last = [r for r in tests if r["ratio"]==ratio][-1]
                blast = run("blast",64,mode,folder,reference)
                data = projected(folder/f"blast_64_{mode}.npz",f"width_{divisor}")
                rows.append(dict(taper=1/divisor,mode=mode,p_all=last["p_all"],p_outer=last["p_outer"],
                                 temporal=last["all"],steps=blast["steps"],retries=blast["retries"],
                                 L1_8192=data["L1_8192"],budget=blast["budget"]))
    with (out/"summary.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
