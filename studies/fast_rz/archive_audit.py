import numpy as np
from pathlib import Path
from movingmesh.analysis.flow_phase_budget import replay
from movingmesh.problems.rotating_flow import run
base=Path("output/fast_rz")
old=base/"before/n8_cap96/rs0.1"
for block in [0,1]:
    row=replay(old,block)
    print('exact old replay',block,row['matched'],'residual',row['budget_error'])
with np.load(old/"final.npz") as f:
    end=float(f["time"])
run(.1,8,96,end,base/"archived_restart",old/"half_orbit_1.npz", frames=True,
    ic='rotating',thermal_weight=1/16)
s=Path(__file__).with_name('reference_check.py').read_text()
exec('def compare('+s.split('def compare(')[1].split('\ncompare(out/')[0])
compare(old,base/'archived_restart/n8_cap96/rs0.1')
