"""Repeat matched end-to-end adiabatic steps, alternating the order after warmup."""
import csv
import numpy as np
from movingmesh.benchmarks.validate_fast_rz import ROOT, run

out = ROOT/'timing'
out.mkdir(parents=True, exist_ok=True)
ref = ROOT/'new/output/cylindrical/sphere_8192.npz'
rows = []
for case in ('blast','adaptive','pulse'):
    modes = ['ref','global','five'] if case != 'pulse' else ['global','five']
    for trial in range(4):
        for mode in modes[::(-1)**trial]:
            r = run(case,64,mode,out,ref)
            fn = f"{case}_64_{mode}.npz"
            with np.load(out/fn) as trial_data, np.load(ROOT/'rz'/fn) as original:
                for key in ('points','initial_sites','initial_U','clocks','U'):
                    np.testing.assert_array_equal(trial_data[key],original[key])
            row = dict(case=case, mode=mode, trial=trial, seconds=r['seconds'], steps=r['steps'],
                       updates=r['updates'], retries=r['retries'], error=r['error'])
            rows.append(row)
            with (out/'times.csv').open('w',newline='') as stream:
                writer = csv.DictWriter(stream,fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
    for mode in modes:
        t = [r['seconds'] for r in rows if r['case']==case and r['mode']==mode and r['trial']>0]
        print(case,mode,'median, range',np.median(t),min(t),max(t),flush=True)
