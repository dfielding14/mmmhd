"""Small before/after reference run in clean imports, except for the shared Python environment."""
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
root=Path.cwd()
out=(root/'output/fast_rz').resolve()
out.mkdir(parents=True, exist_ok=True)
for name,cwd in [('before', out/'reference'), ('after', root)]:
    driver = ['rotating_flow.py'] if name == 'before' else ['-m', 'movingmesh.problems.rotating_flow']
    cmd=[sys.executable, *driver,'--sonic','.1','--ic','rotating','--thermal-weight','.0625',
        '--resolution','8','--shell-cap','96','--end',str(.57*2*np.pi),'--frames','--output',str(out/name)]
    with (out/(name+'.log')).open('w') as fp:
        subprocess.run(cmd,env=dict(os.environ,PYTHONPATH=str(cwd)),cwd=cwd,stdout=fp,stderr=subprocess.STDOUT,check=True)

def compare(before, after, last_step=None):
    nframes=0
    for f in list(before.glob('*.npz'))+list((before.parent/'movies/frames/rs0.1').glob('*.npz')):
        if last_step is not None and f.name in ('final.npz','rates.npz'): continue
        if last_step is not None and f.stem.isnumeric() and int(f.stem)>last_step: continue
        other=after.parent/f.relative_to(before.parent)
        with np.load(f) as x, np.load(other) as y:
            assert x.files==y.files, f
            for key in x.files:
                np.testing.assert_array_equal(x[key],y[key],err_msg=f'{f} {key}')
        nframes+=1
    h,g=(np.genfromtxt(p/'history.csv',names=True,delimiter=',') for p in (before,after))
    assert h.dtype.names==g.dtype.names
    if last_step is not None:
        h=h[:last_step+1]
        g=g[:last_step+1]
    for k in h.dtype.names:
        if k!='seconds':np.testing.assert_array_equal(h[k],g[k],err_msg=k)
    print(nframes,'npz files (all arrays) and',len(h),'history rows match exactly apart from wall time')
compare(out/'before/n8_cap96/rs0.1',out/'after/n8_cap96/rs0.1')
