import warnings
import sys
from pathlib import Path
from time import perf_counter
import numpy as np
from movingmesh.cylmesh import Mesh
from collections import Counter
warnings.simplefilter('error',RuntimeWarning)
def check(p):
    with np.load(p) as z:
        x=z['points']
        try:
            m=Mesh.sphere(x,float(z['outer']),int(z['segments']),incremental=True)
            a=m.rebuild(x)
            if not np.array_equal(a.volume,m.volume):
                return 'nondeterministic %.2g'%np.max(abs(m.volume/a.volume-1))
        except RuntimeWarning as e:
            return str(e)
    return 'ok'
samples=0
summary=Counter()
tic=perf_counter()
for case in (sys.argv[1:] or ['returnmix','return128','return64','mix0625','heat_only','mass_six']):
    folder=next(Path('output/subsonic',case).glob('n*/rs0.1'))
    files=[folder/'initial.npz',*sorted(folder.glob('half_orbit*.npz')),folder/'final.npz']
    for file in files:
        state=check(file);summary[state]+=1;samples+=1
        if state!='ok':print(case,file.name,state,flush=True)
print('Summary elapsed',perf_counter()-tic,'N',samples,summary)
