from pathlib import Path
from unittest.mock import patch
import importlib
import numpy as np
from movingmesh.problems import rotating_flow as rf
ad=importlib.import_module("movingmesh.adapt")
base=Path('output/fast_rz')
old=(base/'reference/movingmesh/adapt.py').read_text().split("def _ring_centers")[1].split("def remap")[0]
ns={}
exec("def _ring_centers"+old,ad.__dict__,ns)
legacy=ns['_ring_centers']
modern=ad._ring_centers
hits=[]
def trace(polys,c):
    a,b=modern(polys,c),legacy(polys,c)
    if not np.array_equal(a,b):
        print('different',len(polys),'max',abs(a-b).max())
        hits.append(abs(a-b).max())
    return b
with patch.object(ad,'_ring_centers',trace):
    rf.run(.1,8,96,.57*rf.TCIRC,base/'oldcentroid',frames=True,thermal_weight=1/16,ic='rotating')
print('number of changed remaps', len(hits))
s=Path(__file__).with_name('reference_check.py').read_text()
exec('def compare('+s.split('def compare(')[1].split('\ncompare(out/')[0])
compare(base/'before/n8_cap96/rs0.1',base/'oldcentroid/n8_cap96/rs0.1')
