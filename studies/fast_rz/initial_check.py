from pathlib import Path
import numpy as np
from movingmesh.cgm import Flow,totals
from movingmesh.problems.rotating_flow import initial,saved_mesh

f = Flow(.1)
for n, tags in [(128,['rotating','mix0625']),(256,['mass_six','heat_only'])]:
    m,U=initial(f,n,12*n,ic='rotating',incremental=True)
    for name in tags:
        p=next(Path('output/subsonic',name).glob('n*/rs0.1/initial.npz'))
        with np.load(p) as z:
            b=saved_mesh(z)
            np.testing.assert_array_equal(z['points'],m.points)
            dv=np.max(abs(m.volume/z['volume']-1))
            du=np.sum(abs(U-z['U']),axis=0)/np.sum(abs(z['U']),axis=0)
            df=np.max(abs(totals(m,U)/totals(b,z['U'])-1))
        print(name,len(U),'max dV/V',dv,'max normed L1 dU',du.max(),'total mass, Lz or energy',df)
