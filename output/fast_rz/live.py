from pathlib import Path
import numpy as np
from math import tau
import sys
for name in sys.argv[1:]:
    folder=next(Path("output/fast_rz",name).glob('n*/rs0.1'),None)
    if not folder:continue
    h=np.genfromtxt(folder/'history.csv',delimiter=',',names=True)
    i=max(0,len(h)-129)
    a,b=h[i],h[-1]
    elapsed=b['time']-a['time']
    print(name, f"t/TCIRC={b['time']/tau:.3f}, fine={b['step']:.0f}, coarse={b['syncs']:.0f}, retries={b['retries']:.0f}",
          f"recent s/orbit={tau*(b['seconds']-a['seconds'])/elapsed:.1f}, sink={(b['mass_star']-a['mass_star'])/(elapsed*1.0768883415527):.5f}, peak budget={max(np.max(abs(h[key+'_error'])) for key in ('mass','energy','angular')):.2e}")
