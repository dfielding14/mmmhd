from pathlib import Path
import numpy as np
from movingmesh.analysis.flow_waves import shell_series,pulse_metrics

root=Path('output/fast_rz')
for target,reference in [('mix','mix0625'), ('mass','rotating')]:
    case=f'cpu5_{target}128'
    folder=root/case/'n128_cap1536/rs0.1'
    w=shell_series(folder,np.array([8.]),limit=385)
    new,=pulse_metrics(w,case,[8.])
    with np.load(root/'diagnostics'/f'{reference}_waves.npz') as orig:
        old,=pulse_metrics(orig,reference,[8.])
    print(target, 'peak, trough, tpeak, ttrough, energy')
    keys=['peak','trough','t_peak','t_trough','energy_plus']
    print('old',*[round(old[k],7) for k in keys])
    print('new',*[round(new[k],7) for k in keys])
    print('energy change',100*(new['energy_plus']/old['energy_plus']-1),'%')
