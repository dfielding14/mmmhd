"""Identify which local constraint actually saturated each fine timestep."""
import csv
from unittest.mock import patch
import numpy as np
from movingmesh import cylindrical as cyl, multirate as mr, rz_flux
from movingmesh.benchmarks.validate_fast_rz import ROOT, RADIUS, run, zero

out = ROOT/"limits"
out.mkdir(parents=True, exist_ok=True)
cycle = mr.cycle
def study(case, n, mode):
    rows = []
    t = 0.
    def measured(m, U, limit, count, native, boundary, advance):
        nonlocal t
        accepted = []
        def sample(grid, state, h, region):
            if region.incoming is not None:
                return advance(grid, state, h, region)
            q = cyl.primitive(grid,state,5/3)
            w, _, sound = cyl._motion(grid, q, 5/3)
            lock = np.zeros(len(q),bool) if region.fixed is None else region.fixed
            w[lock] = 0.
            local = rz_flux.local_timestep(grid, state, 5/3, potential=zero, w=w)
            if region.active is not None:
                local[~region.active] = np.inf
            a = local.argmin()
            adjacent = ((grid.i==a) | (grid.j==a)) & grid.inside
            other = np.where(grid.i[adjacent]==a, grid.j[adjacent], grid.i[adjacent])
            strain = (np.linalg.norm(w[a]-w[other],axis=1)/grid.distance[adjacent]).max()
            rate = .3/local[a]
            assert strain/rate < 1.000000001
            reason = "cap" if h/local[a] < .9999999 else "shear" if strain/rate > .9999999 else "wave"
            assert h/local[a] < 1.0000001
            near = lock[a] or lock[other].any()
            radius = np.linalg.norm(grid.centroid[a])
            accepted.append(dict(dt=h,limit=reason,near=int(near),locked=int(lock[a]),r=radius,
                scale=grid.h[a]*n/RADIUS,nearest=grid.distance[adjacent].min()*n/RADIUS,
                rho=q[a,0],sound=sound[a],speed=np.linalg.norm(q[a,[1,3]]),strain_rate=strain/rate))
            return advance(grid,state,h,region)
        result = cycle(m,U,limit,count,native,boundary,sample)
        assert len(accepted) == result[-1]
        for row in accepted:
            t += row['dt']
            row['t'] = t
            rows.append(row)
        return result
    with patch.object(mr,'cycle',measured):
        run(case,n,mode,out,ROOT/'new/output/cylindrical/sphere_8192.npz')
    stem = f'{case}_{n}_{mode}'
    with np.load(out/f'{stem}.npz') as new, np.load(ROOT/f'rz/{stem}.npz') as old:
        np.testing.assert_array_equal(new['U'],old['U'])
    with (out/f'{stem}_limits.csv').open('w',newline='') as f:
        table = csv.DictWriter(f,fieldnames=rows[0])
        table.writeheader()
        table.writerows(rows)
    for kind in ('wave','shear','cap'):
        subset = [r for r in rows if r['limit']==kind]
        if not subset:
            continue
        print(stem,kind,len(subset),sum(r['near'] for r in subset),'near pinned sites',
            'median r, h/dx, d/dx, dt',*[np.median([r[k] for r in subset]) for k in ('r','scale','nearest','dt')],flush=True)

for size in (32,64):
    for test in ('blast','adaptive'):
        for clock in ('global','five'):
            study(test,size,clock)
