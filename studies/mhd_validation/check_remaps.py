"""Replay one matched pair and isolate changes to magnetic and thermal energy at remeshes."""
import csv
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from movingmesh import mhd, superbubble

root = Path("output/mhd_validation")
scheme = sys.argv[1]
assert scheme in superbubble.SCHEMES
remap = mhd.accept_remap
construct = mhd.Field.__init__


def budget(field, U):
    total = U[:, 4].sum()
    magnetic = mhd.magnetic_energy(field, U).sum()
    kinetic = .5*((U[:, 1:4]**2).sum(1)/U[:, 0]).sum()
    return np.array([total, magnetic, kinetic, total-magnetic-kinetic])


def check(field, U, proposal):
    new, state, *changed = remap(field, U, proposal)
    if new is not field:
        np.testing.assert_allclose(U.sum(0), state.sum(0), rtol=0., atol=2.e-13)
        delta = budget(new, state) - budget(field, U)
        operation = 'insertion' if len(changed) == 1 else 'adaptation'
        log.writerow([kind, operation, *changed, *([0] if len(changed)==1 else []), *delta])
    return new, state, *changed


def check_field(field, *args, **kwargs):
    construct(field, *args, **kwargs)
    div, rel = field.divergence()
    assert np.isfinite(div).all() and rel.max() < 64*np.finfo(float).eps
    samples.append((np.max(abs(div)), rel.max()))


with TemporaryDirectory() as scratch, (root/f'remaps_{scheme}.csv').open('w') as stream:
    log = csv.writer(stream)
    log.writerow(['kind', 'operation', 'insert_or_split', 'merge', 'dE', 'dMagnetic', 'dK', 'dThermal'])
    for kind in ('driven', 'control'):
        samples = []
        with patch.object(mhd, 'accept_remap', check), patch.object(mhd.Field, '__init__', check_field):
            superbubble.run(scheme, n=48, end=.05, control=kind=='control', output=scratch,
                            ism=root/'ism48/initial.npz', source_mesh='insert', conductivity=1.e-4, viscosity=1.e-4)
        sub = Path('insert')/scheme/kind
        with np.load(root/'ism48'/sub/'final.npz') as old, np.load(Path(scratch)/sub/'final.npz') as new:
            for key in old.files:
                np.testing.assert_array_equal(old[key], new[key])
        print(scheme, kind, 'all endpoint arrays bitwise identical,', len(samples),
              'CT constructions. Max absolute and relative imbalance', np.max(samples, axis=0))
