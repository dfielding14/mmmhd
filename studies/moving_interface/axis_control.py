"""Test changes in split direction at the same physical remap times on the two clocks."""
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import adapt_times
from compare import read, write
from split_axis import adapt, covariance, out


def measure(n,name):
    folder = out/name
    directory = folder/"cadence"
    directory.mkdir(parents=True, exist_ok=True)
    # Run the same time-matching protocol using this orientation throughout.
    numpy = SimpleNamespace(**{**vars(np),"cov":lambda vt:covariance(vt.T,name)})
    with patch.object(adapt,"np",numpy),patch.multiple(adapt_times,BASE=folder,OUT=directory):
        adapt_times.matched(n)
    return dict(rule=name,**read(directory/f"matched_{n}.csv"))


if __name__=="__main__":
    for n in map(int,sys.argv[1:]):
        rows = [measure(n,name) for name in ("vertices","area","perimeter")]
        write(out/f"controls_{n}.csv",rows)
