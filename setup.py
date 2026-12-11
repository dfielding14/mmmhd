"""Optional CPU kernels for the axisymmetric moving mesh."""

import os
import sysconfig
from pathlib import Path

from pybind11.setup_helpers import Pybind11Extension
from setuptools import setup

# Respect the interpreter's deployment target on Apple silicon.
if target := sysconfig.get_config_var("MACOSX_DEPLOYMENT_TARGET"):
    os.environ.setdefault("MACOSX_DEPLOYMENT_TARGET", target)

flags = ["/O2", "/fp:precise"] if os.name == "nt" else ["-O3", "-ffp-contract=off"]
setup(ext_modules=[
    Pybind11Extension(f"movingmesh.{src.stem}", [str(src)], cxx_std=17,
                      extra_compile_args=flags, optional=True)
    for src in sorted(Path("movingmesh").glob("_*.cpp"))
])
