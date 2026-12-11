from pathlib import Path
import sys, sysconfig, subprocess, pybind11
src=Path('movingmesh',sys.argv[1]+'.cpp')
out=src.with_suffix(sysconfig.get_config_var("EXT_SUFFIX"))
tmp=out.with_suffix('.tmp')
subprocess.run(["c++","-std=c++17","-O3","-ffp-contract=off","-Wall","-fvisibility=hidden","-bundle","-undefined","dynamic_lookup","-I"+sysconfig.get_path("include"),"-I"+pybind11.get_include(),*sys.argv[2:],str(src),"-o",str(tmp)],check=True)
tmp.replace(out)
