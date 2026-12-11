"""Instrument an isolated copy of the production kernel, with identical FP flags."""
from pathlib import Path
import sysconfig,os
import pybind11
out=Path("output/fast_rz/geom_review").resolve()
out.mkdir(parents=True, exist_ok=True)
src=Path('movingmesh/_voronoi.cpp').read_text()
src=src.replace('namespace py = pybind11;', '''#include <pybind11/stl.h>
namespace py = pybind11;
static double multiplier=128;
static std::vector<std::array<double,4>> tiny;''')
src=src.replace('if (norm2(v.x-last) > (128*eps)*(128*eps)*size2) {','''if(j>=0 && norm2(v.x-last)<(400*eps)*(400*eps)*size2)
                tiny.push_back({double(i),double(j),std::sqrt(norm2(v.x-last)),128*eps*std::sqrt(size2)});
            if (norm2(v.x-last) > (multiplier*eps)*(multiplier*eps)*size2) {''')
for msg in ('Missing reciprocal Voronoi face','Missing opposite Voronoi face'):
    src=src.replace('"'+msg+'");','"'+msg+' " + std::to_string(i) + " " + std::to_string(j));')
src=src.replace('PYBIND11_MODULE(_voronoi, m) {','''PYBIND11_MODULE(_guardprobe, m) {
    m.def("set_multiplier", [](double t) {multiplier=t; tiny.clear();});
    m.def("get_tiny", []() {return tiny;});''')
probe=out/'_guardprobe.cpp'
probe.write_text(src)
so=out/('_guardprobe'+sysconfig.get_config_var("EXT_SUFFIX"))
os.execvp("c++",["c++","-std=c++17","-O3","-ffp-contract=off","-Wall","-fvisibility=hidden","-bundle","-undefined","dynamic_lookup","-I"+sysconfig.get_path("include"),"-I"+pybind11.get_include(),str(probe),"-o",str(so)])
