set -eu
O=output/fast_rz
mkdir -p "$O"
py="$PWD/.venv/bin/python"
export PYTHONPATH=. MPLBACKEND=Agg VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$py" -m pytest -q tests/test_incremental.py tests/test_local_remap.py tests/test_fast_gcl.py tests/test_rz_flux.py tests/test_multirate*.py tests/test_fast_replay.py tests/test_adapt.py >$O/targeted.log 2>&1
tail -3 $O/targeted.log
"$py" -m pytest -q tests/test_rotating_flow.py -k '(0.1 and not supersonic_characteristics) or converging_generators or hybrid_adaptation or local_thermal_target or force or depleted_disk or local_pressure_recovery' > $O/original.log 2>&1
tail -3 $O/original.log
"$py" -m pytest -q tests/test_flow_diagnostics.py -k 'not acoustic_directions' >>$O/original.log 2>&1
tail -3 $O/original.log
"$py" -m pytest -q tests/test_cylindrical.py -k 'rz or spherical' >>$O/original.log 2>&1
tail -3 $O/original.log
"$py" -m pytest -q tests/test_remap.py --deselect 'tests/test_remap.py::test_splitting_a_dilute_layer_cannot_generate_velocity_extrema[3]' >>$O/original.log 2>&1
tail -3 $O/original.log
uv build --wheel --out-dir "$O/dist" >$O/wheel.log 2>&1; tail -1 $O/wheel.log
target="$PWD/$O/dist/latest"
mkdir -p "$target"; unzip -oq $O/dist/*whl -d "$target"
(cd "$target"; "$py" -c 'from movingmesh import _rz_flux, _gcl, _remap, _voronoi; print([m.__file__ for m in (_rz_flux, _gcl, _remap, _voronoi)])')
