#!/bin/bash
# Run at the project root. Outputs below output/standard_compare are replaced.
# The original benchmark snapshots, cooling-flow runs and all 3D runs stay untouched.
set -euo pipefail
export PYTHONPATH="$PWD" JAX_PLATFORMS=cpu MPLBACKEND=Agg
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
d=output/standard_compare
s=studies/standard_compare
py=.venv/bin/python
mkdir -p "$d"/{new,old,logs,figures}
tar -xzf output/fast_rz/baseline.tgz -C "$d/old" movingmesh
# Run identical benchmark drivers against the archived solver in isolation.
mkdir -p "$d/old/movingmesh/benchmarks"
cp movingmesh/benchmarks/{__init__,validation,validate_mhd,validate_cylindrical,standard_mhd,validate_3d}.py "$d/old/movingmesh/benchmarks/"
/bin/bash "$s/select_checks.sh" | tee "$d/logs/sweep_checks.log"
/bin/bash "$s/check.sh" hydro
/bin/bash "$s/hydro_steps.sh"
for phase in radial cylindrical; do
    /bin/bash "$s/check.sh" "$phase" old
    /bin/bash "$s/check.sh" "$phase" new
done
for phase in planar fine blasts shocks; do
    /bin/bash "$s/check.sh" "$phase" new
done
/bin/bash "$s/rj.sh"
for phase in reference clocks ct fine; do /bin/bash "$s/sweep.sh" "$phase"; done
/bin/bash "$s/more_ref.sh"
/bin/bash "$s/alternate.sh"
"$py" -u -m movingmesh.benchmarks.validate_fast_rz --output output/standard_compare/rz magblast 16 32 64
"$py" -u -m movingmesh.benchmarks.replay_rz_blast --output "$d/replay" 16 32 64
for study in trace remote_cut shells overlap order timing; do
    "$py" -u "$s/$study.py" | tee "$d/logs/$study.log"
done
"$py" -u "$s/verify.py" | tee "$d/logs/verify.log"
"$py" "$s/figures.py" crowding convergence mhd
