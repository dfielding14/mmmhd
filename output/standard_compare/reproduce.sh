#!/bin/bash
# Run at the project root. Outputs below output/standard_compare are replaced.
# The original benchmark snapshots, cooling-flow runs and all 3D runs stay untouched.
set -euo pipefail
export PYTHONPATH="$PWD" JAX_PLATFORMS=cpu MPLBACKEND=Agg
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
d=output/standard_compare
py=.venv/bin/python
mkdir -p "$d"/{new,old,logs,figures}
tar -xzf output/fast_rz/baseline.tgz -C "$d/old" movingmesh
cp validation.py validate_mhd.py validate_cylindrical.py "$d/old/"
/bin/bash "$d/select_checks.sh" | tee "$d/logs/sweep_checks.log"
/bin/bash "$d/check.sh" hydro
/bin/bash "$d/hydro_steps.sh"
for phase in radial cylindrical; do
    /bin/bash "$d/check.sh" "$phase" old
    /bin/bash "$d/check.sh" "$phase" new
done
for phase in planar fine blasts shocks; do
    /bin/bash "$d/check.sh" "$phase" new
done
/bin/bash "$d/rj.sh"
for phase in reference clocks ct fine; do /bin/bash "$d/sweep.sh" "$phase"; done
/bin/bash "$d/more_ref.sh"
/bin/bash "$d/alternate.sh"
"$py" -u validate_fast_rz.py magblast 16 32 64
"$py" -u replay_rz_blast.py 16 32 64
for study in trace remote_cut shells overlap order timing; do
    "$py" -u "$d/$study.py" | tee "$d/logs/$study.log"
done
"$py" -u "$d/verify.py" | tee "$d/logs/verify.log"
"$py" "$d/figures.py" crowding convergence mhd
