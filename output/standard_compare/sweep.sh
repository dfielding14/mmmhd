#!/bin/bash
set -euo pipefail
py=.venv/bin/python
export PYTHONPATH=. MPLBACKEND=Agg JAX_PLATFORMS=cpu VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
case "$1" in
    clocks)
        for n in 16 32 64; do
            for problem in blast adaptive sod pulse uniform; do
                "$py" -u validate_fast_rz.py "$problem" "$n" --modes global five
            done
        done ;;
    reference)
        for problem in blast adaptive sod pulse uniform; do
            "$py" -u validate_fast_rz.py "$problem" 16 32 --modes ref mesh jax
        done ;;
    ct) "$py" -u validate_fast_rz.py torsion 16 32 64 --modes ref mesh jax ;;
    fine)
        for problem in blast adaptive sod pulse; do
            "$py" -u validate_fast_rz.py "$problem" 128 --modes global five
        done ;;
    *) exit 2 ;;
esac
