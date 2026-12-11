#!/bin/bash
# Use isolated output trees so historical benchmarks remain untouched.
set -euo pipefail
root=$PWD
dir="$root/output/standard_compare"
py="$root/.venv/bin/python"
export PYTHONPATH="$root" JAX_PLATFORMS=cpu MPLBACKEND=Agg
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$dir/${2:-new}"
if [[ ${2:-new} == old ]]; then
    root="$dir/old"
    export PYTHONPATH="$root"
fi
"$py" -c 'import movingmesh as m, pathlib, os; assert pathlib.Path(m.__file__).parent.parent == pathlib.Path(os.environ["PYTHONPATH"]);print(m.__file__)' 
planar=output/mhd_benchmarks/planar
case "$1" in
    hydro)
        (cd "$dir/old"; PYTHONPATH="$dir/old" "$py" -u validation.py) | tee "$dir/logs/hydro_old.txt"
        "$py" -u "$root/validation.py" | tee "$dir/logs/hydro_new.txt"
        diff -u "$dir/logs/hydro_old.txt" "$dir/logs/hydro_new.txt" ;;
    planar) "$py" -u "$root/validate_mhd.py" --output "$planar" ;;
    fine) "$py" -u "$root/validate_mhd.py" --fine --output "$planar" ;;
    blasts) "$py" -u "$root/validate_mhd.py" --blasts --output "$planar/blasts" ;;
    shocks) "$py" -u "$root/validate_mhd.py" --shocks --output "$planar" ;;
    radial)
        "$py" -u "$root/validate_cylindrical.py" collapse 64 128 256 512 1024 2048
        "$py" -u "$root/validate_cylindrical.py" sphere 1024 2048 4096 8192
        "$py" -u "$root/validate_cylindrical.py" blast 16 32 64 128 ;;
    cylindrical)
        "$py" -u "$root/validate_cylindrical.py" torsion 12 24 48 96
        for case_name in kepler cold_disk loop; do
            "$py" -u "$root/validate_cylindrical.py" "$case_name" 8 16 32
        done ;;
    *) exit 2 ;;
esac
