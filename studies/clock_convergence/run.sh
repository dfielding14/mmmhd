#!/bin/bash
# Run one branch from the project root. Preserve any previous output.
set -eu
export PYTHONPATH=. MPLBACKEND=Agg VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
root=output/clock_convergence
tag=$1
n=$2
k=$3
out="$root/$tag"
mkdir -p "$root"
mkdir "$out"
cmd=(.venv/bin/python -u -m movingmesh.problems.rotating_flow --sonic 0.1 --ic rotating --thermal-weight 0.0625 --thermal-radius 1.0 --solver fast --resolution "$n" --shell-cap "$((12*n))" --subcycles "$k" --end 100.53096491487338 --frames --output "$out")
if [[ $# -eq 4 ]]; then
    cmd+=(--restart "$4")
fi
printf '%q ' "${cmd[@]}" > "$out/command.txt"
printf '\n' >> "$out/command.txt"
date -u > "$out/start"
echo "$$" > "$out/pid"
rc=0
nice -n 10 "${cmd[@]}" > "$out/run.log" 2>&1 || rc=$?
date -u > "$out/stop"
echo "$rc" > "$out/exit"
tail -5 "$out/run.log"
exit "$rc"
