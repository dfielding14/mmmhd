#!/bin/bash
# At the 12-orbit checkpoint, change only the time step scheme.
set -eu
base=output/clock_convergence
from=$1
n=$2
case "$from" in
    g) to=h; k=5 ;;
    h) to=g; k=1 ;;
    *) exit 2 ;;
esac
source="$base/$from$n"
if [[ $from$n = h128 ]]; then source=output/fast_rz/cpu5_mix128; fi
key=n${n}_cap$((n*12))
folder="$source/$key/rs0.1"
tag="${from}${to}${n}"
# Supply the driver's complete restart history, but keep only one copy of
# the first twelve orbits of movies. Save the shared first frame explicitly.
prefix="$base/prefix/$tag"
mkdir -p "$prefix"
cp "$folder"/{history.csv,rates.npz,initial.npz} "$prefix/"
for j in {1..24}; do cp "$folder/half_orbit_$j.npz" "$prefix/"; done
/bin/bash "$(dirname "$0")/run.sh" "$tag" "$n" "$k" "$prefix/half_orbit_24.npz"
cp "$source/$key/movies/frames/rs0.1/1536.npz" "$base/$tag/$key/movies/frames/rs0.1/"
