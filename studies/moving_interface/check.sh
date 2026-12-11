#!/bin/bash
set -euo pipefail
here=output/moving_interface
mkdir -p "$here"
python=.venv/bin/python
files=(tests/test_{ct,cylindrical,gravity,hlld,hydro,mhd,parallel,radial,remap,riemann,transport,adapt,incremental,fast_gcl,local_remap,reference,fast_standards,rz_flux,multirate,multirate_order,moving_interface}.py)
"$python" -m pytest -q --collect-only "${files[@]}" >"$here/all.txt"
grep '^tests/' "$here/all.txt" |grep -Ev 'superbubble|_wind_|magnetized_driving|test_custom_gas_criterion|test_run_metadata|\[3\]$' >"$here/selected.txt"
if [[ "${1:-}" == collect ]]; then
  grep '^tests/' "$here/all.txt" | grep -vxFf "$here/selected.txt" || :
  wc -l "$here/selected.txt"
else
  args=()
  while IFS= read -r id; do args+=("$id");done <"$here/selected.txt"
  "$python" -m pytest -q "${args[@]}"
fi
