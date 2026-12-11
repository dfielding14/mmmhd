#!/bin/bash
set -euo pipefail
d="$PWD/output/standard_compare"
PYTHONPATH="$d/old:$PWD" .venv/bin/python -u studies/standard_compare/hydro_steps.py old
PYTHONPATH="$PWD" .venv/bin/python -u studies/standard_compare/hydro_steps.py new
cmp "$d"/{old,new}/hydro_steps.csv
wc -l "$d/new/hydro_steps.csv"
