#!/bin/bash
set -euo pipefail
d="$PWD/output/standard_compare"
PYTHONPATH="$d/old:$PWD" .venv/bin/python -u studies/standard_compare/rj.py old
PYTHONPATH="$PWD" .venv/bin/python -u studies/standard_compare/rj.py new
cmp "$d"/{old,new}/output/rj/rj.csv
