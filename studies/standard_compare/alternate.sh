#!/bin/bash
set -euo pipefail
for test in blast adaptive pulse sod; do
    .venv/bin/python -u -m movingmesh.benchmarks.validate_fast_rz --output output/standard_compare/rz "$test" 16 32 64 --modes two
done
