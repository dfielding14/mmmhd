#!/bin/bash
set -euo pipefail
for n in 64 128; do
    for test in blast adaptive; do
        .venv/bin/python -u -m movingmesh.benchmarks.validate_fast_rz --output output/standard_compare/rz "$test" "$n" --modes ref mesh jax
    done
done
