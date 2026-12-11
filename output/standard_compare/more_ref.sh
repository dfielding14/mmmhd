#!/bin/bash
set -euo pipefail
for n in 64 128; do
    for test in blast adaptive; do
        .venv/bin/python -u validate_fast_rz.py "$test" "$n" --modes ref mesh jax
    done
done
