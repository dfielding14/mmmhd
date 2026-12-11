#!/bin/bash
set -euo pipefail
for test in blast adaptive pulse sod; do
    .venv/bin/python -u validate_fast_rz.py "$test" 16 32 64 --modes two
done
