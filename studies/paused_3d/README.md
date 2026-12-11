# 3D work stopped on December 10, 2026

All eleven processes were terminated. No job is suspended or scheduled to restart. Completed snapshots and measurements remain under `output/ct3d_validation`, `output/mhd_benchmarks` and `output/mhd3d`. The four `output/paused_3d/partial/*/history.csv` files are interrupted synchronized controls, with no final state. Their last saved steps are 180 (mass), 265 (thermal), 300 (hybrid) and 330 (tracer). Exclude them from comparisons.

## Later restart on the larger machine

The unfinished jobs have to start from their initial conditions. From the project root, after transferring the solver, scripts, data directories and plotting dependencies, run the following cases when ready. The second Brio–Wu calculation was a diagnostic replay of the same problem and is unnecessary.

```sh
python=.venv/bin/python
"$python" -m movingmesh.benchmarks.validate_3d slow 32
"$python" -m movingmesh.benchmarks.validate_3d entropy 32
"$python" -m movingmesh.benchmarks.standard_mhd rotor 32
"$python" -m movingmesh.benchmarks.standard_mhd loop 32
"$python" -m movingmesh.benchmarks.standard_mhd brio 512
"$python" -m movingmesh.benchmarks.standard_mhd rj2a 1024
"$python" -m movingmesh.visualization.plot_standard_mhd
```

The first 512-zone Brio–Wu attempt exposed a seam failure at step 237. The [saved failing geometry](../../output/mhd_benchmarks/tubes/brio_512_step237_geometry.npz) supplies a reproduction. The repaired calculation passed that point before being stopped. The snapshot is a geometry fixture, not a fluid restart.

The separate $24^3$ pilot has all four winds and ordinary controls. To generate the four remaining synchronized controls with the pilot's original order of floating-point operations, apply the [pilot patch](../../output/mhd3d/pilot_geometry.patch) to a temporary copy only. The working directory stays at the project root. The `-P` flag lets the temporary copy on `PYTHONPATH` take precedence over the current directory.

```sh
archive=$(mktemp -d)
cp -R movingmesh "$archive/"
patch -d "$archive" -p0 < output/mhd3d/pilot_geometry.patch
PYTHONPATH="$archive" "$python" -P -m movingmesh.analysis.compare_3d output/mhd3d/run24 --run mass thermal hybrid tracer --sync-controls
"$python" -m movingmesh.analysis.compare_3d output/mhd3d/run24 --sync-controls
"$python" -m movingmesh.analysis.compare_setups
```

Dedicated serial timing replays are also deferred. Run `PYTHONPATH="$archive" "$python" -P -m movingmesh.benchmarks.timing_3d` separately on a quiet machine. Only compare timings from like hardware and the same software environment.
