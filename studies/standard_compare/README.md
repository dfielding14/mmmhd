# Reproducing the standard test comparison

Read the [comparison and conclusions](../../docs/STANDARD_COMPARE.md) first. This directory contains scripts for the historical 1D and 2D comparison. Results linked here require the local data in `output/standard_compare/`. The local results are from FP64 CPU calculations on the Mac. [Verification](../../output/standard_compare/logs/verify.log) and [pytest output](../../output/standard_compare/logs/sweep_checks.log) summarize the final checks. The original historical files were left in place.

## Where to look

| Data | Meaning |
|---|---|
| [Hydro](../../output/standard_compare/logs/hydro_new.txt) and [per-step digests](../../output/standard_compare/new/hydro_steps.csv) | Exact timesteps and separate SHA-256 hashes of sites, volumes and conserved variables |
| [Spherical and cylindrical](../../output/standard_compare/cylindrical_pairs.csv), [planar CT](../../output/standard_compare/planar_pairs.csv), [Ryu–Jones](../../output/standard_compare/rj_pairs.csv) | Snapshot pairs, numbers of identical arrays and hashes of their decoded contents |
| [Hydro and CT cases](../../output/standard_compare/rz_cases.csv) | 110 controlled runs, including accepted steps, starts, pressure, conservation, divergence, retries, timing and subcycle counts |
| [Cell averages](../../output/standard_compare/profiles/summary.csv) | Errors against the 4,096- and 8,192-shell reference solutions, with a separate radial profile comparison |
| [Shifted interface](../../output/standard_compare/far/summary.csv) | Matched global and hierarchical controls, expressed in the same units as the primary blast |
| [Prescribed generator paths](../../output/standard_compare/replay/) | Synchronized, half-step and freely moving controls |
| [Common volume intersections](../../output/standard_compare/overlap.csv) | Relative field differences on the intersections of two final meshes |
| [Temporal order](../../output/standard_compare/temporal_order.csv) | Fixed irregular geometry and a five-to-one timestep ratio against a full-domain RK4 solution |
| [CFL limits](../../output/standard_compare/limits/) | Limiting cells and reasons on each accepted fine step |
| [Timing trials](../../output/standard_compare/timing/times.csv) | Trial 0 warms up kernels. Use trials 1 to 3 for the medians |
| [Tests](../../output/standard_compare/selected.txt) and [source hashes](../../output/standard_compare/sources.sha256) | Selected pytest node IDs and the source state used for the comparison |

In `rz_cases.csv`, `ref` uses Qhull, the sparse geometric conservation solve and JAX fluxes. `mesh` selects incremental tessellation and, where applicable, local remapping. `jax` also selects the accelerated geometric conservation solve and hydro timestep selection. `global` adds native hydro fluxes. `two` and `five` allow up to two or five inner steps. CT always uses JAX HLLD on one clock. `grouped` is the fraction of physical time advanced in intervals containing more than one inner step. `groups_k` counts accepted intervals with $k$ inner steps. The `updates` column counts accepted active cells, including the outer update once per interval.

The raw `error` column depends on the test. For the blasts it samples the interpolated 1D density at each centroid. Use `L1_8192` in [the projected table](../../output/standard_compare/profiles/summary.csv) for the primary volume-integrated comparison. For `magblast` the raw column tests vanishing toroidal components. Use `magnetic_ratio`, `compression` and the field overlap table for the nonlinear comparison. The marker `ref` in these exercises means the reference path in the current solver. The independent original-code reruns under `old/` use the archived package.

## Commands

Run from the project root with the prepared environment and built extensions. To check the existing results without evolving gas, run

```sh
export PYTHONPATH="$PWD" JAX_PLATFORMS=cpu MPLBACKEND=Agg
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
d=output/standard_compare
s=studies/standard_compare
.venv/bin/python "$s/verify.py"
.venv/bin/python "$s/figures.py" convergence crowding mhd
```

The following focused run writes into a separate directory. It uses the stored radial reference.

```sh
.venv/bin/python -m movingmesh.benchmarks.validate_fast_rz blast 64 --modes ref global five --output "$d/check_blast"
.venv/bin/python -m movingmesh.benchmarks.validate_fast_rz magblast 32 --output "$d/check_ct"
.venv/bin/python -m pytest -q tests/test_fast_standards.py
```

The [full sequence](reproduce.sh) reruns the comparisons in place with `/bin/bash studies/standard_compare/reproduce.sh`. This replaces generated results in `output/standard_compare/`. Only an isolated copy of the original pinned-interface solver can reproduce the historical numbers. The current solver uses moving interfaces. It requires the [archived package](../../output/fast_rz/baseline.tgz), [historical planar results](../../output/mhd_benchmarks/planar/), and [randomized shock table](../../output/mhd_validation/stretched_shocks.csv). The archived and current solver packages run with the same installed dependencies and validation drivers. The original campaign ran independent suites concurrently and timed each comparison sequentially. The reproduction script runs them serially, so wall times will vary. The magnetic blast diagnostic accepts the current optional potential argument. The stationary-band controls leave the production scheduler and solver files unchanged.

The [plot script](figures.py) uses the project's [plotting helpers](../../movingmesh/visualization/plotting.py) and the local `dbfplot` checkout. The [Ryu–Jones script](rj.py) uses the existing tube states and Rankine–Hugoniot solution in a plane with all velocity and magnetic components. No 3D mesh is built.

The report and study scripts are tracked in Git. Numerical snapshots, figures, tables and historical baselines remain in the workspace.
