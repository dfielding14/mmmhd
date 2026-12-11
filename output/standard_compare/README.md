# Reproducing the standard test comparison

Read the [comparison and conclusions](../../STANDARD_COMPARE.md) first. This directory contains fresh runs and diagnostics from the 1D and 2D tests. The local results are from FP64 CPU calculations on the Mac. [Verification](logs/verify.log) and [pytest output](logs/sweep_checks.log) summarize the final checks. The original historical files were left in place.

## Where to look

| Data | Meaning |
|---|---|
| [Hydro](logs/hydro_new.txt) and [per-step digests](new/hydro_steps.csv) | Exact timesteps and separate SHA-256 hashes of sites, volumes and conserved variables |
| [Spherical and cylindrical](cylindrical_pairs.csv), [planar CT](planar_pairs.csv), [Ryu–Jones](rj_pairs.csv) | Snapshot pairs, numbers of identical arrays and hashes of their decoded contents |
| [Hydro and CT cases](rz_cases.csv) | 110 controlled runs, including accepted steps, starts, pressure, conservation, divergence, retries, timing and subcycle counts |
| [Cell averages](profiles/summary.csv) | Errors against the 4,096- and 8,192-shell reference solutions, with a separate radial profile comparison |
| [Shifted interface](far/summary.csv) | Matched global and hierarchical controls, expressed in the same units as the primary blast |
| [Prescribed generator paths](replay/) | Synchronized, half-step and freely moving controls |
| [Common volume intersections](overlap.csv) | Relative field differences on the intersections of two final meshes |
| [Temporal order](temporal_order.csv) | Fixed irregular geometry and a five-to-one timestep ratio against a full-domain RK4 solution |
| [CFL limits](limits/) | Limiting cells and reasons on each accepted fine step |
| [Timing trials](timing/times.csv) | Trial 0 warms up kernels. Use trials 1 to 3 for the medians |
| [Tests](selected.txt) and [source hashes](sources.sha256) | Selected pytest node IDs and the source state used for the comparison |

In `rz_cases.csv`, `ref` uses Qhull, the sparse geometric conservation solve and JAX fluxes. `mesh` selects incremental tessellation and, where applicable, local remapping. `jax` also selects the accelerated geometric conservation solve and hydro timestep selection. `global` adds native hydro fluxes. `two` and `five` allow up to two or five inner steps. CT always uses JAX HLLD on one clock. `grouped` is the fraction of physical time advanced in intervals containing more than one inner step. `groups_k` counts accepted intervals with $k$ inner steps. The `updates` column counts accepted active cells, including the outer update once per interval.

The raw `error` column depends on the test. For the blasts it samples the interpolated 1D density at each centroid. Use `L1_8192` in [the projected table](profiles/summary.csv) for the primary volume-integrated comparison. For `magblast` the raw column tests vanishing toroidal components. Use `magnetic_ratio`, `compression` and the field overlap table for the nonlinear comparison. The marker `ref` in these exercises means the reference path in the current solver. The independent original-code reruns under `old/` use the archived package.

## Commands

Run from the project root with the prepared environment and built extensions. To check the existing results without evolving gas, run

```sh
export PYTHONPATH="$PWD" JAX_PLATFORMS=cpu MPLBACKEND=Agg
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
d=output/standard_compare
.venv/bin/python "$d/verify.py"
.venv/bin/python "$d/figures.py" convergence crowding mhd
```

The following focused run writes into a separate directory. It uses the stored radial reference.

```sh
.venv/bin/python validate_fast_rz.py blast 64 --modes ref global five --output "$d/check_blast"
.venv/bin/python validate_fast_rz.py magblast 32 --output "$d/check_ct"
.venv/bin/python -m pytest -q tests/test_fast_standards.py
```

The [full sequence](reproduce.sh) reruns the comparisons in place with `/bin/bash output/standard_compare/reproduce.sh`. This replaces generated results here. It requires the [archived package](../fast_rz/baseline.tgz), [historical planar results](../mhd_benchmarks/planar/), and [randomized shock table](../mhd_validation/stretched_shocks.csv). The archived and current solver packages run with the same installed dependencies and validation drivers. The original campaign ran independent suites concurrently and timed each comparison sequentially. The reproduction script runs them serially, so wall times will vary. The magnetic blast diagnostic accepts the current optional potential argument. The stationary-band controls leave the production scheduler and solver files unchanged.

The [plot script](figures.py) uses the project's `plotting.py` and the local `dbfplot` checkout. The [Ryu–Jones script](rj.py) uses the existing tube states and Rankine–Hugoniot solution in a plane with all velocity and magnetic components. No 3D mesh is built.

The compact archive includes the report, figures, tables and study scripts. Full numerical snapshots, historical baselines and the installed environment remain in the workspace.
