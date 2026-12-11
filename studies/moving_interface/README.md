# Reproducing the moving-interface tests

[Method, measurements and limitations](../../docs/MOVING_INTERFACE.md) · [Movie](../../output/moving_interface/figures/interface.mp4) · [Mesh](../../output/moving_interface/figures/interface.pdf) · [Convergence](../../output/moving_interface/figures/convergence.pdf) · [Time order](../../output/moving_interface/figures/order.pdf) · [Controls](../../output/moving_interface/figures/controls.pdf)

The scripts live in `studies/moving_interface/`. Links to generated results require local data under `output/moving_interface/`. To run the selected 1D and 2D regression suite from a fresh checkout with the test dependencies and compiled kernels installed, use the following command at the repository root.

```sh
/bin/bash studies/moving_interface/check.sh
```

## Results

| File | Interpretation |
|---|---|
| [Main table](../../output/moving_interface/results.csv) | 60 current hydro runs, original-limiter runs, reruns of the saved pinned scheduler and historical comparisons. Use `error_primary` for the error against a reference. |
| [Physical field differences](../../output/moving_interface/overlap.csv) | Volume-integrated differences on the intersections of actual final rings. Each denominator is the corresponding global norm. |
| [Comparison to three radial references](../../output/moving_interface/radial/summary.csv) | Integrals against 4,096, 8,192 and 16,384 moving spherical shells and signed radial momentum errors. |
| [Time order](../../output/moving_interface/order.csv), [original limiter](../../output/moving_interface/order_classic.csv), [width sweep](../../output/moving_interface/sensitivity/summary.csv) | Same shearing paths, two clocks, separate RK4 references and sensitivity to halving the reference step. |
| [Coupled order](../../output/moving_interface/coupled_order.csv), [figure](../../output/moving_interface/figures/coupled.pdf) | The velocities follow the evolving gas. The 2,048-step RK4 reference integrates positions and conserved quantities together. |
| [Drift trials](../../output/moving_interface/drift/summary.csv), [field differences](../../output/moving_interface/drift/overlap.csv), [extra cost](../../output/moving_interface/drift/medians.csv) | 90 adiabatic tests with an extra CFL check and three trajectory rules. The timing controls compare methods inside this experiment only. |
| [Free-stream test](../../output/moving_interface/free_stream.csv) | Removing the radial and axial area corrections at fixed motion. The column `peak` includes all synchronization times. |
| [Forced shock crossing](../../output/moving_interface/forced/), [projected controls](../../output/moving_interface/controls.csv), [replay](../../output/moving_interface/replay/) | Actual jump and shock pair counts, CFL tests, physical projection and full-domain trajectory replay. |
| [Cadence controls](../../output/moving_interface/cadence/) | Exact physical times of the hierarchy's adaptations, global runs at those times and intersected field differences. |
| [JAX vs compiled](../../output/moving_interface/backends/summary.csv), [stage and remapping traces](../../output/moving_interface/backends/trace/) | Global and hierarchical runs with JAX fluxes at $N=16,32$. The derivative checks hold gas, geometry and timestep fixed at each compiled stage. |
| [Split directions](../../output/moving_interface/figures/split.pdf) at [$N=16$](../../output/moving_interface/axis/summary_16.csv), [32](../../output/moving_interface/axis/summary_32.csv), [64](../../output/moving_interface/axis/summary_64.csv) and [128](../../output/moving_interface/axis/summary_128.csv) | Original vertex covariance, uniform polygon area and uniform perimeter. Differences compare backends using the same split rule and clock. |
| [Matched remapping at 32](../../output/moving_interface/axis/controls_32.csv), [64](../../output/moving_interface/axis/controls_64.csv) and [128](../../output/moving_interface/axis/controls_128.csv) | Both clocks use compiled fluxes. For each rule, repeat the global run at the physical remap times of the hierarchy. |
| [Prescribed schedules](../../output/moving_interface/axis/schedule/), [replay at regular times](../../output/moving_interface/axis/actions/summary_0.csv), [shifted replay](../../output/moving_interface/axis/actions/summary_0.5.csv), [figure](../../output/moving_interface/figures/replay.pdf) | Both clocks step to independently prescribed event times. Then hold the removed IDs and inserted coordinates fixed, once in each direction. |
| [Thermal and rotational balance](../../output/moving_interface/rotation/), [reflecting wall](../../output/moving_interface/rotation/reflecting/), [flagged cells](../../output/moving_interface/rotation/trace/locations.csv) | A Gaussian rotating equilibrium at one inverse vertical frequency. The control changes only the physical boundary flux. |
| [Contact with an abrupt wall](../../output/moving_interface/rim/raw/), [contact with eased mesh motion](../../output/moving_interface/rz/) | The abrupt-wall calculation has large local errors at $N=32$. Those measurements are retained. |
| [Magnetic controls](../../output/moving_interface/ct/) | Single-clock torsional wave and magnetic blast. For the blast, `error` measures unwanted toroidal components. |
| [Warmed timings](../../output/moving_interface/timing/summary.csv), [raw trials](../../output/moving_interface/timing/times.csv) | Sequential, alternating global and hierarchical pairs. Trial zero is omitted from the median. The other timing columns in the suite are shared-machine elapsed times. |
| [Regression log](../../output/moving_interface/logs/regression.log), [selected tests](../../output/moving_interface/selected.txt), [array checks](../../output/moving_interface/logs/verify.log) | The selected 1D and 2D regressions and independent checks of the saved data. |

`current` uses the moving scheduler and tapered PLM. `classic` uses the moving scheduler and original PLM. `fixed` and `fixed_tapered` use the [saved pinned scheduler](baseline/pinned.py) with today's geometry kernels and the indicated limiter. `archive` denotes the [prior saved results](../../output/standard_compare/rz/). In the overlap table `pinned` compares the two historical arrays. For the standard runs `five` and `two` are caps. The `grouped` column measures the fraction of physical time advanced with more than one short step. The `clocks` array in each snapshot counts accepted intervals by number of substeps. `updates` counts active cells in the accepted gas updates. Ghost prediction, geometry, rejected work and remapping all contribute to wall time.

For blasts the raw `error` samples the radial solution at centroids. The primary metric `L1_8192` integrates the reference over each actual Voronoi ring. For the tube, the primary metric averages the absolute error in ring-averaged analytic density over $R<1$, $0\le z<3.5$. The pulse uses the absolute density perturbation as its denominator. The contact uses the excess mass of the dense sphere. The uniform test reports the maximum absolute primitive error. The comparisons within one case use the same size, initial sites, random seed and gas integrals. Errors normalized by different denominators should be interpreted separately.

## Check the saved run

Run from the project root. The test machine was an Apple M4 Max, arm64 macOS 26.6.2, Python 3.12.13. All measurements used CPU float64. [Pinned package versions](../../output/moving_interface/environment.txt) and [checksums](../../output/moving_interface/sources.sha256) identify the software used here. The checksum manifest refers to the original source paths and versions before the package reorganization. Use the project's built CPU extensions. Rebuild after changing C++ sources.

```sh
export PYTHONPATH="$PWD" JAX_PLATFORMS=cpu MPLBACKEND=Agg
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
D=output/moving_interface
S=studies/moving_interface
P=.venv/bin/python
"$P" setup.py build_ext --inplace
"$P" "$S/verify.py"
```

The [suite selector](check.sh) excludes 3D and unrelated driving, wind and superbubble tests. Running it refreshes the two text lists. The new controls do not launch a production cooling flow. In the hydro driver, `global` and `five` use compiled fluxes. Their JAX counterparts are `jax` and `jax-five`.

```sh
/bin/bash "$S/check.sh"
"$P" -m movingmesh.benchmarks.validate_fast_rz blast 64 --modes global five jax jax-five --output "$D/example"
```

## Repeat the measurements

The commands below replace the corresponding results in `output/moving_interface/`. Use a copy to preserve the original run. The [previous experiment](../standard_compare/README.md) supplies the two original radial reference snapshots, the archived pinned and global arrays, [ring intersections](../standard_compare/overlap.py) and [exact shell integration](../standard_compare/shells.py). The [source backup](../../output/moving_interface/baseline/before.tgz) contains the original scheduler and validation drivers. The old campaign's reproduction commands refer to that earlier code.

```sh
for problem in blast adaptive; do
  "$P" -m movingmesh.benchmarks.validate_fast_rz "$problem" 16 32 64 128 --modes global five two
  "$P" -m movingmesh.benchmarks.validate_fast_rz "$problem" 256 --modes global five
  "$P" -m movingmesh.benchmarks.validate_fast_rz "$problem" 16 32 64 128 --modes global five --classic-plm
done
for problem in uniform pulse sod contact; do
  "$P" -m movingmesh.benchmarks.validate_fast_rz "$problem" 16 32 64 128 --modes global five
done
for problem in torsion magblast; do
  "$P" -m movingmesh.benchmarks.validate_fast_rz "$problem" 16 32 --modes ref jax --output "$D/ct"
done
"$P" "$S/fixed_control.py" 32 64 128
"$P" "$S/fixed_control.py" --case adaptive 64 128
"$P" "$S/forced.py" blast 16 32 64
"$P" "$S/forced.py" sod 16 32 64
"$P" "$S/free_stream.py"
"$P" "$S/moving_order.py" --reference 2048
"$P" "$S/moving_order.py" --taper 0 --reference 4096 --output "$D/order_classic.csv"
"$P" "$S/sensitivity.py"
"$P" "$S/coupled_order.py"
for method in linear midpoint history; do
  "$P" "$S/drift.py" "$method" 16 32 64
done
"$P" "$S/drift_summary.py"
"$P" -m movingmesh.benchmarks.replay_rz_blast 16 32 64
"$P" "$S/wall_control.py"
"$P" "$S/adapt_times.py" 64 128 256
"$P" "$S/rotation.py" 16 32 64 128
"$P" "$S/rotation.py" --reflecting 16 32 64 128
"$P" "$S/flag_locations.py"
"$P" "$S/radial_reference.py"
"$P" "$S/compare.py"
"$P" "$S/compare.py" --overlap
"$P" "$S/backends.py"
"$P" "$S/backend_trace.py"
"$P" "$S/split_axis.py" 16 32 64 128
"$P" "$S/axis_control.py" 32 64 128
"$P" "$S/axis_schedule.py" 0 32 64 128
"$P" "$S/axis_schedule.py" 0.5 32 64 128
"$P" "$S/axis_replay.py" 0 0.5
"$P" "$S/figures.py"
"$P" "$S/motion.py"
"$P" "$S/timing.py"
"$P" "$S/drift_timing.py"
"$P" "$S/verify.py"
```

Run each [main timing](timing.py) and [drift timing](drift_timing.py) script by itself. They check the initial and final arrays, steps per interval and boundary transfers against the corresponding runs. The [movie](motion.py) requires FFmpeg with libx264. At each of 169 common physical times it evaluates the piecewise-linear paths of the accepted solver substeps and reconstructs all Voronoi polygons. It confirms the initial and final sites against the saved states. It repeats the last frame for one second. All figures and the movie use the project's local `dbfplot` setup.

The [backend trace](backend_trace.py) replays the $N=32$ adaptive blast, including a mixed calculation with JAX only on the first synchronization interval. The maximum nearest-site separation compares unordered sets in both directions. The [split controls](split_axis.py) use `one55` for an area-based direction only in parent 208 on the 55th step and `area55` for every parent splitting on that sweep. Both interventions are diagnostic. The parent ID comes from the first large jump in the trace. The original vertex rule is unchanged in the production code.

The `experiments` folder preserves development probes, including discarded geometry and limiter variants. Some probes depend on interim versions of the solver. They do not supply the headline measurements. The diagnostic [predictor comparison](experiments/positive.py) can be rerun after the rotating controls. The original lower-level trial did not invoke the driver's transaction retry. All reported reflecting controls use that retry.
