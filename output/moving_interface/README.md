# Reproducing the moving-interface tests

[Method, measurements and limitations](../../MOVING_INTERFACE.md) · [Movie](figures/interface.mp4) · [Mesh](figures/interface.pdf) · [Convergence](figures/convergence.pdf) · [Time order](figures/order.pdf) · [Controls](figures/controls.pdf)

## Results

| File | Interpretation |
|---|---|
| [Main table](results.csv) | 60 current hydro runs, original-limiter runs, reruns of the saved pinned scheduler and historical comparisons. Use `error_primary` for the error against a reference. |
| [Physical field differences](overlap.csv) | Volume-integrated differences on the intersections of actual final rings. Each denominator is the corresponding global norm. |
| [Comparison to three radial references](radial/summary.csv) | Integrals against 4,096, 8,192 and 16,384 moving spherical shells and signed radial momentum errors. |
| [Time order](order.csv), [original limiter](order_classic.csv), [width sweep](sensitivity/summary.csv) | Same shearing paths, two clocks, separate RK4 references and sensitivity to halving the reference step. |
| [Coupled order](coupled_order.csv), [figure](figures/coupled.pdf) | The velocities follow the evolving gas. The 2,048-step RK4 reference integrates positions and conserved quantities together. |
| [Drift trials](drift/summary.csv), [field differences](drift/overlap.csv), [extra cost](drift/medians.csv) | 90 adiabatic tests with an extra CFL check and three trajectory rules. The timing controls compare methods inside this experiment only. |
| [Free-stream test](free_stream.csv) | Removing the radial and axial area corrections at fixed motion. The column `peak` includes all synchronization times. |
| [Forced shock crossing](forced/), [projected controls](controls.csv), [replay](replay/) | Actual jump and shock pair counts, CFL tests, physical projection and full-domain trajectory replay. |
| [Cadence controls](cadence/) | Exact physical times of the hierarchy's adaptations, global runs at those times and intersected field differences. |
| [JAX vs compiled](backends/summary.csv), [stage and remapping traces](backends/trace/) | Global and hierarchical runs with JAX fluxes at $N=16,32$. The derivative checks hold gas, geometry and timestep fixed at each compiled stage. |
| [Split directions](figures/split.pdf) at [$N=16$](axis/summary_16.csv), [32](axis/summary_32.csv), [64](axis/summary_64.csv) and [128](axis/summary_128.csv) | Original vertex covariance, uniform polygon area and uniform perimeter. Differences compare backends using the same split rule and clock. |
| [Matched remapping at 32](axis/controls_32.csv), [64](axis/controls_64.csv) and [128](axis/controls_128.csv) | Both clocks use compiled fluxes. For each rule, repeat the global run at the physical remap times of the hierarchy. |
| [Prescribed schedules](axis/schedule/), [replay at regular times](axis/actions/summary_0.csv), [shifted replay](axis/actions/summary_0.5.csv), [figure](figures/replay.pdf) | Both clocks step to independently prescribed event times. Then hold the removed IDs and inserted coordinates fixed, once in each direction. |
| [Thermal and rotational balance](rotation/), [reflecting wall](rotation/reflecting/), [flagged cells](rotation/trace/locations.csv) | A Gaussian rotating equilibrium at one inverse vertical frequency. The control changes only the physical boundary flux. |
| [Contact with an abrupt wall](rim/raw/), [contact with eased mesh motion](rz/) | The abrupt-wall calculation has large local errors at $N=32$. Those measurements are retained. |
| [Magnetic controls](ct/) | Single-clock torsional wave and magnetic blast. For the blast, `error` measures unwanted toroidal components. |
| [Warmed timings](timing/summary.csv), [raw trials](timing/times.csv) | Sequential, alternating global and hierarchical pairs. Trial zero is omitted from the median. The other timing columns in the suite are shared-machine elapsed times. |
| [Regression log](logs/regression.log), [selected tests](selected.txt), [array checks](logs/verify.log) | The selected 1D and 2D regressions and independent checks of the saved data. |

`current` uses the moving scheduler and tapered PLM. `classic` uses the moving scheduler and original PLM. `fixed` and `fixed_tapered` use the [saved pinned scheduler](baseline/pinned.py) with today's geometry kernels and the indicated limiter. `archive` denotes the [prior saved results](../standard_compare/rz/). In the overlap table `pinned` compares the two historical arrays. For the standard runs `five` and `two` are caps. The `grouped` column measures the fraction of physical time advanced with more than one short step. The `clocks` array in each snapshot counts accepted intervals by number of substeps. `updates` counts active cells in the accepted gas updates. Ghost prediction, geometry, rejected work and remapping all contribute to wall time.

For blasts the raw `error` samples the radial solution at centroids. The primary metric `L1_8192` integrates the reference over each actual Voronoi ring. For the tube, the primary metric averages the absolute error in ring-averaged analytic density over $R<1$, $0\le z<3.5$. The pulse uses the absolute density perturbation as its denominator. The contact uses the excess mass of the dense sphere. The uniform test reports the maximum absolute primitive error. The comparisons within one case use the same size, initial sites, random seed and gas integrals. Errors normalized by different denominators should be interpreted separately.

## Check the saved run

Run from the project root. The test machine was an Apple M4 Max, arm64 macOS 26.6.2, Python 3.12.13. All measurements used CPU float64. [Pinned package versions](environment.txt) and [checksums](sources.sha256) identify the software used here. Use the project's built CPU extensions. Rebuild after changing C++ sources.

```sh
export PYTHONPATH="$PWD" JAX_PLATFORMS=cpu MPLBACKEND=Agg
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
D=output/moving_interface
P=.venv/bin/python
"$P" setup.py build_ext --inplace
shasum -a 256 -c "$D/sources.sha256"
"$P" "$D/verify.py"
```

The [suite selector](check.sh) excludes 3D and unrelated driving, wind and superbubble tests. Running it refreshes the two text lists. The new controls do not launch a production cooling flow. In the hydro driver, `global` and `five` use compiled fluxes. Their JAX counterparts are `jax` and `jax-five`.

```sh
/bin/bash "$D/check.sh"
"$P" validate_fast_rz.py blast 64 --modes global five jax jax-five --output "$D/example"
```

## Repeat the measurements

The commands below replace the corresponding results inside this directory. Use a copy to preserve the original run. The [previous experiment](../standard_compare/README.md) supplies the two original radial reference snapshots, the archived pinned and global arrays, [ring intersections](../standard_compare/overlap.py) and [exact shell integration](../standard_compare/shells.py). The [source backup](baseline/before.tgz) contains the original scheduler and validation drivers. The old campaign's reproduction commands refer to that earlier code.

```sh
for problem in blast adaptive; do
  "$P" validate_fast_rz.py "$problem" 16 32 64 128 --modes global five two
  "$P" validate_fast_rz.py "$problem" 256 --modes global five
  "$P" validate_fast_rz.py "$problem" 16 32 64 128 --modes global five --classic-plm
done
for problem in uniform pulse sod contact; do
  "$P" validate_fast_rz.py "$problem" 16 32 64 128 --modes global five
done
for problem in torsion magblast; do
  "$P" validate_fast_rz.py "$problem" 16 32 --modes ref jax --output "$D/ct"
done
"$P" "$D/fixed_control.py" 32 64 128
"$P" "$D/fixed_control.py" --case adaptive 64 128
"$P" "$D/forced.py" blast 16 32 64
"$P" "$D/forced.py" sod 16 32 64
"$P" "$D/free_stream.py"
"$P" "$D/moving_order.py" --reference 2048
"$P" "$D/moving_order.py" --taper 0 --reference 4096 --output "$D/order_classic.csv"
"$P" "$D/sensitivity.py"
"$P" "$D/coupled_order.py"
for method in linear midpoint history; do
  "$P" "$D/drift.py" "$method" 16 32 64
done
"$P" "$D/drift_summary.py"
"$P" replay_rz_blast.py 16 32 64
"$P" "$D/wall_control.py"
"$P" "$D/adapt_times.py" 64 128 256
"$P" "$D/rotation.py" 16 32 64 128
"$P" "$D/rotation.py" --reflecting 16 32 64 128
"$P" "$D/flag_locations.py"
"$P" "$D/radial_reference.py"
"$P" "$D/compare.py"
"$P" "$D/compare.py" --overlap
"$P" "$D/backends.py"
"$P" "$D/backend_trace.py"
"$P" "$D/split_axis.py" 16 32 64 128
"$P" "$D/axis_control.py" 32 64 128
"$P" "$D/axis_schedule.py" 0 32 64 128
"$P" "$D/axis_schedule.py" 0.5 32 64 128
"$P" "$D/axis_replay.py" 0 0.5
"$P" "$D/figures.py"
"$P" "$D/motion.py"
"$P" "$D/timing.py"
"$P" "$D/drift_timing.py"
"$P" "$D/verify.py"
```

Run each [main timing](timing.py) and [drift timing](drift_timing.py) script by itself. They check the initial and final arrays, steps per interval and boundary transfers against the corresponding runs. The [movie](motion.py) requires FFmpeg with libx264. At each of 169 common physical times it evaluates the piecewise-linear paths of the accepted solver substeps and reconstructs all Voronoi polygons. It confirms the initial and final sites against the saved states. It repeats the last frame for one second. All figures and the movie use the project's local `dbfplot` setup.

The [backend trace](backend_trace.py) replays the $N=32$ adaptive blast, including a mixed calculation with JAX only on the first synchronization interval. The maximum nearest-site separation compares unordered sets in both directions. The [split controls](split_axis.py) use `one55` for an area-based direction only in parent 208 on the 55th step and `area55` for every parent splitting on that sweep. Both interventions are diagnostic. The parent ID comes from the first large jump in the trace. The original vertex rule is unchanged in the production code.

The `experiments` folder preserves development probes, including discarded geometry and limiter variants. Some probes depend on interim versions of the solver. They do not supply the headline measurements. The diagnostic [predictor comparison](experiments/positive.py) can be rerun after the rotating controls. The original lower-level trial did not invoke the driver's transaction retry. All reported reflecting controls use that retry.
