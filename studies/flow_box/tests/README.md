# Short controls for the rotating flow

Production data live in `output/flow_box/`. The directories listed below are relative to `output/flow_box/tests/`. This study contains short runs of the same solver. The test names below matter because some of the pilot snapshots predate the `ic` and `thermal_weight` metadata. Use the main driver to reproduce the selected physical models. Use the archived scripts here to reproduce exploratory variants, including their original arithmetic. A common set of shell radii and a fixed time window are used in [flow_waves.py](../../../movingmesh/analysis/flow_waves.py).

## Launch tests

The rotating hot-flow tests use $R_{\rm sonic}=0.1$, and end at $2.5t_{\rm circ}$ unless stated otherwise. $N$ sets the mass scale and $C$ caps the target number per unit $\ln r$ in the initial halo.

| Directory | $N$ | $C$ | Start and refinement |
|---|---:|---:|---|
| `coarse` | 32 | 384 | Original. Also contains a cold-flow control. |
| `baseline` | 64 | 768 | Original |
| `finer_halo` | 64 | 1536 | Original with only the halo cap changed |
| `smooth32`, `smooth` | 32, 64 | $12N$ | Smooth rotation and speed taper alone |
| `slow32`, `slow` | 32, 64 | $12N$ | Coupled hot-flow expansion, adopted as `--ic rotating` |
| `mass15`, `mass3` | 32 | 384 | Original with $\beta=1/16,1/4$ |
| `thermal` | 32 | 384 | Original with $\beta=1$ in the inner region |
| `compact`, `sharp` | 32 | 384 | Eighth-power and piecewise continuations of the hot expansion |
| `adiabatic`, `adiabatic_half` | 32 | 384 | Trial interior enthalpy corrections |
| `spin_0`, `spin_0.5`, `spin_0.75`, `spin_1` | 64 | 768 | Only $v_\phi$ changed. All stop at $0.30t_{\rm circ}$, before a central collapse can obscure the initial acceleration. |

The two reference launch controls in `prototypes/hot_starts.py` were identified by their numerical names during exploration. `slow32` is the same profile as `slow` at lower resolution. `smooth32` is the lower-resolution taper control.

`nospin` and `cusped` are **incomplete** experiments. The first removes spin and then undergoes a central collapse. The second is a deliberately concentrated density cusp. Both exhausted the available nearby thermal energy during the positivity correction even after step subdivision. No temperature floor was introduced. They are excluded from late rates and all matched pulse integrals. `prototypes/debug_nospin.log` and `prototypes/nospin-failure.npz` record the failed no-spin step. The four finite-duration spin controls above all completed.

For $R_{\rm sonic}=10$, `pressure_gate` used the initial pressure switch with $b=1$ and no change to the trajectories of the cold stream. `cold_taper` used the smaller impact scale, `cold_orbits` added bending from the cutoff, and `cold_extended` extended that pressureless approximation into the heated inflow as far as the sonic point. `cold_orbits` supplied the cold branch adopted for production. The tabulated density, pressure and velocities agree with the production prescription to roundoff. The short cold trials used $N=32,C=384$.

## Reproduction

Run from the project root. Use a separate copy of the output tree for new experiments because the pilot scripts reuse directory names. The original `prototypes/` directory and the trial data are local archives. The three historical prototype commands below require that archive. Its scripts import `rotating_flow` by its former name, so the subshell adds only the driver directory to the search path for those commands.

```sh
export PYTHONPATH=. MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
tests=output/flow_box/tests
.venv/bin/python -m movingmesh.problems.rotating_flow --sonic 0.1 --resolution 64 --shell-cap 768 --frames --end 15.707963267948966 --output "$tests/baseline"
.venv/bin/python studies/flow_box/tests/spin_control.py
.venv/bin/python studies/flow_box/tests/layer_trials.py
# Historical controls from the local archive
(
    export PYTHONPATH="$PWD/movingmesh/problems:$PWD"
    .venv/bin/python "$tests/prototypes/hot_starts.py" smooth 64 2.5
    .venv/bin/python "$tests/prototypes/hot_starts.py" slow 64 2.5
    .venv/bin/python "$tests/prototypes/cold_starts.py" cold_orbits
)
.venv/bin/python -m movingmesh.analysis.flow_waves --controls
```

The `layer_trials.py` pilot also tries two experimental refinement scores. `exposed` uses $\beta=1/4$ and adds the face-area-weighted positive neighbor temperature jump to the local temperature used for refinement. `capped` clips $T/T_{\rm cut}$ to $[1,\sqrt{T_{\rm vir}/T_{\rm cut}}]$ before computing the local thermal score. These two special pilot names identify their scoring rules. The stored scalar weight by itself does not specify these rules. The production replayer and its mass/thermal score audit apply to the unmodified linear blends only.

## Close generators in the additional resolution study

The first attempt at the $N=64$, $C=768$ coupled mass case stopped at $t=5.80222t_0$ during a mesh rebuild. The partial run is in `mass64_geom_failed` and is excluded. Near $R=0.1044$, two generators were $8.0\times10^{-9}$ apart with meridional cell widths $0.0125$ and $0.0086$. Their relative motion kept reducing the separation. The shared face speed exceeded $2\times10^4 v_c$. Even halving the timestep produced an inconsistent tessellation.

A safeguard for the spherical $R$–$z$ grid acts when the separation is less than $0.005$ times the smaller meridional width. For an isolated interior pair it gives both generators their mean drift and opposite normal speeds of $0.1$ times the smaller signal speed. This stops the singular rotation of a finite-length face as the generators coalesce. A site on the outer surface remains fixed. Only the mesh velocity changes. The solver retains the original Riemann states and all geometry and conservation checks.

`prototypes/near_pair/repro_step.npz` holds the accepted state immediately before failure. `repro_geom.npz` contains the failed proposed mesh. `after.log` records the replay through 141 more steps. A small independent test in `tests/test_rotating_flow.py` verifies separation, face speed, boundary motion and the gas velocities. To reproduce the exact replay, run

```sh
PYTHONPATH="$PWD/movingmesh/problems:$PWD" .venv/bin/python output/flow_box/tests/prototypes/near_pair/verify.py
```

The extra three $N=64$ runs in `output/flow_box/` start again at zero and use this safeguard. `prototypes/near_pair/production.py` wraps the usual driver and counts the affected steps. The ten primary runs were already advancing when this was added. The archived failed run, the matched restarts and the counted reruns are kept separate.

## Outer mesh control

`outer_control.py` starts the original fast-inflow ($R_{\rm sonic}=10$) mass calculation from its $3t_{\rm circ}$ checkpoint. It caps the split score at two for cell centers at $r>85$. This prevents splits there, leaving low-score cells eligible to merge. The mesh motion, hydro step, source terms and characteristic boundary condition are unchanged. This is a diagnostic through $7t_{\rm circ}$ only. The first three orbits of the stored histories and the checkpoint arrays must match the original before measuring the signal at $r=80$.

```sh
PYTHONPATH=. .venv/bin/python studies/flow_box/tests/outer_control.py --run
```

Omit `--run` to regenerate the measurements from the stored control. The two columns in the upper row follow the cells just inside the row of generators touching the outer surface. The lower row compares the inward acoustic amplitude and the actual flux through the outer boundary. The plotted time series and the mesh measurements are in `output/flow_box/diagnostics/outer_control_series.csv` and `output/flow_box/diagnostics/outer_mesh.csv`.

