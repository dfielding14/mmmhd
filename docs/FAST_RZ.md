# Faster rotating cooling flows

**Historical version.** The runs below used the original limiter and a stationary band between clocks. The accelerated solver now uses [a moving interface and a continuous treatment of small faces](MOVING_INTERFACE.md). The timings, disk comparisons and restart expectations below describe the earlier version.

This implementation targets the subsonic, rotating, axisymmetric hydro calculation in a spherical volume. It keeps the original double precision, PLM reconstruction, HLLC fluxes with local HLLE recovery, Heun RK2, external potential, cooling law, sink, live reservoir and refinement score. The default driver still uses the reference solver. The acceleration is opt-in and specific to this geometry. The periodic, spherical 1D and CT MHD drivers are unchanged.

## Run

A C++17 compiler and pybind11 build four small CPU extensions. The standard editable install builds the extensions when a compiler is available. To rebuild them in the existing environment, run the following from the project root.

```sh
uv pip install --python .venv/bin/python 'setuptools>=68' 'pybind11>=2.13'
.venv/bin/python setup.py build_ext --inplace -j 4
.venv/bin/python -c 'from movingmesh import _voronoi, _remap, _gcl, _rz_flux'
```

This example starts from the first-order hot initial conditions, with the mild blend, and evolves through one box dynamical time rounded up to 16 circular orbits.

```sh
.venv/bin/python -m movingmesh.problems.rotating_flow --sonic 0.1 --ic rotating \
    --resolution 128 --shell-cap 1536 --thermal-weight 0.0625 \
    --solver fast --subcycles 5 --end 100.53096491487338 \
    --output output/fast_example --frames
```

Use `--thermal-weight 0` for mass targeting. For a much shorter check use `--end 0.5`. Use a different output tree for each run. The cadence of `--frames` is 128 snapshots per orbit, so omit it for a lightweight timing run.

| Solver | Voronoi geometry and remap | Volume correction | Hydro fluxes |
|---|---|---|---|
| `reference` | Qhull and Shapely | Direct sparse solve | JAX |
| `fast-jax` | Compiled, incremental | Compiled with a direct fallback | JAX |
| `fast` | Compiled, incremental | Compiled with a direct fallback | C++ |

Both accelerated solvers use the same local CFL calculation. Choose `--subcycles 1` for a global step, or 2 through 5 for an upper bound on inner steps per halo step. Five is the interval between split/merge passes in the original driver. All coordinates, hydrodynamic variables and geometric corrections remain in FP64. These timings use the Mac CPU.

## Geometry and remap

[The Voronoi update](../movingmesh/_voronoi.cpp) starts from each cell's previous neighbors and intersects their new bisecting half-planes. A spatial tree bounds the remaining sites. Its leaves are refitted on motion and its ordering is rebuilt after membership changes. The search admits newly adjacent sites, so topology can change at either RK stage. The solver also clips each polygon to the axis and spherical boundary and identifies shared corners and edges. If the two sides disagree numerically it warns and tries the independent Qhull construction. Highly degenerate single-ring layouts can require that path.

The full set of moving cells still needs new volumes, centroids and normals. The saved neighbor graph accelerates this work. The [split/merge transfer](../movingmesh/local_remap.py) is more local. A retained cell can change only if it used to touch a removed site or now touches an inserted site. Two distinct retained sites share the same bisector before and after an edit, so neither can gain material from the other. The overlap calculation therefore needs just the edited cells, their affected neighbors and the additional one-ring PLM stencils. All other conserved integrals are copied unchanged.

The [intersection kernel](../movingmesh/_remap.cpp) clips convex polygons and integrates $2\pi R$, $2\pi R^2$ and $2\pi Rz$ over each overlap. Coverage is checked on both meshes, and donor fractions are normalized before applying limited slopes. The azimuthal variable is $L_z$. Transporting mass $m$ from centroid $a$ to $b$ adds $m(\Phi_a-\Phi_b)$ to its gas energy. The existing local heat exchange and edit deferral still protect cold rotating gas.

A separate regression exposed a corner case in the Shapely reference calculation. A collection containing a polygon and a dangling line used to be integrated as a single closed ring. The reference now integrates polygon components separately and ignores zero-area fragments. On 30 randomized comparisons, the maximum absolute discrepancy fell from $2.06\times10^{-4}$ to $1.48\times10^{-13}$. Ordinary single polygons gave identical results before and after the fix.

Fresh reference runs record `remap_version=2`. Reference restarts from older archives retain their original intersection convention and emit a warning, so existing trajectories can still be replayed exactly. Switching to either fast solver always uses the new polygon kernel. In the [archive check](../output/fast_rz/archive_audit.log) both half-orbit replays matched, and a restart from the pre-change driver reproduced all arrays in 78 files and every non-timing column in 74 history rows.

The long tests exercised the fallback. In [three targeted replay windows](../output/fast_rz/geom_review/replay.log) the two independently clipped cells put a tiny diagonal on opposite sides of the short-edge tolerance. Eight of 3,822 constructions in those windows used Qhull. This fraction applies to the selected windows only. The [measured diagonals](../output/fast_rz/geom_review/measurements.csv) were at $R=50.9$, $56.7$ and $92.9$, with lengths below $8.2\times10^{-13}$ of the local cell width. Forcing either connectivity changed any volume by at most $5.8\times10^{-13}$ relative. The Qhull construction also collapsed a few other short edges. Its largest volume difference from the keep-edge construction was $6.57\times10^{-11}$ relative. All 80 replayed frames agreed exactly.

Tiny faces can still affect slope limiting through the neighbor list. In [separate one-interval checks](../studies/fast_rz/geom_review/README.md), keeping or omitting the disputed edge changed the final primitive variables by at most $8.61\times10^{-15}$, with velocities measured in local sound speeds and density and pressure measured relatively. The largest difference with Qhull was $1.67\times10^{-11}$. All branches made the same number of splits and merges.

## Geometric conservation

Let $B$ be the signed cell-face incidence matrix of the concatenated old and new face lists, and $A$ the diagonal matrix of their physical face areas. Both RK stages contribute to the swept volume. The constraint on the normal speeds $s$ is

$$
\frac{\Delta t}{2} B A s=V^{n+1}-V^n.
$$

The reference projection chooses the closest speeds to the instantaneous Voronoi values $s_0$ in the area-weighted norm. The correction is $B^T\psi$, with $BAB^T\psi=2\Delta V/\Delta t-BAs_0$. Each connected component has one arbitrary additive constant.

[The compiled projection](../movingmesh/_gcl.cpp) uses conjugate gradients with a symmetric Gauss-Seidel preconditioner. It distributes each remaining volume defect across a set of later neighbors in proportion to their face areas, ending at a large cell in each component. This final transfer closes the volume constraint to roundoff. It can add a small circulation to the minimum-norm correction. The solver bounds its area norm and peak, checks the actual swept volume of every active cell and falls back to a [direct solve](../movingmesh/gcl.py) when a check fails. It never corrects through a physical boundary or a stationary timestep interface.

Across [417 saved-state projections](../output/fast_rz/gcl_probe_all.csv) on the full mesh and on inner and outer masks, the maximum fractional volume defect was $5.97\times10^{-17}$. The largest difference from the direct correction was 0.87% in area norm, and the largest individual speed difference was $2.50\times10^{-4}$ times the smaller adjacent sound speed. No probe needed the direct fallback. The [isolated full-mesh timings](../output/fast_rz/gcl_probe.csv) had a median speedup of $9.0\times$ over the sparse projection.

## Two timestep levels

At synchronization, [the scheduler](../movingmesh/multirate.py) obtains one limit $\tau_i$ per cell from signal speeds relative to moving faces, mesh strain, rotation and acceleration. For at most $k$ fine steps, it marks the entire sink region $r<2$ and cells with $\tau_i<k\min_j\tau_j$, then adds their face neighbors. This allows the fast region to expand during startup. If it reaches the reservoir or the whole mesh is needed to support the stencils, the solver uses a global step.

1. Hold both owners of every cut face and two more neighbor rings fixed in space. Gas still crosses these faces. Recompute the CFL limits for that motion. The coarse interval is capped by the halo limit, $k$ times the fine limit, the history cadence and the requested end time.
2. Crop the fine mesh with two ghost rings and a third ring to close their polygons. Check that the needed volumes, centroids, cut neighbors and oriented edge coordinates match the full mesh. A stationary Euler prediction including cooling supplies the two ghost rings. Interpolate those states linearly in time for fine-stage reconstruction. This prediction contributes no physical sources or sink removal.
3. Recompute the fine CFL limit before each step. Integrate each crossing face on the fine side, storing its equal and opposite transfer to the coarse owner. Accumulate mass, both meridional momenta, angular momentum and **total** energy. In particular the energy flux includes $\Phi_f F_m$ at the common face.
4. Advance the halo once over the actual elapsed fine time $H$. Omit those crossing faces from its Riemann solves and use the accumulated transfer divided by $H$ in both Heun stages. Convert back to gas energy using the receiving centroid's potential. The two RK weights sum to one, so the transfer enters exactly once. Join the meshes and verify every independent fine cell.
5. Accept the whole interval together. A failed interface or physical-state check discards all tentative sources, sink bins, fluxes and counters, retries one ordinary global step, and can then halve that step. Split/merge operations and checkpoints happen only at synchronization.

The interface is a band of temporarily stationary **generators**. Its position and membership can change at the next synchronization. This changes the mesh trajectory. CFL limits are evaluated individually, but there are two clocks and a maximum ratio of five. The scheme makes no claim of arbitrary individual timesteps or asynchronous CT.

## Verification

- [Temporal convergence](../tests/test_multirate_order.py) uses a fixed irregular mesh, rotation, gravity, cooling and mass transfer across a four-to-one interface. It compares to full-domain RK4 with unsplit cooling. Halving both steps reduced the global error by factors 4.26 and 3.95. The corresponding ratios were 3.65 and 4.02 on the fine interface and 5.27 and 4.68 on the coarse interface. This isolates temporal order with a fixed partition.
- [Moving-mesh tests](../tests/test_multirate.py) preserve uniform gas both at rest and flowing across the cut. They test accepted source budgets, a deliberately rejected join, end-time clipping, heat donor isolation and an exact restart. [A separate comparison](../output/fast_rz/seam_review/probe.log) recomputed every cropped fine stage on the full moving mesh of three saved states. All fine derivatives agreed bit for bit despite face changes.
- In a [prescribed-motion test](../studies/fast_rz/global_order.py), halving the steps gave error ratios from 3.90 to 4.09 at the interface. The global ratios decreased to 2.20 and 1.85 on the two finest halvings. Most of the error came from the outermost cells and was [shared by the global integrator](../output/fast_rz/global_order.log). In cells 517 and 433 a small sign change in one extrapolated pressure increment switched the [Barth–Jespersen slope multiplier](../output/fast_rz/limiter_probe.log) abruptly between zero and one. A [control](../output/fast_rz/rim_control.log) holding the reservoir cells to the existing first-order spatial reconstruction gave global temporal ratios of 3.97 to 4.23. The production comparison retains the original limiter. Temporal order on a smooth stencil does not guarantee second-order convergence through limiter switches or remeshing events.
- The [phase replay](../movingmesh/analysis/flow_phase_budget.py) integrates actual accepted source halves and excludes ghost predictions. The immediate remap comparison evaluates both copies with the same first accepted fine half-step. This controlled probe is separate from the physical cooling totals.
- The [initial site layout](../output/fast_rz/initial_check.log) is identical to the reference. Near symmetry, Qhull can coalesce very short diagonals that the clipped construction resolves. Initial gas integrals are computed from the same analytic field on each solver's own volumes and centroids. Across both resolutions the largest normalized $L_1$ difference of any initial conserved component was $7.1\times10^{-12}$. Total mass, angular momentum and energy agreed within $4.5\times10^{-16}$ relative. The performance trials below start from exactly the same stored sites and conserved arrays.

```sh
.venv/bin/python -m pytest -q tests/test_incremental.py tests/test_local_remap.py \
    tests/test_fast_gcl.py tests/test_rz_flux.py tests/test_multirate*.py \
    tests/test_fast_replay.py tests/test_adapt.py
```

## Matched timings

[The benchmark](../movingmesh/benchmarks/benchmark_fast_rz.py) starts each mode at the same refinement phase. It warms up the kernels, then advances the same physical interval of $t_{\rm circ}/16$ three times per mode, reversing alternate sweeps. It includes timestep selection, rejected attempts, hydro, source terms, cumulative budgets and split/merge passes. It excludes initialization, JIT warmup, snapshots and movie I/O. The reported speedup divides the median reference time by the median time for that mode. The number of active finite-volume cell updates excludes ghost predictions and geometry work. The measured seconds include them.

```sh
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
.venv/bin/python -m movingmesh.benchmarks.benchmark_fast_rz \
    output/subsonic/returnmix/n128_cap1536/rs0.1/half_orbit_64.npz \
    output/subsonic/heat_only/n256_cap3072/rs0.1/half_orbit_24.npz
.venv/bin/python -m movingmesh.analysis.compare_fast_rz --timings output/fast_rz/timings.csv
```

[Timing plot](../output/fast_rz/diagnostics/speed.pdf) · [Medians and ranges](../output/fast_rz/diagnostics/speed.csv) · [Every measurement](../output/fast_rz/timings.csv)

The checkpoints are the $N=128$ mild blend at orbit 32 and the $N=256$ mild blend at orbit 12, with $N$ defined by $m_t=\dot M_0(R_{\rm circ}/v_c)/N$ in the inner flow. They have different physical ages, so use each column for a comparison of algorithms at fixed resolution and initial state. A sweep interrupted by laptop sleep was discarded. The table uses a new, complete set of three sweeps on the M4 Max. The times are extrapolations to seconds per orbit from the matched interval.

| Method | $N=128$ s/orbit | Speedup | $N=256$ s/orbit | Speedup |
|---|---:|---:|---:|---:|
| Original JAX solver | 353.6 | 1.00 | 1054.9 | 1.00 |
| Incremental mesh and local remap, original projection | 169.1 | 2.09 | 482.9 | 2.18 |
| Also accelerated projection and CFL, JAX fluxes | 111.9 | 3.16 | 320.3 | 3.29 |
| Same, two levels | 79.0 | 4.47 | 189.6 | 5.56 |
| C++ fluxes, global step | 64.4 | 5.49 | 162.8 | 6.48 |
| C++ fluxes, two levels | 41.6 | **8.51** | 101.1 | **10.44** |

At $N=128$, the reference and hierarchy took 261 inner steps. The hierarchy needed 54 halo steps and 47.2% of the reference cell updates. At $N=256$ it took **312** inner steps versus 292 global steps, with 64 halo steps and 48.1% of the reference cell updates. Changing the generator motion changes the subsequent CFL limits. The two-level speedup over the already accelerated global C++ step was 1.55 and 1.61, respectively. The optional C++ flux kernel uses the same reconstruction and local troubled-cell logic as JAX.

For those short intervals, the C++ hierarchy changed the sink rate, mean specific angular momentum removed and integrated radiative loss by $(+0.016,+0.016,-0.322)\%$ at $N=128$ and $(+0.007,-0.017,+0.075)\%$ at $N=256$. No timing trial needed a rejected-interval retry. The largest closed-budget residual was $2.54\times10^{-11}$ in units of the mass delivered over the timed interval, with $v_c=R_{\rm circ}=1$. These are short-interval checks. Disk morphology and the initial wave require longer comparisons.

## Does the accelerated flow evolve the same way?

[Flow comparison](../output/fast_rz/diagnostics/flow_checks.pdf) · [Four-orbit means](../output/fast_rz/diagnostics/flows.csv) · [Higher-resolution restart](../output/fast_rz/diagnostics/fine_orbit.csv)

Both new $N=128$ runs started at $t=0$ with the first-order rotating halo, $R_{\rm sonic}=0.1 R_{\rm circ}$ and $R_{\rm out}=100 R_{\rm circ}$. They reached $16t_{\rm circ}=100.53R_{\rm circ}/v_c$ with no rejected intervals. The controls are the archived [mass](../output/subsonic/rotating/n128_cap1536/rs0.1) and [mild blend](../output/subsonic/mix0625/n128_cap1536/rs0.1) integrations. The blend uses $\beta=1/16$.

| Target | Original updates | Two-level updates | Fine steps | Halo steps | Elapsed with frames |
|---|---:|---:|---:|---:|---:|
| [Mass](../output/fast_rz/cpu5_mass128/n128_cap1536/rs0.1) | 234,534,169 | 104,767,487 | 45,822 | 9,354 | 6 min 31 s |
| [Blend](../output/fast_rz/cpu5_mix128/n128_cap1536/rs0.1) | 371,106,709 | 171,982,271 | 59,420 | 12,118 | 12 min 30 s |

The machine was shared during these runs. Use the matched trials above to estimate speedup. The table below averages over orbits 12–16. Rates are in units of $\dot M_0$, specific angular momentum in $R_{\rm circ}v_c$, luminosity in $\dot M_0 v_c^2$ and lengths in $R_{\rm circ}$. The net inflow at $r=2$ comes from the change in the gas mass inside the sphere plus the sink integral. The cold height is $\sqrt{\int \rho z^2\,dV/\int\rho\,dV}$ for $T<2T_{\rm cut}$, using 64 equal-area vertical cuts on each side of the disk over $0.2<R<1$, $|z|<1$, at 65 times.

| Target and solver | Sink rate | Inflow at 2 | $\langle j_\star\rangle$ | $R_{50,\star}$ | Luminosity | Cold height |
|---|---:|---:|---:|---:|---:|---:|
| Mass, original | 1.00101 | 0.99888 | 0.66629 | 0.75231 | 6.1146 | 0.07573 |
| Mass, two levels | 1.00089 | 1.00278 | 0.66601 | 0.75370 | 6.1191 | 0.07288 |
| Blend, original | 0.99968 | 0.99678 | 0.66567 | 0.77586 | 6.1228 | 0.05216 |
| Blend, two levels | 1.00218 | 1.00325 | 0.66529 | 0.77430 | 6.1365 | 0.05261 |

The largest changes in sink rate, removed specific angular momentum and radiative loss are 0.25%, 0.06% and 0.23%, respectively. The mass-targeted disk is 3.77% thinner and the blend disk is 0.86% thicker. The thinner disk with the blend survives the change of integrator. A convergence claim for the interface would require further resolution tests.

For both complete accelerated runs, the largest residual in mass, angular momentum or gas plus potential energy was $1.45\times10^{-13}$ relative to the mass delivered through the outer surface in code units. This includes the sink and radiated energy. The [phase-budget replay](../output/fast_rz/diagnostics/cpu5_mass128_phase_5.csv) repeated 1,610 inner steps from a mass-target checkpoint, matched the next checkpoint exactly and closed the cold-mass decomposition to $5.6\times10^{-15}$ in units of the nominal supply over the replay.

### Sensitivity to subcycling

The [mass](../output/fast_rz/diagnostics/start1_mass128_launch.csv) and [blend](../output/fast_rz/diagnostics/start1_mix128_launch.csv) global-step controls started from the same accelerated initial conditions and ran through $2.5t_{\rm circ}$. The wave diagnostic is $A_+=(\delta v_r+\delta p/(\rho_0 c_0))/2$ relative to the initial halo. At $r=8$ the [outgoing signal](../movingmesh/analysis/flow_waves.py) uses 256 equal-solid-angle rays and integrates

$$
E_+(8)=\frac{4\pi r^2}{\dot M_0}\int_{4}^{13}\left\langle\rho_0\max(c_0+v_{r,0},0) A_+^2\right\rangle_\Omega\,dt
$$

in code units. This linear acoustic diagnostic squares the local amplitude before averaging. The top left panel plots the signed mean amplitude. The open-system energy check above is independent of this diagnostic.

| Target | Original | C++ global | C++ two levels | Two levels vs. C++ global |
|---|---:|---:|---:|---:|
| Mass | 0.05077 | 0.05000 | 0.05232 | +4.63% |
| Blend | 0.05135 | 0.04748 | 0.05087 | +7.14% |

The two-level method changes the generator motion near the time-level boundary as well as the step sequence. Even the C++ global-step run follows a different sequence of mesh edits from the archived calculation. Agreement in the sink budget alone would miss this sensitivity.

### Branching from a settled disk

I started [one global-step](../output/fast_rz/end1_mix128/n128_cap1536/rs0.1) and [one two-level](../output/fast_rz/end5_mix128/n128_cap1536/rs0.1) C++ run from the same stored blend state at orbit 12. All fields in the two starting archives matched. The top right panel of the flow comparison shows the time RMS of the angle-averaged outgoing amplitude about its own four-orbit mean. Both lower panels show orbits 12–16. The last two groups repeat the same archived blend as a reference, alongside the accelerated run started at orbit 0 or the two branches started at orbit 12.

| $N=128$, orbits 12–16 | C++ global | C++ two levels | Change |
|---|---:|---:|---:|
| Active cell updates | 87,047,078 | 42,178,222 | −51.5% |
| Time with frames (s) | 242.2 | 159.1 | −34.3% |
| Sink rate | 0.99739 | 0.99943 | +0.20% |
| Inflow at 2 | 0.99674 | 0.99710 | +0.04% |
| Removed specific angular momentum | 0.66656 | 0.66620 | −0.05% |
| Radiative luminosity | 6.12081 | 6.12344 | +0.04% |
| Cold height | 0.05098 | 0.05448 | +6.88% |
| Cold $\int\rho v_z^2\,dV/\int p\,dV$ | 0.38188 | 0.42673 | +11.75% |

The [individual orbits](../output/fast_rz/diagnostics/disk_orbits.csv) give height differences of $+5.4,-1.4,+14.8,+10.1$ percent. The cold vertical momentum flux relative to thermal pressure increased in all four comparisons. It includes coherent infall. These four adjacent samples share the same history and cannot establish a systematic bias. The RMS of the outgoing amplitude at $r=2$ rose from 0.00879 to 0.00929. Across the sampled radii $1.5\leq r\leq4$ both profiles decrease smoothly, with relative differences up to 7.0%.

At $N=256$ I [continued the blend](../output/fast_rz/orbit_mix256/n256_cap3072/rs0.1) from the exact archived state at orbit 15 through orbit 16. This checks one orbit at higher resolution. The comparison here uses the archived global JAX run as the control, so it includes all solver changes. There were 6,062 inner steps and 1,219 halo steps, with 32.21 million updates versus 69.33 million originally. The sink rate rose by 0.54%, the removed specific angular momentum fell by 0.26%, radiative luminosity rose by 0.51%, and the mass-budget inflow at $r=2$ rose by 1.08%. No movie frames were written for this continuation, so I did not infer an orbit-averaged height from its endpoint.

**Choice for future runs.** Use `--solver fast --subcycles 5` for bulk accretion and cooling surveys. Keep a `--subcycles 1` branch from the same checkpoint for wave amplitudes, disk thickness and vertical support. For comparisons that require JAX fluxes, use `--solver fast-jax`. The larger differences in the local diagnostics are relevant even though the global conservation residuals are small.

## Repeat the flow checks

The [run list](../studies/fast_rz/run_set.py) records the exact commands and restart locations. It runs the named cases sequentially and skips completed ones. Use a fresh directory to generate independent output. The archived reference runs and their original frames must be available for the following comparison.

```sh
export PYTHONPATH=. MPLBACKEND=Agg
O=output/fast_rz
NEW=output/fast_repeat
.venv/bin/python "studies/fast_rz/run_set.py" --output "$NEW" \
    cpu5_mass128 cpu5_mix128 start1_mass128 start1_mix128 \
    end1_mix128 end5_mix128 orbit_mix256
.venv/bin/python -m movingmesh.analysis.compare_fast_rz --output "$NEW/diagnostics" --timings "$O/timings.csv" \
    output/subsonic/{rotating,mix0625,mass_six,heat_only}/n*/rs0.1 \
    "$NEW"/{cpu5_mass128,cpu5_mix128,start1_mass128,start1_mix128,end1_mix128,end5_mix128}/n*/rs0.1
.venv/bin/python "studies/fast_rz/fine_check.py" --output "$NEW"
.venv/bin/python "studies/fast_rz/disk_orbits.py" --output "$NEW"
```

The [test script](../studies/fast_rz/checks.sh) ran 55 [targeted tests](../output/fast_rz/targeted.log) and 36 [existing regression tests](../output/fast_rz/original.log), then built a wheel and imported all four extensions from the unpacked wheel. All 91 selected tests passed. This verification covers the subsonic calculation and the associated mesh, remap and cylindrical routines. No 3D jobs were run.
