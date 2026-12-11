# Standard MHD tests on moving Voronoi meshes

These are unforced, adiabatic tests. All the moving calculations use PLM, the face-frame HLLD solver and Heun RK2. They carry three velocity and magnetic components. There are no thermal sources, wind particles, driving, explicit diffusion or pressure floors. The generators move with the fluid plus the usual correction toward their cell centroids. The standard problems keep the number of generators fixed. See [the separate remeshing test](CT3D.md) for changing cell count.

**Across 172 completed calculations and 18,805 accepted steps, the largest relative face-flux imbalance was $4.61\times10^{-16}$.** A closed field can still be inaccurate. The finest completed oblique waves have errors between 0.83% and 8.06% of the perturbation amplitude. The rotor and vortex remain resolution dependent. The [restart list](../studies/paused_3d/README.md) records the runs stopped before completion. Their partial trajectories are excluded here.

[Planar benchmarks](../output/mhd_benchmarks/planar/mhd_validation.pdf) · [Wave and shock convergence](../output/mhd_benchmarks/convergence.pdf) · [Shock profiles](../output/mhd_benchmarks/shock_tubes.pdf) · [Field loop](../output/mhd_benchmarks/field_loop.pdf) · [Rotor, vortex and blast](../output/mhd_benchmarks/nonlinear.pdf)

## What is being checked?

The stored face flux $\Phi_f$ is shared by both neighbors. With the signed cell–face incidence $D$, the diagnostic is

$$
\epsilon_B = \max_i\frac{\left|\sum_f D_{if}\Phi_f\right|}
                              {\sum_f |D_{if}\Phi_f|}.
$$

A cell with no flux has zero imbalance. The history saves the maximum over cells at initialization and after **every accepted step**. The [audit table](../output/mhd_benchmarks/audit.csv) also records the dimensional residual $\max_i|\sum_f D_{if}\Phi_f|/V_i$, minimum pressure, maximum drift of each run's conserved integrals divided by box volume, timestep retries and calls to the local first-order HLLE fallback. One fallback can affect several faces. Faces outside that region retain PLM and HLLD.

[The independent 3D audit](../movingmesh/benchmarks/validate_3d.py) reloads the final edge, face and cell incidence matrices, checks that oriented boundaries cancel exactly as integers, verifies periodic windings, rebuilds the area vectors and fluxes, and resums each cell's fluxes with `math.fsum`. [The 2D version](../movingmesh/benchmarks/validate_mhd.py) verifies shared endpoints and periodic potential differences. [The reporting script](../movingmesh/visualization/plot_standard_mhd.py) also rebuilds the 3D field from the saved generator potentials and checks gas pressure against total energy. The threshold for relative closure is $64\epsilon_{64}$ with $\epsilon_{64}=2^{-52}$. A finite-difference divergence of the reconstructed cell-centered field is a different operator.

The table combines the diagnostics and independent final sums stored by each completed run. The optional field rebuild in the reporting script was not repeated after stopping 3D work. One 2D blast replay is counted once. The 80 jitter tests are a separate stress sample with 20 seeds per jitter amplitude.

| Family | Runs | Steps | Local fallbacks | Min $P$ | Peak $\epsilon_B$ | Independent final peak | Peak absolute divergence | Drift per volume |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2D suite | 28 | 7,381 | 570 | 0.01071 | 2.20e−16 | 7.66e−17 | 3.81e−13 | 3.55e−15 |
| 3D cubes | 50 | 7,558 | 4 | 0.01479 | 4.61e−16 | 3.30e−16 | 6.32e−14 | 8.88e−16 |
| Near-cubic tubes | 9 | 2,413 | 0 | 0.06845 | 4.34e−16 | 1.92e−16 | 9.49e−13 | 8.88e−16 |
| Stretched tubes | 5 | 188 | 35 | 0.03343 | 4.12e−16 | 2.20e−16 | 5.06e−14 | 4.44e−16 |
| Stretched jitter sweep | 80 | 1,265 | 1,105 | 0.00891 | 3.80e−16 | 2.10e−16 | 1.08e−14 | 4.44e−16 |

No completed run needed a timestep reduction. The largest dimensional divergence is in the thinnest completed Ryu–Jones tube. Division by a very small volume amplifies the dimensional residual.

## Linear waves and the circularly polarized wave

![Measured wave errors, tube errors and flux closure](../output/mhd_benchmarks/convergence.png)

The four linear modes share a wave normal $\hat n=(1,1,1)/\sqrt{3}$, wave vector $2\pi(1,1,1)$, $\rho_0=1$, $P_0=1/\gamma$, $\gamma=5/3$, and $(B_n,B_{t1},B_{t2})=(1,\sqrt{2},1/2)$ in an orthonormal wave frame. The fast, Alfvén and slow speeds are $2,1,1/2$. The entropy perturbation travels with a unit bulk velocity along the normal. The other modes have zero bulk velocity. Each calculation advances one period on the same initial jittered cube for each $N$, with fractional offsets uniform in $[-0.19,0.19]$ and seed 71. This follows the linear-wave test strategy of [Stone et al.](https://arxiv.org/abs/0804.0402).

[The eigenvectors](../movingmesh/benchmarks/validate_3d.py) multiply $10^{-5}\cos(\mathbf k\cdot\mathbf x-\omega t)$. The fast mode has unit normal velocity amplitude, the Alfvén mode has unit transverse field amplitude, and slow and entropy have unit density amplitude before this factor. [Unit tests](../tests/test_standard_mhd.py) verify that the perturbations satisfy $\Delta F_n=c\,\Delta U$ to linear order and that the vector potential has the specified curl. The error shown is $\max_k\sum_i V_i|q_{ik}-q_k(\mathbf x_i,t)|/10^{-5}$ for all eight primitives at the **final volume centroids**. It includes initialization error. The [wave table](../output/mhd_benchmarks/waves.csv) gives amplitude and phase from a separate volume-weighted fit of the mode projection to a constant, sine and cosine.

One full period would also return a frozen pattern or a perfectly backward-traveling wave to the same place. The [propagation test](../tests/test_standard_mhd.py) advances each mode through $1/12$ of its period and compares the complex coefficient with its starting value. On the $8^3$ mesh the measured advances were $28.68^\circ$, $27.09^\circ$, $28.19^\circ$ and $30.01^\circ$ for fast, Alfvén, slow and entropy waves, respectively. The analytic advance is $30^\circ$.

| Mode | $6^3$ | $8^3$ | $12^3$ | $16^3$ | $24^3$ | $32^3$ | Last slope | Final amplitude / initial | Phase error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Fast | 47.39% | 40.44% | 23.21% | 12.36% | 4.56% | 2.77% | 1.74 | 97.39% | +0.755° |
| Alfvén | 48.67% | 43.60% | 25.11% | 13.23% | 4.09% | 2.09% | 2.33 | 96.53% | +0.102° |
| Slow | 69.21% | 63.96% | 42.22% | 24.02% | 8.06% | — | 2.69 | 87.65% | +0.835° |
| Entropy | 4.77% | 2.77% | 1.65% | 1.26% | 0.83% | — | 1.03 | 99.94% | +0.001° |

The final three columns use the finest available level of each mode. The slope is $\log(e_1/e_2)/\log(N_2/N_1)$ for the last two completed levels. The entropy wave is advected nearly intact, with roughly first-order decay of the measured error.

The axis-aligned perpendicular fast wave and finite-amplitude circularly polarized Alfvén wave provide separate checks. Their propagation directions, polarizations and amplitudes differ from the four linear runs. See [the independent convergence plot](../output/ct3d_validation/validation.pdf).

## Shock tubes

![Moving cells and independent references for the two tubes](../output/mhd_benchmarks/shock_tubes.png)

The box length in $x$ is one. The scored interface is at $x=0.75$ and a reversed interface at $0.25$ closes the periodic domain. Only $0.5\leq x<1$ enters the errors. Distances and times in the plot are $x_{\rm tube}=2L(x-0.75)$ and $t_{\rm tube}=2Lt$. Thus a nominal $N\times4\times4$ run starts with **$N/2$ cells along the scored tube**. The two transverse periods are each $4/N$, so the cells start nearly cubic. There is no constraint on transverse motion. All points have independent perturbations up to 5% of the initial spacing in each direction, seed 71.

The markers show individual cells at their centroids. The reported mean absolute errors compare the piecewise-constant Voronoi solution and the reference at $2^{19}$ common scrambled Sobol volume samples in the scored half-box, seed 913. There is no fitted shift or smoothing. The CSV also records how much the error changes with half the samples and a separate volume-weighted centroid estimate. The distinction matters for the narrow Ryu–Jones plateaus. At $N=32$ neither contains a cell centroid. The centroid estimate of the $v_y$ error rises from 0.01228 to 0.01353 on doubling to 64, while the volume estimate falls from 0.01631 to 0.01242.

**Brio–Wu.** For $L=1$, $\gamma=2$ and $B_x=0.75$, the left and right states $(\rho,P,B_y)$ are $(1,1,1)$ and $(0.125,0.1,-1)$. Velocities and $B_z$ start at zero. At $t=0.1$ the reference for the 3D tubes is a [16,384-cell fixed grid](../output/mhd_benchmarks/planar/reference_16384.npz) evolved independently with minmod PLM, HLL and outflow boundaries. This is a numerical comparison for the compound-wave solution. See also the [FLASH shock and rotor guide](https://flash.rochester.edu/site/flashcode/user_support/flash_ug_devel/node192.html).

I repeated the reference calculation at 4,096, 8,192 and 16,384 cells. Interpolating the coarser solution to the finer centroids, the mean absolute changes in $(\rho,v_y,B_y)$ were $(0.000597,0.001321,0.000683)$ and $(0.000355,0.000732,0.000381)$ on successive doublings. These differences give a scale for the uncertainty of the numerical reference. The original 2D test retains its 4,096-cell comparison.

**Ryu–Jones 2a.** For $L=1.5$, $\gamma=5/3$ and $t=0.2$, we use the states in [Ryu & Jones, Fig. 2a](https://arxiv.org/pdf/astro-ph/9404074), interpreting the final scalar as gas pressure. The left and right pressures are 0.95 and 1.0. The left velocity is $(1.2,0.01,0.5)$, the right velocity vanishes, and the fields are $(2,3.6,2)/\sqrt{4\pi}$ and $(2,4,2)/\sqrt{4\pi}$. The densities are 1.08 and 1. The [reference calculation](../movingmesh/benchmarks/standard_mhd.py) solves the 49 Rankine–Hugoniot equations for six interior states and seven speeds. Approximate HLL plateaus seed the root search. The checks require an ordered solution, positive states, residual below $10^{-12}$, the shock inequalities, and the two-sided characteristic speeds at the contact and rotations. The resulting wave speeds in order are $-0.957840$, $0.143728$, $0.259691$, $0.575383$, $0.902124$, $1.027452$ and $2.263788$.

| Test | Scored cells | $\rho$ error | $P$ error | $B_y$ error | $v_y$ error | $B_z$ error |
|---|---:|---:|---:|---:|---:|---:|
| Brio–Wu | 16 | 0.033048 | 0.055387 | 0.065105 | 0.108775 | 0.000184 |
| Brio–Wu | 32 | 0.023413 | 0.031189 | 0.042231 | 0.066744 | 0.000099 |
| Brio–Wu | 64 | 0.013826 | 0.016208 | 0.025650 | 0.038273 | 0.000088 |
| Brio–Wu | 128 | 0.008479 | 0.010134 | 0.013460 | 0.020304 | 0.000044 |
| Ryu–Jones | 16 | 0.039385 | 0.070564 | 0.041491 | 0.016310 | 0.040218 |
| Ryu–Jones | 32 | 0.020755 | 0.032826 | 0.024294 | 0.012423 | 0.022413 |
| Ryu–Jones | 64 | 0.012141 | 0.019460 | 0.015404 | 0.008596 | 0.012802 |
| Ryu–Jones | 128 | 0.007013 | 0.010524 | 0.008980 | 0.005727 | 0.006828 |
| Ryu–Jones | 256 | 0.003931 | 0.005358 | 0.004712 | 0.003048 | 0.004281 |

The finest Ryu–Jones calculation reaches $v_y=-0.17750$ and $0.20521$ at the two narrow extrema, compared with $-0.18411$ and $0.22157$ in the jump solution. A small volume-mean error can coexist with underresolved plateaus.

[Errors in all eight primitives](../output/mhd_benchmarks/shocks.csv) · [Near-cubic cells](../output/mhd_benchmarks/tubes) · [Stretched cells](../output/mhd_benchmarks/stretched)

### A topology error that survived the volume check

The first $512\times4\times4$ Brio–Wu run stopped at step 237. The [proposed generator positions](../output/mhd_benchmarks/tubes/brio_512_step237_geometry.npz) reproduce the failure. The summed volume was correct to the last stored digit, but the periodic Euler characteristic was $-3$ and four cells had 18 nonzero entries in $DC$. The code rejected this mesh before the flux update.

Rebuilding in a periodic box centered at zero restored Euler characteristic zero and exact integer cancellation. All 8,192 returned generator coordinates were bitwise identical to the input. The largest cell area-vector residual divided by the total face area fell from $1.17\times10^{-10}$ to $1.90\times10^{-14}$. On this mesh, independent unit Gaussian potential components (NumPy seed 1) and $\overline{\mathbf B}=(0.75,0,0)$ gave $\epsilon_B=1.98\times10^{-16}$ and $8.59\times10^{-17}$ with independent summation. This last measurement tests the geometry with arbitrary data. The repaired $512\times4\times4$ replay passed the failure point and was stopped before the final time. Only fully evolved tubes enter the tables.

### Why the stretched test matters

With the original spherical sampling stencil on the $16\times4\times4$ unit cube, the initial reconstruction gave $\max|B_y|=1.775$ from states with $|B_y|=1$. A later RK stage could not recover a positive pressure, even though face fluxes closed. The revised fit measures distances in units of the initial directional mesh spacing, holds that scale fixed throughout motion and remeshing, and transforms gradients back to physical units. The [regression test](../tests/test_standard_mhd.py) checks the reversal and the scale through a restart and insertion. [The method notes](CT3D.md#geometry-and-the-discrete-constraint) describe the estimator and its limitations.

The [randomized sweep](../output/mhd_benchmarks/stretched/sweep/summary_16.csv) uses the same $16\times4\times4$ unit cube and seeds 0 through 19 at each perturbation level. Each displacement is a fraction of that axis's own spacing.

| Jitter | Completed | Initial maximum $\lvert B_y\rvert$ | Minimum $P$ | Steps with local HLLE / steps |
|---:|---:|---:|---:|---:|
| 5% | 20/20 | 1.070 | 0.02731 | 233 / 320 |
| 10% | 20/20 | 1.077 | 0.02575 | 288 / 319 |
| 15% | 20/20 | 1.085 | 0.01738 | 285 / 314 |
| 20% | 20/20 | 1.088 | 0.00891 | 299 / 312 |

No timestep was halved. The worst $\epsilon_B$ was $3.80\times10^{-16}$. These deliberately coarse runs measure robustness. Their frequent first-order fallback makes them poor estimates of shock accuracy.

## Tilted field loop

![Cross sections and magnetic energy of the loop](../output/mhd_benchmarks/field_loop.png)

This is a unit-cube variant of [Gardiner & Stone's inclined field loop](https://arxiv.org/pdf/0712.2634). The axis $\hat a=(-1,0,1)/\sqrt{2}$ winds once in both $x$ and $z$. The nearest-image radial coordinate uses $u=\operatorname{wrap}(x+z)/\sqrt{2}$, $v=y-1/2$ and $r=\sqrt{u^2+v^2}$, with the wrap in $[-1/2,1/2)$. We initialize $\mathbf A=10^{-3}\max(0,0.3-r)\hat a$, $\rho=P=1$ and velocity $(1,1,2)$. The loop returns to its initial location at $t=1$. The grid moves with the bulk flow. This measures errors from reconstruction, mesh regularization and the induction update in a nearly comoving frame.

The continuum magnetic energy is $\frac12(10^{-3})^2\pi(0.3)^2\sqrt2$. The cell field already smooths the two sharp changes at the axis and edge at initialization. Comparing the final magnetic energy only with the initialized energy misses this loss. The exact axial component is zero. The reported leakage is $\sqrt{\langle(\mathbf B\cdot\hat a)^2\rangle/\langle|\mathbf B|^2\rangle}$, with volume weighting.

The reference here is kinematic advection in the weak-field limit. The initial pressure is uniform, so the finite field can drive a small response of order $B_0^2$. For a second baseline I integrated the prescribed field over **each actual cell** at the start and end of the crossing. The curl theorem gives

$$
\langle \mathbf B_{\rm exact}\rangle_i
=\frac{1}{V_i}\sum_{f\in\partial i}
\mathbf n_{if}\times\int_f \mathbf A_{\rm exact}\,dS.
$$

The [quadrature](../movingmesh/visualization/plot_standard_mhd.py) triangulates each face about its centroid and uses a $10\times10$ Gauss rule on the mapped unit square. Repeating with a $6\times6$ rule estimates quadrature sensitivity. The energy of these means measures how much energy a single uniform vector per cell can represent. The field errors in the table use the volume-weighted $L^2$ norm of the difference from those means, divided by their norm. The maps show $z=0.5$ at $t=1$. Dashes mark the analytic loop edge.

| $N$ | Exact means, start | CT, start | Exact means, end | CT, end | CT retention | $L^2$ start | $L^2$ end | Axial rms fraction, end |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 79.01% | 69.69% | 79.64% | 66.49% | 95.41% | 15.22% | 16.97% | 0.308% |
| 12 | 86.55% | 82.83% | 86.89% | 81.36% | 98.23% | 11.65% | 12.96% | 0.181% |
| 16 | 90.66% | 87.72% | 90.89% | 86.64% | 98.77% | 10.02% | 11.55% | 0.137% |
| 24 | 94.46% | 92.31% | 94.53% | 91.60% | 99.23% | 8.22% | 9.57% | 0.096% |

The first four fractions use the continuum magnetic energy as denominator. CT retention divides by the actual initial CT energy. At $24^3$ most of the deficit is already present in the initial projection.

[All field-loop statistics](../output/mhd_benchmarks/field_loop.csv)

## Rotor, Orszag–Tang and blasts

![Planar and three-dimensional nonlinear problems](../output/mhd_benchmarks/nonlinear.png)

The images show the piecewise-constant Voronoi solution, sampled by nearest periodic generator. Each column uses the same scale in both rows. The rotor and vortex start with the same continuum data in two and three dimensions. The 3D runs start on independently jittered cubes and can develop transverse errors. The two blast problems have different initial pressure ratios, field strengths and measurement times.

- The [first rotor problem](https://arxiv.org/pdf/astro-ph/0403124) has $\gamma=1.4$, $P=1$, $B_x=5/\sqrt{4\pi}$, core density 10 and edge speed 2. The core ends at $r=0.1$. A linear taper connects it to stationary unit-density gas at $r=0.115$. The comparison time is 0.15.
- The [Orszag–Tang vortex](https://princetonuniversity.github.io/Athena-Cversion/AthenaDocsTutOT1.html) starts at $\rho=25/(36\pi)$ and $P=5/(12\pi)$, with $(v_x,v_y)=(-\sin 2\pi y,\sin 2\pi x)$ and $(B_x,B_y)=(-\sin 2\pi y,\sin 4\pi x)/\sqrt{4\pi}$. We use $\gamma=5/3$ and compare at $t=0.5$.
- Both blasts start at rest with $\rho=1$, ambient pressure 0.1 and $\gamma=1.4$ in 2D or $5/3$ in 3D. The planar disk has radius 0.1 and $P=100$, with $\mathbf B=(1,1,0)$. The 3D sphere has radius 0.18 and $P=10$, with $\mathbf B=(1,0.5,0.25)$. These stress the low-pressure gas next to the advancing front.

![Planar and 3D rotor and vortex errors at matched initial cell spacing](../output/mhd_benchmarks/extrusion_errors.png)

The [extrusion comparison](../output/mhd_benchmarks/extrusions.csv) samples each solution and the $192^2$ planar calculation at the same $2^{19}$ scrambled Sobol points, seed 417. Relative density and pressure errors divide the volume mean of the absolute difference by the fine planar volume mean. A separate planar calculation at every $N$ measures the error at the same initial spacing. The meshes have independent jitter and different cell shapes. The $96^2$ to $192^2$ difference gives an indication of residual resolution dependence in the comparison itself. We also report the fractions of total kinetic and magnetic energy in $v_z$ and $B_z$. Both vanish for the continuum extrusion. [Vector figure](../output/mhd_benchmarks/extrusion_errors.pdf)

| Problem | Mesh | Relative density error | Relative pressure error | Kinetic fraction in $z$ | Magnetic fraction in $z$ |
|---|---|---:|---:|---:|---:|
| Rotor | $24^2$ | 24.07% | 10.50% | 0 | 0 |
| Rotor | $24^3$ | 23.44% | 9.61% | 0.28448% | 0.00436% |
| Rotor | $96^2$ | 7.05% | 2.33% | 0 | 0 |
| Vortex | $24^2$ | 13.41% | 22.96% | 0 | 0 |
| Vortex | $24^3$ | 13.00% | 22.38% | 0.00775% | 0.00115% |
| Vortex | $32^2$ | 10.72% | 17.93% | 0 | 0 |
| Vortex | $32^3$ | 10.31% | 17.75% | 0.00566% | 0.00072% |
| Vortex | $96^2$ | 3.51% | 5.58% | 0 | 0 |

The differences from the fine planar solution are similar at matched initial spacing in 2D and 3D. The rotor excites more transverse motion than the vortex.

### How local is the first-order correction?

In the planar blast, a step-level flag gives a misleading impression of the affected volume. The [face counter](../movingmesh/benchmarks/validate_mhd.py) counts each distinct face once in each of the two **accepted** RK stages. If a stage fails the entropy or positivity check, only the recomputed stages enter these numbers. The counts measure the additional piecewise-constant HLLE correction. They exclude degeneracy handling within the Riemann solver and the ordinary slope limiter.

| Planar blast | Affected steps | Corrected face evaluations | Fraction | Largest fraction in one stage | Minimum $P$ |
|---|---:|---:|---:|---:|---:|
| $48^2$ | 75 / 80 | 4,140 / 1,105,920 | 0.3743% | 0.984% | 0.05431 |
| $96^2$ | 153 / 158 | 14,566 / 8,736,768 | 0.1667% | 0.380% | 0.05332 |
| $192^2$ | 330 / 335 | 48,037 / 74,096,640 | 0.0648% | 0.137% | 0.04974 |

No step required a smaller timestep. At $48^2$ the instrumented run reproduced all 23 arrays of the original snapshot exactly. The correction affects a decreasing fraction of faces even as the fraction of affected steps approaches one. The reported fractions weight each face equally. They measure how often the algorithm locally reduces order, without quantifying the error contributed by those faces. [Per-run data](../output/mhd_benchmarks/planar/blasts/blasts.csv)

## Reproduce

Use the Python environment in [the main README](../README.md). Before 3D testing stopped and cylindrical coordinates were added, the [full regression run](../output/mhd_benchmarks/tests.log) passed all 156 tests, including the two periodic geometry regressions. The longer simulations below write snapshots and tables in `output/mhd_benchmarks` and `output/ct3d_validation`. Repeating a case replaces its outputs. The last command checks and plots the saved suite without rerunning the simulations.

```sh
python=.venv/bin/python
"$python" -m pytest -q
"$python" -m movingmesh.benchmarks.validate_mhd --output output/mhd_benchmarks/planar
"$python" -m movingmesh.benchmarks.validate_mhd --fine --output output/mhd_benchmarks/planar
"$python" -m movingmesh.benchmarks.validate_mhd --blasts --output output/mhd_benchmarks/planar/blasts
for wave in fast alfven; do
    "$python" -m movingmesh.benchmarks.validate_3d "$wave" 4 6 8 12 16 24
done
for wave in linear_fast linear_alfven; do
    "$python" -m movingmesh.benchmarks.validate_3d "$wave" 6 8 12 16 24 32
done
for wave in slow entropy; do
    "$python" -m movingmesh.benchmarks.validate_3d "$wave" 6 8 12 16 24
done
"$python" -m movingmesh.benchmarks.validate_3d blast 8 12 16 24 32
"$python" -m movingmesh.benchmarks.standard_mhd brio 32 64 128 256
"$python" -m movingmesh.benchmarks.standard_mhd rj2a 32 64 128 256 512
"$python" -m movingmesh.benchmarks.standard_mhd brio 16 32 64 --stretched
"$python" -m movingmesh.benchmarks.standard_mhd rj2a 32 64 --stretched
"$python" -m movingmesh.benchmarks.standard_mhd sweep 16
"$python" -m movingmesh.benchmarks.standard_mhd loop 8 12 16 24
"$python" -m movingmesh.benchmarks.standard_mhd rotor 12 16 24
"$python" -m movingmesh.benchmarks.standard_mhd vortex 12 16 24 32
"$python" -m movingmesh.visualization.plot_standard_mhd
```
