# Moving interfaces between timestep levels

The fast and slow generators can both move. In the spherical blast with $N=128$, the old scheduler took 7,875 short steps and retried 50 intervals. The moving scheduler took 463 short steps with zero retries. A global run took 461 steps. All three used the same initial conditions and the original slope limiter.

[Watch the mesh move](../output/moving_interface/figures/interface.mp4) · [Mesh comparison](../output/moving_interface/figures/interface.pdf) · [Convergence](../output/moving_interface/figures/convergence.pdf) · [Time integration](../output/moving_interface/figures/order.pdf) · [Tables and reproduction](../studies/moving_interface/README.md)

![The same blast and original limiter with pinned and moving generators](../output/moving_interface/figures/interface.png)

The upper panels show the final $N=64$ Voronoi rings and their generators. Orange marks sites with a neighbor closer than $0.15\Delta$, where $\Delta=5/N$. There are 370 such sites in the pinned run and zero in the moving run. The dashed arc marks the minimum fast radius $r=2$. The clock boundary itself changes. In the movie the green line follows the actual fast–slow faces and purple tracks the same four generators on both meshes. The bottom right panel counts active cell updates and excludes the cost of predicting ghosts, moving the mesh and synchronizing.

## How other codes handle asynchronous motion

* [Springel (2010), section 7](https://arxiv.org/abs/0901.4107) assigns AREPO cells to power-of-two timestep bins. A face is active when either neighbor is active. Its short-step flux changes both cells with opposite signs. Local mesh construction and constraints on how quickly a distant signal can arrive are important parts of the method.
* [Pakmor et al. (2016), section 3, equations 19–22](https://arxiv.org/abs/1503.00562) hold a generator's **velocity** constant during its own step. Its position continues to drift. Primitive variables and gradients from the cell's last active time predict its face state on the moving mesh. This is a hybrid of Heun and MUSCL–Hancock. [Weinberger, Springel & Pakmor (2020), figure 3 and equation 61](https://arxiv.org/abs/1909.04667) describe the two geometries and paired active-face updates in public AREPO.
* In numerical fluid dynamics, [Boscheri, Dumbser & Zanotti (2014), section 2](https://arxiv.org/abs/1408.3719) integrate fluxes over parts of moving triangles' space–time boundaries and remember the contributions owed to each neighbor. Even the regions swept by moving vertices can matter. [Winters & Kopriva (2014)](https://doi.org/10.1007/s10915-013-9730-z) use multirate Adams–Bashforth integration on moving spectral elements.
* [Steinberg, Yalinewich & Sari (2016)](https://arxiv.org/abs/1603.06753) study the error when finite-volume fluxes imply a different volume change from the reconstructed Voronoi mesh. [Gaburro et al. (2020)](https://arxiv.org/abs/1905.00967) explicitly fill gaps in space–time using extra elements when Voronoi connectivity changes. This last result concerns changes of topology, independently of the timestep hierarchy.

The pinned band was a choice in our earlier implementation. These experiments do not establish a corresponding failure in AREPO or priority for a new method. The experiment here is to retain PLM, HLLC and the two-stage Runge–Kutta update, allow a new Voronoi diagram at each fine step, and match the integrated gas flux, swept volume and oriented area between clocks.

## One synchronization interval

[The scheduler](../movingmesh/multirate.py) is for spherical-domain, axisymmetric $R$–$z$ hydro. In [the driver](../movingmesh/problems/rotating_flow.py), `--solver fast` uses compiled fluxes and `--solver fast-jax` uses JAX fluxes. Both use the same moving geometry. Set `--subcycles 1` for global stepping or choose an upper bound from 2 to 5. The reference solver and CT MHD retain one clock.

Let $h_0=\min_i\tau_i$ be the shortest local step. For up to $k$ short steps the proposed duration is at most $k h_0$, also limited by output and source schedules. The scheduler starts with $r<2$ and cells with $\tau_i<k h_0$, adds a neighbor ring, and promotes disconnected slow pockets. One connected slow region simplifies the volume constraint. If fast cells reach the reservoir, all current reservoir owners and their first neighbors join the fast clock. The physical wall still has its own boundary prescription.

1. Compute the ordinary gas-following, regularized velocities. A slow generator follows $x_j(t+s)=x_j(t)+s w_j(t)$. Recompute fast velocities on each substep. Rebuild a small moving mesh with three predicted slow rings and two extra rings to close their polygons. A PLM trace needs two rings. Check the stencil at the start and end, and reject a patch if it runs out of neighbors.
2. Predict slow ghost states along that motion. For the cell integral $U_j$, volume $V_j$ and initial right-hand side $K_j$, the hydrodynamic density derivative is
   $$
   \frac{d}{dt}\left(\frac{U_j}{V_j}\right)
   =\frac{K_j-(U_j/V_j)\dot V_j}{V_j}.
   $$
   Extrapolate this density and multiply by the actual new volume. In source runs include the cooling increment and the potential change to the moving centroid. These predictors supply traces only.
3. Solve each fast–slow HLLC problem on the **fast** clock. At both Heun stages accumulate its contribution to the receiving **cell**, indexed by generator. A face may shrink, disappear or have a new neighbor at the next stage. No persistent face identifier is required.
4. Advance the slow cells once over $H=\sum_\ell h_\ell$. Skip their fast–slow Riemann solves. If the integrated contribution with geometric corrections is $I_j$ and the initial rate is $K_{j,0}$, supply $K_{j,0}$ to the predictor and $2I_j/H-K_{j,0}$ to the corrector. Their Heun integral is exactly $I_j$. Apply the same bookkeeping to the initial rate of volume change.
5. Commit fluxes, source terms and star formation only after the whole interval passes the checks. Split and merge only at synchronization. When the patch covers the domain, take a global step. A failed interval is discarded and retried globally, with step reduction if needed.

The transferred conserved variables are $(m,mv_R,L_z,mv_z,E+m\Phi)$, with $L_z=mRv_\phi$. Energy includes the external potential in transit. The code converts back to gas energy at the appropriate stage centroid. Mass, angular momentum and energy are conserved up to explicitly accounted boundary and source terms. Radial momentum has a cylindrical pressure source.

### Matching volume is necessary and insufficient

With outward normals from slow cell $j$, store the following geometric integrals on its shared faces $\mathcal C_j$. Every integral below uses the same two endpoint weights as the gas update.

$$
 S_j=\int_t^{t+H}\sum_{f\in\mathcal C_j} A_f w_{n,f}\,dt',
 \qquad
 \mathbf B_j=\int_t^{t+H}\sum_{f\in\mathcal C_j} A_f\mathbf n_f\,dt'.
$$

Here $A_f$ includes the cylindrical ring factor. The [compiled volume projection](../movingmesh/_gcl.cpp) and [independent sparse solve](../movingmesh/gcl.py) constrain the fast cells on the union of the two face graphs. Ghosts have zero graph potential and can exchange swept volume freely with the fast cells. On the slow step, prescribe $S_j$ and close the remaining $\Delta V_j-S_j$ on slow–slow faces only.

Even with exact swept volumes, a sum of fine trapezoids and one slow trapezoid can see different oriented areas. Define

$$
 \mathbf D_j=\frac{\mathbf B_j}{H}
 -\frac12\left[\sum_{f\in\mathcal C_j(t)}A_f\mathbf n_f
 +\sum_{f\in\mathcal C_j(t+H)}A_f\mathbf n_f\right].
$$

The corresponding rates are added to the slow update. The radial correction $p_jD_{j,R}$ restores balance with the cylindrical pressure source. For the axial part solve $\sum_k a_{jk}(\psi_j-\psi_k)=D_{j,z}$ on the adjacent slow-cell edges of both endpoint meshes, with weights given by face area. Add

$$
 \delta K_j=\sum_k a_{jk}(\psi_j-\psi_k)
 \frac{F_z(q_j)+F_z(q_k)}{2},
$$

where $F_z$ is the physical axial flux including potential energy. Each term has an equal and opposite partner. For a uniform translating gas it supplies exactly $D_{j,z}F_z$. Incompatible connected components cause a retry. This is a quadrature correction on endpoint graphs. It does not reconstruct every transient space–time face.

In a [controlled shear test](../output/moving_interface/free_stream.csv), 16 intervals of five substeps produced 27 appearances or disappearances of faces across the cut. With $v_z=0.4$, volume closure alone left a peak primitive error of $1.67\times10^{-4}$. Adding the radial correction alone left $1.10\times10^{-4}$. With both corrections the peak was $1.22\times10^{-15}$. The global mass, angular momentum and energy residuals were already below $2\times10^{-17}$ in all three runs. A check of global budgets alone would have missed the error.

### A face of vanishing area should lose influence continuously

The original least-squares gradient was area weighted, but a tiny new face could change the extrema and the slope bound on **every** other face. This also affected global stepping. In both accelerated hydro solvers a face now enters the limiter with weight

$$
 b_{ij}=\min\left(1,\frac{A_{ij}}{\epsilon\max_k A_{ik}}\right),\qquad \epsilon=1/8 .
$$

Use $q_i+b_{ij}(q_j-q_i)$ in the extrema calculation and fade the original per-face restriction $\alpha_{ij}$ to $1-b_{ij}(1-\alpha_{ij})$. Clip each trace to the resulting local range. The unmodified bound is recovered on ordinary faces. See [JAX PLM](../movingmesh/hydro.py), [compiled PLM](../movingmesh/_rz_flux.cpp) and [the diagonal flip test](../tests/test_rz_flux.py). The geometry kernel also evaluates nearly coincident endpoints in a common coordinate frame and accounts for roundoff in thin triangles.

![Temporal error on a common moving mesh with and without the small-face limiter](../output/moving_interface/figures/order.png)

The [time test](../studies/moving_interface/moving_order.py) prescribes the same shearing generator paths at every temporal resolution. The $N=24$ wave evolves to $T=0.125$. Each limiter has its own full-domain RK4 reference on those paths. For 32 to 64 coarse intervals the order $p=\log_2(e_{32}/e_{64})$ changed from 1.192 to 1.995 globally and from 0.865 to 1.982 at 5:1. On slow cells adjacent to the initial interface the new order was 1.975. The finest run encountered 25 changes in cut connectivity. The error is a sum over conserved components in code units, divided by the initial mass in the measured region. Density alone gave order 1.995 at 5:1. This test isolates temporal accuracy for prescribed motion. It gives no general order guarantee for shocks, changing refinement or the coupled evolution of the generator velocities.

The [width sweep](../output/moving_interface/sensitivity/summary.csv) gave orders of 1.957, 1.982 and 2.027 at 5:1 for $\epsilon=1/16,1/8,1/4$. All three took 216 steps on the $N=64$ blast. I kept the middle value. The wider transition improved the blast error a little further, but these two problems do not establish an optimal width.

### When the gas determines the mesh motion

The prescribed-path test factors out the accuracy of the mesh trajectory. In the [coupled test](../studies/moving_interface/coupled_order.py) I let the hydro solution set the velocity of each generator, including mesh regularization. A smooth pulse evolves to $T=0.125$ on the same jittered $N=24$ mesh in every trial. The initial density and velocity perturbations are 2,000 times the linear pulse evaluated at $t=0.85$. The reference evolves the coupled positions and gas integrals with 2,048 full-domain RK4 steps, using the same spatial operator. Halving the reference resolution changes each reported error by less than $8\times10^{-13}$ in absolute units.

The default drift takes $w_i$ at the beginning of each generator's step. I tested two estimates of acceleration for an alternative drift,

$$
 \bar w_i=w_i(t_i)+\tfrac12\Delta t_i\,a_i,\qquad
 x_i(t_i+\Delta t_i)=x_i(t_i)+\Delta t_i\,\bar w_i .
$$

* **Midpoint prediction** uses a single full-domain Euler probe from $(x,U)$ to $(x+\tfrac h2 w,U+\tfrac h2 K)$ at synchronization. Here $h$ is the short step, so the probe stays inside the fast CFL limit. Set $a=2(w_{\mathrm{probe}}-w)/h$. The slow step extrapolates this estimate over $H$. Each fast step starts with its own current $w_i$ and reuses the acceleration estimate.
* **Velocity history** estimates $a$ from successive synchronized velocities divided by the elapsed time. With no history the correction is zero. A control artificially discards the entire history every five synchronization intervals, with no change to the mesh or gas.

![Temporal order for motions determined by the gas on a five-to-one hierarchy](../output/moving_interface/figures/coupled.png)

The [measured orders](../output/moving_interface/coupled_order.csv) use 32 and 64 coarse intervals. Position and density errors are mean absolute differences weighted by initial volume. Cell-mass error is $\sum_i |m_i-m_{i,\mathrm{ref}}|/\sum_i m_{i,0}$, comparing **the same generator IDs**. A displaced cell can have the correct density and a different mass. This diagnostic measures trajectory and transport error, independently of global conservation.

| Drift | Clock | Position order | Cell-mass order | Density order |
|---|---|---:|---:|---:|
| Start velocity | Global | 1.006 | 1.005 | 2.025 |
| Start velocity | 5:1 | 1.006 | 1.005 | 1.769 |
| Midpoint | Global | 2.007 | 2.004 | 2.010 |
| Midpoint | 5:1 | 2.008 | 2.006 | 1.974 |
| History | 5:1 | 2.012 | 2.010 | 1.974 |
| History reset every five intervals | 5:1 | 1.080 | 1.082 | 1.973 |

At 64 coarse intervals, midpoint prediction reduced the 5:1 position error from $3.07\times10^{-6}$ to $7.47\times10^{-9}$ and the cell-mass error from $8.00\times10^{-6}$ to $1.79\times10^{-8}$. The density error changed from $1.43\times10^{-9}$ to $1.18\times10^{-9}$. The two clocks share the leading position error in the default path. RK2 for the gas alone does not guarantee second order for the coupled evolution.

I ran [90 additional adiabatic trials](../output/moving_interface/drift/summary.csv) with three drift rules, five problems, two clocks and $N=16,32,64$. The [experimental driver](../studies/moving_interface/drift.py) uses 95% of the ordinary CFL estimate for all three methods. It checks the actual proposed velocities against the full CFL limit before advancing. A wall owner has zero acceleration. After a split or merge this version discards the mesh's velocity history. That happened often enough to leave 38 of 42 accepted intervals without a history in the $N=64$ adaptive hierarchy, counting the initial interval.

| Hierarchical density error at $N=64$ | Start velocity | Midpoint | History |
|---|---:|---:|---:|
| Blast | 1.7913% | 1.7791% | 1.7775% |
| Adaptive blast | 1.8944% | 1.8609% | 1.9000% |
| Sod | 0.8278% | 0.8241% | 0.8242% |
| Sound pulse | 11.9349% | 11.9372% | 11.9372% |
| Translating contact | 29.2805% | 29.3723% | 29.3739% |

Each row has its own normalization, as defined in the [test notes](../studies/moving_interface/README.md). Midpoint prediction triggered 43 global and 10 hierarchical CFL retries in the $N=64$ Sod tube. The start-velocity control had zero. The [density difference between clocks](../output/moving_interface/drift/overlap.csv) fell from 0.0444% to 0.00697% in Sod but rose from 0.00181% to 0.0201% in the blast. Changing the trajectories also changes the times of adaptive events.

The [sequential recheck](../output/moving_interface/drift/medians.csv) gave midpoint overheads of 49% on the global blast, 18% on the hierarchical blast and 11% on the hierarchical adaptive blast. Each median uses three runs after one warmup with the order rotated. I repeated the series because the [first pass](../output/moving_interface/drift/shared/medians.csv) overlapped a large change in background load. All timed runs reproduced the corresponding saved arrays. The additional velocity and CFL checks apply even to the control in this experiment. The production timing comparison below is separate.

I kept the start-of-step drift in the production scheduler. Both centered variants are executable adiabatic experiments. The midpoint rule is useful when the actual generator path matters. Its extra work and shock retries bought little systematic reduction in physical density error here. A history method would need a consistent policy for carrying information through adaptation and restart.

## What changed in the blast

The sphere has outer radius 5, 128 meridional boundary segments and initial spacing $\Delta=5/N$. The initial gas has $\gamma=5/3$, $\rho=1$, zero velocity and pressure 10 inside $r=1.25$ and 0.1 outside. The pressure integral in every initially cut cell is set by its volume inside the sphere. We evolve to $t=0.7$. There is no gravity, cooling, sink or driving. Adaptive runs target the initial meridional cell area for $r<3.5$ and use second-order split and merge remapping. The baseline adaptation cadence is every five accepted short steps.

### Isolating the effect of the interface

All rows below use $N=128$ without splitting and merging. The [saved pinned scheduler](../studies/moving_interface/baseline/pinned.py) was run on the current geometry and flux kernels. With the original limiter it reproduced the earlier pinned blast arrays exactly at $N=32,64,128$. The new global run with the original limiter has the same step count as the archived global run at $N=128$, with a relative cell-mass difference of $3.5\times10^{-10}$. Every row uses identical initial site and gas arrays.

| Interface and limiter | Short steps | Retries | Crowded sites | Active updates / global | Density error vs 1D | Density difference vs global |
|---|---:|---:|---:|---:|---:|---:|
| Global, original | 461 | 0 | 0 | 1.000 | 1.0458% | 0 |
| Pinned, original | 7,875 | 50 | 2,178 | 6.019 | 1.0906% | 0.93154% |
| Moving, original | 463 | 0 | 0 | 0.358 | 1.0455% | 0.00586% |
| Global, tapered | 461 | 0 | 0 | 1.000 | 0.9838% | 0 |
| Pinned, tapered | 7,105 | 34 | 2,165 | 5.471 | 1.0139% | 1.00560% |
| Moving, tapered | 463 | 0 | 0 | 0.358 | 0.9842% | 0.00732% |

The final column compares to the global solution **using the same limiter**, integrating over the [physical intersections of the two meshes](../output/moving_interface/overlap.csv). For a scalar $q$ this is $\int |q_a-q_b|\,dV/\int|q_a|\,dV$ with global state $a$. For velocity it uses the vector norm. The density error against the 1D solution is a different measurement. It compares each cell's mass to the integral of the radial reference over that cell. Two fields can have similar errors against a reference and still disagree with each other.

The [trajectory files](../output/moving_interface/paths) track the same 198 generators starting at $1.95\le r\le 2.15$ for $N=64$. Their median displacement was $3.87\times10^{-8}$ with the pinned band and 0.356 with the moving interface. The [full-domain replay](../output/moving_interface/replay) followed the hierarchy's paths with global steps. At $N=64$ the cell-mass difference from the hierarchy was $5.83\times10^{-8}$ of total mass. The replay fixes the trajectory and sampling times. Its largest step across the three resolutions exceeded its own local limit by 0.047%. The half-step and freely moving global controls enforced their own limits.

### Accuracy and work with the new limiter

![Convergence in the shock tube, sound pulse and two blasts](../output/moving_interface/figures/convergence.png)

The first reference below uses 8,192 spherical shells to match the [previous comparison](STANDARD_COMPARE.md). The controls at the largest two resolutions also use 4,096 and [16,384 shells](../output/moving_interface/radial/summary.csv). Each pair lists global first and moving hierarchy second. The hierarchy can take up to five substeps. $N$ counts initial widths per radius, so $N=256$ starts with 102,866 gas cells.

| Test | $N$ | Short steps | Density error vs 1D | Relative difference between density fields | Active fraction |
|---|---:|---:|---:|---:|---:|
| Blast | 64 | 215 / 216 | 1.7924% / 1.7923% | 0.00214% | 36.9% |
| Blast | 128 | 461 / 463 | 0.9838% / 0.9842% | 0.00732% | 35.8% |
| Blast | 256 | 1,062 / 1,063 | 0.5127% / 0.5125% | 0.00984% | 35.2% |
| Adaptive blast | 64 | 197 / 199 | 1.9053% / 1.8994% | 0.43543% | 36.8% |
| Adaptive blast | 128 | 413 / 411 | 1.0725% / 1.0713% | 0.28581% | 34.4% |
| Adaptive blast | 256 | 834 / 838 | 0.5761% / 0.5744% | 0.20389% | 33.8% |

Increasing the reference to 16,384 shells changes the $N=256$ blast errors to 0.53034% and 0.53016%. The integrated radial momentum errors are +0.11088% and +0.11089%. The reference uncertainty is appreciably larger than the difference between the two error norms. I would not rank the clocks by that difference.

### Wall time

The [timings](../output/moving_interface/timing/summary.csv) are medians of three warmed comparisons on one M4 Max, using the compiled CPU solver in double precision. Each pair ran sequentially with the order reversed on successive trials. Each run reproduced the saved sites, integrals, clock history and boundary transfers. The timer includes hydro, geometry, retries, adaptation and the in-loop diagnostics. It excludes initialization, final reference integration and writing files.

| Test | $N$ | Global | Moving hierarchy | Speedup |
|---|---:|---:|---:|---:|
| Blast | 64 | 2.10 s | 1.37 s | $1.53\times$ |
| Adaptive blast | 64 | 2.14 s | 1.46 s | $1.47\times$ |
| Blast | 128 | 19.91 s | 13.52 s | $1.47\times$ |
| Adaptive blast | 128 | 20.87 s | 14.11 s | $1.48\times$ |
| Sound pulse | 64 | 20.66 s | 14.94 s | $1.38\times$ |

Even with only 35.8% of the active updates on the $N=128$ blast, the hierarchy still has to build the moving patch, predict the slow state, synchronize the geometry and check the join. The $N=256$ runs shared the machine with other experiments, so I report work counts for them. The [individual trial times](../output/moving_interface/timing/times.csv) are available separately.

### Why the adaptive fields differ

Equal numbers of short steps do not guarantee equal physical times. A split or merge changes which ring volumes the next Riemann solves see. I recorded the exact adaptation times of the hierarchy and forced the global run to land on those times, shortening its last step before each event. Each code still chose which cells to refine from its own state. The [control](../studies/moving_interface/adapt_times.py) changes both the time of remapping and the few global steps needed to land on those times.

| $N$ | Adaptation passes | Density difference, every five steps | Density difference, same times | Pressure difference, same times | Velocity difference, same times |
|---:|---:|---:|---:|---:|---:|
| 64 | 39 | 0.43543% | 0.05238% | 0.1966% | 1.4321% |
| 128 | 82 | 0.28581% | 0.00733% | 0.0459% | 0.6865% |
| 256 | 167 | 0.20389% | 0.00206% | 0.0199% | 0.4339% |

This explains much of the density difference. The velocity difference remains measurable. For future accuracy comparisons I would schedule split and merge checks at common physical times. The production driver keeps its original cadence.

![Changing remap times and comparing height and support in a rotating equilibrium](../output/moving_interface/figures/controls.png)

### How arithmetic differences grow at a split

I repeated [20 full problems with JAX fluxes](../output/moving_interface/backends/summary.csv) at $N=16,32$. All had identical starting arrays and matching histograms of accepted subcycle counts to their compiled counterparts. The histogram does not specify the actual step lengths. Among these 20 pairs, the largest final differences occurred in the $N=32$ adaptive blast. With global stepping, the integrated density and velocity differences were 0.00786% and 0.996%. For the hierarchy they were 0.00668% and 0.953%. These percentages compare two backends on **one** clock. They are separate from the comparison between the two clocks.

I evaluated the two hydrodynamic derivatives on identical inputs at every stage of those two compiled runs. The largest absolute entrywise difference in code units over [192 global](../output/moving_interface/backends/trace/rates_global.csv) and [256 hierarchical evaluations](../output/moving_interface/backends/trace/rates_five.csv) was $2.49\times10^{-14}$. Using JAX only for the first global step and compiled fluxes thereafter was already enough to reproduce a [0.995% final velocity difference](../output/moving_interface/backends/trace/summary.csv). The hierarchy's response to that perturbation was much smaller.

![Nearly identical polygons with different split directions and the growth in nearest-site distance](../output/moving_interface/figures/split.png)

These are the actual parent polygons for generator 208 just before the 55th short step's remap. The right panel compares each synchronized site set to its counterpart at the same step count. It plots the larger of the two maximum nearest-site distances. Each curve includes the states immediately before and after a remap. The first large jump is the same split on both clocks.

The existing split rule diagonalizes the covariance of the polygon vertices, with equal weight for every vertex. A tiny edge gives one corner two votes. In the [global control](../output/moving_interface/axis/vertices/shapes_global.csv), the compiled cell had six vertices including an edge of length $7.78\times10^{-6}$. JAX had five. The long axes differed by $26.49^\circ$ modulo $180^\circ$. With the exact covariance of uniform polygon area the difference was $0.00286^\circ$. The orange and green segments in the figure join the daughter sites computed with these two rules. The [hierarchical control](../output/moving_interface/axis/vertices/shapes_five.csv) had the same issue, with the backends reversed.

The [intervention](../studies/moving_interface/split_axis.py) changes which measure defines the principal axis, preserving the center, separation prescription, split and merge criteria, and conservative remap. For area or perimeter, integrate $C=\langle xx^T\rangle-\langle x\rangle\langle x\rangle^T$ over triangles or edges. Subdividing an edge leaves either tensor unchanged. Their eigenvectors can still be sensitive when the two eigenvalues approach equality.

| Change at $N=32$ | Site gap after step 55, global / hierarchy | Final velocity difference, global / hierarchy |
|---|---:|---:|
| Standard vertex rule | 0.02378 / 0.02349 | 0.9959% / 0.9529% |
| Area rule only for parent 208 at step 55 | 0.000093 / 0.000074 | 0.0213% / 0.7605% |
| Area rule for all splits at step 55 | 0.000093 / 0.000074 | 0.0159% / 0.0152% |
| Area rule throughout | 0.000093 / 0.000074 | 0.4921% / 0.0130% |
| Perimeter rule throughout | 0.000093 / 0.000074 | 0.0175% / 0.0349% |

Correcting just that one split eliminates the immediate jump. It cannot determine all the later discrete choices. At [$N=64$](../output/moving_interface/axis/summary_64.csv), the perimeter rule cut the global velocity discrepancy from 0.763% to $2.56\times10^{-5}$%. At [$N=128$](../output/moving_interface/axis/summary_128.csv), it raised the hierarchical discrepancy from $7.74\times10^{-5}$% to 0.888%. The projected density errors against the 1D reference at $N=128$ remained between 1.071% and 1.076% across all three rules and both backends. The original vertex rule remains in the driver to keep the timestep change isolated. The area and perimeter rules are experiments. The [test directory](../studies/moving_interface/README.md) also includes controls that synchronize the physical remapping times separately for each rule.

### Separating the clock from the split and merge decisions

With times supplied by the hierarchy at $N=128$, the area rule gave an unusually small [velocity difference](../output/moving_interface/axis/controls_128.csv) of 0.000300% between clocks, compared with 0.686% for the original rule. Each rule selected its own event times. To test sensitivity to that choice I prescribed the times before evolving either solution,

$$
 M=5N/8,\qquad t_j=(j-\eta)T/M,\qquad j=1,\ldots,M-1,\qquad \eta=0,\tfrac12 .
$$

The [36 scheduled runs](../studies/moving_interface/axis_schedule.py) use the ordinary local CFL limits and shorten the last interval before each event. The code calls the two-clock hydro integrator directly, so there is no additional five-step adaptation constraint. Both clocks use the same event times. Each initially decides for itself which sites to replace. At $N=128$ the area rule gave velocity differences of 0.00199% and 0.736% on the two schedules. Its apparent advantage depends on the schedule.

I then used the production vertex rule and [replayed the actual decisions](../studies/moving_interface/axis_replay.py). At every remap, take only the removed cell indices and the inserted coordinates from one run. Remap the other run's own gas conservatively to its resulting mesh. Retained sites keep their own trajectories and both clocks choose their own intervening CFL steps. Repeat with the direction reversed. Before each replayed event, corresponding generator positions differed by at most 0.00271 local widths over all 12 comparisons.

![Clock differences when matching event times alone or also replaying actual removals and insertions](../output/moving_interface/figures/replay.png)

| $N$ | Schedule | Independent velocity difference | Replay global choices | Replay hierarchical choices |
|---:|---|---:|---:|---:|
| 32 | Regular | 4.427% | 0.0252% | 0.0219% |
| 32 | Earlier | 0.620% | 0.0113% | 0.0243% |
| 64 | Regular | 0.00234% | 0.00131% | 0.00131% |
| 64 | Earlier | 2.318% | 0.00291% | 0.00299% |
| 128 | Regular | 0.364% | 0.000828% | 0.000824% |
| 128 | Earlier | 0.149% | 0.000672% | 0.000714% |

The [regular](../output/moving_interface/axis/actions/summary_0.csv) and [shifted](../output/moving_interface/axis/actions/summary_0.5.csv) replays show how an adaptive run amplifies small differences in integration. At $N=64$ on the shifted schedule, the density difference fell from 0.1954% to at most 0.000186%. Matching event times alone can leave different sites in the two calculations. Matching the decisions and positions isolates the remaining difference for that particular remeshing history. This control does not select an optimal history or establish the cause of the earlier disk discrepancy.

## Transport across a changing boundary

The usual local CFL criterion can promote both sides of a shock to the fast clock. A small error then says little about shock transmission through the cut. The [crossing experiment](../studies/moving_interface/forced.py) makes the fast region $r<2$ plus a neighbor ring on an initially uniform mesh. At each synchronization the minimum global CFL bound of all three solutions sets $H$. The controls advance the full mesh once by $H$ or five times by $H/5$. The hierarchy uses both clocks. All three check the local timestep again on each actual step.

* At $N=64$ the [Sod shock](../output/moving_interface/forced/sod_64.csv) lay between the centers of a fast–slow pair 2,706 times in the interior column. Counts include repeated encounters. There were 304 cut-face appearances or disappearances. The density errors were 0.8197% for long steps, 0.8233% for short steps and 0.8245% for the hierarchy.
* The [spherical blast](../output/moving_interface/forced/blast_64.csv) registered 18,115 encounters with a pressure ratio above 1.5 and 281 cut-face changes. Projected density errors were 1.7925%, 1.7799% and 1.7909% in the same order.
* A smooth shearing free stream stayed uniform to roundoff in the separate area test above. In a [freely moving uniform flow](../output/moving_interface/rz/uniform_128_five.csv) the maximum final primitive error was $2.35\times10^{-14}$ at $N=128$.

With the ordinary scheduler at $N=128$, the Sod density errors were 0.4725% and 0.4736% of the left-state density. The finest shock tube required four rejected intervals in the hierarchy because the predictor volume would have been nonpositive. The accepted global and hierarchical steps flagged 12 and 9 cell updates for HLLE respectively. The sound-pulse density errors were 3.699% and 3.732% of the analytic perturbation. The [60 hydro runs](../output/moving_interface/results.csv) used identical paired initial states, had peak normalized mass, angular momentum and energy residual $1.06\times10^{-15}$ or less, and required no heat redistribution.

### A physical wall can produce a separate pileup

The contact test translates a radius-0.5 sphere of density 10 through gas of density 1 at $v_z=1$ and $p=0.6$. Its center moves from $z=1.35$ to 2.85. The exact solution has uniform pressure and velocity. Both the initial and final reference masses are integrated over the Voronoi rings.

The original mesh stopped abruptly on the fixed physical reservoir. In the [unmodified wall test](../output/moving_interface/rim/raw) at $N=32$ the maximum absolute pressure error reached 4.65 globally and 4.30 hierarchically. I stopped that variant before completing $N=64$. For this through-flow test only, multiply the mesh velocity by $s^2(3-2s)$ with $s=\mathrm{clip}[(5-r)/1.5,0,1]$. Gas fluxes and the entire $r\le3.5$ interior are unchanged. The outer mesh prescription in the cooling-flow driver has not changed.

With this boundary treatment the $N=128$ pressure and velocity errors stayed below $4\times10^{-13}$ at the final time. The hierarchy saw 37,313 fast–slow density jumps greater than unity. Diffusion of the contact remains substantial. The integrated absolute density errors were 19.56% and 19.48% of the **excess** mass. Pressure balance alone does not establish a sharply resolved contact.

## A rotating control with an exact equilibrium

The [rotating atmosphere](../studies/moving_interface/rotation.py) removes radiative losses, mass dropout, accretion and remapping. In code units choose

$$
 \Phi=\tfrac12(\Omega^2R^2+z^2),\qquad
 v_\phi=\Omega R,\quad \Omega=0.5,\qquad
 p=\rho=\exp(-z^2/2),\qquad v_R=v_z=0 .
$$

Centrifugal acceleration cancels radial gravity and $\partial_z p=-\rho z$. The initial states sample the analytic solution at cell centroids. The mesh regularizes freely, with an eightfold finer central patch to create distinct local timesteps. The end time is one inverse vertical frequency. No analytic equilibrium subtraction is used in the accelerated solver.

For a closed wall define the measured height and vertical virial balance by

$$
 H_{\rm rms}^2=\frac{\sum_i m_i z_i^2}{\sum_i m_i},\qquad
 S_z=\frac{\sum_i(p_i V_i+m_i v_{z,i}^2)-\sum_{\rm wall}z_f p_f n_{z,f} A_f}
 {\sum_i m_i z_i^2}.
$$

The pressure on the spherical surface contributes to the balance. In the continuum equilibrium $S_z=1$. Finite volume quadrature and truncation of the atmosphere give a measured initial height near 0.9574. The reported changes are $H_{\rm rms}(1)/H_{\rm rms}(0)-1$ and $S_z(1)-S_z(0)$.

A prescribed analytic wall pressure is a poor closure for the tenuous polar cells. [All 4,688 flagged cell updates](../output/moving_interface/rotation/trace/locations.csv) over the two clocks and four resolutions touched the physical wall and none touched a clock cut. The mass weighting of the two diagnostics hides large local velocity errors in this variant.

For the [reflecting control](../output/moving_interface/rotation/reflecting) the gas has zero normal flux. Extrapolate the local pressure by $\exp[(z_i^2-z_f^2)/2]$ and apply the pressure ratio from the symmetric normal Riemann problem at the owner's Mach number. Changes in the gas state now influence the wall force. At $N=32,64,128$ neither clock needed a retry, a flagged HLLE cell or a heat transfer.

| $N$ | Global height drift | Hierarchical height drift | Absolute gap in height drift | Absolute gap in support drift |
|---:|---:|---:|---:|---:|
| 32 | $1.1244\times10^{-4}$ | $1.1236\times10^{-4}$ | $8.54\times10^{-8}$ | $1.21\times10^{-7}$ |
| 64 | $2.4389\times10^{-5}$ | $2.4405\times10^{-5}$ | $1.58\times10^{-8}$ | $4.58\times10^{-8}$ |
| 128 | $6.0718\times10^{-6}$ | $6.0710\times10^{-6}$ | $8.45\times10^{-10}$ | $5.43\times10^{-9}$ |

At $N=128$ the final mass-weighted RMS vertical velocities were $1.1493\times10^{-4}$ and $1.1489\times10^{-4}$. The close agreement holds for this smooth equilibrium and this duration. It leaves open the behavior of a radiating interface over many orbits.

The deliberately coarse $N=16$ reflecting hierarchy rejected 20 intervals because predicted ghost pressure could become nonpositive. Replacing those predictions with the initial primitive state, or limiting the extrapolation toward that state, eliminated retries but increased the relative density difference from $7.03\times10^{-5}$ to $9.11\times10^{-5}$ and introduced a small heat redistribution. The accepted implementation keeps the global retry. The prescribed and reflecting walls are benchmark choices only.

## Scope and verification

The active hydro implementation supports one fast and one slow level. It does not use a time bin per cell or a general signal-arrival wakeup tree. A large, fragmented fast set can leave little work to skip. A short-lived face entirely between two sampled geometries is not integrated explicitly. Refinement is synchronized and can change future trajectories. A restart from the older accelerated solver warns about the changed limiter and clock interface.

The [184 selected tests](../output/moving_interface/logs/regression.log) cover 1D and 2D regression cases, compiled and JAX fluxes, moving ghost cells, face changes, rollback, conservation and restart. [Eight axisymmetric CT control runs](../output/moving_interface/ct) compare the reference and accelerated geometry at $N=16,32$ on a torsional Alfvén wave and a magnetic blast. The peak normalized flux imbalance $\max_i|\sum_f\Phi_{if}|/\sum_f|\Phi_{if}|$ was $1.72\times10^{-16}$ or less. I also reconstructed boundary chains and independently summed the stored face fluxes. CT still uses a single clock. The 3D and production cooling-flow runs stayed stopped.
