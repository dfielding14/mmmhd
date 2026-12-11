# Refinement, overcooling and momentum

**The hot-gas energy target matters more than the name of the refinement scheme in the smooth sphere.** At 8.36–8.45 million cell updates the thermal run's ambient momentum error is $+0.59\%$, versus $-9.73\%$ with mass targeting. Giving the tracer criterion the same hot-gas energy target as the thermal run yields $+0.33\%$ at 6.24 million updates. The magnetized 2D and 3D experiments below test which parts of this conclusion carry over into a multiphase medium.

All numbers below are in code units. Each wind injects $L=10$ for $t=0.05$, adding $0.5$ in energy and $1/3000$ in mass at rest. The source radius is $0.04$, the injected temperature is $1000$, and $\gamma=5/3$. The gas cools above $T=4$ at a volumetric rate $3000\rho^2$. After reaching that branch it relaxes toward $\mathrm{clip}(\rho^{-2},0.25,4)$ on a time of $0.025$. This idealized law permits thermal instability and rapid cooling in mixed gas. It has no dimensional calibration.

## Metrics

Each adaptive run has its own no-wind control with the same initial data, cooling, transport, mesh policy and refinement targets. Let $\Delta$ denote wind minus control and $f_i$ the ejecta mass fraction.

$$
\eta_E=\frac{\Delta E_{\rm total}}{Lt}
=1-\frac{\Delta E_{\rm radiated}-\Delta E_{\rm heating}}{Lt},
\qquad
p_{\rm amb}(<R)=\Delta\sum_{r_i<R}(1-f_i)\,\mathbf p_i\cdot\hat{\mathbf r}_i .
$$

Here $R=0.3$ and the cell centroid defines membership. Inward motion counts negatively. Momentum is measured in the source frame. The sum is a scalar and can increase even when the total Cartesian momentum is conserved. Both kinetic energy and momentum differ from the ejecta-fraction-weighted pressure work in the older histories. That work is sensitive to the tracer profile. The main comparisons below use momentum directly.

Work is $\sum_k N_k$ over **accepted wind steps**, counting cells before each update. The no-wind controls, rejected trials, JAX compilation and the details of tessellation cost are excluded from that count. Histories include CPU and wall seconds, with a discarded first step to warm the initial JAX kernels. Several runs shared the machine. Treat elapsed times as records of these runs, not serial speed measurements.

## Spherical hydrodynamics at matched cost

![Errors, retention and the temperature profiles at matched cost](../output/radial_convergence/convergence.png)

[Vector figure](../output/radial_convergence/convergence.pdf) · [Matched runs](../output/radial_convergence/matched.csv) · [Full adaptive sequence](../output/radial_convergence/summary.csv) · [Fixed-grid sequence](../output/radial_convergence/reference.csv)

The ambient medium starts uniform and stationary with $\rho=P=1$ on $0\leq r\leq0.5$. Both boundaries reflect and insulate. The wind excavates its own cavity. There is no magnetic field, viscosity, source insertion or merge protection in this experiment. The imposed thermal diffusivity is $\chi=10^{-4}$, so $\kappa=\rho\chi/(\gamma-1)$. [El-Badry et al.](https://arxiv.org/abs/1902.09547) motivate resolving the conducting, cooling interface in spherical bubbles. The continuous source and constant diffusivity here define a controlled numerical test.

The [Eulerian reference](../movingmesh/benchmarks/radial_convergence.py) independently implements fixed-volume spherical PLM, generalized monotonized central slopes, HLLE fluxes and RK2. It shares the thermal source law and initial radial volumes with the moving solver. The moving code uses minmod PLM, moving-face HLLC, RK2 and adaptive shells. Both advect the tracer with the upwind mass flux. The stationary no-wind state on the fixed grid is analytic.

| Fixed shells | Ambient radial momentum | Retention |
|---:|---:|---:|
| 1,024 | 0.08608491 | 67.473% |
| 2,048 | 0.08821755 | 69.307% |
| 4,096 | 0.08914771 | 70.034% |
| 8,192 | 0.08941122 | 70.234% |
| 16,384 | 0.08945952 | 70.272% |
| 32,768 | **0.08946173** | **70.277%** |

The finest reference took 648,631 steps. Its energy residual was $-8.52\times10^{-15}$. The final doubling changed momentum by $0.0025\%$ and retention by $0.0047$ percentage points. This comparison measures sensitivity to grid spacing. It does not bound errors shared by both solvers.

The following limited-linear runs are the samples nearest 8.5 million updates for each scheme. The two mixed criteria use $T_\star=10$. The tracer weight ramps from zero to one over $0\leq f\leq0.1$.

| Target | Initial shells | Updates, millions | CPU seconds | Retention | $p_{\rm amb}$ | Error | Shells across interface |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mass | 2,272 | 8.385 | 13.29 | 62.61% | 0.080756 | −9.73% | 3 |
| Thermal | 1,044 | 8.417 | 22.17 | 70.47% | 0.089992 | +0.59% | 10 |
| Hybrid | 2,152 | 8.364 | 16.57 | 68.06% | 0.086614 | −3.18% | 2 |
| Tracer | 2,192 | 8.447 | 16.62 | 67.47% | 0.085752 | −4.15% | 2 |

In [four warm sequential replays](../output/radial_convergence/timing.csv) per target, median wall times were 15.57 s for mass, 20.12 s for thermal, 13.26 s for hybrid and 13.50 s for tracer. Other activity on the machine was substantial. The ranges overlap widely, for example 5.44–22.30 s for mass and 7.55–31.19 s for thermal. The replay checked exact agreement in generators, volumes, conserved variables, tags, pressure work, initial-condition ID and update counts.

The interface width is the distance between the outermost $T=100$ and $T=5$ crossings, interpolated in $\log T$ at the last output. The table counts shell centroids between them. The fixed-grid width is $0.001358$ over 89 shells. Thermal targeting measures $0.001344$. Mass targeting spreads the transition over $0.01086$ with just three centroids. A similar apparent width from a two-cell transition is weak evidence of convergence.

As a second resolution diagnostic, use the outermost hot shell ($T>4$) and estimate the distance heat can diffuse in one local cooling time,

$$
\frac{\ell_{\rm diff}}{\Delta r}
=\frac{1}{\Delta r}\sqrt{\frac{\chi T}{(\gamma-1)\,3000\rho}}.
$$

This uses the local thermal energy divided by the hot-branch loss rate. The actual cooling law changes below $T=4$. The ratio is 27.4 on the finest fixed grid, 3.46 for the matched thermal run, and 0.55, 0.89 and 0.81 for mass, hybrid and tracer. Only the thermal run resolves this length with several shells at the matched budget.

At matched work the central mass-targeted shell reaches $r=0.1305$. It dilutes the source across a volume roughly 35 times larger than the injection sphere. The thermal run's innermost shell ends at $0.0188$, with four shells intersecting the source. Resolving the injection and the interface both change the solution. This comparison alone cannot assign a fraction of the error to either effect.

Changing the remap order alone gives no consistent reduction in momentum error. At 2,048 initial shells the constant and linear mass-target runs are respectively 8.58% and 10.51% low. At 4,096 the errors are 4.77% and 4.73% low. For thermal targeting both methods are already within 0.3% at 2,048. The target determines whether there are enough cells on which to reconstruct a gradient.

### How much work gives 1% accuracy in momentum?

For each limited-linear sequence the table gives the first **sampled** resolution at which that run and every finer run in the sequence are within 1% of the fixed-grid result. This is a test of the sampled points only. The thermal run at 256 shells passes individually and the one at 512 misses, so 256 would be a misleading threshold. The $T_\star=1$ row uses the same hot-gas target as thermal refinement.

| Target | Initial shells | Updates, millions | Momentum error | Interface centroids |
|---|---:|---:|---:|---:|
| Mass | 12,288 | 922.17 | −0.802% | 6 |
| Thermal | 768 | 4.34 | +0.979% | 7 |
| Hybrid, $T_\star=10$ | 6,144 | 130.85 | −0.573% | 6 |
| Tracer, $T_\star=10$ | 6,144 | 130.81 | −0.783% | 6 |
| Tracer, $T_\star=1$ | 256 | 0.34 | +0.434% | 1 |

Even at **16,384 initial shells**, mass refinement puts a single shell over the entire source, out to $r=0.0845$. The run reaches $-0.364\%$ in momentum after 2.138 billion updates. Its interface remains 71% too wide, at $0.002328$. For the default hybrid and tracer settings at 8,192 shells, momentum errors fall to $-0.296\%$ and $-0.532\%$, with respective widths of $0.001336$ and $0.001315$.

### Independent pressure impulse

The spherical momentum equation, integrated to the outer wall $R_b$, gives

$$
\frac{dP_r}{dt}=8\pi\int_0^{R_b}rP(r)\,dr-4\pi R_b^2P_{\rm wall}
=8\pi\int_0^{R_b}r[P(r)-1]\,dr .
$$

The last equality applies while the wall remains unperturbed, which [the replay](../movingmesh/benchmarks/radial_impulse.py) checks at every output. The wind injects zero momentum. The replay independently integrates the pressure of each shell against $d(4\pi r^2)$, then uses the trapezoidal rule in time. It recovers the final arrays bit for bit and compares the pressure impulse to **all** gas momentum before subtracting ejecta.

| Target | Pressure impulse | Total $P_r$ | Ejecta $P_r$ | Relative discrepancy |
|---|---:|---:|---:|---:|
| Mass | 0.081715 | 0.081748 | 0.000993 | −0.040% |
| Thermal | 0.091431 | 0.091464 | 0.001472 | −0.036% |
| Hybrid | 0.087974 | 0.088038 | 0.001424 | −0.072% |
| Tracer | 0.087096 | 0.087166 | 0.001414 | −0.081% |

Ambient momentum outside $r=0.3$ is below $6\times10^{-17}$ in magnitude in all four cases. The small impulse discrepancy includes finite time sampling and the piecewise-constant pressure quadrature. The solver itself uses both RK stages and a pressure-slope correction. [Impulse data](../output/radial_convergence/impulse.csv)

### Comparing the same thermal target

Let $m_0$ and $e_0$ be the initial mean mass and mean thermal energy per cell. The thermal criterion uses $e/e_0$. The hybrid criterion uses $\max(m/m_0,e/e_\star)$, with $e_\star=m_0 T_\star/(\gamma-1)$. The tracer criterion multiplies the energy term by $\min(1,f/0.1)$. Thus **the default $T_\star=10$ gives ten times the pure thermal energy target** in this initially uniform sphere. Differences between the default schemes mix two effects, where the energy criterion applies and how tightly it is set.

At $T_\star=1$ the two energy targets coincide. At 1,024 shells the unrestricted hybrid reproduces the pure thermal run bit for bit in the final generators, volumes, conserved variables, tag and pressure work. The tracer condition changes the result.

| Initial shells | Thermal momentum error | Tracer momentum error | Thermal retention | Tracer retention | Thermal updates, M | Tracer updates, M |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | −5.564% | −8.608% | 62.61% | 62.15% | 0.10 | 0.08 |
| 192 | −1.653% | −2.159% | 66.51% | 68.05% | 0.23 | 0.18 |
| 256 | +0.879% | +0.434% | 69.01% | 70.00% | 0.41 | 0.34 |
| 320 | +0.963% | −0.379% | 69.71% | 69.23% | 0.70 | 0.55 |
| 384 | +0.923% | +0.425% | 70.12% | 70.60% | 0.96 | 0.78 |
| 512 | +1.132% | −0.032% | 70.72% | 70.14% | 1.86 | 1.46 |
| 768 | +0.979% | +0.270% | 70.52% | 70.54% | 4.34 | 3.39 |
| 1,024 | +0.638% | +0.330% | 70.51% | 70.48% | 8.15 | 6.24 |
| 2,048 | +0.274% | +0.251% | 70.36% | 70.40% | 38.56 | 26.97 |
| 4,096 | +0.088% | +0.009% | 70.32% | 70.31% | 194.80 | 148.03 |

For the equal-cap pair at 1,024 shells, the four warm replays gave median wall times of 31.10 s (28.91–34.87 s) for thermal and 25.71 s (22.34–26.40 s) for tracer.

The tracer runs stay within 1% of the reference momentum from 256 shells onward in this sample. At 1,024, 2,048 and 4,096 shells they require 23%, 30% and 24% fewer updates. They sample the $T=100$ to $5$ band more sparsely, with 6, 13 and 37 shell centers versus 11, 22 and 45. At 256 and 512 shells the small momentum errors accompany just one and two centers in the band. At 4,096 shells the tracer and thermal widths are $0.001366$ and $0.001368$, respectively, both within 1% of the reference. The integral approaches the reference earlier than the temperature profile. [Data including default thresholds](../output/radial_convergence/energy_cap.csv)

### Can adding generators at the source rescue the mass criterion?

![Coverage, momentum error and computational cost with and without source insertion](../output/radial_convergence/source_mesh.png)

[Vector figure](../output/radial_convergence/source_mesh.pdf) · [All 12 wind and control pairs](../output/radial_convergence/source_mesh.csv)

Start every run with the same 1,024 uniform shells. The standard run has no source protection. The second run forbids merging generators inside the source. The last also fills gaps every five steps on a lattice with half the initial spacing. All four targets use their default normalizations. The following arrows compare standard adaptation with insertion.

| Target | Shells touching source | Shells across interface | Retention | Momentum error | Updates, M |
|---|---:|---:|---:|---:|---:|
| Mass | 1 → 106 | 3 → 2 | 55.89% → 50.85% | −15.88% → −22.32% | 1.13 → 16.50 |
| Thermal | 5 → 107 | 11 → 10 | 70.51% → 70.40% | +0.64% → +0.37% | 8.15 → 20.16 |
| Hybrid | 1 → 113 | 2 → 1 | 63.22% → 62.69% | −9.35% → −10.39% | 1.31 → 16.78 |
| Tracer | 1 → 112 | 2 → 2 | 63.59% → 62.83% | −7.66% → −9.61% | 1.25 → 16.77 |

**Resolving the launch region alone is insufficient.** The inserted mass run spent 14.6 times the updates of the standard mass run. It added 3,257 generators and performed 3,738 merges. The final transition width of $0.0263$ is still 19 times the fixed-grid width. The source-overlap estimate of the net cooling loss actually decreased from 0.00371 to 0.00271, while total net cooling increased by 0.0252. This points to losses outside the source. The overlap estimate assumes uniform cooling within a straddling cell. It cannot cleanly separate all physical and numerical mixing processes.

## Conservative remapping

The default is still a piecewise-constant donor. For `--remap-order 2`, [linear_parts](../movingmesh/remapping.py) uses the intersection moments of old cell $i$ and new cell $j$ for a [conservative remap](https://www.sciencedirect.com/science/article/pii/S0021999102000335). For a density such as mass per volume, use the intersection centroid $\mathbf c_{ij}$ and volume $V_{ij}$,

$$
U'_j=\sum_i V_{ij}\left[\frac{U_i}{V_i}
    +G_i(\mathbf c_{ij}-\bar{\mathbf c}_i)\right],
\qquad
\bar{\mathbf c}_i=\frac{\sum_j V_{ij}\mathbf c_{ij}}{\sum_j V_{ij}} .
$$

The donor weights are normalized after checking coverage. Centering on the measured first moment makes the slope contribution sum to zero even with rounded intersections. Spherical shells use the $4\pi r^2\,dr$ measure. Planar and spatial cells use periodic polygons and polyhedra in the donor's coordinate chart.

Velocities and ejecta fractions are specific quantities. Given the reconstructed overlap masses $m_{ij}$, use a **mass-weighted** center for each such quantity $s$,

$$
s_{ij}=s_i+G_{s,i}(\mathbf c_{ij}-\bar{\mathbf c}_{m,i}),
\qquad \bar{\mathbf c}_{m,i}=\frac{\sum_j m_{ij}\mathbf c_{ij}}{m_i}.
$$

One slope factor per component and donor bounds the overlap values by the neighboring extrema and keeps $\sum_j m_{ij}s_{ij}=m_i s_i$. The energy fit is in the donor rest frame. The inverse transformation includes the momentum change to preserve lab-frame total energy. If any overlap would have nonpositive internal energy the code drops all slopes for that donor. For MHD the receiving state must also pass a pressure check after rebuilding the field. Mixing streams into one cell can still convert kinetic energy to heat.

### Why the velocity limiter matters

The first implementation bounded momentum density in the donor rest frame. A dense neighbor could still give a dilute donor an excessively steep velocity gradient. In a [five-layer regression](../tests/test_remap.py) the input velocities span 0 to 2. The initial split gave $-0.726$ to $2.258$ in spherical geometry. The corrected remap satisfies the bounds in 1D, 2D and 3D, conserves all integrals and preserves a tracer fraction proportional to velocity.

I also replayed the 1,024-shell mass-targeted wind with generator insertion. The largest excursion of an overlap velocity outside its donor neighborhood fell from 34.57 to $1.07\times10^{-14}$. The cumulative signed kinetic-energy change from splits and merges went from $+0.718$ to $-0.0245$. The sum of absolute changes went from 4.17 to 0.149. The injected energy is 0.5. Repeated conversions between kinetic and internal energy can exceed the injected energy cumulatively even when the total-energy residual is tiny. Both runs closed the budget to $3\times10^{-15}$. [Diagnostic data](../output/radial_convergence/remap_audit/summary.csv) · [Original history](../output/radial_convergence/remap_audit/momentum_density.npz) · [Corrected history](../output/radial_convergence/remap_audit/specific_velocity.npz)

## What the remap changes in 2D

![Kinetic-energy change at fixed events, and independently evolved winds with synchronized controls](../output/remap_comparison/synchronized/remap.png)

[Vector figure](../output/remap_comparison/synchronized/remap.pdf) · [Results and budgets](../output/remap_comparison/synchronized/summary.csv) · [Replays](../movingmesh/analysis/compare_remap.py)

The $48^2$ magnetized multiphase experiment starts from the [same archived ISM](../output/mhd_validation/ism48/initial.npz) in every run. It uses source insertion, isotropic $\kappa=10^{-4}$ and dynamic viscosity $\mu=10^{-4}$. The constant-remap replays of the original winds and free-running controls reproduce every pre-existing saved array bit for bit. For the table below each control takes its wind's exact timesteps. This puts the mesh decisions on the same physical clock.

For each accepted split, merge or insertion, evaluate both remaps on the **same** input state and exactly the same old and new meshes. The first result below is the cumulative kinetic-energy loss from these paired evaluations along the original trajectory, after subtracting the corresponding control loss and dividing by the injected energy. The other columns allow each remap to drive its own subsequent evolution. Arrows go from piecewise constant to limited linear.

| Target | Kinetic loss at fixed events | Retention | Signed ambient momentum | Updates, millions |
|---|---:|---:|---:|---:|
| Mass | 8.77% → 2.88% | 33.61% → 38.15% | 0.05922 → 0.06718 | 1.64 → 2.32 |
| Thermal | 0.021% → −0.007% | 67.03% → 67.13% | 0.08179 → 0.08157 | 3.04 → 3.04 |
| Hybrid | 5.03% → 2.36% | 39.15% → 40.66% | 0.06394 → 0.06659 | 1.88 → 2.36 |
| Tracer | 8.98% → 2.93% | 33.85% → 39.27% | 0.05846 → 0.06757 | 1.71 → 2.34 |

Linear remapping cuts the instantaneous mass-target kinetic loss by 67%. The freely evolving mass run gains 13.4% in ambient radial momentum and spends 41% more cell updates. Its retention still trails the thermal run by 29.0 percentage points. Of this gap, 25.6 points come from greater excess radiative loss and 3.4 from a larger reduction in background heating. The thermal run transfers 21.4% more signed momentum and uses 31.3% more cell updates than the linear mass run.

The kinetic loss of 2.88% was measured at the original events. Along its own trajectory the linear mass run loses 4.42% of the input energy from resolved motion during remapping. This heat can subsequently do work or radiate. It cannot be added back to retention as a correction. Reconstructing a velocity gradient can also put a small amount of energy back into resolved motion. Control subtraction can change the sign of a small loss.

Allowing the [controls to choose their own timesteps](../output/remap_comparison/summary.csv) changes final retention by at most 0.61 percentage points and signed momentum by at most 0.00061. Increasing the aperture to 0.4 changes the synchronized result by at most 0.000083. Across all 24 trajectories, the largest energy residual was $2.0\times10^{-15}$ and the largest relative magnetic flux imbalance was $2.44\times10^{-16}$.

## Magnetized multiphase bubbles in 3D

The [3D solver and validation](CT3D.md) use HLLD, PLM, moving-mesh RK2 and vector-potential constrained transport. The periodic unit cube begins with pressure one and a lognormal density perturbation of amplitude 0.05 in $\ln\rho$. The initial field is $(0.25,0.07,0.10)$, so the initial plasma beta is $2P/B^2\simeq25.8$. The driver has amplitude 2, correlation time 0.2 and seed 7. The box uses thermal-energy refinement and evolves to 0.6, including thermal instability, parallel conductivity $\kappa_\parallel=10^{-4}$, zero explicit perpendicular conductivity and dynamic viscosity $\mu=10^{-4}$. The same transport coefficients apply during the wind.

Each experiment clears gas with centroid radius below 0.07 to $\rho=0.01$, $P=1$ and zero velocity. The magnetic field threads the launch region. These initial conditions include a hot cavity. The uniform 1D sphere has no such cavity. All four 3D winds start from identical arrays **within each setup**, switch off turbulent driving, inject continuously, and use limited-linear remapping and source insertion. Adaptation and source insertion are also active in their controls. The pressure work weighted by ejecta fraction is saved for comparison only.

### Does preparing the mesh change the ISM?

![The initial multiphase medium for each launch](../output/mhd3d/preparation.png)

[Vector figure](../output/mhd3d/preparation.pdf) · [Phase fractions](../output/mhd3d/preparation.csv)

The two evolved cases keep the generators and all exterior conserved variables of their respective parents. The $16^3$ and $24^3$ boxes share the forcing coefficients and forcing clock. Each has its own small-scale density perturbations, mesh and turbulent response. The two projected cases conservatively remap the same evolved $16^3$ state to jittered lattices before clearing the cavity. This changes the amount of mixed gas and which cells the cavity intersects. Projection cannot restore the fine structure of an ISM evolved at higher resolution.

| Starting mesh | Actual cells | Mass at $T<0.5$ | Mass at $0.5\le T\le2$ | Effective cavity radius |
|---|---:|---:|---:|---:|
| Evolved $16^3$ | 4,002 | 76.92% | 6.20% | 0.0753 |
| Evolved $24^3$ | 13,661 | 79.77% | 3.99% | 0.0701 |
| $16^3$ parent projected to $16^3$ | 4,096 | 37.33% | 52.15% | 0.0781 |
| $16^3$ parent projected to $24^3$ | 13,824 | 49.82% | 37.85% | 0.0766 |

The evolved $16^3$ parent contains 0.7688 units of cold mass before clearing. The remap to $24^3$ followed by clearing leaves only 0.4970. The cavity removes at most 0.00233 in total mass in that preparation. Most of the loss of cold gas is due to mixing during projection. The projected run therefore provides a sensitivity test to the initial medium. A convergence comparison requires keeping the evolved mesh or starting from the same smooth continuum initial condition.


### Which signal belongs to the wind?

A change in global timestep also changes how often the code attempts to insert, split and merge generators. In a turbulent medium, changing this cadence alters numerical mixing and the heating and cooling of the unperturbed ISM. I therefore ran **two controls per wind**. The default control evolves on its own stable timesteps. The synchronized control lands on every wind time, checks its own stability at every step and takes no wind energy or mass. The $16^3$ mass control needed a shorter step just after the 40th wind step. Controls can therefore take extra fluid steps while keeping mesh decisions on every fifth wind step. Their histories count and record all substeps. Matching the clock leaves the two meshes free to respond differently to the gas.

The table uses global retention and the same signed ambient momentum estimator as the 1D and 2D runs. At these coarse resolutions, whole cells can cross the measurement boundary as the mesh moves. I therefore also integrate the piecewise-constant momentum density over the sphere directly,

$$
p_{\rm vol}(<R)=\Delta\int_{|\mathbf x-\mathbf x_0|<R}
(1-f)\,\rho\mathbf v\cdot\frac{\mathbf x-\mathbf x_0}{|\mathbf x-\mathbf x_0|}\,d^3x .
$$

For each sampled point, the nearest periodic generator supplies the fluid state. The radial direction varies continuously across the cell. Wind and control use the same four independently scrambled Sobol point sets, with $2^{18}$ points per set inside radius 0.4 and seeds 9176 through 9179. The reported standard error is the sample standard deviation of the four paired estimates divided by two. This measures integration noise only. It leaves hydrodynamic truncation error and variability between ISM realizations unmeasured. The CSV files give both momentum estimates at radii 0.25, 0.30, 0.35 and 0.40. The finite-sphere energy columns include energy transport across the aperture. Only the whole periodic box has a closed energy budget.

![Effect of the control clock on retention and of the aperture on momentum](../output/mhd3d/controls.png)

[Control histories](../output/mhd3d/controls.pdf) · [Paired energy budgets](../output/mhd3d/controls.csv)

At $t=0.006$ the mass-target wind appears to retain **117.06%** using the independent control and **89.56%** using the synchronized control. The net injected energy is 0.06. For the independent control, extra heating exceeds extra radiation by 0.01023. This is a real difference between two numerically evolved backgrounds, and the energy budget closes. At $t=0.05$ the same two estimates are 50.03% and 48.32%. I use the synchronized controls below. They reduce this ambiguity but cannot remove differences in the actual faces, remaps or radiative losses.

### Four refinement rules on the evolved $16^3$ ISM

![Midplanes at the default targets](../output/mhd3d/native16/synchronized/slices.png)

[Default histories](../output/mhd3d/native16/synchronized/comparison.pdf) · [Default table](../output/mhd3d/native16/synchronized/summary.csv) · [Matched work](../output/mhd3d/native16/budget1400000/synchronized/summary.csv) · [Equal energy cap](../output/mhd3d/native16/equal_cap/synchronized/summary.csv)

| Targets | Refinement | Retention | $p_{\rm amb}$ | $p_{\rm vol}$ | $p_{\rm vol}(0.4)$ | Cells with $T>10$ | Wind updates (million) |
|---|---|---:|---:|---:|---:|---:|---:|
| Default | Mass | 48.32% | 0.07816 | 0.07657 | 0.07715 | 13 | 1.073 |
| Default | Thermal | 60.91% | 0.07605 | 0.07470 | 0.08039 | 311 | 2.255 |
| Default | Hybrid | 57.51% | 0.08659 | 0.08489 | 0.08765 | 51 | 1.459 |
| Default | Tracer | 57.36% | 0.08717 | 0.08534 | 0.08658 | 40 | 1.380 |
| Matched work | Mass | 46.47% | 0.07550 | 0.07496 | 0.07499 | 13 | 1.408 |
| Matched work | Thermal | 56.07% | 0.08030 | 0.07822 | 0.07973 | 145 | 1.457 |
| Equal energy cap | Hybrid | 61.05% | 0.07492 | 0.07385 | 0.07966 | 314 | 2.627 |
| Equal energy cap | Tracer | 46.74% | 0.07279 | 0.07275 | 0.07450 | 161 | 1.778 |

**At default targets** the thermal run resolves the hot interior with 24 times as many cells and retains 12.59 percentage points more of the injected energy than the mass run. Yet their excess ambient kinetic energies inside $r=0.3$ are 0.07064 and 0.06999. The ordering of their momenta changes when the aperture grows from 0.3 to 0.4. The two capped schemes deliver more signed ambient momentum at both radii in this realization.

**At comparable work** I targeted 1.4 million wind cell updates, accepting a 5% difference either way. The mass target was multiplied by 0.76 and the thermal target by 2.15. The hybrid and tracer runs already met the budget, so their default rows carry over. At $r=0.3$ their volume-integrated momenta exceed mass targeting by 13.3% and 13.9%. Thermal targeting exceeds it by 4.4%. At $r=0.25$ thermal targeting instead falls below mass targeting. The largest integration standard error at $r=0.3$ in this table is 0.000073. Aperture sensitivity is much larger.

**At equal hot-phase energy cap** I set $T_\star=(\gamma-1)E_{\rm th,tot}/M=0.933022$ for the two hybrids. That cap applies fully to the tracer rule only where $f\geq0.1$. The hybrid result then closely follows thermal refinement and requires 16.5% more updates. The tracer case retains only 46.74%, despite its large number of hot cells. Counting hot cells alone does not tell us how well the cooling interface is resolved. These single-seed cubes lack a resolved 3D reference. The ordering of measured momentum or retention therefore cannot establish the ordering of the errors.

Dedicated 3D timing replays are deferred. The counts above measure accepted cell updates. The histories also give CPU and wall seconds on a shared machine.

### Projected $24^3$ pilot

The four winds and independently stepped controls finished. The [synchronized controls were stopped](../studies/paused_3d/README.md) before completion and do not enter this table. The projected initial condition and the native $16^3$ mesh differ in preparation, so this is a separate pilot.

| Target | Retention | Volume-integrated $p_{\rm amb}(<0.3)$ | $p_{\rm amb}(<0.4)$ | Hot cells | Updates, millions |
|---|---:|---:|---:|---:|---:|
| Mass | 45.83% | 0.07177 | 0.07147 | 68 | 9.450 |
| Thermal | 60.38% | 0.06760 | 0.07654 | 1,310 | 12.709 |
| Hybrid | 57.14% | 0.07583 | 0.07893 | 212 | 10.117 |
| Tracer | 55.83% | 0.07693 | 0.07835 | 183 | 9.990 |

Thermal targeting retains 14.55 percentage points more energy than mass targeting. Their signed radial momenta change order between the two apertures. The largest quadrature standard error at $r=0.3$ is 0.000066. [Results](../output/mhd3d/run24/summary.csv) · [Histories](../output/mhd3d/run24/comparison.pdf) · [Slices](../output/mhd3d/run24/slices.pdf)


### Reproduce the 3D variants

After running the [four initial conditions](CT3D.md#start-a-run), execute these commands for the two variations on the evolved $16^3$ mesh. Each nondefault target gets a separate output directory. The commands with `--run` simulate fresh winds and controls and overwrite the corresponding histories. The commands without that option read existing histories.

```sh
python=.venv/bin/python
native=output/mhd3d/native16
for mode in "" --sync-controls; do
    "$python" -m movingmesh.analysis.compare_3d "$native" --run hybrid tracer --equal-cap $mode
    "$python" -m movingmesh.analysis.compare_3d "$native" --run mass --target-scale 0.76 $mode
    "$python" -m movingmesh.analysis.compare_3d "$native" --run thermal --target-scale 2.15 $mode
    "$python" -m movingmesh.analysis.compare_3d "$native" --equal-cap $mode
    "$python" -m movingmesh.analysis.compare_3d "$native" --budget 1400000 $mode
done
"$python" -m movingmesh.analysis.compare_setups
"$python" -m movingmesh.benchmarks.timing_3d
```

The work selector considers the standard target and completed `scale*/insert` trials only. It selects the closest wind update count for each scheme and fails if any is outside 5% of the budget. The cap experiment has its own directory and does not participate in that search. The timing replay reads each distinct selected wind on the evolved $16^3$ mesh, re-runs the same physical calculation in a temporary folder and checks the non-timing history and final state before recording the cost.

#### Replaying the archived 3D pilot exactly

I also rebuilt all four final driven fields of the projected $24^3$ comparison using the current mesh builder and the stored potentials. The largest absolute change was $7.22\times10^{-16}$ in any cell field component and $1.85\times10^{-18}$ in any face flux. Independent summation of the rebuilt final fluxes gave a maximum relative imbalance of $1.79\times10^{-15}$. This compares the two curl evaluations at fixed generator positions. An evolved trajectory can be more sensitive to roundoff.

The wind study began before the [periodic seam subtraction change](CT3D.md#geometry-and-the-discrete-constraint) for very thin shock tubes. Its paired controls use the **same** floating-point operation order as their winds. The final solver uses the improved subtraction for all new runs, including every test in [the standard suite](MHD_BENCHMARKS.md). The two formulas are algebraically equivalent. Small changes in roundoff can change subsequent adaptive trajectories. Use the current solver for new measurements. To time a replay of the original winds, apply the [one-hunk geometry patch](../output/mhd3d/pilot_geometry.patch) only to a temporary copy. Keep the project directory as the working directory so the script reads the archived histories.

```sh
archive=$(mktemp -d)
cp -R movingmesh "$archive/"
patch -d "$archive" -p0 <output/mhd3d/pilot_geometry.patch
PYTHONPATH="$archive" .venv/bin/python -P -m movingmesh.benchmarks.timing_3d
```


## Reproduce the radial and planar experiments

Run the commands below from the project root with the plotting and test dependencies installed. Simulation commands overwrite the corresponding case files. To rebuild the figures from the supplied histories, run just `movingmesh/analysis/compare_radial.py` and the two `movingmesh/analysis/compare_remap.py` commands without `--run`. The moving-grid suite includes a matched-work search, extra samples around the 1% threshold, and the separate source-mesh and equal-cap experiments.

```sh
python=.venv/bin/python
"$python" -m movingmesh.benchmarks.radial_convergence --reference 512 1024 2048 4096 8192 16384 32768
"$python" -m movingmesh.benchmarks.radial_convergence --moving 256 512 1024 2048 4096 8192
"$python" -m movingmesh.benchmarks.radial_convergence --moving 16384 --schemes mass
"$python" -m movingmesh.benchmarks.radial_convergence --orders 2 --moving 768
"$python" -m movingmesh.benchmarks.radial_convergence --orders 2 --schemes mass --moving 2272 12288
"$python" -m movingmesh.benchmarks.radial_convergence --orders 2 --schemes thermal --moving 128 192 320 384 896 1044
"$python" -m movingmesh.benchmarks.radial_convergence --orders 2 --schemes hybrid --moving 2152 6144
"$python" -m movingmesh.benchmarks.radial_convergence --orders 2 --schemes tracer --moving 2192 6144
"$python" -m movingmesh.benchmarks.radial_convergence --orders 2 --schemes hybrid --t-star 1 --moving 1024
"$python" -m movingmesh.benchmarks.radial_convergence --orders 2 --schemes tracer --t-star 1 \
    --moving 128 192 256 320 384 512 768 1024 2048 4096
"$python" -m movingmesh.benchmarks.radial_convergence --orders 2 --source-mesh protect --moving 1024
"$python" -m movingmesh.benchmarks.radial_convergence --orders 2 --source-mesh insert --moving 1024
"$python" -m movingmesh.analysis.compare_radial
"$python" -m movingmesh.benchmarks.radial_impulse
"$python" -m movingmesh.benchmarks.radial_timing
```

Run the timing script with the machine otherwise quiet. It repeats the matched winds in a temporary directory and checks that they reproduce the original dynamics. The fixed-grid reference and the moving runs both use the same cooling law. Changing that law requires rebuilding both.

```sh
"$python" -m movingmesh.analysis.compare_remap --run mass thermal hybrid tracer
"$python" -m movingmesh.analysis.compare_remap --run mass thermal hybrid tracer --sync-controls
"$python" -m movingmesh.analysis.compare_remap
"$python" -m movingmesh.analysis.compare_remap --sync-controls
```

The planar comparison reads the archived $48^2$ magnetized box and verifies the constant-remap replay against the originals in [the earlier MHD study](MHD_RESULTS.md). For the periodic cube, start with [the 3D setup and solver tests](CT3D.md). The failed velocity reconstruction is preserved as diagnostic data only. The runnable solver uses the corrected reconstruction.
