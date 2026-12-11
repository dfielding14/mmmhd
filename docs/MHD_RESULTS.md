# Planar moving-mesh MHD verification

For the subsequent 3D work, see [the CT method](CT3D.md) and [standard tests in two and three dimensions](MHD_BENCHMARKS.md).

**The largest relative magnetic flux imbalance was $2.18\times10^{-16}$ over 9,946 accepted steps in 24 runs.** The maximum occurred in the $96^2$ Orszag–Tang vortex. The test used double precision on CPU, with $\epsilon_{64}=2.22045\times10^{-16}$. This is an observed result for the runs below. The algebraic cancellation holds for any closed face graph in exact arithmetic.

See the [method and literature](MHD_PLAN.md), [run instructions](guide.md#ideal-mhd-with-constrained-transport), [benchmark code](../movingmesh/benchmarks/validate_mhd.py) and [figure PDF](../output/mhd_validation/mhd_validation.pdf).

![Magnetic field in the vortex, measured flux imbalance, wave convergence and a shock comparison](../output/mhd_validation/mhd_validation.png)

## What was measured

Each Voronoi face has one oriented flux $\Phi_f$. The Riemann solver uses $B_n=\Phi_f/|f|$ on both sides. With $s_{if}=+1$ for the cell the face points out of and $-1$ for its neighbor, define

$$
D_i=\sum_{f\in i}s_{if}\Phi_f,\qquad
\eta_i=\frac{|D_i|}{\sum_{f\in i}|\Phi_f|},\qquad
(\nabla_h\cdot B)_i=\frac{D_i}{V_i}.
$$

For a cell with every $\Phi_f=0$, set $\eta_i=0$. The acceptance threshold was $64\epsilon_{64}$. The last column below is dimensional, in field per length. It depends on cell size and field strength. A gradient computed from interpolated cell-centered fields uses a different divergence operator.

| Suite | Steps | Peak $\eta_i$ | Peak absolute divergence |
| --- | ---: | ---: | ---: |
| [15 source-free benchmarks](../output/mhd_validation/benchmarks.csv) | 3,745 | $2.1803\times10^{-16}$ | $5.289\times10^{-14}$ |
| [Turbulent box and eight wind/control runs](../output/mhd_validation/drivers.csv) | 6,201 | $2.1302\times10^{-16}$ | $5.037\times10^{-14}$ |

These are maxima over cells and recorded states, including the initial states. The figure takes the largest value in each 2% interval of elapsed simulation time. The benchmark budgets drifted by at most $3.56\times10^{-15}$ in any conserved integral. The driven energy budgets closed to $1.67\times10^{-15}$ after accounting for forcing, injection, cooling and heating.

**Independent check.** [Reloading all 25 snapshots](../output/mhd_validation/audit.log), including the prepared ISM, gave 66,029 cells and 197,943 faces. The audit checked the incidence of every vertex in each cell, periodic winding, the flux from the stored endpoints and the box-integrated field. Regrouping the serialized fluxes by cell and summing with `math.fsum` gave a maximum $\eta_i=9.18\times10^{-17}$. Rebuilding the mesh and field from the saved generators and potentials reproduced the face fluxes to $3.34\times10^{-16}$ absolute. Separate [stage checks](../output/mhd_validation/stages.log) included trial states before a flux retry for the blast, shock tube and a smaller vortex.

## Accuracy and shock robustness

For the fast wave and circularly polarized diagonal Alfvén wave, the entries are the largest of the volume-weighted $L^1$ component errors after one period, divided by the imposed amplitudes $10^{-5}$ and $0.1$. The Alfvén mesh starts with up to 18% jitter in each coordinate. Separate quarter-period tests check the direction and phase of propagation.

| Cells per side | Fast wave | Alfvén wave |
| ---: | ---: | ---: |
| 12 | 0.13438 | 0.22692 |
| 24 | 0.03809 | 0.04494 |
| 48 | 0.01165 | 0.01479 |
| 96 | 0.00324 | 0.00505 |

The orders between 48 and 96 are 1.85 and 1.55. At $96^2$ the largest Alfvén error is a spurious density perturbation, with absolute $L^1$ error $5.05\times10^{-4}$. The $B_z$ error is $4.23\times10^{-4}$. These measurements leave room to improve the accuracy on distorted meshes.

**Brio–Wu.** Two mirrored discontinuities keep the square periodic. The right half corresponds to $x_{\rm tube}=2(x-0.5)$ at $t_{\rm tube}=2t=0.1$. The reference uses a separate 4,096-cell Eulerian 1D solver with minmod PLM, two-wave HLL fluxes, RK2 and outflow boundaries. It is a numerical reference. The moving mesh broadens the sharp transitions.

| Moving mesh | Density $L^1$ | $B_y$ $L^1$ |
| --- | ---: | ---: |
| $32\times8$ | 0.04572 | 0.08265 |
| $64\times16$ | 0.02322 | 0.06648 |
| $128\times32$ | 0.01766 | 0.04314 |

- The [320 perturbed shock tubes](../output/mhd_validation/stretched_shocks.csv) cover four mesh shapes, 5%, 10%, 15% and 20% jitter and 20 seeds each. All reached the target time. The minimum pressure was 0.0273 and peak $\eta_i$ was $1.98\times10^{-16}$. A local first-order retry occurred in 225 runs, on 1,221 steps in all.
- A $48^2$ blast with a 1,000-fold pressure jump and $B=(1,1,0)$ reached $t=0.02$ with minimum pressure 0.0543. **75 of 80 steps** needed a local retry. This is the most demanding case for the pressure safeguard. The retry recomputes both RK stages with first-order HLLE on flagged faces. The count excludes individual HLLD degeneracies. None of the 15 standard benchmarks needed a timestep reduction.
- A $32^2$ weak-field loop moving at $(2,1)$ retained 99.95% of its initial magnetic energy after one box traversal in $y$ and two in $x$. The $48^2$ rotor reached $t=0.15$ and the $96^2$ vortex reached $t=0.5$ with positive gas pressure and no local retries.
- [Short strong-field runs](../output/mhd_validation/strong_field.log) used a $16^2$ driven box, seed 7, $t=0.12$ and $B=(1,2,3)\sqrt{2/(14\beta)}$ for initial $\beta=1,0.1,0.01,0.001$. At $\beta=0.001$ the minimum final gas pressure was 0.887 and the peak fractional energy residual was $2.80\times10^{-16}$.
- [Eight adaptive repeats](../output/mhd_validation/adaptive_beta.log) set the mass target to 0.45 or 2.2 times the initial mean mass to force refinement or coarsening. At $\beta=0.001$ these runs performed 98 splits and 70 merges respectively. Both finished with $\eta_i<2\times10^{-16}$ throughout and no remesh vetoes.

## Multiphase ISM and continuous wind

The demonstration uses a $48^2$ thermal-target box driven to $t=0.6$ with seed 7, initial $B=(0.25,0.07,0.1)$, $\beta\simeq25.8$ and constant $\kappa=\mu=10^{-4}$ in code units. The prepared cavity retains the evolved field. Initially 46.3% of the gas mass has $T<0.5$ and 12.3% has $T>2$. All eight runs used the same initial mesh, field and gas state, verified by a common SHA-256 digest. Both winds and controls insert generators near the source. The thermal wind adds energy and mass with zero added magnetic flux.

![Voronoi gas temperatures with field contours before injection and in the control and wind runs](../output/mhd_validation/magnetized_bubble.png)

White curves in the [bubble PDF](../output/mhd_validation/magnetized_bubble.pdf) are contours of the total $A_z$ at intervals of 0.01 on triangles connecting each site to the endpoints of each face. They show the in-plane field geometry. A given curve has no persistent identity across panels. The colors show gas temperature.

At $t=0.05$ each wind has supplied 0.5 units of energy. Retention is $(E_{\rm wind}-E_{\rm control})/0.5$ including magnetic energy. The momentum is the control-subtracted, signed radial momentum of the ambient gas inside $r<0.3$. Updates count active cells summed over accepted wind steps. The runs overlapped other jobs, so wall times are unsuitable for ranking speed.

| Refinement | Energy retained | Magnetic gain / input | Ambient $\Delta p_r$ | Wind cell updates |
| --- | ---: | ---: | ---: | ---: |
| Mass | 34.22% | 0.44% | 0.05908 | 1,641,512 |
| Thermal | 67.09% | 1.52% | 0.08180 | 3,043,120 |
| Hybrid | 39.19% | 0.50% | 0.06333 | 1,883,000 |
| Tracer | 34.18% | 0.45% | 0.05801 | 1,707,355 |

These are integration tests at one resolution and one seed. The [paired budgets](../output/mhd_validation/ism48/insert/summary.csv) include the thermal, kinetic and magnetic contributions. The pressure-work diagnostic covers gas pressure alone and excludes Maxwell stresses.

### What the remeshing changes

I [replayed the eight runs](../studies/mhd_validation/check_remaps.py) and measured each energy component immediately before and after every accepted insertion or adaptation. Every final array matched the original run bit for bit. Across 12,749 constructions of the magnetic field, including RK predictors and remeshes, the largest $\eta_i$ was $2.131\times10^{-16}$ or less. Across 1,679 remeshing events the largest absolute change in total energy was $8.89\times10^{-16}$ or less.

**Conserving total energy still allows the energy partition to change.** For example, the first 33 inserted points increased magnetic energy by $1.12\times10^{-5}$, decreased thermal energy by the same amount and changed total energy by $2.22\times10^{-16}$. Overlap remapping mixes velocities inside a new cell. If masses $m_j$ enter with velocities $v_j$, the kinetic energy lost in that cell is $\tfrac12\sum_j m_j|v_j-\bar v|^2$, where $\bar v$ is their mass-weighted mean. At fixed total energy this loss and any change in reconstructed magnetic energy enter the thermal budget.

The following [sums of instantaneous changes](../output/mhd_validation/remaps.csv) subtract the matched control and divide by the injected energy. The kinetic columns separate ordinary adaptation from insertion at the source.

| Refinement | Kinetic change from adaptation | Kinetic change from insertion | Magnetic change from both | Thermal change from both |
| --- | ---: | ---: | ---: | ---: |
| Mass | −8.370% | −0.396% | +0.078% | +8.688% |
| Thermal | −0.001% | −0.020% | +0.026% | −0.006% |
| Hybrid | −4.778% | −0.251% | +0.052% | +4.977% |
| Tracer | −8.540% | −0.445% | +0.061% | +8.924% |

For mass refinement the kinetic change from ordinary adaptation was much larger than that from insertion. The table measures direct changes at the events. The later cooling and acceleration of the mixed gas depend on the subsequent flow, so these numbers cannot be used as a correction to the final retention or momentum. A resolution study should track this exchange alongside the wind budgets.

## Limits and regressions

These runs assume ideal MHD in a periodic plane, with all three velocity and field components. Numerical diffusion remains, including the damping of unresolved potential variations. The first-order retry and remesh veto do not guarantee positivity for arbitrary shocks or magnetization. A regular, purely radial field in the spherical domain would vanish at all radii, so that driver stays hydrodynamic. [Three-dimensional CT](CT3D.md) uses line integrals along polyhedral edges.

The [100 tests](../output/mhd_validation/tests.log) and [original hydro validation](../output/mhd_validation/hydro_validation.log) passed. For a short hydro box, a planar wind and a spherical wind, the before/after comparison matched all 74 snapshot arrays bit for bit and all 133 history rows excluding timing. The runs used Python 3.12.13, JAX 0.12.1, NumPy 2.5.5, SciPy 1.18.1 and Shapely 2.2.0 on an arm64 CPU.
