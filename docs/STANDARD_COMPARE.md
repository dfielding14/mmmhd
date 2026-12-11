# Standard tests of the moving-mesh changes

**Historical comparison.** These are the original measurements with the pinned interface. The [moving-interface study](MOVING_INTERFACE.md) repeats the tests with drifting generators, including a control that holds the limiter fixed. The archived results below remain available for comparison.

The compiled global solver reproduced the accuracy of the original global solver. **A shock crossing the stationary band between timestep levels exposed a separate problem.** Generators crowded against the band, and the blast profile changed. Moving the band ahead of the blast recovered the global accuracy. The cooling flow stayed stopped throughout this comparison.

[Mesh and timestep figure](../output/standard_compare/figures/interface.pdf) · [Convergence figure](../output/standard_compare/figures/convergence.pdf) · [MHD figure](../output/standard_compare/figures/mhd.pdf) · [Run tables and scripts](../studies/standard_compare/README.md)

## Existing hydro and MHD suite

[All 159 selected checks passed](../output/standard_compare/logs/sweep_checks.log). This comprises 156 existing unit tests and [three new tests](../tests/test_fast_standards.py). The original benchmark runs below are additional to those checks. The [independent verification](../output/standard_compare/logs/verify.log) compared actual array contents, including shape, precision and signed zeros.

| Suite | Comparison | Result |
|---|---|---|
| Planar and spherical hydro | Same drivers with archived and current solver packages | All 13,430 step records matched, including $\Delta t$, generators, volumes and conserved states |
| Spherical, $R$–$z$ and $R$–$\phi$ benchmarks | Fresh archived and current runs | [353 arrays in 27 snapshots](../output/standard_compare/cylindrical_pairs.csv) matched bit for bit |
| Planar CT MHD | Fresh runs against the original saved suite | [644 arrays in 28 distinct snapshots](../output/standard_compare/planar_pairs.csv) matched bit for bit |
| Perturbed Brio–Wu tubes | 20 seeds, four mesh shapes and four jitter levels | All [320 rows](../output/standard_compare/new/output/mhd_benchmarks/planar/stretched_shocks.csv) matched the historical table |
| Ryu–Jones 2a | Existing tube states and seven-wave solution applied to planar CT, $N_x=32$ to 256 | [All 92 arrays](../output/standard_compare/rj_pairs.csv) matched fresh archived-code runs |

The archived package came from [the pre-optimization snapshot](../output/fast_rz/baseline.tgz). The periodic CT, HLLD, mesh and evolution modules are byte-identical to their archived sources. The only edit in the existing validation suite was to pass the current optional potential argument through the magnetic blast's diagnostic wrapper. No solver defaults or production equations changed. The 3D and wind drivers stayed off.

For hydro, the [original results](../output/standard_compare/logs/hydro_new.txt) give a Sod density $L^1$ error of 0.01182 at $64^2$, final acoustic convergence orders of 1.86 in the plane and 1.98 in spherical symmetry, and a blast expansion exponent of 0.3981. The conduction and shear tests also agree. The cylindrical suite includes spherical collapse, a hydrodynamic blast, a torsional wave, a Keplerian disk, a cold magnetized disk and field-loop advection.

![Planar CT fields, wave convergence, shock tube and magnetic closure](../output/standard_compare/figures/mhd.png)

Across the 28 planar cases, 7,381 steps completed without a timestep retry. The rotor, Orszag–Tang vortex and magnetized blast reached $192^2$. The largest absolute change of any conserved total was $3.55\times10^{-15}$. The minimum pressure was 0.01071. There were 570 local first-order HLLE fallback warnings. In the $192^2$ magnetic blast, 330 of 335 steps used the fallback somewhere, affecting 48,037 of 74,096,640 face evaluations (0.065%).

The CT statistic is the imbalance of one cell's signed magnetic face fluxes relative to the sum of their magnitudes,

$$
\epsilon_B=\max_i\frac{|\sum_f D_{if}\Phi_f|}{\sum_f |D_{if}\Phi_f|}.
$$

The planar peak over all steps was $2.1964\times10^{-16}$. Independently reconstructing the saved face fluxes and summing them with compensated precision gave a maximum final imbalance of $7.66\times10^{-17}$. The largest dimensional divergence was $3.81\times10^{-13}$ after dividing by the small cell volumes. At $96^2$ the largest amplitude-normalized $L^1$ wave errors were 0.324% for the fast wave and 0.505% for the circularly polarized Alfvén wave. The loop retained 99.950% of its magnetic energy.

I also exercised accelerated geometry and geometric conservation directly in single-clock $R$–$z$ CT. At $N=64$ the torsional velocity error was 1.12049% with either geometry. In a nonlinear blast with $B_z=1$ the reference and accelerated magnetic energy ratios were 1.064276 and 1.064272. The two magnetic fields differed by 0.0297% in volume-weighted relative $L^1$ on common cell intersections. Toroidal field and velocity stayed zero. The peak relative magnetic imbalance across these new CT runs was $1.74\times10^{-16}$. Asynchronous CT remains untested.

## What changed in the clean experiments?

The accelerated path is available for a meridional $R$–$z$ mesh with a spherical boundary. The ordinary periodic tests bypass it. I ran the original tests first, then used [source-free tests](../movingmesh/benchmarks/validate_fast_rz.py) on this geometry to isolate the changes. I disabled gravity, radiative cooling, sinks and driving, including cooling in the coarse ghost predictor. The hydro tests use PLM, HLLC and RK2. The CT tests use PLM, HLLD and RK2 on a single clock.

$N$ counts initial cell widths across the sphere's radius of 5. The blast has $25{,}700$ initial rings at $N=128$. Every global–hierarchical pair started from identical sites and integrated conserved states. The alternative geometric reference computed its own cell volumes on the same sites. Its largest relative initial difference in the summed absolute conserved components was $4.94\times10^{-16}$.

### Results at $N=128$

| Problem | Global error | Hierarchical error | Time spent subcycling | Active updates relative to global |
|---|---:|---:|---:|---:|
| Sod tube | 0.475% | 0.488% | 11.65% | 99.7% |
| Outgoing sound pulse | 3.6967% | 3.6970% | 99.99% | 49.3% |
| Blast | 1.046% | 1.091% | 99.48% | 601.9% |
| Blast with splitting and merging | 1.139% | 1.378% | 94.42% | 37.6% |

Each row has its own normalization. Sod uses the mean absolute density error in units of the left density. The pulse uses the integrated absolute error divided by the integrated absolute analytic perturbation. The blasts use the fraction of the total mass in the absolute density discrepancy. Time spent subcycling counts accepted intervals with more than one inner step. The work column counts active cell updates and excludes ghost prediction, tessellation, I/O and rejected work.

![Convergence of two waves and two blasts](../output/standard_compare/figures/convergence.png)

The pulse and Sod tests have a small central patch with eight times finer spacing to generate a genuine CFL contrast. The wave crosses the clock interface in the spatially uniform part of the mesh. The pulse is the cleaner timing test. At high resolution the Sod scheduler often selected a single step for the whole box. Uniform axial flow was preserved to $5.53\times10^{-15}$ in the primitive variables.

### Where the blast difference comes from

The gas starts at rest with $\rho=1$, $\gamma=5/3$, and pressure 10 inside $r=1.25$ and 0.1 outside. The initial pressure is volume averaged. The shock reaches $r\simeq2.6$ by $t=0.7$. The scheduler starts its fine mask at $r<2$, adds cells required by the CFL condition, grows the mask by a neighbor ring, and holds several rows of generators on both sides stationary during an interval. The actual median interface radius was 2.09 at $N=64$, weighted by fine-step duration. Gas can cross the interface.

![Generator crowding, shell profile and the CFL history](../output/standard_compare/figures/interface.png)

The top row shows the same window at $t=0.7$. The purple line marks $r=2$ in both panels for orientation. The dots are generator locations. Orange highlights a nearest-neighbor distance below $0.15$ times the initial spacing. There were 370 such generators across the hierarchical mesh and zero across the global mesh. The bottom panels show profiles on common radial shells and fine steps selected by the CFL condition. Steps shortened by synchronization or the end time are omitted from the timestep panel.

At $N=64$, 1,259 of 1,345 CFL-limited steps were set at a pinned site or its immediate neighbor. The median limiting cell width, measured as the square root of its meridional area, fell to $0.145$ of the initial spacing. The wave-speed bound set 1,265 of these 1,345 steps and the generator-strain bound set 80. The [recorded limits](../output/standard_compare/limits/blast_64_five_limits.csv) distinguish these mechanisms. With splitting and merging, only 6 of 171 CFL-limited steps were set next to the band.

I [replayed the accepted generator paths](../movingmesh/benchmarks/replay_rz_blast.py) while evolving every cell on a common clock. The outer generators follow their linear trajectory between synchronization points. These controls all used the same blast without mesh edits.

| $N=64$ control | Density error against 1D | Steps |
|---|---:|---:|
| Global, freely moving | 1.9059% | 217 |
| Hierarchical, nominal interface at 2 | 2.4766% | 1,540 |
| Global, same generator paths and fine steps | 2.4761% | 1,540 |
| Global, same paths with each fine step halved | 2.4758% | 3,080 |
| Global, free motion on the short schedule | 1.8873% | 1,568 |
| Hierarchical, nominal interface at 4 | 1.9057% | 218 |

Reducing the maximum ratio from five to two left the stationary band in place. At $N=64$ this reduced the unadapted blast to 576 steps and 2.311% error. In the adaptive blast the two-step error was 2.443%, compared with 2.300% at five and 1.999% globally. A smaller timestep ratio alone did not consistently recover the global profile.

The free-motion control subdivided the prescribed intervals as needed for its own CFL limit. In the exact-schedule replay, the maximum ratio of the prescribed step to the recalculated CFL limit was 1.0000011. The half-step replay stayed below 0.976 and gave the same conclusion. With the same final geometry, the sum of absolute differences in cell mass between the hierarchy and the full-step replay was $1.02\times10^{-5}$ of the total mass.

The [outer-interface control](../studies/standard_compare/remote_cut.py) halves every length and time, including the synchronization cap, while keeping the scheduler's hard-coded radius at 2. In the original units this places the threshold at 4. After rescaling, every global control reproduced the original generator positions, volumes and conserved arrays bit for bit. The blast front therefore remains inside the freely moving region until the final time.

| $N=128$ | Global | Interface at 2 | Interface at 4 |
|---|---:|---:|---:|
| Blast density error | 1.0458% | 1.0906% | 1.0457% |
| Blast inner steps | 461 | 7,875 | 462 |
| Adaptive blast density error | 1.1390% | 1.3783% | 1.1369% |
| Adaptive blast inner steps | 407 | 410 | 409 |
| Adaptive blast active updates | 10.24 million | 3.85 million | 7.48 million |

The adaptive test split cells above twice the initial meridional area and merged below half that area inside $0.7$ of the box radius. It used second-order local remapping every five fine steps. This criterion tests mesh quality independently of a thermodynamic model. It also changes where the front is resolved. Moving the interface outward recovered the global error level while retaining 27% fewer active updates. The two adaptive density fields still differed by 0.44% of the mass on their common volume overlaps.

The unadapted $N=128$ hierarchy retried 50 intervals, 44 for nonpositive predicted volumes and 6 for inconsistent cropped and full cells. The adaptive version retried 5. The driver discards the trial ledger and retries globally. The maximum budget residual across all 110 source-free runs, including the net boundary transfers, was $6.01\times10^{-16}$. The net radial momentum of the blast differed between global and hierarchical runs by only 0.047% without mesh edits and 0.084% with edits. Integrated momentum alone misses this discrepancy.

## Separating spatial errors from temporal errors

For a blast cell $i$, the primary error metric is

$$
E_\rho=\frac{\sum_i |m_i-\int_{V_i}\rho_{\rm 1D}(r)\,dV|}{\sum_i m_i}.
$$

The radial reference has 8,192 spherical shells. The [projection](../studies/standard_compare/shells.py) integrates its piecewise constant density over each actual Voronoi ring by evaluating an oriented edge integral for each radial jump. It uses $\partial_R[-\pi(s^2-R^2-z^2)_+]=2\pi R\,{\bf 1}_{r<s}$. The raw run tables also retain a simpler centroid estimate. For example, at $N=64$ that estimate is 2.31% globally and 2.93% hierarchically. Cell averaging reduces both errors and preserves the ranking.

At $N=128$ the unadapted blast's global and hierarchical profiles have 3.44% and 4.50% relative errors on common shells over $0.5<r<3.5$. The corresponding adaptive values are 3.80% and 4.75%. These numbers weight the disturbed region more heavily. The [profiles](../output/standard_compare/profiles/summary.csv) include a second radial reference with 4,096 shells. Independently, the [field comparison](../output/standard_compare/overlap.csv) weights differences of piecewise constant states by the exact ring volumes of polygon intersections, snapping shared edges at roundoff scale. Each mesh's volume was recovered to better than $6\times10^{-13}$ in summed relative error.

I also [held a single irregular mesh fixed](../studies/standard_compare/order.py) and propagated a smooth pulse through a prescribed 5:1 interface, comparing the same spatial operator against RK4. Halving both steps on the last refinement gave orders 2.01 overall, 2.02 on the inner edge and 2.00 on the outer edge. At 320 fine steps, the global and hierarchical temporal errors were $5.26\times10^{-7}$ and $1.11\times10^{-5}$ of the density signal. Both converge quadratically. The larger coarse step has a measurable error even on fixed geometry.

## Cost and the global acceleration

Each row reports median seconds for the same $N=64$ initial state, final time and output cadence, after a warm-up. Three repetitions alternated the order of the solvers. These are CPU wall times on the shared Mac. The timer includes accepted steps, discarded attempts, diagnostics and mesh edits, and excludes initialization, the final comparison and file writes. The [individual times](../output/standard_compare/timing/times.csv) include the warm-up as trial 0.

| Test | Original global path | Compiled global | Hierarchical |
|---|---:|---:|---:|
| Blast | 17.66 s | 2.62 s | 10.31 s |
| Adaptive blast | 17.71 s | 2.59 s | 1.76 s |
| Sound pulse | — | 22.67 s | 15.02 s |

At $N=128$ the unadapted blast's density difference on common overlaps was 0.0098% of the mass between the original and compiled global paths. Switching only the accelerated JAX fluxes to native fluxes gave a difference of $1.56\times10^{-9}$ of the mass. With the original hierarchy it was 0.93% relative to compiled global. The mesh and geometric conservation changes can perturb small faces and individual refinement decisions. They did not reproduce the hierarchy's systematic excess blast error.

**Recommendation.** Use the compiled global path for the reference calculations. For subcycling, keep the stationary band in smooth gas and measure the work of doing so. The clean blast identifies a failure mode worth testing in a rotating flow. The cause of the earlier disk thickness difference remains open.
