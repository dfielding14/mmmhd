# The startup wave and the disk–halo interface

This extends the [four-orbit experiment](ROTATING_FLOW.md). The [initial-condition guide](../ROTATING_ICS.pdf) derives the rotating start from the spherical cooling solution. Its [TeX source](ROTATING_ICS.tex) is self-contained.

The two axisymmetric hydro flows have $R_{\rm sonic}/R_{\rm circ}=0.1$ and $10$. I call these the hot and cold cases according to how the gas arrives at the disk. Both have $v_\phi$, a truncated isothermal potential, radiative cooling, a characteristic inflow boundary, and removal of cold dense gas on one circular orbit. No conduction, viscosity, magnetic field, feedback or self-gravity is active.

Use $r=\sqrt{R^2+z^2}$ for spherical radius and $R$ for cylindrical radius. Distances and speeds are in units of $R_{\rm circ}$ and $v_c$. The time unit is $t_0=R_{\rm circ}/v_c$, and $t_{\rm circ}=2\pi t_0$. I use the outer **crossing** time $r_b/v_c$ for one box dynamical time. With $r_b=100R_{\rm circ}$ this is $100t_0=15.9155t_{\rm circ}$. All common comparisons end at $16t_{\rm circ}=100.531t_0$. One *circular orbit at the edge* would take $100t_{\rm circ}$.

A crossing time is short compared with the time for the supplied gas to reach the disk. The spherical reference gives $\int_1^{100}dr/u_0=365.7t_{\rm circ}$ and $37.0t_{\rm circ}$ in the hot and cold cases. Inner rates can settle well before the whole halo has been replaced. The final four orbits are the fixed late measurement interval.

## What changed in the initial conditions

The [six-page derivation](../ROTATING_ICS.pdf) and its [plain TeX source](ROTATING_ICS.tex) specify the full construction. The original start adds rotation to a spherical solution. In the smooth exterior the pressure, gravity and meridional advection already balance, leaving the entire centrifugal acceleration unopposed. In units $R_{\rm circ}=v_c=1$,

$$
\frac{\langle|\partial_t{\boldsymbol v}_m|^2\rangle^{1/2}}{g}
=\frac{\sqrt{2/3}}{r^2}, \qquad
\left\langle\partial_t v_r\right\rangle=\frac{2 f_\phi^2}{3r^3}
$$

where the first expression uses full rotation and $f_\phi$ in the second is the fraction of the original azimuthal speed. This predicts the launch independently of the numerical fluxes. The [four spin controls](../output/flow_box/diagnostics/spin_control.pdf) change only this rotation and the matching supply. Over the first $0.2t_0$ at $r=2$ the measured accelerations are $0.00012$, $0.0201$, $0.0451$ and $0.0800$ for $f_\phi=0,0.5,0.75,1$. The corresponding instantaneous predictions are $0$, $0.0208$, $0.0469$ and $0.0833$.

The coupled start corrects pressure, density, radial inflow and streamline bending together in the hot halo. It uses the spherical solution as the radial reference. In the cold plunge it estimates the deflection and radial deceleration of a pressureless orbit starting at the cooling cutoff. Both branches taper the initial mass flux and angular momentum smoothly at small radius. There is no pre-existing disk. This supplies an approximate rotating halo, with a central transient that is deliberate and measurable. The [continuous force residual](../output/flow_box/diagnostics/initial_balance.pdf) decreases outside the circular orbit and can increase inside it. The initial masses and angular momenta in the disk region change as well. Comparing refinement rules with the same coupled start isolates the effect of the mesh prescription.

### Which part of the pulse is acoustic?

We evaluate the initial analytic state $i$ at the current volume centroid of every sampled Voronoi cell. This avoids a spurious wave from subtracting two different meshes. We integrate over uniformly spaced $\mu=\cos\theta$ on the shell. The equatorial and polar sectors have $|\mu|<0.25$ and $|\mu|>0.75$, respectively. For small perturbations of a locally uniform gas, define

$$
A_\pm=\frac{1}{2}\left[\delta v_r\pm\frac{\delta P}{\rho_i c_i}\right],\qquad
E_+(r)=4\pi r^2\int_{t_a}^{t_b}
\left\langle\rho_i\max(c_i+v_{r,i},0)A_+^2\right\rangle\,dt .
$$

We square before averaging so opposite lobes do not cancel. The integration window $[t_a,t_b]/t_0=[\max(0,r-4),r+5]$ includes the leading compression and the trailing rarefaction at $r=4$ to $10$. Both endpoints are interpolated to common times. The quantity is a local acoustic energy estimate. It includes any slow changes in the background and cannot replace the conservative total energy budget. In a supersonic inflow the two radial acoustic characteristics both travel inward.

In the original $N=128$ hot flow, a straight-line fit to the time of maximum mean $A_+$ over $r=4,6,8,10,12,15,20$ gives $1.03v_c$. Its extrapolated time at $r=1$ is $0.19t_0$. The linear characteristic $\mathrm{d}r/\mathrm{d}t=c_{s,0}-u_0$ gives $0.96v_c$ over the same interval. The difference is plausible for a pulse of finite amplitude. The independently sampled [256-ray](../output/flow_box/diagnostics/early_original_256.csv) and [512-ray](../output/flow_box/diagnostics/early_original_512.csv) estimates of $E_+(8)$ agree to better than $0.1\%$ when the time sampling is also doubled.

[Short controls](../output/flow_box/diagnostics/pulse_controls.pdf) · [Numerical values](../output/flow_box/diagnostics/pulse_controls.csv) · [Pilot provenance](../studies/flow_box/tests/README.md)

At the same $N=64,C=768$, the energy estimates at $r=8$ in units $\dot M_0t_0v_c^2$ are $0.285$ for the original start, $0.199$ for smoothing the taper alone and $0.0493$ for the coupled start. Increasing only the original halo cap to $C=1536$ gives $0.305$. In other words, refinement alone transmits the startup wave slightly more efficiently. A long no-spin pilot and a trial with an artificially concentrated density cusp exhausted the local thermal energy available for pressure recovery at the center. They are recorded as failed pilots and excluded from the matched measurements. All four spin controls above end at $0.30t_{\rm circ}$ before this occurs.

## Starting the hot flow with a cold disk

The optional `--ic disk` start replaces the inner gas where a vertically supported, isothermal disk has higher pressure than the rotating halo. Its surface is the pressure crossing. The incoming halo has the same velocities as before. The [derivation](../output/pdf/ROTATING_DISK.pdf) and [TeX source](ROTATING_DISK.tex) give the surface density, vertical structure and rotation law.

The default initial rings barely sample the disk. The disk option adds columns of sites to the midplane. Use `--disk-mesh` with `--ic rotating` to put the control on precisely the same mesh. Both calculations subsequently use ordinary mass refinement. The resolution parameter $N$ specifies the inner target mass $\dot M_0 t_0/N$. The pilot uses $N=32$, $C=384$, and $2.5t_{\rm circ}$. Run from the project root with a fresh output directory.

```sh
base=output/disk_repeat
for ic in rotating disk; do
    .venv/bin/python -m movingmesh.problems.rotating_flow --sonic 0.1 --ic "$ic" --disk-mesh \
        --resolution 32 --shell-cap 384 --frames --end 15.707963267948966 \
        --output "$base/$ic"
done
.venv/bin/python -m movingmesh.analysis.compare_disk_start "$base/rotating/n32_cap384/rs0.1" \
    "$base/disk/n32_cap384/rs0.1" --output "$base/diagnostics"
```

[Wave, inflow and sink](../output/disk_start/diagnostics/disk_start.pdf) · [Temperature and mesh](../output/disk_start/diagnostics/disk_maps.pdf) · [Wave measurements](../output/disk_start/diagnostics/pulses.csv) · [Mass bookkeeping](../output/disk_start/diagnostics/storage.csv)

**The seeded disk strengthened the rarefaction in the hot pilot.** At $r=8$, the minimum shell mean $A_+/v_c$ changed from $-0.0417$ to $-0.0558$. Both its pressure and velocity terms became more negative. The table uses the same windows and acoustic energy units as the earlier launch tests.

| $r/R_{\rm circ}$ | Halo only $E_+$ | Halo with disk $E_+$ | Change |
|---:|---:|---:|---:|
| 2 | 0.17290 | 0.24502 | +42% |
| 4 | 0.07545 | 0.11572 | +53% |
| 8 | 0.04533 | 0.07093 | +56% |

The initial disk has $1.010\,\dot M_0 t_\star$ of cold gas. Its sink starts immediately. The surrounding halo still cools and flows inward. Over the first orbit, the change in cold mass plus the mass removed by the sink was $1.55\,\dot M_0 t_\star$ without a disk and $1.58\,\dot M_0 t_\star$ with one. This explains the overshoot in the cold reservoir. The incident halo flux across the fixed initial disk surface is only $0.0645\,\dot M_0$. That initial velocity integral cannot predict the integrated phase transfer across a moving cooling layer.

The old disk-free pilot using the original site layout gave $E_+(8)=0.04934$. The fresh disk-free run on the shared disk mesh is the control for the table. Doubling the number of sampling rays changes $E_+(8)$ by less than 0.1% in each run. This is a single hydrodynamic resolution with a median of only three initially cold cells between the midplane and one surface over $0.2<R<1$. Neither the transition width nor the pulse strength has been shown to converge. See the [sampling checks](../output/disk_start/diagnostics/sensitivity.csv) and [budgets](../output/disk_start/diagnostics/budgets.csv).

## Which cells are refined?

$N$ is a target number per supplied mass $\dot M_0t_0$, not the number of mesh cells along a side. The original graded mass target $m_t(r)$ approaches $\dot M_0t_0/N$ near the disk and increases in the outer halo to cap the initial cell count near $C$ per unit $\ln r$. Each production run uses $C=12N$. The halo grading is based on the spherical reference and remains fixed in radius.

Write $w=1$ for $r\le1$, $w=[1+\cos\{\pi(r-1)\}]/2$ for $1<r<2$, and $w=0$ outside. The score is a convex combination of two extensive quantities normalized to agree at $T_{\rm cut}$,

$$
S=(1-\beta w)\frac{m}{m_t}
+\beta w\frac{E_{\rm th}}{m_t T_{\rm cut}/(\gamma-1)}
=\frac{m}{m_t}\left[1+\beta w\left(\frac{T}{T_{\rm cut}}-1\right)\right].
$$

The thermal term subtracts the kinetic energy in all three velocity components. The adaptation routine converts $L_z$ to $m v_\phi$ for scoring and conserves $L_z$ during remapping. Every fifth step, $S>2$ flags a cell to split and $S<1/2$ makes it eligible to merge. Geometry, neighbor conflicts and positive internal energy can delay a change. The gas at the cooling cutoff has the same score for every $\beta$. At $T_{\rm vir}$ and $r\le1$ the two blends increase the score by factors of $2.91$ and $8.66$ at fixed mass. Adiabatically cooled gas can fall below the cutoff and receive a lower score. There is no artificial temperature floor.

### Measuring the interface

Use $h=\sqrt{A_{Rz}}$ for the size of a meridional polygon. Its three-dimensional volume includes a circumference factor and is unsuitable for measuring the vertical cell spacing. For each half-orbit snapshot we intersect the **actual Voronoi edges** with 64 vertical lines spaced uniformly in $R^2$ over $0.2<R<1$, on both sides of the disk. Thus each of 128 cuts has equal projected area. A valid cut begins below $2T_{\rm cut}$ in the midplane and reaches $T\ge0.5T_{\rm vir}$ by $|z|=1$.

We count the intermediate-temperature cells between the last cold cell and the first hot one. A direct jump means the two cells touch. Coverage includes every cut in the denominator. Conditional widths and jump fractions include only valid cuts. A separate measurement weights all faces leaving cold gas in the same aperture by their physical areas. Its geometry includes inclined and disconnected surfaces. These two definitions test different aspects of the transition.

For a cell above the cutoff the distance sound travels in one instantaneous cooling time is

$$
\ell_{\rm cool}=c_s t_{\rm cool}
=\frac{\sqrt{\gamma}\,T^2}{(\gamma-1)\rho\sqrt{T_{\rm vir}}}.
$$

A small $h$ on the hot side does not ensure many cells with intermediate temperatures. A gas with no imposed conductivity admits discontinuous contacts. A zero measured layer width cannot by itself establish numerical convergence, a physical mixing rate, or the true thickness of the transition.

### What counts as accretion?

To determine the average net mass flux through $r=2$, clip every polygon at the sphere, integrate each cell's volume with the correct axisymmetric weight, and take

$$
\overline{\dot M(2)} =
\frac{M_{<2}(t_2)-M_{<2}(t_1)+M_\star(t_2)-M_\star(t_1)}
     {t_2-t_1}.
$$

This uses that every sink is inside $r=2$. The angular momentum check uses the same construction with $J_z$. An independent solid-angle integral of the instantaneous cell states checks each estimate. The surface samples are diagnostic and can be biased by the coarsest cells. We track net flux, one-sided gross inflow, cold mass, sink removal and storage separately. The live characteristic boundary can temporarily change its inflow in response to a wave. All rates in this comparison use each run's fixed spherical $\dot M_0$ or $\dot J_0=2\dot M_0/3$.

The global check includes the signed boundary flux, stellar removal, radiation, gas kinetic and internal energy, and the static potential. The error scale uses the mass actually supplied over the run, with $v_c=R_{\rm circ}=1$. A conservative remap can still change how much gas is on each side of a temperature cut. The [operator replay](../movingmesh/analysis/flow_phase_budget.py) counts that change explicitly.

### Why try these two weights?

I first tested six targets in the hot model with the original initial conditions, $N=32$ and $C=384$. Their initial points and conserved variables match bit for bit. These are **early, coarse pilots**. The medians combine four snapshots from $1$ through $2.5t_{\rm circ}$, while the cost counts all cell updates from zero to $2.5t_{\rm circ}$ relative to the mass run. A cell update here means one accepted full RK2 step for one cell.

| Central rule | Relative updates | Hot $h$ | Cold $h$ | Cut coverage | Direct jumps |
|---|---:|---:|---:|---:|---:|
| Mass | 1.00 | 0.166 | 0.0490 | 96% | 64% |
| $\beta=1/16$ | 1.10 | 0.0730 | 0.0357 | 91% | 90% |
| $\beta=1/4$ | 1.63 | 0.0394 | 0.0268 | 76% | 90% |
| Thermal | 4.48 | 0.0279 | 0.0252 | 85% | 56% |
| Thermal with a cap | 1.33 | 0.0562 | 0.0310 | 89% | 89% |
| $\beta=1/4$ with a neighbor temperature term | 2.66 | 0.0377 | 0.0197 | 96% | 72% |

The cap limits the thermal multiplier to the interval $[1,\sqrt{T_{\rm vir}/T_{\rm cut}}]$. The neighbor term gives a cold cell sharing a face with hot gas additional weight. It made the cold side finer than any other pilot at a considerable cost. I selected the two simple linear blends for the long runs because they bracket a large range in hot-side spacing without the full cost of thermal targeting. All six keep the original halo prescription at $r\ge2$.

[Trial table](../output/flow_box/diagnostics/pilot_targets.csv) · [Actual cells](../output/flow_box/diagnostics/coarse_mesh.pdf) · [Exploratory rules](../studies/flow_box/tests/layer_trials.py)

### How the refinement operations affect cooling

Define $M_c$ as the mass of **all gas in the domain** with $T<2T_{\rm cut}$. Across each accepted step, record the change in $M_c$ immediately across the individual operations. The identity for the whole measurement interval is

$$
\Delta M_c = \Delta M_{\rm cool}+\Delta M_{\rm hydro}
             +\Delta M_{\rm remap}-\Delta M_\star .
$$

The first three terms are signed and the last is a positive removed mass. The hydrodynamic term includes transport and compressional changes. Gas in a new cell has the temperature obtained from its remapped conserved variables. A small amount of exchanged energy can therefore change the phase label of the entire cell. The same gas can cross the temperature cut many times.

An independent diagnostic uses emitted energy. Let $U^-$ and $U^+$ be the gas immediately before and after a remap, each on its own mesh. Apply the next sink and cooling half-step to both states with the actual accepted timestep. Record the radiative loss for $U^+$ minus that for $U^-$. The second calculation is discarded. Summing these paired differences measures the **immediate** effect on radiation before any further hydrodynamic evolution. It misses delayed changes. The last remap in the interval is omitted if its following source step would be outside the interval. The disk aperture uses cell centroids with $0.2\le R<1$ and $|z|<1$. Its luminosity includes the cold disk as well as the transition and the overlying halo.

A separate replay disables all splits and merges for half an orbit. The mesh still moves. This tests accumulated effects, including changes in cell shapes and timesteps. The two experiments answer different questions. Neither measures a unique radiative loss from physical mixing.

In the original hot mass runs over $2$ to $2.5t_{\rm circ}$, $\Delta M_{\rm remap}/(\dot M_0\Delta t)$ is $-5.64$, $-5.72$ and $-5.82$ for $N=32,64,128$. Simply doubling $N$ twice leaves the large reclassification rate intact. At $N=128$ the signed contributions in order are $+7.108$, $-0.230$, $-5.823$ and $-1.033$, leaving growth of $0.022$. Moving the temperature cut to $5T_{\rm cut}$ or $10T_{\rm cut}$ changes the remap term to $-1.27$ or $+0.086$, respectively. This is why the phase label alone is a poor proxy for the physical accretion rate.
