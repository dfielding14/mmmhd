# A rotating cooling flow from the CGM to a cold disk

For the longer runs, see [the full-box comparison](ROTATING_BOX.md) and the [derivation of the rotating initial conditions](../ROTATING_ICS.pdf). The four-orbit runs on this page use the original start, `--ic legacy`.

The two runs ask whether gas reaches $2R_{\rm circ}$ hot or cold, where it settles, and whether the disk can shed the supplied mass **and** angular momentum. The gas evolves on a moving, axisymmetric $R$–$z$ Voronoi mesh with all three velocity components. The disk forms from the flow. The model has no stellar feedback, gas self-gravity, magnetic field, imposed viscosity or conduction.

[Initial conditions and sources](../movingmesh/cgm.py) · [Run the experiment](../movingmesh/problems/rotating_flow.py) · [Analyze the saved states](../movingmesh/analysis/compare_rotating_flow.py) · [Focused tests](../tests/test_rotating_flow.py)

## Results after four orbits

**Both flows form a rotating cold disk, fed from very different thermal states.** For $R_{\rm sonic}/R_{\rm circ}=0.1$, the gas at $r=2$ is still near the virial temperature and subsonic. For $R_{\rm sonic}/R_{\rm circ}=10$, the inflow has cooled before reaching $r=2$ and is highly supersonic. Here and below, the two labels specify the spherical reference used to construct the initial conditions.

![Density, temperature, rotation and radial Mach number of the two evolved flows](../output/rotating_flow/n128_cap1536/inner_flow.png)

The maps and table use the finest **graded-halo pair**, with $N=128$ and $C=1536$. Both use a constant mass target throughout the sink region. The [test matrix](#test-matrix) includes separate pairs with a constant target all the way out to $100R_{\rm circ}$.

**Movies** · [Full halo](../output/rotating_flow/n128_cap1536/movies/full.mp4) · [Inner disk](../output/rotating_flow/n128_cap1536/movies/zoom.mp4) · [Frame times](../output/rotating_flow/n128_cap1536/movies/frame_times.csv)

Both movies cover $0\le t/t_{\rm circ}\le4$, with $t_{\rm circ}=2\pi R_{\rm circ}/v_c$. The top row has $R_{\rm sonic}/R_{\rm circ}=0.1$ and the bottom row has $10$. The matching curves below give the sink rate in units of each run's own $\dot M_0$. Colors are fixed in time and shared across rows.

The full view mirrors the meridional slice about the axis, $R=|x|$. The last column subtracts the initial spherical radial velocity at each current centroid, so positive $\Delta v_r$ includes gas that is falling in more slowly. The disk view covers $0\le R/R_{\rm circ}\le3$ and $|z|/R_{\rm circ}\le1.5$. Arrows show the direction of $(v_R,v_z)$ and shorten below $0.05v_c$. The two views use different color ranges to resolve halo and disk structure.

| Quantity | $R_{\rm sonic}/R_{\rm circ}=0.1$ | $R_{\rm sonic}/R_{\rm circ}=10$ |
| --- | ---: | ---: |
| Final inflow-weighted $T(2)/T_{\rm vir}$ | 1.284 | 0.0315 |
| Final inflow-weighted $-v_r/c_s$ at $r=2$ | 0.223 | 12.18 |
| Cold share of incoming mass at $r=2$, orbit 4 | 0% | 100% |
| Mass removed / mass supplied, orbit 4 | 101.9% | 99.0% |
| Angular momentum removed / supplied, orbit 4 | 98.8% | 99.1% |
| Change of $M(<2)$ / mass supplied, orbit 4 | −2.27% | +0.77% |
| Change of $L_z(<2)$ / angular momentum supplied, orbit 4 | +1.65% | +0.71% |
| Median $R/R_{\rm circ}$ of removed gas, orbit 4 | 0.720 | 0.766 |
| Cumulative mass removed / supplied over all four orbits | 83.4% | 73.8% |

The hot case draws on gas already inside the aperture. Its measured net supply through $r=2$ is $0.996$ times the outer supply, while the sink removes $1.019$ and the enclosed mass falls by $0.023$ in the same units. For the cold case the corresponding ratios are $0.998$, $0.990$ and $+0.008$. The fractions of incoming gas classified as cold describe the sampled positive mass flux at $r=2$. Both flows contain cold gas farther in.

![Time evolution of gas removal and enclosed reservoirs](../output/rotating_flow/n128_cap1536/evolution.png)

**The inner flow approaches balance. The full halo is still evolving.** On the first orbit the sinks remove just 34.2% and 31.6% of the supplied mass. In the hot case the startup disturbance travels out to about $27R_{\rm circ}$ by the fourth orbit. In the cold case the final inflow-weighted Mach number crosses unity between $9.89$ and $10.11R_{\rm circ}$. The hot run remains subsonic in that diagnostic over $1\le r/R_{\rm circ}<100$.

![Measured and reference radial profiles at the final snapshot](../output/rotating_flow/n128_cap1536/radial.png)

For scale, the travel times in the unperturbed spherical solutions are

$$
\frac{1}{t_{\rm circ}}\int_{2R_{\rm circ}}^{100R_{\rm circ}}\frac{dr}{u(r)}
\simeq 365\ \text{and}\ 36.9.
$$

These tests probe delivery from the pre-existing halo, the response of the reservoir, and the buildup of the disk. They cannot establish that material entering at the boundary has traversed the entire domain.

[Maps](../output/rotating_flow/n128_cap1536/inner_flow.pdf) · [Time series](../output/rotating_flow/n128_cap1536/evolution.pdf) · [Radial profiles](../output/rotating_flow/n128_cap1536/radial.pdf) · [Temperature, angular momentum and removal radius](../output/rotating_flow/n128_cap1536/distributions.pdf) · [Orbit averages](../output/rotating_flow/n128_cap1536/orbits.csv)

## A short reproduction

From the project directory, use the [prepared environment](../README.md#quick-start). The following commands run **both** cases and check their budgets before making the figures. The example uses a separate directory to keep the measured runs intact.

```sh
export MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m movingmesh.problems.rotating_flow --resolution 32 --shell-cap 384 --end 6.283185307179586 --output output/my_flow
.venv/bin/python -m movingmesh.analysis.compare_rotating_flow output/my_flow/n32_cap384
.venv/bin/python -m pytest -q tests/test_rotating_flow.py
```

Omit `--shell-cap` for a **constant mass target throughout the halo**. That is the driver default and is much more expensive. `--sonic 0.1` or `--sonic 10` runs one case. `--end` is in dynamical times, with one circular orbit equal to $2\pi$. Rerunning in the same directory replaces that case's history and snapshots. Use a separate output directory for each duration.

The measured runs used Python 3.12.13, NumPy 2.5.5, SciPy 1.18.1, JAX 0.12.1 and Shapely 2.2.0. Figures use the Helvetica preset in `dbfplot` 0.18.0 with Matplotlib 3.11.2. This preset embeds TrueType fonts in the PDFs on the test machine.

### Reproduce the movies

[The movie script](../movingmesh/visualization/animate_rotating_flow.py) uses the saved four-orbit $N=128$ pair, `dbfplot` and FFmpeg with libx264. With the environment variables above, run

```sh
.venv/bin/python -m movingmesh.visualization.animate_rotating_flow record --jobs 8
.venv/bin/python -m movingmesh.visualization.animate_rotating_flow full
.venv/bin/python -m movingmesh.visualization.animate_rotating_flow zoom
```

The first command replays each half orbit with the original adaptive timesteps. Skip it when the frame files already exist. All [16 intervals](../output/rotating_flow/n128_cap1536/movies/replay.log) reproduced the saved generator positions and conserved arrays exactly. Each movie shows the first accepted step at or after each nominal time $i\,t_{\rm circ}/256$ for $i=0,\ldots,1024$. The largest timing difference between the two rows is $0.00227\,t_{\rm circ}$ or less. Each pixel takes the value of its Voronoi cell, with no temporal interpolation. Playback is 30 fps with an extra half second on the initial state and one second on the final state.

## Physics

Write $r=(R^2+z^2)^{1/2}$, $R_{\rm circ}=v_c=1$, $t_0=R_{\rm circ}/v_c$, $t_{\rm circ}=2\pi t_0$, $\gamma=5/3$ and $T=P/\rho$. Take $r_b=100$, $a=0.01$ and $\Phi(\infty)=0$. A small harmonic core regularizes the origin. Both $\Phi$ and its derivative are continuous.

$$
\Phi(r)=
\begin{cases}
\ln(a/r_b)-1+\tfrac12[(r/a)^2-1], & r<a,\\
\ln(r/r_b)-1, & a\le r\le r_b,\\
-r_b/r, & r>r_b .
\end{cases}
$$

The two runs have the same cooling coefficient. Choosing the density unit sets $\Lambda_0=1$.

$$
T_{\rm vir}=\tfrac12,\qquad T_c=10^{-1.5}T_{\rm vir},\qquad
\mathcal L=\rho^2\Lambda_0\left(T/T_{\rm vir}\right)^{-1/2}{\bf 1}_{T>T_c}.
$$

For a cooling substep of length $\tau$, integrate the isochoric equation analytically. When $T>T_c$,

$$
T_{\rm new}^{3/2}=\max\left[T_c^{3/2},\ T^{3/2}-\tfrac32(\gamma-1)\rho\Lambda_0\sqrt{T_{\rm vir}}\,\tau\right].
$$

For $T\le T_c$ the cooling loss is zero. Expansion and numerical energy redistribution can produce colder gas. The hydro update never imposes a temperature floor.

### Initial flow

The two $R_{\rm sonic}$ values refer to **steady spherical solutions without rotation**. The evolving sonic surface is free to change shape or disappear. For $u=-v_r>0$ and $K=P/\rho^\gamma$, the reference solves

$$
\dot M_0=4\pi r^2\rho u,\qquad
u\frac{du}{dr}=-\frac{1}{\rho}\frac{dP}{dr}-\frac{d\Phi}{dr},\qquad
q\equiv\frac{d\ln K}{d\ln r}=\frac{(\gamma-1)r\mathcal L}{uP}.
$$

Require $u_s=c_{s,s}$ and $q_s=\gamma(2-v_c^2/c_{s,s}^2)$ at the critical point and $c_s(r_b)=v_c$ at the boundary, with $c_s^2=\gamma T$. This fixes $\dot M_0$ separately in each case. The subsonic branch uses a boundary-value solve. Integrate the supersonic branch inward to the cooling cutoff, then continue at $T_c$ with compressional heating balanced by cooling for the cold reference.

| $R_{\rm sonic}/R_{\rm circ}$ | $\dot M_0$ | $r(T_c)$ | $T(2)/T_{\rm vir}$ | $u(2)/c_s(2)$ | $r_b/u_b$ in $t_0$ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.1 | 1.076888 | 0.03822 | 1.314 | 0.186 | 3335 |
| 10 | 104.330902 | 3.74637 | 0.03162 | 12.39 | 343 |

The flow with the larger sonic radius has about 97 times the mass supply. Compare efficiencies using each run's own supply. The plotted spherical solutions extend inside $r=1$ to show their nominal critical points.

![Spherical reference temperature and Mach number](../output/rotating_flow/n32_cap384/spherical_profiles.png)

To initialize the rotating flow, set $x=\max(1,r)$, evaluate $\rho,T,u$ at $x$, and take

$$
(v_R,v_z)=-u(x)\frac{(R,z)}{x},\qquad
v_\phi=\frac{R}{\max(r,a)\,x}.
$$

Thus $j_z=\sin^2\theta$ for $r\ge1$, the equatorial circularization radius is 1, and the injected mean specific angular momentum is $2/3$. The inner taper and added rotation perturb the spherical solution. The first orbit includes disk assembly and an outgoing disturbance in the subsonic halo. The small-$R_{\rm sonic}$ case never starts with a resolved sonic point at 0.1.

### Reservoir, refinement and sink

* **Outer surface.** Use the whole meridional half-plane, including both signs of $z$, bounded by a 128-facet approximation to the sphere. The volume error relative to the sphere is $-1.51\times10^{-4}$. At subsonic inflow the reservoir supplies entropy, tangential velocity, $j_z$ and the incoming invariant $J_-=v_n-2c_s/(\gamma-1)$. Extrapolate the perturbation in $J_+=v_n+2c_s/(\gamma-1)$ from the interior relative to the stratified reference. Advected quantities come from inside on outflow. At supersonic speeds take the full upstream state. The actual mass flux can respond to the interior.
* **Mesh.** Hold the generators touching the outer surface fixed during each motion step. The physical boundary flux supplies gas once, at the two RK stages with their respective weights. A growing cell splits through the usual refinement sweep, so no separate point injection is needed. The interior mesh can move more slowly than supersonic gas, which passes through the moving faces.
* **Mass target.** `--resolution N` sets $m_0=\dot M_0 t_0/N$. Thus $N$ counts cells per dynamical time of supplied mass. It is independent of the number of cells spanning a radius. Check for splits at $m>2m_{\rm target}$ and merges at $m<m_{\rm target}/2$ every five accepted steps. A graded halo with `--shell-cap C` uses $m_{\rm target}=\max[m_0,4\pi r^3\rho_{\rm initial}(r)/C]$. With $C=12N$ the target stays at $m_0$ through $r=2.214$ and $10.605$, respectively. The entire sink region uses the constant inner target in either case. The cap is computed from the initial spherical profile, so an overdensity still triggers mass refinement.
* **Gas sink.** Define $\rho_{\rm ref}=\dot M_0/(4\pi R_{\rm circ}^2v_c)$. Within $r<2$, only gas with $T<2T_c$ and $\rho>10\rho_{\rm ref}$ is eligible. Over $\tau$, remove $(1-e^{-\tau/t_{\rm circ}})$ of each of $(m,p_R,L_z,p_z,E_{\rm gas})$. This preserves the remaining gas's specific angular momentum, velocity and temperature. Bookkeep the removed mass, spin and energy including $m\Phi$. The sink represents star formation only as gas removal. It produces no particles or feedback.

### Numerical checks

The solver uses limited piecewise-linear reconstruction, moving-frame HLLC and Heun RK2. Apply half a sink step and half a cooling step before hydro, then the same operations in reverse order. Remapping integrates overlap volumes and uses each overlap's cylindrical lever arm for $L_z$. A donor-wise correction preserves the donor's total $L_z$. The gravitational work includes changes of cell position and the potential energy carried by mass flux.

Cold, rapidly rotating rings can exhaust their internal energy if a change of radius increases the rotational kinetic energy at fixed $L_z$. Recompute risky faces with first-order HLLE. For a remaining deficit, redistribute thermal energy from face neighbors while keeping each cell's mass and momenta fixed. These runs allowed up to four face layers before retrying with a smaller timestep. The [higher resolution subsonic experiment](SUBSONIC_FLOW.md) increases that limit to six and still uses the smallest successful neighborhood. Remapping instead defers changes with insufficient heat among immediate neighbors. This procedure conserves total energy but can change local cooling. The report below quantifies it separately from the conservation error.

The reference equations follow [CGM_ICs at `0983e12f`](https://github.com/dfielding14/CGM_ICs/tree/0983e12fd825e18e00a400794d5eb788e4f9e443), pinned by AthenaK's `gotham_dev` branch at [`891f06cf`](https://github.com/dfielding14/athenak/blob/891f06cf45513a9ea19804032e5532875e51f901/src/pgen/gotham.cpp#L1035-L1055). The rotation law follows `SetRotation` with a regularized origin. The [optional cross-check](../tests/check_cgm_ics.py) runs the original dimensional shooting solver independently. Across 107 and 59 samples from $0.4R_{\rm sonic}$ to $100R_{\rm circ}$, the maximum fractional discrepancies for $(\dot M_0,\rho,u,T)$ were $(3.86\times10^{-8},5.16\times10^{-8},3.03\times10^{-8},4.97\times10^{-7})$ or smaller. See the [measured errors](../output/rotating_flow/cgm_check.log).

```sh
# Point this at the listed CGM_ICs checkout to repeat the optional comparison.
CGM_ICS=/path/to/CGM_ICs
PYTHONPATH=".:$CGM_ICS/pysrc" .venv/bin/python -B tests/check_cgm_ics.py
```

The primary solver needs no AthenaK installation. [The regression log](../output/rotating_flow/tests.log) includes the command and the selected 1D and 2D tests. The 3D suite stays paused.


## Reading the outputs

Each `nN_capC` directory contains `rs0.1/` and `rs10/`. Each case stores `initial.npz`, half-orbit snapshots, `final.npz`, `history.csv` and `rates.npz`. Snapshots include the generating points, cell volumes and centroids, conserved integrals `U`, and primitives `q` in the order $(\rho,v_R,v_\phi,v_z,P)$. The history records the integrated mass, angular momentum and energy fluxes at the physical boundary, together with radiative losses, gas removal and refinement counters. The two drivers [rotating_flow.py](../movingmesh/problems/rotating_flow.py) and [cooling_flow.py](../movingmesh/problems/cooling_flow.py) are separate experiments.

Define $\dot M_b=-\Delta M_{\rm out}/\Delta t$ and $\dot J_b=-\Delta L_{\rm out}/\Delta t$ from the accepted RK fluxes. The sign convention in `history.csv` is outward positive. At every recorded time the audit checks

$$
\begin{aligned}
M-M_0+M_{\rm out}+M_\star &=0,\\
L_z-L_{z,0}+L_{\rm out}+L_\star &=0,\\
\mathcal E-\mathcal E_0+E_{\rm out}+E_\star+E_{\rm rad}&=0,\\
\mathcal E&=\sum_i(E_{{\rm gas},i}+m_i\Phi_i).
\end{aligned}
$$

$E_\star$ includes the binding energy of removed gas and can be negative. For each saved snapshot the analysis rebuilds the Voronoi cells and recomputes the totals directly from `U`. The maximum absolute residuals in `summary.csv` use the delivered mass $M_b=-M_{\rm out}(t_{\rm end})$ as the scale, with factors $R_{\rm circ}v_c$ for spin and $v_c^2$ for energy. This is more stringent than normalizing by the whole initial halo.

* **`orbits.csv`** gives full-orbit means. `sfr` and `spin_fraction` measure $\Delta M_\star/\Delta M_b$ and $\Delta L_\star/\Delta J_b$. `volume_growth` and `volume_spin_growth` measure the change in enclosed gas mass and spin, divided by their boundary supplies. `median_R` is the median cylindrical removal radius, interpolated within logarithmic bins of width 0.059 dex.
* **`summary.csv`** includes cumulative budgets and costs, plus the same rate diagnostics over the final **quarter orbit**. `formed_fraction` is the integrated ratio over the full run. `jstar` is the cumulative specific angular momentum removed. `jstar_rate` is a rate divided by the mass supply. `spin_fraction` divides by the angular momentum supply.
* **`radial.csv`** samples the final state at 221 radii. Each sphere uses 2,048 equal-solid-angle samples of the containing Voronoi cells. Temperature and inward Mach number are weighted by positive inward mass flux. Net flux includes both signs. `r2_cold` and `r2_very_cold` use $T<2T_c$ and $T<0.1T_c$, respectively, as fractions of gross inward mass at $r=2$. Time averages weight each sample by elapsed time.
* **`rates.npz`** stores those flux distributions at $r=2$ and the binned cumulative mass removed at each cylindrical radius. The distributions figure shows the last quarter orbit per dex. The dotted angular momentum curve integrates the isotropic supply law $F(<j)=1-\sqrt{1-j}$ for $0\le j\le1$. It follows from $j=\sin^2\theta$ and a uniform distribution of $\cos\theta$.
* **Figures** are exported by `dbfplot` as PNG and PDF. The evolution plot divides rates by the target values $\dot M_0$ and $\dot J_0=2\dot M_0/3$. The tables use the measured boundary supplies. The flow maps use the evolved Voronoi cells with a common scale in each column. Arrows give the meridional direction with reduced length at speeds below $0.05v_c$. Triangular colorbar ends mark clipping.

For the enclosed budget, clip each Voronoi polygon at $r=2$ and integrate its fraction of the cell volume with the cylindrical measure $2\pi R\,dR\,dz$. The clipped volumes recover the analytic sphere volume to $6\times10^{-7}$ relative precision. At the saved orbit endpoints this gives a separate estimate

$$
\langle\dot M(2)\rangle_{\rm budget}=
\frac{M_{<2}(t_2)-M_{<2}(t_1)+\Delta M_\star}{t_2-t_1}.
$$

Use the same expression with $L_z$ for angular momentum. Between snapshots, `growth` and `spin_growth` use whole cells selected by centroid. Only the outer flux in the global balance is integrated directly by the solver. In orbit four of the cold case, the coarsest constant-target run gives $1.103\,\dot M_b$ by surface sampling versus $0.998\,\dot M_b$ from the enclosed budget. The finest graded run gives $1.000$ versus $0.998$. Use the enclosed budget for mass balance and the surface distributions for the phase of the incoming gas.

## Test matrix

Download the [36 orbit averages](../output/rotating_flow/all_orbits.csv) or the [12 run summaries](../output/rotating_flow/all_summary.csv). These concatenate the per-pair CSVs below and add `resolution` and `shell_cap`.

All calculations use the same two spherical solutions and the same cooling, rotation and sink prescriptions. The following commands reproduce the pairs in separate directories under `output/repeat`. The default comparison script verifies the budgets before plotting.

```sh
export MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for pair in 16:0 16:192 32:0 32:384 64:768 128:1536; do
    n=$(echo "$pair" | cut -d: -f1)
    c=$(echo "$pair" | cut -d: -f2)
    stop=25.132741228718345
    if [ "$n" = 32 ]; then stop=6.283185307179586; fi
    .venv/bin/python -m movingmesh.problems.rotating_flow --resolution "$n" --shell-cap "$c" --end "$stop" --output output/repeat
    .venv/bin/python -m movingmesh.analysis.compare_rotating_flow "output/repeat/n${n}_cap${c}"
done
```

| $N$ | $C$ | Orbits | Purpose | Outputs |
| ---: | ---: | ---: | --- | --- |
| 16 | 0 | 4 | Constant target to the outer boundary | [Orbit means](../output/rotating_flow/n16_cap0/orbits.csv) · [Costs and budgets](../output/rotating_flow/n16_cap0/summary.csv) |
| 16 | 192 | 4 | Same inner target with graded halo | [Orbit means](../output/rotating_flow/n16_cap192/orbits.csv) · [Costs and budgets](../output/rotating_flow/n16_cap192/summary.csv) |
| 32 | 0 | 1 | Halve the global target mass | [Orbit means](../output/rotating_flow/n32_cap0/orbits.csv) · [Costs and budgets](../output/rotating_flow/n32_cap0/summary.csv) |
| 32 | 384 | 1 | Same inner target with graded halo | [Orbit means](../output/rotating_flow/n32_cap384/orbits.csv) · [Costs and budgets](../output/rotating_flow/n32_cap384/summary.csv) |
| 64 | 768 | 4 | Intermediate resolution | [Orbit means](../output/rotating_flow/n64_cap768/orbits.csv) · [Costs and budgets](../output/rotating_flow/n64_cap768/summary.csv) |
| 128 | 1536 | 4 | Finest inner resolution | [Orbit means](../output/rotating_flow/n128_cap1536/orbits.csv) · [Costs and budgets](../output/rotating_flow/n128_cap1536/summary.csv) |

Only compare equal durations. Changing $C$ also changes the initial Voronoi tessellation. The graded cases test sensitivity to outer resolution at fixed inner target. Changing $N$ changes the mass represented by a cell, so doubling $N$ does not double spatial resolution.


## Resolution, cost and limitations

**Constant mass target through $100R_{\rm circ}$.** The four-orbit pair used $N=16$. Its [maps](../output/rotating_flow/n16_cap0/inner_flow.pdf), [evolution](../output/rotating_flow/n16_cap0/evolution.pdf) and [profiles](../output/rotating_flow/n16_cap0/radial.pdf) show the same hot and cold feeding modes as the finer graded pair. The table compares orbit-four rates at the same inner target, with the computational work integrated over all four orbits.

| $R_{\rm sonic}/R_{\rm circ}$ | Halo | Cell updates | Elapsed | $\Delta M_\star/\Delta M_b$ | $\Delta L_\star/\Delta J_b$ | $\Delta M(<2)/\Delta M_b$ |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0.1 | Constant target | 128.68 M | 2,654 s | 108.6% | 105.2% | −5.83% |
| 0.1 | Graded | 2.68 M | 121 s | 106.2% | 102.6% | −1.52% |
| 10 | Constant target | 8.77 M | 264 s | 95.9% | 96.1% | +3.86% |
| 10 | Graded | 1.33 M | 69 s | 95.5% | 95.5% | +4.08% |

The larger difference in the hot case is a reason to keep both controls. The uniform-target hot run is still drawing down its central gas reservoir faster than the finest graded run. Using $C=12N$ is economical for exploring inner resolution, with a measurable effect on the rates.

**Outer resolution.** At $N=32$ the constant-target pair started with 73,562 and 7,439 cells. Grading the halo at $C=384$ reduced this to 1,680 and 1,109. The following numbers span the same first orbit. One cell update counts a cell advanced through an accepted RK2 step. The elapsed times include initialization, compilation and output, and other runs were executing on the same machine. Cell updates give a more repeatable cost comparison.

| $R_{\rm sonic}/R_{\rm circ}$ | Halo | Cell updates | Elapsed | $\Delta M_\star/\Delta M_b$ | $\Delta L_\star/\Delta J_b$ |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0.1 | Constant target | 72.07 M | 2,091 s | 34.94% | 28.68% |
| 0.1 | Graded | 1.63 M | 67 s | 34.68% | 28.38% |
| 10 | Constant target | 5.20 M | 122 s | 32.81% | 32.66% |
| 10 | Graded | 0.78 M | 31 s | 32.77% | 32.64% |

The graded halo lowered the work by factors of 44.3 and 6.65 at this resolution. The contrast follows from $dN/d\ln r=N r/u(r)$ for a constant target outside the taper. The slower hot reference packs many more cells into the outer halo for a given inner mass resolution.

**Inner resolution.** The orbit-four values below all use the same grading law, $C=12N$. The hot and cold columns label the state arriving at $r=2$.

| $N$ | Hot mass removal / supply | Cold mass removal / supply | Hot $R_{50}$ | Cold $R_{50}$ | Cold inflow at $T<0.1T_c$ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 106.2% | 95.5% | 0.734 | 0.735 | 13.94% |
| 64 | 104.5% | 97.1% | 0.727 | 0.839 | 2.23% |
| 128 | 101.9% | 99.0% | 0.720 | 0.766 | 0.49% |

The hot versus cold distinction at $r=2$ survives these tests. The low-temperature tail is strongly resolution dependent. The median removal radius in the cold run also shifts nonmonotonically. Treat detailed disk structure and the coldest temperatures as unresolved. The sink acts over an imposed orbital timescale. Agreement between supply and removal checks the gas budget. A physical star formation efficiency lies outside this model.

The mass thresholds trigger adaptation every five steps. They are soft limits because neighboring mesh changes can conflict, and a change that would leave insufficient internal energy may be deferred. In the finest final snapshots, 0.17% and 0.30% of cells lay outside the factor-of-two target band. The largest cells contained 2.30 and 2.61 times their respective targets.

**Thermal redistribution.** On the finest pair the accepted hydro updates redistributed heat totaling 1.46% and 0.143% of $E_{\rm rad}$. The subsets requiring more than immediate neighbors were 0.427% and 0.0027%. Remapping transferred an additional 0.625% and 0.208%. These figures count energy moved once from donor to recipient, with no net change to total energy. The predictor transfer is recorded separately because the predictor is discarded. The fractions of cell updates flagged for a first-order flux retry were 0.038% and 0.083%. Global conservation alone cannot establish the accuracy of the local temperature or the cooling loss.

**Boundary response.** For $N=128$ the measured mean mass supply differed from $\dot M_0$ by $+0.31\%$ and $+0.068\%$. The actual specific angular momenta of the supplied gas were 0.66654 and 0.66647, close to $2/3$. This is an open boundary with the outgoing characteristic determined by the fluid, so small changes in mass supply are expected.

**Verification.** All 12 runs completed, with 49,188 accepted steps and no timestep halvings. Across all histories the largest normalized mass, angular momentum and energy residuals were $9.89\times10^{-14}$, $1.16\times10^{-13}$ and $3.02\times10^{-12}$. The [1D and 2D regression suite](../output/rotating_flow/tests.log) passed 190 tests, including 23 specific to this experiment. The [output audit](../output/rotating_flow/audit.log) covers the saved states, rate integrals and exported figures.

