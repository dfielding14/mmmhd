# A settled subsonic rotating cooling flow

The [accelerated solver](FAST_RZ.md) can restart these snapshots with compiled geometry, local conservative remapping and up to five inner steps per halo step. The measurements below are the original global-step results.

For work on the disk, start with the [mild blend at orbit 32](../output/subsonic/settled_blend_N128.zip). The [mass control](../output/subsonic/settled_mass_N128.zip) starts at the same age. Both have $N=128$, $C=1536$ and $R_{\rm sonic}=0.1R_{\rm circ}$. I kept the [first-order rotating halo](ROTATING_ICS.tex), its inner taper, the cooling law, the sink and the characteristic boundary unchanged. The flow forms its own disk with no seeded cold gas or artificial damping.

The startup wave remains in a run begun at $t=0$. Starting analysis at orbit 32 allows the initial pulse and the first returning disturbance to pass the inner halo. The original clock, generator positions, refinement cadence and cumulative budgets carry through the restart. Here $r=(R^2+z^2)^{1/2}$, $t_0=R_{\rm circ}/v_c$ and $t_{\rm circ}=2\pi t_0$. One crossing of the box at $v_c$ takes $15.92\,t_{\rm circ}$. The supplied gas takes about $366\,t_{\rm circ}$ to travel from the edge to $r=1$ in the spherical model. The inner mass and spin budgets settle well before the whole halo is replaced.

The $N=128$ blend resolves the hot side of the disk more finely than $N=256$ mass refinement at half the cell updates. Both give stable accretion rates. The [radial profiles](../output/subsonic/diagnostics/disk_profiles.pdf) show why the local disk thickness and cooling still need resolution checks.

## Use the saved state

From the project root, use new output directories. The example follows the blend for another four orbits. The end time is absolute in units of $R_{\rm circ}/v_c$, with $t_{\rm circ}=2\pi R_{\rm circ}/v_c$. In the existing workspace the full original trajectory is also available, including the frames before the restart.

~~~sh
.venv/bin/python -m movingmesh.problems.rotating_flow --sonic 0.1 --ic rotating \
    --resolution 128 --shell-cap 1536 --thermal-weight 0.0625 \
    --restart output/subsonic/returnmix/n128_cap1536/rs0.1/half_orbit_64.npz \
    --end 226.1946710584651 --frames --output output/from_settled_blend
~~~

For mass refinement use `return128` in the path, set `--thermal-weight 0` and choose a different output directory. To use a zip archive, unpack it into a fresh directory and follow its README. It includes every half-orbit checkpoint through the chosen state, with the history and rates truncated there. It omits the movie frames. The restart driver reads the neighboring files, so keep the directory together.

I unpacked each archive and reran through the next half-orbit checkpoint. Every array in that snapshot and every original history field except wall time agreed bit for bit with the unbroken interval on this Mac. See the [mass replay](../output/subsonic/diagnostics/return128_restart.log), [blend replay](../output/subsonic/diagnostics/returnmix_restart.log) and [packing script](../studies/subsonic/experiments/bundle.py).

## What happened to the pulse?

[Mass run through orbit 36](../output/subsonic/diagnostics/return128_transit.pdf) · [Mild blend](../output/subsonic/diagnostics/returnmix_transit.pdf) · [Movie of the launch and disk](../output/subsonic/diagnostics/wave_and_disk.mp4)

The maps give signed solid-angle means on fixed spheres. At each sample I evaluate the initial solution at the current cell centroid. The linear characteristic amplitudes are

$$
A_\pm=\tfrac12\left(\delta v_r\pm\frac{\delta P}{\rho_i c_i}\right).
$$

The dashed curves follow the spherical reference with positive inward speed $u_0$. The estimated outward travel time from $r=1$ is $\int_1^{100} dr/(c_0-u_0)=16.23\,t_{\rm circ}$. The return time is $\int_1^{100}dr/(c_0+u_0)=14.68\,t_{\rm circ}$. At $r=8$ the returning signal peaks at orbit 29.92 in the mass run, close to the predicted 29.97. It reaches $0.00114\,v_c$ above the preceding mean. The initial outgoing trough there was $-0.04542\,v_c$. These are signed shell amplitudes at different times. Geometric spreading, dissipation and the outer mesh all contribute, so their ratio cannot give a boundary reflection coefficient.

For [arrival measurements](../output/subsonic/diagnostics/return128_arrival.csv) at each radius I use the predicted return time $\tau$ in orbits, a reference interval $[\tau-6,\tau-2]$ and a peak search over $[\tau-2,\tau+3]$. For the separate [fixed-window comparison](../output/subsonic/diagnostics/return128_acoustics.csv) I measure fluctuations relative to the mean over orbits 8–12. This holds the reference fixed across the launch and late intervals. The RMS of the outgoing shell mean at $r=8$ falls from $0.01390\,v_c$ in orbits 0–4 to $0.00293\,v_c$ in orbits 32–36. The table also gives the mean and the RMS about each interval's own mean.

## Does the disk keep accumulating mass?

Initially the analytic taper forces accumulation. In units of $R_{\rm circ}$, the subsonic solution has $s=(1+r^4)^{1/4}$ and

$$
\dot M_i(r)=\dot M_0(r/s)^3,\qquad
\frac{d\dot M_i}{d\ln r}=\frac{3\dot M_0 r^3}{(1+r^4)^{7/4}}.
$$

Only $0.595\,\dot M_0$ crosses $r=1$ initially. The largest imposed buildup per logarithmic radius is at $r=(3/4)^{1/4}=0.931$. Refining a fixed analytic start leaves that imbalance in place. The taper is applied only at initialization. Thereafter the hydrodynamic fluxes determine how gas reaches the disk.

I clip the actual volume of every intersecting cell at $r=2$ and add the sink removal. For a time interval $\Delta t$ the inward mass flux obeys

$$
\overline{\dot M}(2)=\frac{\Delta M_{<2}+\Delta M_\star}{\Delta t}.
$$

I apply the same test to $J_z$. Mass and angular momentum rates below use $\dot M_0$ and $\dot J_0=(2/3)\dot M_0 R_{\rm circ}v_c$. The sink's mean specific angular momentum uses $R_{\rm circ}v_c$. Each row averages orbits 32–36.

| $N$ and rule | Net inflow at 2 | Sink | Mass growth | Spin growth | $\langle j_\star\rangle$ | $R_{50}$ | $z_{\rm rms}$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| [64 mass](../output/subsonic/diagnostics/return64_rates.csv) | 1.00034 | 0.99743 | 0.00292 | 0.00231 | 0.66661 | 0.747 | 0.0769 |
| [128 mass](../output/subsonic/diagnostics/return128_rates.csv) | 1.00123 | 1.00136 | −0.00012 | 0.00041 | 0.66653 | 0.754 | 0.0750 |
| [128 mild blend](../output/subsonic/diagnostics/returnmix_rates.csv) | 1.00175 | 1.00366 | −0.00191 | −0.00024 | 0.66527 | 0.775 | 0.0509 |

The early accumulation is real. The mass run at $N=128$ stores $0.191\,\dot M_0$ on average during orbits 0–4 and $0.00056\,\dot M_0$ during orbits 8–12. In **every** four-orbit interval from 12 to 36, both $N=128$ runs have net inflow, sink removal and mean cold mass within $0.5\%$ of $\dot M_0$, $\dot M_0$ and $\dot M_0 t_\star$, respectively. These are six disjoint intervals, including the first return. The median cylindrical sink radius $R_{50}$ and the thickness remain sensitive to refinement even after the total accretion rates agree.

The driver saves the first accepted state at or after each scheduled half orbit, shortening a step only at the requested end. The rate tables give both the nominal intervals and their actual endpoints. The budget integrals use the actual elapsed time. $R_{50}$ uses the mass removed over that interval, interpolated within logarithmic bins.

## Which mesh resolves the disk?

[Resolution comparison](../output/subsonic/diagnostics/resolution.pdf) · [Actual cells at orbit 16](../output/subsonic/diagnostics/disk_mesh.pdf) · [Radial profiles](../output/subsonic/diagnostics/disk_profiles.pdf) · [Numerical table](../output/subsonic/diagnostics/comparison.csv)

The inner target mass is $\dot M_0t_0/N$. With the same outer grading $C=12N$, the three initial meshes have 3,360, 6,721 and 13,441 cells. At fixed $N$ the initial mesh and gas integrals match bit for bit. The [refinement score](ROTATING_BOX.md#which-cells-are-refined) is

$$
S=\frac{m}{m_t(r)}
\left[1+\beta w(r)\left(\frac{T}{T_{\rm cut}}-1\right)\right].
$$

The weight $w$ is unity inside $r=1$ and drops with a cosine taper to zero at $r=2$. The mass, mild and strong rules use $\beta=0,1/16,1/4$. At the cooling cutoff the three rules give the same score. At $T_{\rm vir}$ inside $r=1$ the multipliers are 1, 2.91 and 8.66.

The table measures the launch and the subsequent disk separately. $E_+(8)$ integrates $4\pi r^2\langle\rho_i(c_i+v_{r,i}) A_+^2\rangle$ over $4\le t/t_0\le13$ in units of $\dot M_0t_0v_c^2$. The other physical columns cover **orbits 12–16**. Lengths are in $R_{\rm circ}$. Cost counts millions of accepted RK2 cell updates from 0 to 16, excluding the sensitivity runs, replays and later continuations. Wall times varied with the other jobs on the Mac.

| $N$ | Rule | $E_+(8)$ | Inflow at 2 | Sink | $R_{50}$ | $h_{\rm hot}$ | $z_{\rm rms}$ | $\langle v_z^2\rangle/\langle T\rangle$ | Updates, millions |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | Mass | 0.0487 | 0.9992 | 1.0008 | 0.748 | 0.1178 | 0.0818 | 2.104 | 81.1 |
| 128 | Mass | 0.0508 | 0.9989 | 1.0010 | 0.752 | 0.0775 | 0.0757 | 1.647 | 234.5 |
| 256 | Mass | 0.0543 | 0.9988 | 0.9986 | 0.764 | 0.0503 | 0.0605 | 0.982 | 735.0 |
| 64 | Mild | 0.0533 | 1.0007 | 0.9973 | 0.778 | 0.0471 | 0.0508 | 0.414 | 119.3 |
| 128 | Mild | 0.0514 | 0.9968 | 0.9997 | 0.776 | 0.0334 | 0.0522 | 0.402 | 371.1 |
| 256 | Mild | 0.0539 | 1.0046 | 1.0069 | 0.765 | 0.0238 | 0.0533 | 0.507 | 1,135.3 |
| 128 | Strong | 0.0528 | 0.9993 | 0.9996 | 0.785 | 0.0170 | 0.0523 | 0.236 | 520.0 |

**The pulse survives refinement.** The measured outgoing energy at $r=8$ ranges from 0.0487 to 0.0543. Both fine runs finish with zero timestep rejections. Across the seven cases the largest recorded mass, spin or energy residual is $3.45\times10^{-13}$ when scaled by the supplied mass and the corresponding powers of $R_{\rm circ}$ and $v_c$. This includes radiation, potential energy, boundary fluxes and the sink.

**The mild blend buys smaller hot cells at a useful cost.** At $N=128$ it costs 1.58 times as many updates as mass refinement. Compared with $N=256$ mass, it costs 50.5% as much, has the same measured cold cell size to three significant figures (0.0159) and has 34% smaller hot cells. The stronger blend costs another 40% at $N=128$.

For these sizes I intersect the Voronoi edges with 64 lines spaced uniformly in $R^2$ over $0.2<R<1$, on each face of the disk, in 65 snapshots per four-orbit interval. I use the median $\sqrt{A_{Rz}}$ of the first hot cell ($T\ge0.5T_{\rm vir}$) and last cold cell ($T<2T_{\rm cut}$) along valid cuts. Thickness uses the mass-weighted second moment about $z=0$ of **all** cold column segments out to $|z|=1$, including detached material. The vertical velocity statistic is $\int_{\rm cold}\rho v_z^2\,dV/\int_{\rm cold}P\,dV$. Infall and coherent oscillations both contribute.

**The disk structure is still sensitive to resolution.** The mild blend's overall thickness changes by only 2.2% going from $N=128$ to 256. At $R=0.543$ it increases from 0.0277 to 0.0390, a 41% change. The $N=256$ mass run gives 0.0661 there. The [radial data](../output/subsonic/diagnostics/disk_profiles.csv) show a narrower peak in cold surface density near $R=0.83$ in the blend. At $N=256$ the last cold cell touches the first hot cell on 58% of valid cuts with mass refinement and 91% with the mild blend. These runs have no explicit conduction or viscosity. Finer sampling of the hot gas does not establish a converged thickness or physical mixing rate at the contact.

The [time sampling check](../output/subsonic/diagnostics/time_sampling.csv) repeats the measurement with only the nine half-orbit snapshots. The largest change in overall thickness among the seven runs is 6.9% going from nine to 65 samples. For the $N=256$ mass and mild cases the thickness ratio at $R=0.543$ changes from 1.81 to 1.70. The disk tables and profiles use all 65 samples. The [sampling script](../studies/subsonic/experiments/time_sampling.py) also checks the two archived recovery controls.

## How much cooling follows a remap?

The table gives a replay of orbits 12–12.5 in each of the five runs below. Each replay reproduced the next saved mesh and every conserved variable exactly. For every split or merge step with a following source step in the interval, I applied that same sink and cooling half step to **both** the original cells and the remapped cells. The original-mesh calculation is discarded. The paired differences in radiation are summed and divided by the actual radiation in the indicated region over the half orbit.

The two mass columns measure the signed change in mass below a temperature threshold across the remap itself, in units of $\dot M_0\Delta t$. Gas can cross a threshold many times. The radiation columns use $\dot M_0 \Delta t\,v_c^2$. Here the disk aperture uses cell centroids in $0.2\le R<1$, $|z|<1$ and includes the halo above and below the disk. The middle temperature range is $2T_{\rm cut}\le T<0.5T_{\rm vir}$ in that aperture.

| $N$ and rule | $<2T_{\rm cut}$ | $<5T_{\rm cut}$ | All radiation | Disk | Middle | Immediate, all | Immediate, disk |
|---|---:|---:|---:|---:|---:|---:|---:|
| [128 mass](../output/subsonic/diagnostics/phase_rotating_rs0.1_24.csv) | −5.436 | −0.926 | 6.119 | 1.498 | 0.329 | 3.19% | 9.73% |
| [256 mass](../output/subsonic/diagnostics/phase_mass_six_rs0.1_24.csv) | −5.357 | −0.989 | 6.153 | 1.483 | 0.327 | 2.73% | 8.36% |
| [128 mild blend](../output/subsonic/diagnostics/phase_mix0625_rs0.1_24.csv) | −1.687 | −0.293 | 6.115 | 1.099 | 0.073 | 1.94% | 5.93% |
| [256 mild blend](../output/subsonic/diagnostics/phase_heat_only_rs0.1_24.csv) | −1.792 | −0.225 | 6.150 | 1.143 | 0.067 | 1.79% | 5.94% |
| [128 stronger blend](../output/subsonic/diagnostics/phase_mix25_rs0.1_24.csv) | −0.671 | −0.091 | 6.137 | 0.984 | 0.080 | 1.22% | 3.72% |

At $N=256$ the mass run radiates 30% more in the disk aperture than the mild blend while the total luminosities agree to 0.06%. Most of the aperture difference comes from intermediate temperatures. The immediate remap excesses differ by only $0.124-0.068=0.056$, about one sixth of the $0.341$ difference in disk radiation.

I repeated the measurement at **orbits 15.5–16**. At $N=256$, the [mass run](../output/subsonic/diagnostics/phase_mass_six_rs0.1_31.csv) radiated 1.406 in the disk aperture and the [mild blend](../output/subsonic/diagnostics/phase_heat_only_rs0.1_31.csv) radiated 1.049. The mass run was 34% brighter there and 0.9% brighter globally. Intermediate temperatures accounted for 0.270 of the 0.357 local difference. The immediate remap difference was 0.055. This probe misses subsequent changes in the dynamics and cooling history. It cannot identify the total numerical contribution to the radiation.

At $N=128$ the immediate response in the second interval is [9.71% for mass](../output/subsonic/diagnostics/phase_rotating_rs0.1_31.csv), [5.82% for the mild blend](../output/subsonic/diagnostics/phase_mix0625_rs0.1_31.csv) and [3.61% for the strong blend](../output/subsonic/diagnostics/phase_mix25_rs0.1_31.csv) in the disk aperture. The stronger blend deserves consideration if disk radiation is the main observable. It has only one resolution and 16 orbits of data. The mild blend has both a resolution sequence and a long, verified restart. The operator measurements cover 19,378 accepted steps in ten replays. They sample two half orbits out of the four-orbit comparison interval.

## Pressure recovery near the axis

In the original $N=256$ mild-blend run a dense ring at $R\simeq0.029$ moved outward while the radius of its volume centroid decreased. Representing the same angular momentum on a ring of smaller radius raises $L_z^2/(2mR^2)$. The cold patch had very little internal energy left. At step 36354, even $\Delta t/512$ exhausted the heat available within four face layers in the predictor. The run stopped at $6.545\,t_{\rm circ}$.

I kept the existing conservative recovery and allowed it to search **up to six face layers**. It still tries immediate neighbors first and stops at the first sufficient pool. A factor of two in cell count per unit mass in two dimensions reduces the characteristic spacing by about $\sqrt{2}$. Six layers is a practical approximation to the previous four-layer reach, with no guarantee of equal physical distance on irregular cells. The operation changes only the energy column, preserves its sum, and leaves the mass and all three momenta of each cell intact. Splits and merges still have only immediate neighbors available and can be deferred. There is no added energy floor.

The [exact-state regression](../output/subsonic/diagnostics/heat_regression.txt) passed at the original full timestep on three rejected states. I independently replayed all 3,283 accepted steps from orbit 6.5 to 7 using the final solver. The [next generator positions and conserved state](../output/subsonic/diagnostics/phase_heat_only_rs0.1_13.csv) matched bit for bit. The cold-phase accounting residual was below $10^{-12}$ of the supplied mass. The [15 selected subsonic and numerical tests](../output/subsonic/diagnostics/tests.txt) passed, including a cold patch with useful heat six faces away and a case with insufficient heat anywhere.

I also tested converting rotational shear to heat in a ring and its face neighbors after repeated rejections. That conserves total $J_z$ but transports it between cells. The [half-orbit control](../output/subsonic/diagnostics/recovery_control.csv) took 266 rejected attempts and 45 corrector interventions, compared with zero of either for the wider heat search. The two sink rates were 0.9943 and 0.9961. I left shear conversion out of the production solver. Moving heat between cells can still change their cooling, even when energy closes exactly.

The sensitivity controls below use the same initial conditions, $N=256$ and orbits 12–16. Rejections and interventions count the full 16 orbits. The alternative shear recovery was enabled only in the last row.

| Run | Rejections | Shear corrections | Inflow at 2 | Sink | $R_{50}$ | $z_{\rm rms}$ |
|---|---:|---:|---:|---:|---:|---:|
| [Mass, four layers](../output/subsonic/diagnostics/fine_rates.csv) | 2 | 0 | 0.9998 | 1.0020 | 0.754 | 0.0661 |
| [Mass, six layers](../output/subsonic/diagnostics/mass_six_rates.csv) | 0 | 0 | 0.9988 | 0.9986 | 0.764 | 0.0605 |
| [Mild blend, six layers](../output/subsonic/diagnostics/heat_only_rates.csv) | 0 | 0 | 1.0046 | 1.0069 | 0.765 | 0.0533 |
| [Mild blend, four layers plus shear](../output/subsonic/diagnostics/mix0625_fine_rates.csv) | 266 | 45 | 0.9996 | 0.9958 | 0.775 | 0.0509 |

Increasing the search radius lowers the measured thickness by 8.4% for mass refinement. The mild blend is 4.5% thinner in the shear trial than in the six-layer run. For comparison, switching from mass to mild refinement with six layers reduces the measured thickness by 11.9%. These are single trajectories. They do not separate a systematic shift from time variability. For example, the [four-layer mass continuation](../output/subsonic/diagnostics/post_mass_disk.csv) gives $z_{\rm rms}=0.0591$ over orbits 16–20. Over orbits 12–16, the accepted hydro and remap operations in the two primary fine runs transfer heat equal to 1.18% and 1.63% of the radiated energy, respectively. This counts heat moved once from donor to recipient. Its net contribution to the energy budget is zero.

## The outer cells

The radial velocity of the outermost gas cells overestimates the flux admitted by the characteristic boundary. At $N=128$ in orbits 32–36, the sampled flux at $r=98$ is $1.178\,\dot M_0$, while the clipped mass budget gives $1.000\,\dot M_0$. At $r=90$ these are 1.017 and 0.997. The imposed characteristic state couples the velocity and sound speed. Equating the wall flux to the extrapolated cell velocity would change the boundary condition.

I repeated orbits 24–36 from exactly the same $N=64$ checkpoint with the mass target reduced only at $r>75$. The multiplier on the refinement score rises smoothly to eight at $r=90$. The extra cells cost 27% more updates over those 12 orbits. In orbits 32–36, the absolute sampled-minus-budget discrepancy at $r=98$ fell from 0.270 to 0.040 in units of $\dot M_0$. At $r=90$ it fell from 0.112 to 0.003. Use the budget for fluxes, and treat velocity structure in the last few cells with caution. The [trial script](../studies/subsonic/experiments/outer_mesh.py) applies this grading only in the [outer mesh control](../output/subsonic/diagnostics/edge64_halo.csv). The archives use the original grading. See the [matched baseline](../output/subsonic/diagnostics/return64_halo.csv) and [higher resolution](../output/subsonic/diagnostics/return128_halo.csv).

## Reproduce the calculations

Run from the repository root with the existing virtual environment. The following example starts the fine blend from the analytic halo in a new directory. The solver uses double precision on the CPU. The characteristic outer boundary, cooling, sink, mesh motion and refinement cadence are identical across the primary comparison.

~~~sh
export PYTHONPATH=. MPLBACKEND=Agg VECLIB_MAXIMUM_THREADS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m movingmesh.problems.rotating_flow --ic rotating --sonic 0.1 \
    --resolution 256 --shell-cap 3072 --thermal-weight 0.0625 \
    --frames --end 100.53096491487338 --output output/repeat/heat_only
~~~

The run names below match the saved directories under `output/subsonic`. For a fresh suite keep the names and change the root. Use $C=12N$ and the same 16-orbit end time as above for the common comparison.

| $N$ | Mass | $\beta=1/16$ | $\beta=1/4$ |
|---:|---|---|---|
| 64 | `return64` | `mix0625_64` | |
| 128 | `rotating` | `mix0625` | `mix25` |
| 256 | `mass_six` | `heat_only` | |

The three 36-orbit runs continued from the corresponding 16-orbit final states. Use the same flags, a separate output directory, `--restart` pointing at that run's `final.npz`, and `--end 226.1946710584651`. Keep the intermediate stop at 16 for exact reproduction of the clipped last step. The continuations are `return64` (use a separate name for its 16-orbit precursor), `return128` and `returnmix`. The [outer control](../studies/subsonic/experiments/outer_mesh.py) starts from the 24-orbit mass state at $N=64$.

The two fine calculations reused all accepted steps through orbit 8 for mass and 6.5 for the blend. The shorter heat search had succeeded at every step up to these checkpoints. The two [mass](../output/subsonic/diagnostics/phase_mass_six_rs0.1_16.csv) and [blend](../output/subsonic/diagnostics/phase_heat_only_rs0.1_13.csv) replays check the first half orbit following each branch. The discarded runs are preserved separately. The trial with angular momentum exchange is archived under `output/subsonic/experiments/rotation_trial`.

Rebuild the diagnostics from the saved trajectories with the following commands. The audits check mesh geometry, positive pressure, the initial analytic fields, identical initial sites and conserved arrays at fixed $N$, the split and merge counts, every recorded frame time and the open mass, angular momentum and energy budgets. The movie compares the five $N=128$ and $256$ runs up to orbit 16. The top row mirrors the radial velocity change across the symmetry axis. The zoom shows actual Voronoi edges.

~~~sh
.venv/bin/python -m movingmesh.analysis.compare_subsonic return64 rotating mass_six mix0625_64 \
    mix0625 heat_only mix25 return128 returnmix edge64
.venv/bin/python -m movingmesh.visualization.plot_subsonic
.venv/bin/python -m movingmesh.visualization.plot_subsonic --movie
for block in 24 31; do
    .venv/bin/python -m movingmesh.analysis.flow_phase_budget --root output/subsonic --sonic 0.1 \
        --block "$block" --columns rotating mix0625 mass_six heat_only mix25
done
~~~

The analytic start, numerical measurements and plots are in [the driver](../movingmesh/problems/rotating_flow.py), [initial conditions](../movingmesh/cgm.py), [comparison](../movingmesh/analysis/compare_subsonic.py), [operator replay](../movingmesh/analysis/flow_phase_budget.py) and [figure script](../movingmesh/visualization/plot_subsonic.py). The [restart packer](../studies/subsonic/experiments/bundle.py) takes either `return128` or `returnmix` and checks an unpacked copy against the next saved half orbit.
