# Cylindrical disks, external gravity and cooling

Use **$R$–$z$ for a rotating cooling flow**. Each Voronoi cell represents a ring. Gas can move radially, rotate, and flow vertically. The calculation resolves the vertical structure and enforces $\partial_\phi=0$. Use **$R$–$\phi$ for spirals or other nonaxisymmetric features** in a disk of unit thickness. This geometry evolves all three velocity components with $\partial_z=0$.

Both modes use [the cylindrical solver](../movingmesh/cylindrical.py), run on a moving mesh, and support hydro and ideal MHD. The 1D solver is spherical hydro. Its independent potential and blast tests are [below](#verification).

For a continuously replenished halo, see [the rotating transonic cooling flows](ROTATING_FLOW.md). The new spherical outer surface in the meridional plane uses `Mesh.sphere` and a hydro reservoir supplied to `cyl.step`. The rectangular disk example below retains its open outflow boundaries.

[Run the example](#start-a-calculation) · [Gravity](#gravity-and-conservation) · [Verification](#verification) · [Cooling-flow results](#rotating-cooling-flow)

In the [example atmosphere](../output/cooling_flow/meridional.pdf), cooling produces a thin rotating layer. Its [rms height](../output/cooling_flow_late/disk.pdf) changes by 1.9% from $64\times128$ to $128\times256$. In the [magnetized comparison](../output/cooling_flow_late/targets.pdf), thermal targeting gives about one quarter as many cold cells as mass targeting. For the vertical structure of the cold disk, start with a fixed count of moving generators or a mass target and check the number of cells through the layer.

## Start a calculation

From the project directory, run

```sh
python=.venv/bin/python
"$python" -m movingmesh.problems.cooling_flow --n 32 --end 1.6 --output output/my_disk
"$python" -m movingmesh.problems.cooling_flow --n 32 --end 1.6 --bz .05 --output output/my_disk
"$python" -m movingmesh.benchmarks.validate_cylindrical kepler 8
"$python" -m movingmesh.benchmarks.validate_cylindrical loop 8
```

The first two commands run paired cooling-off and cooling-on $R$–$z$ atmospheres. A run takes $N$ radial and $2N$ vertical sites. `--rotation` sets the signed fraction of the midplane circular speed, `--cooling-time` sets the initial central cooling time, and `--bz` supplies a uniform vertical field. A zero field selects hydro. The last two commands exercise the two $R$–$\phi$ examples in [validate_cylindrical.py](../movingmesh/benchmarks/validate_cylindrical.py).

[The cooling-flow example](../movingmesh/problems/cooling_flow.py) defaults to moving a fixed number of generators. Add `--criterion mass` or `--criterion thermal` to split and merge every five steps with limited linear remapping. The target defaults to the initial mean and stays fixed. Override it with `--target`. Since $T$ starts uniform, these default targets are initially proportional. Add `--conductivity`, `--viscosity` or, for MHD, `--parallel-conductivity` to enable transport. All three default to zero.

Each run writes `history.csv` and `final.npz` under `<output>/<model>/<N>/<case>/`, e.g. `output/my_disk/hydro/32/cooling/` or `output/my_disk/thermal_bz0.05/32/cooling/`. The cases `control` and `cooling` use the known equilibrium for reconstruction. The cases `free_control` and `free_cooling` use the same initial data and potential without a supplied equilibrium. Use a new `--output` when changing run time, rotation, cooling parameters, diffusion coefficients or target. Repeating a path overwrites those results.

## Defining a disk in Python

This is a complete step of a magnetized $R$–$z$ calculation in a specified potential. The initial atmosphere and acceleration have no dependence on $\phi$. An imposed vertical field has zero initial Lorentz force.

```python
import numpy as np
from movingmesh import cylindrical as cyl
from movingmesh.problems.cooling_flow import potential, atmosphere

gamma = 5/3
mesh = cyl.Mesh.rz(16, 32, rmax=1., zlim=(-1., 1.), periodic=False)
R, z = mesh.centroid.T
rho, vphi, pressure = atmosphere(R, z)
zero = np.zeros_like(R)
grid = cyl.Field(mesh, np.full_like(R, .05))
q = np.column_stack((rho, zero, vphi, zero, pressure, zero))
U = cyl.conserved(grid, q, gamma)
dt = cyl.timestep(grid, U, gamma, potential=potential)
grid, U, budget = cyl.step(grid, U, dt, gamma, potential=potential,
                           equilibrium=atmosphere, budget=True)
rho, vR, vphi, vz, pressure, BR, Bphi, Bz = cyl.primitive(grid, U, gamma).T
divergence, relative = grid.divergence()
```

Use `grid = mesh` and omit the sixth input column for hydro. Use `periodic=True` for periodic $z$, with periodic initial data and potential. Both choices have a regular, zero-area axis at $R=0$ and an open outer radius. At an open end the exterior state extrapolates outflow and sets inward normal gas speed to zero. Diffusive stress and heat flux vanish there. Pressure and magnetic stresses still act at the boundary, and a magnetic field can carry angular momentum and energy across it.

For a full $2\pi$ annulus, use angles in radians and require $R_{\min}>0$. The two radial boundaries are open and the azimuthal seam is periodic. This example advances a Keplerian disk. The two snippets run independently.

```python
import numpy as np
from movingmesh import cylindrical as cyl

def potential(R, phi):
    return -1./R

gamma = 5/3
grid = cyl.Mesh.rphi(16, 96, rmin=.6, rmax=1.4)
R, phi = grid.centroid.T
q = np.column_stack((np.ones_like(R), 0*R, 1/np.sqrt(R), 0*R, .1+0*R))
U = cyl.conserved(grid, q, gamma)
dt = cyl.timestep(grid, U, gamma, potential=potential)
grid, U = cyl.step(grid, U, dt, gamma, potential=potential)
```

### State conventions

| Quantity | $R$–$z$ | $R$–$\phi$ |
| --- | --- | --- |
| `mesh.points`, `mesh.centroid` | $(R,z)$ | $(R,\phi)$ |
| `mesh.volume` | $2\pi\int R\,dR\,dz$ | $\int R\,dR\,d\phi$ |
| Hydro primitive input and output | $(\rho,v_R,v_\phi,v_z,P)$ | Same |
| Additional MHD input to `conserved` | $B_\phi$ | $B_z$ |
| Potential at each **generator** supplied to `Field` | $a=2A_\phi/R$ | Periodic part of $a=A_z$ |
| MHD columns appended by `primitive` | $(B_R,B_\phi,B_z)$ | Same |
| First five integrals in `U` | $(m,p_R,L_z,p_z,E)$ | Same |
| Sixth MHD integral | $2\pi\int B_\phi\,dR\,dz$ | $\int B_z\,dV$ |

The distinction between sites and volume centroids matters near the axis. Initialize the potential at `mesh.points` and the fluid variables at `mesh.centroid`. For custom generators use `mesh.rebuild(points)`. The discrete relation is $L_{z,i}=m_i\bar R_i v_{\phi,i}$, with $\bar R_i$ the volume-weighted radius. $E$ includes thermal, kinetic and magnetic energy in units with $\mu_0=1$. It excludes gravitational potential energy. No pressure or density floor is applied by the fluid solver.

Use the same `potential`, `conductivity`, `viscosity` and `parallel_conductivity` keywords in `timestep` and `step`. Nonnegative scalar coefficients or vectorized functions `law(rho, T)` are accepted, with $T=P/\rho$. Viscosity is dynamic shear viscosity. The field-aligned coefficient adds to the isotropic conductivity. [Cylindrical stress](../movingmesh/cyltransport.py) includes the azimuthal normal stress and transports torque and work across each shared face. The explicit timestep includes diffusion, wave propagation, mesh strain, rotation and acceleration.

For cell adaptation use `grid, U, splits, merges = cyl.adapt(grid, U, "thermal", target, potential=potential, remap_order=2)`. Pass `"mass"` or a function `criterion(gas)` for other choices. The function receives $(m,mv_R,mv_\phi,mv_z,E_{\rm gas})$ with the magnetic energy removed. It returns one extensive score per cell. The built-in thermal score is $PV/(\gamma-1)$. The default thresholds are $0.5$ and $2$ times the target. The API defaults to constant overlap reconstruction, with order 2 available for a limited linear reconstruction. [The remap](../movingmesh/adapt.py) integrates the ring or annular measure over polygon intersections, including periodic images. It transfers $L_z$ and accounts for the change in $m\Phi$. CT refits the potential at new generators. An inadmissible gas state rejects the whole proposed mesh change.

## Gravity and conservation

[gravity.py](../movingmesh/gravity.py) takes a **time-independent external potential** in code units. Provide a vectorized function taking separate coordinate arrays. It may return an array of the same length or a scalar. The function must be finite at the evaluation points, including faces, and periodic along any periodic direction. For example, a point mass at the origin works on an annulus. A domain including the origin needs a regular central potential.

| Geometry | Function | Time integration |
| --- | --- | --- |
| Spherical shells | `potential(r)` | `hydro.timestep` and `hydro.step` |
| Periodic Cartesian plane | `potential(x, y)` | `hydro` or `mhd`, same calls |
| Meridional plane | `potential(R, z)` | `cyl.timestep` and `cyl.step` |
| Annulus | `potential(R, phi)` | `cyl.timestep` and `cyl.step` |

Set `potential=potential` in **both** the timestep and the update. Pass the same keyword to `adapt` or `remap` if changing the mesh separately. Omitting it recovers the gravity-free solver. There is no self-gravity or time-dependent potential term.

The force per unit mass is $-\nabla\Phi$. The code uses centered differences with displacement $10^{-4}$ times a local cell size in each coordinate, so a NumPy function or differentiable interpolant works. In the annulus the second component returned by the force helper is a specific torque, $-\partial_\phi\Phi$. Its corresponding physical acceleration is $-(1/R)\partial_\phi\Phi$. A radial or axisymmetric potential cannot torque the disk about $z$.

The conserved discrete energy for a static potential is

$$
\mathcal E=\sum_i (E_i+m_i\Phi_i),\qquad \Phi_i=\Phi(\bar{\boldsymbol x}_i).
$$

Use the same mass crossing each moving face for the potential-energy flux. For an outward mass flux $F_{m,if}$, including face area, the gas-energy update contains $-\sum_f F_{m,if}(\Phi_f-\Phi_i)$. A cell whose centroid moves also changes potential. For the two-stage Heun update the predictor subtracts $m_i^*\Delta\Phi_i$ and the final gas energy subtracts $(m_i^0+m_i^*)\Delta\Phi_i/2$. These follow by applying RK2 to $E_i+m_i\Phi_i$ and then recovering $E_i$. A remapped piece of mass $\delta m$ similarly receives $\delta m(\Phi_{\rm donor}-\Phi_{\rm receiver})$ in its gas energy. This treatment of mass exchange is related to [Springel's moving-mesh gravity formulation](https://arxiv.org/abs/0901.4107).

With `budget=True`, `cyl.step` returns **time-integrated** outward fluxes and gravitational torque. Sum these over accepted steps. In the absence of other sources check

$$
M+M_{\rm out}=M_0,\qquad
L_z+L_{\rm out}-\int \tau_z\,dt=L_{z,0},\qquad
\mathcal E+E_{\rm out}+E_{\rm rad}=\mathcal E_0 .
$$

The keys are `mass_out`, `angular_out`, `torque` and `energy_out`. The last includes the potential energy carried out. The cooling operator records $E_{\rm rad}$ separately. Open-boundary losses are distinct from the residuals of the budget. They also do not measure a central accretion rate.

### Force balance and cylindrical fluxes

The [mesh](../movingmesh/cylmesh.py) constructs Voronoi polygons in $(R,s)$ using $s=z$ or $s=R_{\rm ref}\phi$, where $R_{\rm ref}=(R_{\min}+R_{\max})/2$. In the annulus this is a computational chart. The physical normal, area, orbital speed and swept volume include the metric factors. Integrals of $R$ over the polygons give volumes, and first moments give volume centroids. A shared-face correction enforces the discrete geometric conservation law when neighbors change. Very wide annuli can have poor cell aspect ratios away from $R_{\rm ref}$. Check radial and azimuthal resolution separately.

The solver uses PLM, face-frame HLLC for hydro or HLLD for ideal MHD, and Heun RK2 with 64-bit JAX flux kernels. [Skinner & Ostriker](https://arxiv.org/abs/1004.2487) give the cylindrical conservation equations. As in the angular-momentum form of those equations, a face carries $R_f$ times the physical azimuthal momentum flux. The radial equation has a curvature source

$$
S_R = \frac{P+B^2/2+\rho v_\phi^2-B_\phi^2-\tau_{\phi\phi}}{R},
$$

where $\tau_{\phi\phi}$ is the viscous stress. The volume measure cancels the factor $1/R$. Near the axis the reconstruction uses $v_R/R$, $\Omega=v_\phi/R$, $B_R/R$ and $B_\phi/R$ to enforce regularity. In a meridional section the face radius for the angular variables satisfies $R_f^2=\int_f R^3\,dl/\int_f R\,dl$. This integrates the quadratic rotation and hoop terms for rigid rotation and $B_\phi\propto R$. With no gravity the reconstruction of $P-\rho v_\phi^2/2+B_\phi^2$ also preserves the equilibrium of this test.

In a radially attractive annular potential the PLM variable is $\Omega/\Omega_{\rm circ}$, where $\Omega_{\rm circ}^2=(\partial_R\Phi)/R$. This lets both sides of a sliding face reconstruct the same circular speed. Otherwise the solver reconstructs $\Omega$. Gravitating annuli use $RB_\phi$ as the toroidal PLM variable. It is constant for a current-free toroidal field.

An annular generator moves with angular speed $v_\phi/\bar R$. Mesh regularization switches on gradually for centroid offsets from 2% to 6% of a cell width, so a regular ring can rotate without being disrupted by roundoff. [Duffell's DISCO](https://arxiv.org/abs/1605.03577) also uses a moving mesh for orbital flows. Here the sites are free to change both radial and azimuthal neighbors.

For $R$–$z$ with known initial equilibrium, `equilibrium(R,z)` returns $(\rho_{\rm eq}, v_{\phi,\rm eq}, P_{\rm eq})$. It must satisfy

$$
\partial_R P_{\rm eq}=\rho_{\rm eq}(v_{\phi,\rm eq}^2/R-\partial_R\Phi),
\qquad \partial_z P_{\rm eq}=-\rho_{\rm eq}\partial_z\Phi.
$$

Following the principle of [well-balanced reconstruction](https://www.aanda.org/articles/aa/pdf/2016/03/aa27815-15.pdf), the code reconstructs departures from this solution. For the reference part of the source it uses the same pressure integral as the faces. This cancels hydrostatic and centrifugal forces on the starting regular mesh. Cooling can drive departures freely. An inconsistent reference introduces a spurious force. A nonuniform magnetic field with a Lorentz force or a viscous torque changes the equilibrium. Mesh regularization and split/merge operations can also introduce perturbations. Always run a matched cooling-off control.

The [spherical solver](../movingmesh/radial.py) reconstructs deviations from a local isothermal atmosphere $P\propto\exp(-\Phi/T)$ without needing a supplied profile. Where $|\Delta\Phi|/T>1$ to a neighbor or face, it switches that cell to direct gravity and ordinary PLM to avoid extrapolating an unresolved exponential. The periodic Cartesian plane uses direct gravity.

### Magnetic flux

The [CT implementation](../movingmesh/cylct.py) assigns each shared corner a single potential, fitted from the moving sites. For the oriented boundary of a cell the face flux is

$$
{\cal F}_f=
\begin{cases}
-\pi\Delta_f(R^2a) & (R,z),\\
\Delta_f a + {\cal F}_{\rm net}\Delta_f\phi/(2\pi) & (R,\phi).
\end{cases}
$$

In $R$–$z$, setting `a` constant produces uniform $B_z=a$, and the axis has zero poloidal flux. In $R$–$\phi$, `Field(mesh, a, radial_flux=2*np.pi*C)` adds the allowed $B_R=C/R$ field. Its potential has a winding across the seam. Use the periodic part of $A_z$ for `a`. The annulus has no axis. The harmonic radial flux is fixed during evolution.

At each RK stage the solver takes one normal field per face from the CT flux. The induction update uses the Riemann electric field transformed into the generator frame. It damps unresolved oscillations in the site potential using the residual of a trapezoidal gradient integral. Cell fields are reconstructed from face moments. The third field component has a separate conservative flux. When cells change neighbors the oriented potential differences still telescope. There is no divergence-cleaning step.

`grid.divergence()` returns the signed flux sum divided by cell volume, and the dimensionless imbalance

$$
\epsilon_B = \frac{|\sum_f {\cal F}_{if}|}{\sum_f |{\cal F}_{if}|}
$$

with zero for a cell with zero unsigned flux. Only the latter is a scale-free roundoff check. Differencing the reconstructed cell fields measures a different operator. [The snapshot audit](../movingmesh/benchmarks/validate_cylindrical.py) also checks oriented corner incidences as integers, reconstructs the saved fluxes and sums them independently with `math.fsum`. Flux closure alone cannot check whether the field has the correct phase or strength. The tests below check both.

## Verification

All values below use $\gamma=5/3$. The plots and tables come from [the verification driver](../movingmesh/benchmarks/validate_cylindrical.py) and [the plotting script](../movingmesh/visualization/plot_cylindrical.py). They cover solutions that move, equilibria, shocks, and three-component magnetic fields.

![Spherical collapse and blast, torsional wave and disk convergence](../output/cylindrical/convergence.png)

| Test | Initial resolution | Errors from coarse to fine |
| --- | --- | --- |
| [Spherical collapse](../output/cylindrical/collapse.csv) | 64, 128, 256, 512, 1,024, 2,048 shells | Density $L^1$ of 0.00569, 0.00143, 0.000356, 0.0000886, 0.0000221, 0.00000552 |
| [Blast in $R$–$z$](../output/cylindrical/blast.csv) | $N_R=16,32,64,128$ and $N_z=2N_R$ | Excess radial momentum of 4.89%, 1.72%, 0.82%, 0.41% |
| [Torsional Alfvén wave](../output/cylindrical/torsion.csv) | $N_z=12,24,48,96$ and $N_R=N_z/2$ | $v_\phi$ relative $L^2$ of 16.98%, 5.09%, 1.58%, 0.486% |
| [Keplerian disk](../output/cylindrical/kepler.csv) | $N_R=8,16,32$ and $N_\phi=6N_R$ | Mass through open ends of 0.0716%, 0.0370%, 0.0200% |
| [Cold magnetized disk](../output/cylindrical/cold_disk.csv) | $N_R=8,16,32$ and $N_\phi=6N_R$ | Relative pressure $L^1$ of 0.931%, 0.592%, 0.294% |
| [Rotating field loop](../output/cylindrical/loop.csv) | $N_R=8,16,32$ and $N_\phi=6N_R$ | Vector field relative $L^2$ of 33.57%, 8.68%, 1.07% |

**1D collapse.** Uniform gas with $P_0=0.04$ and $\rho_0=1$ falls in $\Phi=r^2/2$. For $a=\cos t$ the exact homologous solution has $\rho=a^{-3}$, $v_r=-r\tan t$ and $P=P_0a^{-3\gamma}$. Score the region $r<0.5$ at $t=0.5$ before it feels the reflecting outer wall at 1. The relative volume-weighted errors decrease at second order. The largest fractional change in $\mathcal E$ across all time steps and resolutions is $4.45\times10^{-16}$ or less.

**Cross-geometry shock.** A sphere with $P=10$ inside $r=0.125$ expands into gas at $P=0.1$, with $\rho=1$ everywhere. Both solvers use exact initial volume fractions. Compare at $t=0.07$ with an [8,192-shell solution](../output/cylindrical/sphere.csv). Its signed radial momentum is 0.07027193, versus 0.07027628 with 4,096 shells. The $128\times256$ meridional mesh gives 0.07055788, with a 2.22% relative density $L^1$ error in $r<0.5$ against the interpolated spherical profile. The ratio of summed absolute transverse to radial momentum is 1.09%. The plot mirrors the rings for display.

![Meridional blast and its spherical reference](../output/cylindrical/blast.png)

**Torsional wave.** Use periodic $z$ of length one and $B_z=\rho=P=1$. The linear solution is $v_\phi=-B_\phi=10^{-5} R\cos[2\pi(z-t)]$. After one period, the finest $B_\phi$ error is 0.486%. Separately the [winding test](../tests/test_cylindrical.py) checks the instantaneous sign and magnitude of $\partial_t B_\phi=R(\boldsymbol B\cdot\nabla)\Omega$ with vertical shear in $R$–$z$ and radial shear in $R$–$\phi$. At 16 radial cells the maximum relative interior winding errors in the two tests are below $10^{-6}$ and $5\times10^{-4}$ respectively.

**Keplerian shear.** The annular tests use $0.6<R<1.4$ and run to $t=2\pi$, one orbit at $R=1$. For $\Phi=-1/R$ the initial gas has $\rho=1$, $P=0.1$ and $v_\phi=R^{-1/2}$. At $32\times192$ the volume-weighted rms radial speed is $1.70\times10^{-5}$, the relative rotation-speed $L^1$ error is $4.80\times10^{-5}$, and the maximum angular-momentum residual including the open flux is $1.74\times10^{-16}$ or less in units of initial angular momentum. A separate lopsided-annulus test compares the torque from a nonaxisymmetric potential with its analytic integral.

**Cold magnetized disk.** Lower the initial pressure to $10^{-3}$ and set $A_z=-0.03\ln R$, so $B_\phi=0.03/R$ and the Lorentz force vanishes. The orbital Mach number at $R=1$ is about 24.5. On the finest mesh 0.0298% of the gas leaves the annulus and the toroidal-field relative $L^1$ error is 0.081%. Errors are larger near the open edges. The minimum over the run is $P=0.0009624$, about 3.8% below the initial pressure. The run is a one-orbit test. For secular transport, measure boundary drift in a control over the actual duration of interest.

In an [earlier matched run](../output/cylindrical/cold_disk_Bphi_over_R.csv) the annulus used the regular-axis variable $B_\phi/R$. At $32\times192$ the mass loss was 0.247% and the pressure error was 0.592%. Changing only the toroidal reconstruction to $RB_\phi$ reduced both errors at all three resolutions.

**Orbital transport.** In $\Phi=R^2/2$ the mesh rotates at $\Omega=1$. A Gaussian $A_z=10^{-5}\exp[-d^2/(2\sigma^2)]$, with $\sigma=0.12$ and $d$ the distance to the orbiting center, embeds a weak loop at $(x,y)=(1,0)$. A density enhancement of the same shape tests advection across the seam. At $32\times192$, magnetic energy retention is 99.9979%. The vector error in the table includes the initial spatial reconstruction error. Across the wave, cold disk and loop runs $\max\epsilon_B=2.22\times10^{-16}$, with peak absolute $|\nabla\cdot\boldsymbol B|=2.04\times10^{-14}$ in code units. No cleaning was used.

![Magnetic field magnitude and radial profile after one orbit](../output/cylindrical/orbit.png)

To reproduce the verification figures, generate the spherical reference before the $R$–$z$ blast.

```sh
python=.venv/bin/python
"$python" -m movingmesh.benchmarks.validate_cylindrical collapse 64 128 256 512 1024 2048
"$python" -m movingmesh.benchmarks.validate_cylindrical sphere 1024 2048 4096 8192
"$python" -m movingmesh.benchmarks.validate_cylindrical blast 16 32 64 128 --reference 8192
"$python" -m movingmesh.benchmarks.validate_cylindrical torsion 12 24 48 96
"$python" -m movingmesh.benchmarks.validate_cylindrical kepler 8 16 32
"$python" -m movingmesh.benchmarks.validate_cylindrical cold_disk 8 16 32
"$python" -m movingmesh.benchmarks.validate_cylindrical loop 8 16 32
MPLBACKEND=Agg "$python" -m movingmesh.visualization.plot_cylindrical
```

## Rotating cooling flow

This is an illustrative **dimensionless** problem. It has no sink, no imposed inflow, no self-gravity and no explicit transport unless requested. It isolates cooling, gravity and rotation in an initially stationary atmosphere. Nothing removes cooled material from the midplane.

In units with asymptotic circular speed, central density and outer radius equal to one, choose $r_c=0.2$, $T_0=0.4$, $f=0.6$ and $-1<z<1$. In the following equations $r^2=R^2+z^2$.

$$
\Phi(R,z)=\tfrac12\ln[1+r^2/r_c^2],\quad
v_\phi=\frac{fR}{\sqrt{r_c^2+R^2}},\quad
\rho=\exp\!\left(\frac{f^2\Phi(R,0)-\Phi(R,z)}{T_0}\right),\quad
P=T_0\rho.
$$

The initial velocities $v_R$ and $v_z$ vanish. The $R$ derivative of $f^2\Phi(R,0)$ is precisely $v_\phi^2/R$. A test differentiates the pressure profile independently to verify both force components. A second set of runs starts with $B_z=0.05$ and $B_R=B_\phi=0$.

The radiated power per volume is

$$
{\cal L}=\frac{\rho^2 T_0}{(\gamma-1)t_{c,0}}\sqrt{T/T_0},
\qquad t_{c,0}=0.8.
$$

During an isochoric source step $d\sqrt{T/T_0}/dt=-\rho/(2t_{c,0})$. Two exact half steps surround the moving-mesh update. Radiative losses stop at $T_{\min}=0.04$. Gas that expands adiabatically can cool further and is never reheated by this cutoff. This is a simple cooling law for a controlled test. It is separate from the multiphase box cooling curve.

### Checking the inflow

Use a smooth central weight $W=\exp[-r^2/(2r_c^2)]$. The reported core density is $\sum Wm/\sum WV$. Temperature and spherical radial speed $v_r=(Rv_R+zv_z)/r$ are weighted by $Wm$. Negative $v_r$ indicates inflow. These diagnostics sample a fixed physical region as the mesh moves. The figure shows piecewise-constant hydro states with $64\times128$ moving generators at two times, with one common scale per column.

![Density, temperature, azimuthal speed and radial speed at two times](../output/cooling_flow/meridional.png)

At $t=0.6$, the hydro controls and cooling runs give

| Initial mesh | Core density, control | Core density, cooling | Core $T$, cooling | Core $v_r$, cooling | Core $v_r$, free control | Core $v_r$, free cooling |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| $16\times32$ | 0.37412 | 0.43165 | 0.31360 | −0.06407 | −0.00310 | −0.06636 |
| $32\times64$ | 0.37486 | 0.43262 | 0.31334 | −0.06403 | −0.000394 | −0.06430 |
| $64\times128$ | 0.37504 | 0.43284 | 0.31327 | −0.06408 | −0.000062 | −0.06412 |

With the analytic equilibrium and fixed cell count, the largest hydro control speed in the meridional plane stays below $1.2\times10^{-15}$ through $t=0.6$. Without it, the core drift decreases with resolution. Both treatments produce consistent inflow once cooled. For $B_z=0.05$ at $64\times128$ the cooled core has $\rho=0.43268$, $T=0.31316$ and $v_r=-0.06383$.

### A cold rotating layer at $t=1.6$

At the highest hydro resolution the cold layer contains **4.75% of the remaining mass**. Its rms height is 0.01165 and its rms radius is 0.10986, giving an aspect ratio of 0.106. The height changes by 1.9% in the last resolution doubling. The total mass and angular momentum leaving the open ends are 0.0480% and 0.0866% of their initial values.

![R-z density and moving Voronoi boundaries in three hydro resolutions](../output/cooling_flow_late/disk.png)

Define cold cells by $T<0.08$, twice the radiative cutoff. [The measurement code](../movingmesh/analysis/compare_cooling_flow.py) integrates the piecewise-constant density over the full polygons, including their internal widths. For example $H^2=\int_{\rm cold}\rho z^2\,dV/M_{\rm cold}$. Counting only centroid positions biases this height low on a coarse mesh. The vertical count is the number of distinct cold polygons crossed at $R=0.1$. It is a local resolution diagnostic.

For rotational support the table uses the ratio of the centrifugal and gravitational terms in the radial virial equation,

$$
f_{\rm rot}=\frac{\sum_{\rm cold} m_i v_{\phi,i}^2}
                  {\sum_{\rm cold} m_i R_i\,\partial_R\Phi(R_i,z_i)}.
$$

This ratio does not include pressure, magnetic stresses, noncircular motion or the flux of gas through the temperature cut. A value near 0.9 indicates substantial support by rotation. It cannot by itself establish equilibrium.

| Initial hydro mesh | Cold mass fraction | Cold cells | Vertical count | $R_{\rm rms}$ | $H$ | $f_{\rm rot}$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| $32\times64$ | 4.795% | 50 | 4 | 0.10988 | 0.01227 | 0.8929 |
| $64\times128$ | 4.763% | 231 | 7 | 0.10947 | 0.01187 | 0.8973 |
| $128\times256$ | 4.746% | 984 | 17 | 0.10986 | 0.01165 | 0.8973 |

Moving the temperature cut from 0.06 to 0.10 on the finest mesh changes the cold mass fraction from 4.41% to 5.11% and $H$ from 0.01131 to 0.01218. The corresponding $f_{\rm rot}$ changes from 0.8974 to 0.8957. The choice of threshold matters more for the inferred thickness than the last resolution doubling.

The paired $64\times128$ hydro runs with and without the equilibrium reconstruction have core densities of 0.62628 and 0.62623 at $t=1.6$. Their outer mass losses are more sensitive to this choice, at 0.0526% and 0.0126% respectively. Use a larger domain or a boundary convergence study before interpreting small mass fluxes physically.

### Magnetic winding and mesh allocation

The uniform vertical field initially has $B_\phi=0$ and $\boldsymbol B\cdot\nabla\Omega=0$. As the cooling gas flows inward, rotation develops a vertical gradient and the field bends. By $t=1.6$ the toroidal field has opposite signs above and below the disk. In the $64\times128$ fixed-count MHD calculation $B_\phi/B_{z,0}$ spans approximately $-2.05$ to $+2.08$. The curves on the right trace constant $R^2a/B_{z,0}$, linearly interpolated on triangles joining each generator to the endpoints of each face. The levels correspond to initial radii separated by 0.04.

![Density, angular speed, toroidal field and poloidal flux contours](../output/cooling_flow_late/winding.png)

Starting with the same $B_z=0.05$ atmosphere, compare a fixed number of moving sites with the mass and thermal targets. The two adaptive runs use the same thresholds, cadence and second-order overlap remap. The targets are equivalent initially. As the disk cools, a target thermal energy permits more mass per cold cell. This effect is visible at both resolutions.

![R-z density and actual mesh edges with a fixed cell count, mass target and thermal-energy target at the same time](../output/cooling_flow_late/targets.png)

| Initial mesh | Target | Final cells | Cold cells | Vertical count | Cold mass fraction | $H$ | $f_{\rm rot}$ | Cell updates |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| $32\times64$ | Fixed count | 2,048 | 50 | 5 | 4.801% | 0.01259 | 0.8908 | 761,856 |
| $32\times64$ | Mass | 1,706 | 58 | 5 | 4.652% | 0.01269 | 0.8914 | 669,536 |
| $32\times64$ | Thermal | 1,601 | 16 | 3 | 4.790% | 0.01312 | 0.8722 | 597,501 |
| $64\times128$ | Fixed count | 8,192 | 233 | 11 | 4.779% | 0.01226 | 0.8916 | 6,291,456 |
| $64\times128$ | Mass | 6,866 | 237 | 12 | 4.721% | 0.01217 | 0.8910 | 5,204,543 |
| $64\times128$ | Thermal | 6,513 | 65 | 6 | 4.789% | 0.01258 | 0.8896 | 4,752,692 |

The image shows the three runs starting at $64\times128$. The mean cold-cell mass is 3.70 times larger with thermal targeting. The integrated radiated energies are 0.12086 and 0.12099 for mass and thermal targeting, a 0.11% difference. Thermal targeting uses 8.7% fewer cell updates here. The count is $\sum_k N_k$ over accepted steps, with each complete RK2 step counted once. Wall time also depends on the cost of remapping and geometry. These runs do not time those costs. There is no hot wind source, so this comparison does not determine how a superbubble retains energy.

The $32\times64$ cooling-off MHD controls show the effect of remapping. After repeated splits and merges the core speeds are $-2.13\times10^{-4}$ and $-1.83\times10^{-4}$ for mass and thermal targeting. The corresponding cooling-on speeds are $-0.04285$ and $-0.04501$. Only the fixed-count balanced control preserves the initial equilibrium at roundoff throughout.

### Reproduce the cooling-flow results

[Run summary](../output/cooling_flow/summary.csv) · [Cold-layer measurements and temperature cuts](../output/cooling_flow_late/layer.csv) · [Test command and results](../output/cylindrical/tests.log)

The following commands reproduce the 38 stored runs. The analysis checks regenerated initial cell integrals against the stored arrays, recomputes the final geometry and primitives, and checks the mass, angular momentum and energy balances including transport through the open ends. It also audits the final magnetic face graph. Over 11,096 steps the largest normalized errors in mass, angular momentum and energy were $1.74\times10^{-15}$, $2.37\times10^{-15}$ and $2.92\times10^{-15}$ or smaller. The largest relative magnetic flux imbalance was $2.15\times10^{-16}$ or smaller. These are conservation checks, separate from the spatial errors in the tables.

```sh
python=.venv/bin/python
for n in 16 32 64; do
    for field in 0 .05; do
        "$python" -m movingmesh.problems.cooling_flow --n "$n" --bz "$field" --end .6 \
            --cases control cooling free_control free_cooling
    done
done
late=output/cooling_flow_late
for n in 32 64; do
    "$python" -m movingmesh.problems.cooling_flow --n "$n" --end 1.6 --output "$late" --cases cooling free_cooling
done
"$python" -m movingmesh.problems.cooling_flow --n 128 --end 1.6 --output "$late" --cases cooling
"$python" -m movingmesh.problems.cooling_flow --n 32 --end 1.6 --bz .05 --output "$late" --cases cooling control
"$python" -m movingmesh.problems.cooling_flow --n 64 --end 1.6 --bz .05 --output "$late" --cases cooling
for criterion in mass thermal; do
    "$python" -m movingmesh.problems.cooling_flow --n 32 --end 1.6 --bz .05 --output "$late" \
        --criterion "$criterion" --cases cooling control
    "$python" -m movingmesh.problems.cooling_flow --n 64 --end 1.6 --bz .05 --output "$late" \
        --criterion "$criterion" --cases cooling
done
MPLBACKEND=Agg "$python" -m movingmesh.analysis.compare_cooling_flow
```

For a quick check limited to the new solvers and the cooling example, run

```sh
.venv/bin/python -m pytest -q tests/test_gravity.py tests/test_cylindrical.py tests/test_cooling_flow.py
```

The [full 1D and 2D regression log](../output/cylindrical/tests.log) includes the selection used to exclude every 3D case. All 167 selected tests passed. The [3D restart notes](../studies/paused_3d/README.md) are separate.
