# Moving Voronoi MHD in three dimensions

The 3D solver advances a periodic vector potential on moving generators. It computes a **single oriented line integral per physical edge** and a **single normal magnetic flux per physical face**. Each face uses its stored flux on both sides of the HLLD problem. An independent audit reads those same quantities from disk.

This is vector-potential constrained transport, in the family of [Mocz et al.](https://arxiv.org/abs/1606.02310). In particular, a change of neighbors requires a new discrete curl. There is no interpolation of a vanished face's flux to a guessed successor. The main remaining risks are errors in the induction update, gauge-dependent interpolation and changes of magnetic energy when the mesh changes. Zero discrete divergence alone cannot detect them.

## Start a run

For unforced ideal MHD, see the [standard problems and comparisons](MHD_BENCHMARKS.md). For example, `.venv/bin/python -m movingmesh.benchmarks.standard_mhd brio 64` runs a $64\times4\times4$ shock tube, including the mirrored interface required by periodicity. The geometry, fluid and CT kernels accept three positive box lengths via `build(points, box=[Lx, Ly, Lz])`. The box and feedback drivers use a unit cube.

The 3D drivers use a unit periodic cube. These commands evolve a magnetized, thermally unstable box and prepare a launch cavity on the resulting mesh. Each wind has two controls. One chooses its own timestep and adaptation schedule. The other lands on every accepted wind time and schedules mesh changes at the same physical times in both runs. The commands replace outputs in the specified folders.

```sh
python=.venv/bin/python
base=output/mhd3d/run16
native=output/mhd3d/native16
"$python" -m movingmesh.box --dim 3 --n 16 --end .6 --seed 7 \
    --magnetic-field .25 .07 .1 --parallel-conductivity .0001 \
    --viscosity .0001 --remap-order 2 --output "$base/box"
"$python" -m movingmesh.problems.prepare_ism "$base/box/final.npz" "$native" --keep-mesh --remap-order 2
compare_winds() {
    "$python" -m movingmesh.analysis.compare_3d "$1" --run mass thermal hybrid tracer &&
    "$python" -m movingmesh.analysis.compare_3d "$1" --run mass thermal hybrid tracer --sync-controls &&
    "$python" -m movingmesh.analysis.compare_3d "$1" &&
    "$python" -m movingmesh.analysis.compare_3d "$1" --sync-controls
}
compare_winds "$native"
```

These commands project the **same** $16^3$ parent onto two jittered meshes, then evolve a separate $24^3$ parent using the same driving parameters. The two projections and both evolved states enter the initial-condition comparison. The four-way wind comparisons use the evolved $16^3$ state and the projection onto $24^3$.

```sh
for n in 16 24; do
    projected="output/mhd3d/run$n"
    "$python" -m movingmesh.problems.prepare_ism "$base/box/final.npz" "$projected" --n "$n" --remap-order 2
done
compare_winds output/mhd3d/run24
fine=output/mhd3d/native24
"$python" -m movingmesh.box --dim 3 --n 24 --end .6 --seed 7 \
    --magnetic-field .25 .07 .1 --parallel-conductivity .0001 \
    --viscosity .0001 --remap-order 2 --output "$fine/box"
"$python" -m movingmesh.problems.prepare_ism "$fine/box/final.npz" "$fine" --keep-mesh --remap-order 2
```

The turbulence driver uses both transverse polarizations of each independent integer wave vector with $1\leq|\mathbf k|\leq2$. It advances 32 sine and cosine pairs on the common forcing clock. The wind and its controls start from the same stored state and switch off the stochastic acceleration. The cavity is cleared only if every cell intersecting the source meets the cavity criterion. A coarse or poorly placed launch region can fail this check.

`--sync-controls` reads the driven history, checks that the initial state and run parameters match, then verifies the control's own stability limit on every step. A control with a smaller stable timestep subcycles the fluid between wind times. Each accepted substep advances the moving mesh, includes the thermal sources, and has its own entry in the control history and cost. The substeps introduce no extra split, merge or insertion opportunities. The audit verifies that every wind time is present and that all adaptation events fall on the intended schedule. These histories go in a separate `synchronized` directory.

Use [the experiment report](REFINEMENT_RESULTS.md) for the energy-cap and matched-work variants. The `--run` flag starts simulations. Without it, [compare_3d.py](../movingmesh/analysis/compare_3d.py) reads existing outputs and rebuilds the tables and figures.

The dimensionality of a prepared state is inferred from the points. To start directly from a static pressure-balanced cavity use `python -m movingmesh.superbubble thermal --dim 3 --n 16 --magnetic-field .25 .07 .1 --source-mesh insert --remap-order 2`. Omitting the field selects HLLC hydrodynamics. The spherical option `--radial` uses the separate nonmagnetic shell solver.

Spherical symmetry permits only a radial vector field. The constraint $d(r^2 B_r)/dr=0$ and regularity at $r=0$ force that field to vanish. The 1D bubble therefore tests the hydrodynamic and thermal physics. An ordered ambient field needs a multidimensional run.

The flux kernels use JAX in double precision. SciPy builds the periodic Voronoi mesh on the CPU, and NumPy handles edge connectivity, reconstruction of the potential, and intersection geometry. The local quadratic fit stores 40 samples per Voronoi vertex. The instantaneous number of vertices and the number of cells changed by adaptation both affect cost. Start with small grids before scaling up. The $24^3$ tests here are feasible on a workstation, while extrapolating them directly to $96^3$ would mean 64 times as many initial cells and more timesteps.

## Data contract

```python
import numpy as np
from movingmesh import box, mhd

mesh, gas = box.initial(6, np.random.default_rng(17), dim=3)
field, U = mhd.magnetize(mesh, gas, [.25, .07, .1])
transport = dict(parallel_conductivity=lambda rho, T: 1.e-4*np.sqrt(T))
dt = mhd.timestep(field, U, box.GAMMA, **transport)
field, U = mhd.step(field, U, dt, box.GAMMA, **transport)
div, rel = field.divergence()
assert rel.max() < 64*np.finfo(float).eps
```

For a nonuniform field use `mhd.Field3D(mesh, a, mean)` with an $(N,3)$ periodic array `a` at the generators and the three uniform components `mean`. Then `mhd.conserved(field, q, gamma)` takes $(\rho,v_x,v_y,v_z,P)$ at the cell centroids. The output of `mhd.primitive` also includes the reconstructed $(B_x,B_y,B_z)$.

| Quantity | 2D with three vector components | 3D |
|---|---|---|
| Generator data | Scalar $a=A_z$ and $\bar B_x,\bar B_y$ | Vector $\mathbf a$ and all three mean components |
| In-memory integrals and `mhd_U` | $m,p_x,p_y,p_z,E_{\rm tot},VB_z$ | $m,p_x,p_y,p_z,E_{\rm tot}$ |
| Snapshot `U` | $m,p_x,p_y,p_z,E_{\rm gas}$ | Same |
| Constraint | Signed endpoint differences | Oriented circulation around each polygon |
| Audit | `validate_mhd.audit` | `validate_3d.audit` |

When driving a wind, append the extensive ejecta mass to the in-memory state. Snapshots store it in `tag` and as the last column of `mhd_U`. Refinement sees gas energy after subtracting $V|\mathbf B|^2/2$. The wind adds zero net momentum and no magnetic flux.

## Geometry and the discrete constraint

[mesh3d.py](../movingmesh/mesh3d.py) constructs periodic Voronoi cells with an expanding image halo. A corner is identified by its incident generators and their relative lattice translations. An edge also carries a winding vector, so two periodic paths with identical endpoint indices remain distinct. A convex face is triangulated about an interior point. Its area centroid and its two pyramids give the cell volumes and first moments.

Let $C_{fe}$ be the oriented edge incidence of a face and $D_{if}$ the oriented face incidence of a cell. Set

$$
\Phi_f=\overline{\mathbf B}\cdot\mathbf S_f+\sum_e C_{fe}I_e,\qquad
I_e=\int_e \mathbf a\cdot d\boldsymbol\ell .
$$

The integer identity $DC=0$ cancels every edge twice with opposite signs. The background contribution cancels because $\sum_f D_{if}\mathbf S_f=0$. Using a separately rounded length and normal on each face can degrade this second identity. [ct3d.py](../movingmesh/ct3d.py) builds $\mathbf S_f$ from the same lifted, oriented segments as the curl. This also preserves nonzero flux through a periodic box, which a purely periodic vector potential cannot encode.

The mesh builder checks the Euler characteristic of the periodic domain and multiplies the two integer incidence matrices on every build. A single reversed edge can pass the Euler check but fails $DC=0$. Near a co-spherical configuration, two translated copies of a Voronoi corner can acquire different connectivity in finite precision. If either test fails, the builder tries the same sites in the periodic interval $[-L_k/2,L_k/2)$ on each axis and returns the faces to the original generator coordinates. It rejects a second failure. [The geometry regressions](../tests/test_mesh3d.py) cover nearly co-spherical generators across three seams, an injected orientation error, and rejection of a second bad mesh.

For faces that cross a periodic seam we subtract the period from the larger coordinate before forming a short displacement. Adding the period to the smaller coordinate first loses precision in the geometric area, even for a uniform magnetic field.

At each vertex we fit a local quadratic to generator values using tapered distance weights on 40 periodic samples. A spherical search on an elongated grid may sample only two layers along a long cell axis. The quadratic then extrapolates a poorly constrained curvature to the vertex. To choose the sampling coordinates, the code estimates the directional inverse cell widths using

$$
g_k^2=\frac{1}{V_{\rm box}}\sum_f\frac{S_f}{d_f}n_{f,k}^2 .
$$

Here $d_f$ is the generator separation and each face appears once. On a tensor grid $g_k=1/\Delta x_k$. If the initial ratio $\max g_k/\min g_k$ exceeds 1.5, the code rescales the axes and repeats the estimate on the rescaled tessellation, stopping within 1% of isotropy or after four estimates. It holds the resulting scale fixed as sites move, including through splits and merges. The scale changes only the interpolation stencil and basis. Gradients are converted back to physical units before integration. This treats global axis-aligned stretching. Locally elongated or arbitrarily rotated stencils can still be ill conditioned.

Use `mhd.restore_field(mesh, snapshot)` to recover the stored `stencil_scale`. Older files used the identity scale. Given endpoint values and gradients, a cubic Hermite interpolant along the edge has the exact integral

$$
I_e=\mathbf d_e\cdot\left[
\frac{\mathbf a_p+\mathbf a_q}{2}+
\frac{(\mathbf d_e\cdot\nabla)(\mathbf a_p-\mathbf a_q)}{12}\right].
$$

Here $\mathbf d_e$ is the lifted displacement from $p$ to $q$. Python's `math.fsum` sums the oriented edge contributions on each face. The cell field uses the surface moment $\int_{\partial V}(\mathbf x-\mathbf c) B_n\,dS$, including a correction for variation of $B_n$ across each polygon. A discrete derivative of this cell-centered field is a different diagnostic.

The audit builds the signed incidence matrices from the serialized arrays. It checks $DC=0$, closed vertex loops, zero winding around a face, geometric closure, edge-to-face flux reconstruction, and the volume-integrated field. It recomputes cell imbalances with independent summation. The reported relative error is

$$
\epsilon_B=\max_i \frac{|\sum_f D_{if}\Phi_f|}{\sum_f|D_{if}\Phi_f|},
$$

with zero assigned to a cell with no magnetic flux. The dimensional diagnostic divides by volume instead. It increases with spatial resolution even for a fixed fractional roundoff error. The validation threshold is $64\epsilon_{\rm machine}$ in float64.

## Evolution and changing neighbors

The [HLLD solver](../movingmesh/hlld.py) projects the PLM states onto an orthonormal face frame and uses $B_n=\Phi_f/S_f$ on both sides. It transforms the momentum, total-energy and induction fluxes back from the moving frame. The induction flux supplies both tangential components of $\mathbf v\times\mathbf B$. The sampled tangential velocity and field give its normal component.

For a mesh velocity $\mathbf w$, the potential update uses a frame translating at the volume-weighted mean fluid velocity $\mathbf u$. The continuum equation in this gauge is

$$
\left.\frac{d\mathbf a}{dt}\right|_{\mathbf w}
=(\mathbf v-\mathbf u)\times\mathbf B+
[(\mathbf w-\mathbf u)\cdot\nabla]\mathbf a.
$$

The difference from $\partial_t\mathbf a=\mathbf v\times\mathbf B$ is a gradient and a spatially uniform term when $\mathbf u$ is spatially uniform. Both vanish under a curl. [Springel, Mayer and Pakmor](https://arxiv.org/html/2609.35989v1) discuss the gauge and transport terms for spatially varying frames. The implementation here uses one translation per stage, face-area averages of the Riemann electric fields and upwind advection of the reconstructed generator potential. A dissipative term damps the mismatch between an endpoint difference and the trapezoidal integral of the reconstructed gradients. The coefficient is one quarter of a local Alfvén speed capped by the face signal speed. It is numerical dissipation.

Heun RK2 evaluates the fluxes on the old and new meshes. A graph solve corrects moving-face speeds so that the integrated swept volumes agree with the actual volume change. The 3D solver uses diagonally preconditioned conjugate gradients on a pinned graph Laplacian. If it fails to converge or the volume defect exceeds $5\times10^{-14}V_i$ in any cell, the solver uses a direct factorization. Nonpositive pressure triggers a local HLLE retry and the drivers can reduce the timestep.

After a split, merge or insertion, integrate the conserved gas-plus-field energy and other extensive variables over the intersections. Copy surviving generator potentials up to a constant shift. Fit the new potentials from the old grid, rebuild the edge circulations and reject the entire change if gas pressure would become nonpositive. This conserves total energy. Kinetic, magnetic and thermal energies can exchange numerically and the wind histories record these changes separately.

## Spherical injection in the cube

Weight each source by the intersection volume of the cell and the launch sphere. In coordinates $\mathbf y=(\mathbf x-\mathbf x_0)/R_{\rm inj}$ the divergence of $\mathbf F=\mathbf y/\max(1,|\mathbf y|)^3$ is three inside the unit ball and zero outside. Thus

$$
w_i=\frac{1}{4\pi}\oint_{\partial V_i}\mathbf F\cdot d\mathbf S_y.
$$

The implementation splits face edges where they meet the sphere. For each edge segment it integrates a triangle from the projected sphere center to that segment. Inside the ball the integral is the signed area times the plane offset $h$. Outside, the integral is a solid angle, corrected for any inner circular sector by $[h(3-h^2)/2-\operatorname{sgn}(h)]\,\Delta\theta$ when $|h|<1$. The geometry is analytic up to roundoff. Tests include a source shared equally by eight cells, an offset spherical cap with a known volume, fully enclosed cells and boundaries on the periodic seam. Very small fractional weights below $10^{-13}$ are discarded and the partition is checked before normalization.

The `insert` policy uses spacing $1/(2n)$ and the same five-step cadence in both the wind and control. All sites, including new ones, move after insertion. The source normalization is the total power, independent of the number of contributing sites. The effective source count $1/\sum_i w_i^2$ quantifies concentration of the deposition.

## Field-aligned conduction

The heat flux is

$$
\mathbf q=-\kappa_{\rm iso}\nabla T-
\kappa_\parallel\,\hat{\mathbf b}(\hat{\mathbf b}\cdot\nabla T).
$$

Both coefficients can be constants or functions of $(\rho,T)$. The field direction uses the shared CT normal component and an average of the tangential components, normalized in three dimensions even on a planar mesh. At a field null the parallel flux vanishes. As in the discussion by [Kannan et al.](https://arxiv.org/abs/1512.03053), transverse fluxes on skewed grids need special treatment. Here a harmonic two-point contribution is supplemented by an explicit, limited oblique correction. Each face uses the same correction factor for both cells, based on their available energy changes before crossing a neighboring temperature extreme. This bound applies to the heat operator alone. The coupled update still needs a timestep check.

An instantaneous measurement on a jittered cube uses $T=1+0.2\sin[2\pi(x+y)]$, uniform pressure and a frozen mesh. Project the difference of the conducting and nonconducting energy rates onto the temperature perturbation and divide by the analytic isotropic rate. The exact answers for fields along $(1,1,0)$, $(1,0,0)$ and $(1,-1,0)$ are $1$, $1/2$ and $0$.

| Cells per side | Along | Oblique | Across |
|---:|---:|---:|---:|
| 8 | 0.86361 | 0.46186 | 0.06018 |
| 12 | 0.93513 | 0.48199 | 0.02888 |
| 16 | 0.96304 | 0.48980 | 0.01656 |
| 24 | 0.98341 | 0.49547 | 0.00751 |

The cross-field leakage is measurable and decreases with resolution. These numbers describe a smooth Fourier mode. They give no guarantee of comparable accuracy at a corrugated, radiatively cooling contact.

## What the 3D tests measure

![Wave errors, anisotropic heat flux and constrained transport in 3D](../output/ct3d_validation/validation.png)

[Vector figure](../output/ct3d_validation/validation.pdf) · [Sound wave](../output/ct3d_validation/acoustic.csv) · [Fast wave](../output/ct3d_validation/fast.csv) · [Alfvén wave](../output/ct3d_validation/alfven.csv) · [Blast](../output/ct3d_validation/blast.csv) · [Heat flux](../output/ct3d_validation/conduction.csv)

Each wave travels one wavelength on a jittered moving mesh. The sound wave and the circularly polarized Alfvén wave propagate along the body diagonal. The fast wave travels along $x$ across a unit field in $y$. The two linear perturbations have amplitude $10^{-5}$. The Alfvén wave has amplitude 0.1. The table shows the maximum componentwise volume-weighted $L^1$ error divided by the input amplitude. [validate_3d.py](../movingmesh/benchmarks/validate_3d.py) specifies the components and exact phases.

| Cells per side | Sound | Fast | Alfvén |
|---:|---:|---:|---:|
| 6 | 55.11% | 51.11% | 53.10% |
| 8 | 46.35% | 32.14% | 42.22% |
| 12 | 25.89% | 12.83% | 21.56% |
| 16 | 14.16% | 6.97% | 11.35% |
| 24 | 6.43% | 3.61% | 3.96% |
| Order from 16 to 24 | 1.95 | 1.62 | 2.60 |

These slopes describe one resolution interval. The fast mode in particular is still below second order there. For the magnetized blast the pressure ratio is 100 and the field is $(1,0.5,0.25)$. Through $t=0.05$ the minimum pressure was 0.0601 at $16^3$ and 0.0461 at $32^3$. At $32^3$ the local first-order correction activated on 4 of 66 steps. No step required a smaller timestep. This tests positivity and conservation. There is no analytic blast error estimate.

Across these 17 fast-wave, circular Alfvén and blast runs, all 1,461 steps advanced at the proposed timestep. Only the finest blast needed local flux corrections. The largest absolute drift of a conserved integral was $4.44\times10^{-16}$. The largest relative flux imbalance through all accepted steps was $4.55\times10^{-16}$, or 2.05 float64 epsilons. The maximum of $|\sum_f D_{if}\Phi_f|/V_i$ was $6.32\times10^{-14}$ in code units. Independent summation from the **final** edge and face arrays gave at most $3.08\times10^{-16}$ in relative units. These diagnostics test conservation and field closure. The wave errors above measure accuracy.

I repeated both magnetized waves through $16^3$ and the blast through $12^3$ with the [direct graph solve](../output/ct3d_validation/direct). All twelve runs agreed in step counts, local corrections and timestep retries. Across all cells and all eight primitive variables the largest absolute change in the final state was $3.34\times10^{-15}$. The normalized wave errors changed by at most $2.09\times10^{-12}$ for the fast mode and $2.23\times10^{-16}$ for the circularly polarized Alfvén wave. To force this check I set `hydro.cg = lambda matrix, b, **kwargs: (np.zeros_like(b), 1)` in a separate process before calling `validate_3d.run` with `validate_3d.ROOT` set to the direct comparison directory. [The swept-volume test](../tests/test_mesh3d.py) also forces a spurious convergence report and checks that the direct fallback restores geometric conservation.

### A curl-free potential can still give a small field

For a [pure gauge test](../output/ct3d_validation/gauge.csv) set $\mathbf k=2\pi(1,1,1)$, $\overline{\mathbf B}=0$ and

$$
\mathbf a(\mathbf x) = \nabla\frac{\sin(\mathbf k\cdot\mathbf x)}{|\mathbf k|^2}
=\frac{\mathbf k\cos(\mathbf k\cdot\mathbf x)}{|\mathbf k|^2}.
$$

The continuum field vanishes. The volume-weighted RMS of the reconstructed field decreases from 0.01294 at $8^3$ to 0.00311 at $16^3$ and 0.00136 at $24^3$. The peak relative flux imbalance stays below $1.54\times10^{-16}$. These are absolute field errors in units where the peak norm of $\nabla\mathbf a$ is one.

Adding exact differences of a scalar between edge endpoints would cancel around every polygon. Here we interpolate the **sampled gradient** first, so the resulting edge integrals need not be exact endpoint differences. This is a measurable source of magnetic error even when the discrete divergence is at roundoff. Avoid initializing a large, physically irrelevant gradient on top of a weak field.

### Changing the mesh with physical time frozen

The [remap test](../output/ct3d_validation/remap.csv) initializes the nonuniform, circularly polarized Alfvén wave. It alternates the mass target twice between $0.25/N^3$ and $5/N^3$, without evolving the fluid. It checks the edge and face incidence, magnetic fluxes and conserved integrals after every change. The field error uses the same componentwise norm as above, restricted to the magnetic perturbation.

| Initial grid | Splits | Merges | Initial field error | Final field error | Peak $\epsilon_B$ |
|---:|---:|---:|---:|---:|---:|
| $4^3$ | 15 | 13 | 33.73% | 34.92% | $1.12\times10^{-16}$ |
| $8^3$ | 114 | 99 | 6.50% | 6.72% | $2.11\times10^{-16}$ |
| $12^3$ | 401 | 334 | 2.39% | 2.43% | $1.95\times10^{-16}$ |
| $16^3$ | 958 | 793 | 1.213% | 1.219% | $2.20\times10^{-16}$ |

At $16^3$ the recovered power in the perturbation changes from 95.431% to 95.455% of the analytic value. The field is already slightly smoothed by the initial reconstruction. On coarse grids the large error coexists with roundoff-level divergence.

This test exposed a nearly coplanar intersection. One shared vertex was displaced by $7.7\times10^{-16}$ in a unit box. Clipping with a tolerance proportional to the cell size discarded the vertex and left a relative volume deficit of $1.98\times10^{-8}$. The vertices originate in box coordinates, so the clipping tolerance now uses $16\epsilon_{\rm machine}L_{\rm box}$. The code still rejects donor or receiver volume discrepancies above $10^{-9}$ relative. The regression also verifies that the clipper rejects an actual gap.

## Validation commands

```sh
python=.venv/bin/python
"$python" -m pytest -q
"$python" -m movingmesh.benchmarks.validation
"$python" -m movingmesh.benchmarks.validate_3d acoustic 6 8 12 16 24
"$python" -m movingmesh.benchmarks.validate_3d fast 4 6 8 12 16 24
"$python" -m movingmesh.benchmarks.validate_3d alfven 4 6 8 12 16 24
"$python" -m movingmesh.benchmarks.validate_3d blast 8 12 16 24 32
"$python" -m movingmesh.benchmarks.validate_3d remap 4 8 12 16
"$python" -m movingmesh.benchmarks.validate_3d gauge 4 6 8 12 16 24
"$python" -m movingmesh.benchmarks.validate_3d conduction 6 8 12 16 24
"$python" -m movingmesh.visualization.plot_3d
```

The validation tables and magnetic snapshots are in [output/ct3d_validation](../output/ct3d_validation). For an independent check of a particular wind snapshot, use the following.

```python
import numpy as np
from movingmesh.benchmarks.validate_3d import audit
with np.load("output/mhd3d/native16/insert/thermal/driven/final.npz") as data:
    print(audit(data))
```
