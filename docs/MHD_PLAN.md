# Constrained transport on the moving periodic mesh

This is the original planar design. [The subsequent 3D method](CT3D.md) uses oriented edge integrals and has a [separate suite of standard MHD tests](MHD_BENCHMARKS.md).

## Scope and acceptance criteria

The first target is ideal MHD on the existing moving two-dimensional Voronoi mesh, allowing all three components of velocity and magnetic field. Use code units with $\mu_0=1$. A regular, strictly spherical radial field on a domain containing the origin has $r^2 B_r=\mathrm{const}=0$. A uniform Cartesian background breaks that symmetry, so the spherical driver will reject a magnetic field. A three-dimensional CT implementation would need oriented edge integrals in place of the scalar used here.

1. **Topology.** Construct a shared discrete curl on the physical Voronoi faces. Verify cell-by-cell closure with arbitrary data, nonzero periodic mean flux, seam crossings, four-way corners and very short edges.
2. **Dynamics.** Couple that normal field to a moving-frame MHD Riemann solver, PLM and Heun RK2. Verify analytic fluxes, a contact, a magnetic discontinuity, fast and Alfvén waves, and Galilean boosts. Preserve the existing HLLC hydro path.
3. **Mesh changes and sources.** Exercise neighbor flips, splits, merges, insertion at the wind source, thermal instability and explicit transport. Verify mass, momentum, total energy, net magnetic flux and tracer budgets. Exercise all four refinement rules.
4. **End-to-end verification.** Run a field loop, a shock tube and a nonlinear Orszag–Tang vortex. Reload the actual face arrays and independently compute the divergence. Run the original regression suite. Record failures and limits alongside successful measurements.

For each cell use the oriented face flux sum $D_i=\sum_{f\in i} s_{if}\Phi_f$ and $(\nabla_h\cdot B)_i=D_i/V_i$. The primary roundoff test is $\max_i (|D_i|/\sum_{f\in i}|\Phi_f|)$ with $0/0$ defined as zero for a cell with no magnetic flux. Start with a bound of $64\epsilon_{64}$, where $\epsilon_{64}=2^{-52}$. Also report the dimensional maximum $\max_i (|D_i|/V_i)$, which has units of field per length and depends on resolution. Reject nonfinite states. A smooth field must propagate at the correct speed and converge with resolution even if the discrete divergence vanishes exactly.

## Literature and choices

- [Evans & Hawley (1988)](https://adsabs.harvard.edu/pdf/1988ApJ...332..659E) evolve oriented magnetic fluxes using shared electromotive forces. Each edge contribution cancels around a closed cell. Reconstructing an independent normal field on either side would break this identity.
- [Mocz, Vogelsberger & Hernquist (2014), §§2.3–2.4](https://arxiv.org/abs/1402.5963) apply face CT on moving Voronoi meshes. Their treatment of disappearing faces redistributes residual magnetic flux and restricts simultaneous neighbor changes. Each RK step here couples fluxes on the old and new meshes. A subsequent refinement sweep can change many cells at once. Pairing disappearing faces with persistent neighbors would be fragile here.
- [Mocz et al. (2016)](https://arxiv.org/abs/1606.02310) reconstruct a discrete curl on a modified Delaunay complex. [Mocz (2017)](https://doi.org/10.1016/j.jcp.2016.09.059) explains how a potential update can represent CT. The divergence operator matters. Our acceptance test is on the **Voronoi control volumes used by the fluid**.
- [Springel, Mayer & Pakmor (2026), §§4–5](https://arxiv.org/html/2609.35989v1) describe potential evolution with Riemann information and remapping after refinement. In two dimensions a single out-of-plane potential suffices for the in-plane field. Its additive constant is immaterial. We will explicitly construct shared endpoint values and the face curl, since a generic least-squares curl and divergence need not compose to zero.
- [Gardiner & Stone (2005)](https://arxiv.org/abs/astro-ph/0501557) and [Mignone & Del Zanna (2021)](https://arxiv.org/abs/2004.10542) analyze upwinding and dissipation in CT. An arithmetic mean of unrelated electric fields can lose directional upwinding. We will use the induction flux from the same Riemann problem as the gas, check one-dimensional wave propagation, and test for undamped grid-scale potential modes. The unstructured stencil needs its own accuracy tests.
- [Miyoshi & Kusano (2005)](https://doi.org/10.1016/j.jcp.2005.02.017) resolve the contact and rotational waves with HLLD. Use the more diffusive two-wave HLLE flux for degenerate or inadmissible intermediate states. [Stone et al. (2008)](https://arxiv.org/abs/0804.0402) motivate the wave, advection and nonlinear tests.

## Proposed discrete update

Write $B_{xy}=B_0+(\partial_y a,-\partial_x a)$ with $a$ periodic and $B_0$ a constant two-vector. Keeping $B_0$ separately is necessary on a torus. At the generator positions evolve one scalar $a_i$ per site. Each generator is a vertex of the dual mesh. On that mesh the update of $a_j-a_i$ is the difference of two shared electromotive forces. Construct a **single** potential at each Voronoi corner from nearby site data, using a local polynomial fit with periodic distances. For the face pointing from $i$ to $j$ traverse the boundary counterclockwise around $i$, from corner $p$ to $q$. Use

$$
\Phi_{ij}=a_q-a_p+B_{0x}(y_q-y_p)-B_{0y}(x_q-x_p),\qquad \Phi_{ji}=-\Phi_{ij}.
$$

Coordinate differences include the proper periodic winding. The contribution of every endpoint cancels exactly in real arithmetic. At fixed connectivity the change of each face flux is the difference of two time-integrated corner electromotive forces, including the swept uniform-field term. For new connectivity the same discrete curl defines every new face at once. No divergence cleaning, Poisson projection of $B$, or post-step adjustment of the measured divergence is involved.

Use $B_n=\Phi_f/|f|$ on **both** Riemann states. Recover cell fields by the boundary moment of the face fluxes. Advance mass, three momenta, total energy, $B_z$ and any passive mass conservatively using a shared moving-face flux. The periodic potential follows

$$
\frac{d a_i}{dt}=(v\times B)_z-[w_i\times(B-B_0)]_z
$$

at a generator moving with velocity $w_i$. Transform the induction flux and sampled tangential field from the moving face to the generator frame before averaging. This leaves a spatially constant gauge shift under a uniform boost. Center the gauge to limit cancellation. Check unresolved alternating potential modes and use a consistent jump term if needed. Use the fast magnetosonic signal speed for the CFL limit. Recover gas pressure by subtracting both kinetic and magnetic energy at each RK stage.

## Failure modes to test explicitly

| Risk | Mitigation and check |
| --- | --- |
| Seams and almost coincident vertices | Share corners using the incidence of oriented cell edges. Test winding, repeated periodic neighbors and nearly vanishing faces. Never divide a disappearing face's old flux by a new area. |
| Uniform field lost in remapping | Carry the harmonic component separately. Compare box-integrated fields and uniform states before and after mesh changes. |
| Formally zero divergence with wrong induction | Test the sign and phase speed of waves, boosted advection, decay of a resolved loop and the evolution of magnetic energy. Compare the shock with a refined reference. |
| Noise from interpolation or a hidden potential mode | Use a continuous stencil at short faces, inspect field errors under refinement and exercise cell-scale alternating data. Quantify any extra dissipation. |
| Negative thermal pressure in low-$\beta$ gas | Retry unsafe steps. Remap total energy by overlap, reconstruct the field, and reject an inadmissible remesh. Never silently inject magnetic energy or apply pressure floors. |
| Cooling, wind and refinement acting on magnetic energy | Expose the gas energy to the existing thermal routines and keep magnetic energy in the conserved budget. A purely thermal wind supplies zero magnetic flux. |
| Misleading diagnostics | Store the actual oriented face fluxes, endpoints, cell volumes and fields. Recompute from disk. A least-squares derivative of cell values measures a different quantity. Pressure work excludes Maxwell stresses. |

This plan describes a 2D construction to be tested. Convergence, positivity for a particular test and the algebraic CT identity are separate claims.

## Implementation notes after testing

The [validation report](MHD_RESULTS.md) records the measurements. The following choices arose from the tests.

**Corner fit and magnetic energy.** [ct.py](../movingmesh/ct.py) joins the oriented half-edges by incidence, including four-way vertices. The corner fit uses the 16 closest periodic sites, compact weights and a quadratic polynomial. For a stretched grid the two diagonal entries of $\sum_f (|f|/d_{ij})\,n_f n_f^\mathsf{T}$ vary as the inverse squared spacings. The code averages those entries locally and rescales the fit at fixed area. A box-wide estimate caused distant cells to change when points were added at the wind source. A small diagonal regularization prevents singular fits. A second solve penalizes curvature according to the unexplained fraction of the local variance, capped at 0.01. This limits overshoots at field reversals.

Use $\int_V B\,dV=\oint_{\partial V}(x-x_c)B_n\,ds$ in the plane. For the periodic component, integrating a cubic Hermite approximation to $a$ by parts gives each outward moment

$$
(x_f-x_c)(a_q-a_p)+\frac{\Delta x_f}{12}
\left[(\nabla a_q-\nabla a_p)\cdot\Delta x_f\right],
\qquad \Delta x_f=x_q-x_p .
$$

The second term accounts for the variation of $B_n$ along the face. Dropping it degraded convergence on irregular meshes. The uniform field contributes $VB_0$ separately. For the Riemann flux, combine the uniform and periodic potentials at each endpoint **before** subtraction to reduce cancellation near magnetic nulls.

**EMF and damping.** Let $s$ be the face speed, $n$ the outward normal from $i$, and $t=(-n_y,n_x)$. The HLLD solver returns $F_t=(v_n-s)B_t-v_t B_n$ and the sampled $B_t$. Each generator averages $F_t+(s-w_i\cdot n)B_t+(w_i\cdot t)B_n$ over its incident faces, weighted by face length, then adds $(w_i\times B_0)_z$. The moving interpolation from sites to corners is evaluated afresh at both stages. The time difference of the shared corner potential includes the motion of that interpolation stencil.

Alternating generator potentials can be invisible at every corner on a square grid. To control this mode, add to $\dot a_i$ the sum of

$$
\frac{|f|\lambda_f}{4V_i}\left[a_j-a_i+\frac{d_{ij}}2(b_i+b_j)\cdot t\right]
$$

over links. Here $b$ extrapolates $B-B_0$ to each site. The bracket is the residual of a trapezoidal line integral, zero for a linear field with exact endpoint values. The speed $\lambda_f$ uses the larger adjacent Alfvén speed plus local fluid–mesh slip, capped at the face fast speed. This numerical dissipation is independent of any physical resistivity. Gauge centering subtracts a single constant.

**Pressure recovery.** Trying a shorter timestep alone did not cure a pressure collapse in a distorted shock tube. [Beckwith & Stone (2011), section 3.4.2](https://arxiv.org/pdf/1101.3573) describe a conservative first-order flux correction including changes to the CT electric fields. Here a suspect predictor or final state triggers a second evaluation of **both** stages. Only faces touching the flagged generators switch to piecewise-constant HLLE. Both cells see the same revised flux, and that flux also drives the potential update.

The additional trigger uses the adiabatic invariant $K=P/\rho^\gamma$ of a smooth ideal-gas parcel. See [Ogilvie (2016)](https://www.cambridge.org/core/journals/journal-of-plasma-physics/article/astrophysical-fluid-dynamics/8B7C81A038428F3A4D5B7F27177FB7C0). A trial value below 90% of the lowest old $K$ among the cell and its face neighbors triggers the local retry. This tolerance is an empirical detector. No state is reset to the threshold. With a nonzero or callable conductivity the code checks positivity alone, since heat loss can lower local entropy. If the recomputed state still fails positivity, the driver reduces the timestep. The method has no general positivity guarantee.
