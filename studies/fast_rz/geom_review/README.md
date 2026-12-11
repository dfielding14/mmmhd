# Spherical Voronoi fallback review

Retain the reciprocal-face check and warned Qhull rebuild. All three logged episodes came from roundoff on extremely short diagonals in the outer halo. Accepting either topology had negligible effect on the local update in these tests. Changing the cutoff now would change the numerical trajectory and could put another diagonal on the threshold.

## Exact replays

[Replay script](replay.py) · [Replay log](../../../output/fast_rz/geom_review/replay.log) · [Captured calls](../../../output/fast_rz/geom_review/events.json)

Each replay began with a production half-orbit checkpoint and used the same fast solver, five subcycles and refinement cadence. All 80 subsequent saved frames agreed bit for bit in generator coordinates, centroids and primitives. No synchronization interval was rejected.

| $N=128$ run | Saved sample indices | Synchronizations | Geometry calls including load | Qhull calls | Fine step at synchronization |
|---|---:|---:|---:|---:|---:|
| Mass | 320–352 | 165 | 1,347 | 3 | 7,850 |
| Mild blend | 256–288 | 210 | 1,733 | 2 | 7,405 |
| Mild blend | 640–656 | 90 | 742 | 3 | 17,895 |

These windows were chosen because they contain warnings. The fraction 8/3,822 cannot be extrapolated to the full runs. Each episode affected one full-mesh advance and one or two adaptation calls. Python normally displays the first occurrence of each distinct warning at a given source line.

## Size of the ambiguous face

[Isolated instrumented build](make_probe.py) · [Measurement script](measure.py) · [Measurements](../../../output/fast_rz/geom_review/measurements.csv)

The two incident cells evaluated the same local length cutoff $128\epsilon\max(|x_i|,|x_j|)$ and obtained lengths on opposite sides of it. The comparison below restricts the pair bisector by every other generator and every wall with 60 decimal digits, using the original double-precision input coordinates.

| Run and step | Face $R$ | Face length | Cutoff | Length divided by smaller $h$ |
|---|---:|---:|---:|---:|
| Mass 7,850 | 50.873 | 1.471428e-12 | 1.471450e-12 | 8.08e-13 |
| Mild 7,405 | 56.682 | 1.638882e-12 | 1.639337e-12 | 8.10e-13 |
| Mild 17,895 | 92.881 | 2.688642e-12 | 2.688224e-12 | 7.99e-13 |

Moving the cutoff to $127.9\epsilon$ or $128.1\epsilon$ in an isolated copy changed exactly one interior pair on each captured input. Those two decisions changed cell volumes by at most $5.80\times10^{-13}$ relative. Qhull merged 12–17 short faces, so the maximum cell-volume difference between Qhull and the lower cutoff was $6.58\times10^{-11}$ relative. Total Qhull volumes closed within $2.23\times10^{-16}$ relative.

## One-interval sensitivity

[Branch check](tie_interval.py) · [Branch log](../../../output/fast_rz/geom_review/tie_interval.log)

A small area alone cannot bound the effect on the neighbor extrema used by the slope limiter. I repeated each affected synchronization and its adaptation with Qhull, the short face retained, and the face omitted. The first two branch checks reconstructed the conserved variables from the preceding movie primitives. Their maximum coordinate difference from the exact event was $3.58\times10^{-13}$. The third started at the exact checkpoint. These short comparisons are separate from the exact replays above.

Keeping versus omitting the diagonal changed the post-adaptation primitives by at most $8.61\times10^{-15}$, measuring density and pressure relatively and each velocity component in local sound speeds. Comparing the Qhull branch to either alternative gave at most $1.67\times10^{-11}$ in this metric and $6.25\times10^{-14}$ in the sum of absolute mass differences divided by total gas mass. All three branches chose identical split and merge counts at each episode. These are local sensitivity checks. They do not establish identical long-term trajectories under different tie rules.
