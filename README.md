# MMMHD

**Moving Mesh Magnetohydrodynamics** (MMMHD) is a finite-volume code for astrophysical gas dynamics. Its Voronoi cells follow the flow, split and merge. Targeting thermal energy per cell helps resolve hot, diffuse gas alongside much denser cold gas. The default periodic box uses this criterion to study turbulence in thermally unstable gas. Switch to a mass target with `--criterion mass`.

MMMHD uses JAX and includes optional C++ kernels for axisymmetric flows. The Python import is `movingmesh`. The solvers cover spherical 1D hydro, cylindrical 2D hydro and ideal MHD, and periodic Cartesian 2D and 3D hydro and ideal MHD with constrained transport.

![Thermal instability forms cold, dense filaments. A central heat pulse then drives a blast through the same gas. Density is on the left and temperature on the right.](docs/ti-blast.gif)

**Thermal instability and a blast wave.** Small density variations grow into a network of cold filaments. At $t=0.24$, a single heat pulse at the center launches a shock that travels faster through the warm, diffuse gas. Both panels use fixed logarithmic color scales. Playback slows by a factor of 3.75 after the pulse.

[Full-resolution MP4 (14 seconds)](docs/ti-blast.mp4?raw=true) · [Reproduce the movie](docs/guide.md#reproducing-the-movie)

[**Explore five 2D demonstrations**](demonstrations/) · [Watch the 33-second reel](demonstrations/MMMHD_2D.mp4?raw=true)

## Quick start

Use Python 3.11 or newer. From the project root, install the code and run a short 2D example.

```sh
uv venv --python 3.12
uv pip install -e '.[test]'
.venv/bin/python -m movingmesh.box --n 16 --end 0.01 --output output/quickstart
```

The run writes a step history and final snapshot to `output/quickstart/`. Use `--help` to see the options, or add `--magnetic-field .25 .07 .1` for ideal MHD. Installing with a C++17 compiler builds the optional axisymmetric kernels.

## Problems and methods

| Calculation | Where to start |
| --- | --- |
| Thermally unstable turbulence | [Periodic box](movingmesh/box.py) · [Heating and cooling](docs/guide.md#physics-of-the-example) · [Refinement](docs/guide.md#what-the-target-controls) |
| Winds and blast waves | [Superbubble driver](movingmesh/superbubble.py) · [Spherical hydro](docs/guide.md#spherical-1d-solver) · [Refinement experiments](docs/REFINEMENT_RESULTS.md) |
| Rotating flows and disks | [Cylindrical coordinates](docs/CYLINDRICAL.md) · [Cooling flows](docs/ROTATING_FLOW.md) · [Initial conditions](docs/ROTATING_ICS.tex) |
| Constrained transport | [Planar MHD](docs/guide.md#planar-mhd) · [3D formulation](docs/CT3D.md) · [Benchmark results](docs/MHD_BENCHMARKS.md) |
| Hierarchical timesteps | [Moving interfaces](docs/MOVING_INTERFACE.md) · [Standard hydro and MHD comparisons](docs/STANDARD_COMPARE.md) |

The [user guide](docs/guide.md) covers the numerical methods, physical units, example commands, snapshot format and solver limitations. The [thermal blast example](examples/ti_blast.py) shows how to build a new problem with the Python API.

## Code layout

- [`movingmesh/`](movingmesh/) contains mesh geometry, reconstruction, fluxes, time integration, refinement and physics. [`problems/`](movingmesh/problems/) adds cooling flows and ISM preparation.
- [`benchmarks/`](movingmesh/benchmarks/) contains verification problems, reference solutions and timing drivers. [`tests/`](tests/) contains the automated regression tests.
- [`analysis/`](movingmesh/analysis/) measures simulation results. [`visualization/`](movingmesh/visualization/) makes figures and movies with [dbfplot](docs/guide.md#running-the-comparisons).
- [`studies/`](studies/) contains the scripts for individual research comparisons. Generated data stay in the local `output/` directory.

## Verification

Run the planar and spherical hydro benchmarks or the 1D and 2D regression selection from the project root.

```sh
.venv/bin/python -m movingmesh.benchmarks.validation
bash studies/moving_interface/check.sh
```
