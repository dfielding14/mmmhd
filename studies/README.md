# Research studies

Run study scripts from the repository root after the [editable installation](../README.md#quick-start). A script in `studies/<study>/` generally reads and writes data in `output/<study>/`. The [user guide](../docs/guide.md) lists the dependencies for plotting.

| Study | Purpose |
| --- | --- |
| [moving_interface](moving_interface/) | Moving generators across timestep levels, conservation, convergence and timing |
| [standard_compare](standard_compare/) | Matched hydro and MHD comparisons against an earlier solver |
| [fast_rz](fast_rz/) | Compiled geometry, local remapping and flux benchmarks |
| [clock_convergence](clock_convergence/design.md) | Global and hierarchical timesteps in a rotating disk |
| [flow_box](flow_box/tests/) · [subsonic](subsonic/experiments/) · [rotating_flow](rotating_flow/comparison/) | Rotating cooling flows, initial conditions and disk diagnostics |
| [ism_resolution](ism_resolution/work_audit/) · [mhd_validation](mhd_validation/) | Superbubble work budgets and magnetic remapping checks |
| [paused_3d](paused_3d/) | Restart notes for paused three-dimensional runs |

For a clean checkout, `bash studies/moving_interface/check.sh` runs a selection of 1D and 2D tests without archived snapshots. Some study replays depend on archived solvers, checkpoints or reference tables kept locally under `output/`. Historical checksum manifests refer to the original source layout. Check each study's paths before rerunning a comparison that writes into an existing results directory.
