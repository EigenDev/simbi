# Release notes

## 0.10.0 (unreleased)

Development wheels report `0.10.0.dev0`.

### Changes that can affect existing results

- Flat 2D Cartesian RMHD with HLLE and contact CT uses continuous weighting of the edge electric field. Solutions can differ when the old and new weights differ. This change also applies to existing runs that select these options implicitly.
- Eligible Cartesian RMHD runs on the CPU now use the CT edge electric field for energy transport with Euler, RK2, and RK3. The same selection applies to both field precisions, single grids, host tiles, CPU workers, and fixed refinement. This can change results where the solver previously used the Riemann energy flux. See the [selection and restart rules](CAPABILITIES.md#energy-transport-and-restart).
- RMHD primitive recovery checks the root bracket and its upper endpoint. Some states that previously passed recovery now trigger correction or retry. A valid field-aligned state can also recover where it previously triggered fallback.
- Well-balanced adiabatic HLLE uses the two-wave flux on hydrostatically reconstructed states. It can diffuse a stationary density jump. This also affects faces that take the first-order correction during a balanced HLLC or HLLC+ step.
- First-order mass-flux corrections also update the advected dye flux.
- Single-precision fields now retain their width through source evaluation, refinement transfers, worker exchange, and checkpoint restore on supported paths. A restart with a different field precision is refused.

### Running simulations

- Ordinary RK3 now advances the gas and staggered magnetic fields with the same stage weights on supported Cartesian CPU grids. Refined ideal MHD supports both single and double precision. See [magnetic integrators](CAPABILITIES.md) for the restrictions by regime and backend.
- Python and Rust expose a [coupled RK3 predictor](CAPABILITIES.md#coupled-prediction) for periodic 2.5D RMHD. Use `--timestepping rk3 --coupled-rk3` to request it. It supports fixed refinement, subcycling, collective retries, and restart across compatible partitions. The CPU and managed-memory GPU paths share the method.
- Refined magnetic initialization exchanges shared face data before prolongation. This fixes an out-of-bounds read at a high-side tile cut.
- Local runs and workers share Rust checks for the configuration, partition, and initial data. Malformed primitive rows, incomplete magnetic generators, and inconsistent copies of a padded transverse plane are refused before marching.
- When a body diagnostics table needs the restart sample, SIMBI reads its force and torque from the checkpoint. A missing reaction on an evolved checkpoint or an incomplete final sample stops the restart. Preserve the original table when investigating an interrupted run.
- A failed diagnostics or checkpoint write stops the run and reports the output path. On a worker launch, the coordinator passes the failure to its peers.
- The native bindings reject malformed optional settings and damaged conservation records. The afterglow reader checks photon column lengths and requires a complete velocity vector when the catalog includes one.
- The CLI returns a failure status if the requested backend is missing. Scripts can check the exit status before looking for a checkpoint.
- The example library lives under [simbi_configs/examples](simbi_configs/examples). Run the [quick start](README.md#quick-start) from a checkout. A wheel installation can also run a configuration by path.

### Verification

- [Local GPU verification](CAPABILITIES.md#checking-coupled-rk3-on-cuda) checks the coupled predictor and restart in both precisions. Add `--workers` on a host with two GPUs to check a change of partition on restart.
- [CPU acceptance](CAPABILITIES.md#checking-a-cpu-candidate) runs from a public checkout. The project integrations and archived checkpoint check have separate switches.
- [Release checks](RELEASING.md) compare the source archive and CPU wheel to the checkout, install the wheel in a clean environment, and run a relativistic shock tube through the installed CLI.

### Upgrading

Check `poynting_energy_flux` and `coupled_rk3` in an RMHD checkpoint before resuming. Missing flags read as false. SIMBI refuses a change of either method. Coupled restarts also require the [predictor residuals](book/foundations/checkpoint-format.md#coupled-predictor-state) on every saved level.

Rebuild the native extension for the checkout and Python interpreter you run. Verify the selected backend on the target machine. The [CUDA checks](CAPABILITIES.md#checking-coupled-rk3-on-cuda) exercise the runtime compiler, device execution, and worker launches.

#### Rust API changes

- Read a field's layout with `field.domain()`. Views borrow their field. Bind a writable view with `let mut view = field.view_mut()`. Shallow clones share storage. The caller must keep writes disjoint and exclude reads of a cell during its update.
- Zeroed fields require `symbi_algebra::FieldElement`, and the checkpoint writer accepts `f32` and `f64`.
- Construct CPU outputs with `CpuFieldMut::from_layout`. In-place kernels may read their own cell and donors outside the write window. Use `push_ptrs_to` to pack gas fields into kernel arguments.
- Custom storage backends must uphold the safety contracts of `MemoryStorage` and `MemorySpace`. Releasing raw allocations and copying between raw peer addresses require an unsafe block.
- Remove `debug-emit-knobs` from Cargo features. The CPU generator always checks array bounds and emits both parallel and serial kernels.
