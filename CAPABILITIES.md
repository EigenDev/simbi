# Magnetic integrators in SIMBI

Use this table to choose a time integrator for magnetohydrodynamics (MHD) with constrained transport (CT). The [physics guide](book/physics.md) covers the other gas regimes and charts. The [numerics chapter](book/numerics.md#time-integration) explains how to set reconstruction and time integration independently.

| Method | Backend and grid | Precision and energy transport |
| --- | --- | --- |
| Euler or RK2 with CT | CPU or GPU on supported grids | The regime and driver determine precision. Eligible CPU runs use the Poynting flux below. Other runs use the Riemann energy flux. |
| Ordinary RK3 with Newtonian MHD | CPU, uniform 2D or 3D Cartesian grid | Ideal MHD supports `f32` and `f64`. Isothermal MHD requires `f64`. |
| Ordinary RK3 with special relativistic MHD (RMHD) | CPU, uniform 2D or 3D Cartesian grid | `f32` or `f64`. Requires Poynting transport. |
| Coupled RK3 with RMHD | CPU or managed-memory GPU path, periodic 2D Cartesian square | `f32` or `f64`. Requires Poynting transport and the [predictor settings](#coupled-prediction). |

`timestepping="rk3"` selects ordinary RK3 by default. Ordinary RK3 with CT is refused on GPUs and curved charts. On CPU, eligible configurations can use a single grid, host tiles, or launched workers, including fixed refinement. Single-precision refinement requires Cartesian ideal MHD and excludes registered reductions. Each level and partition must also pass the stencil and feature checks.

## Energy transport and restart

The Python binding selects Poynting transport automatically for ordinary Euler, RK2, and RK3 when all of the following hold:

- Stationary 2D or 3D Cartesian CPU grid in flat spacetime, with linear spacing on each axis.
- RMHD, ideal gas with gamma 4/3, PCM or PLM reconstruction, HLLE or HLLD, and contact CT or UCT.
- Undriven boundaries, with no initial perturbation, declared equilibrium, configured sources, viscosity, resistivity, alpha transport, or immersed bodies.

The [Poynting rule](book/foundations/constrained-transport.md#energy-transport-through-the-edge-field) uses the CT edge electric field to compute electromagnetic energy transport through each face. It applies at both field precisions and across refinement boundaries. The coupled predictor also uses this rule on the GPU.

For an RMHD restart, inspect `timestepping`, `ct_method`, `field_precision`, `poynting_energy_flux`, and `coupled_rk3` in the checkpoint's `metadata` group. Both Boolean flags must match the new run. Missing flags read as false. For example, an ordinary CPU RK2 checkpoint with Poynting transport cannot resume on an ordinary GPU driver that uses the Riemann energy flux. To continue a checkpoint whose method is no longer selected, use the build that wrote it.

## Coupled prediction

Set `timestepping="rk3"` and `coupled_rk3=True` in Python or pass `--timestepping rk3 --coupled-rk3` on the command line. This method evolves three velocity and magnetic components on a 2D mesh.

- Use a periodic square with equal cell widths and at least four cells per side. Select source-free ideal RMHD with gamma 4/3, HLLE, contact CT, and PLM with `plm_theta=1.5`.
- Omit dye, tracers, registered reductions, conservation receipts, and live monitoring.
- Use `simbi run` for a resident grid or hierarchy. Use [`simbi launch`](book/parallel.md#multi-process-runs) with at least two workers for a partitioned grid or multiple GPUs. Each GPU worker needs its own visible device.
- Fixed refinement uses nested rectangles and ratio two. Resident patches need three parent cells of clearance on each side. Launched runs support up to three levels including the root and check the prolongation halo on each cut.

The [checkpoint counters and residuals](book/foundations/checkpoint-format.md#coupled-predictor-state) distinguish predicted steps, ordinary fallback, first-order corrections, and retries. A coupled restart needs the saved field precision, refinement depth, staggered faces, and residuals on every level. The worker assignment can change.

## Verification scope

The table describes implemented paths. CUDA and HIP require separate hardware checks. Verify the selected backend on the target devices, including a restart and a change of partition for distributed runs. Single-precision device execution requires `SIMBI_F32_DEVICE=1`. A launch outside the hardware-tested combinations can require `SIMBI_LAUNCH_EXPERIMENTAL=1`. That switch does not bypass method or stencil checks.

- The [CT grid checks](src/crates/symbi-sim/src/state/workspace.rs), [energy and predictor selection](src/crates/symbi-py/src/poynting.rs), and [precision checks](src/crates/symbi-py/src/precision.rs) define the admission rules.
- The [CT integration tests](simbi/simulation/tests/test_ct_timestepping.py) and [energy tests](simbi/simulation/tests/test_poynting_energy_flux.py) cover ordinary stepping and restart.
- The [resident predictor tests](simbi/simulation/tests/test_coupled_rk3.py) and [worker tests](simbi/simulation/tests/test_coupled_launch.py) exercise coupled prediction, refinement, and collective restart.

### Checking a CPU candidate

Start from a clean checkout with the [build prerequisites](book/installation.md#what-you-need).
The full acceptance run also requires the project fixtures under `simbi_configs/science`.
The runner reports a missing fixture as incomplete coverage.
Set `LEGACY_RZ` to the path of an archived, evolved 16 by 16 two-component (R, z)
checkpoint from before the `plane_operator` tag. The restart test uses a private copy
to verify that the reader refuses the ambiguous layout.

```bash
set -euo pipefail
: "${LEGACY_RZ:?set LEGACY_RZ to the archived checkpoint}"
uv sync --locked --no-install-project
(cd src && cargo check --release --locked --workspace --all-targets -j 2)
.venv/bin/python dev.py install --jobs 2
.venv/bin/python -m scripts.verify_cpu --out "workspace/cpu-$(git rev-parse HEAD)" --legacy "$LEGACY_RZ"
```

The command runs ordinary Python tests, repository checks, and every test selected
by `-m simulation`. The report in `cpu.json` lists device-only skips separately.
Keep the output directory to resume the simulation groups. A group is reusable
when the inputs match and its saved logs and results pass their digest checks.
The input record covers the archived checkpoint and Python modules in
`simbi_configs/science/projects`, including files outside the checkout.
Use `--jobs` to run more than one simulation group at a time on a host with
enough memory.

### Checking coupled RK3 on CUDA

On a host with two visible NVIDIA GPUs, start from a clean checkout with the [build prerequisites](book/installation.md#what-you-need). Run these commands from the repository root in Bash. The Python tests include seed checks that call the CPU extension directly, so build both extensions.

```bash
set -euo pipefail
git rev-parse HEAD
nvidia-smi -L
uv sync --locked --no-install-project
(
    cd src
    cargo test --locked --profile sci -j 2 -p symbi --features cuda,coupled-device \
        --lib hardware_ -- --nocapture --test-threads=1
)
.venv/bin/python dev.py install --cuda --with-cpu --jobs 2
.venv/bin/python - "$(git rev-parse HEAD)" <<'CHECK'
import sys
from simbi.libs import cpu_ext, gpu_ext

for backend in (cpu_ext, gpu_ext):
    print(backend.__file__, backend.BUILD_SOURCE_ID, backend.BUILD_GIT_DIRTY)
    assert backend.BUILD_SOURCE_ID == sys.argv[1] and not backend.BUILD_GIT_DIRTY
CHECK
export SIMBI_PARITY_BACKEND=gpu SIMBI_F32_DEVICE=1 SIMBI_PARITY_EXPERIMENTAL=1
export SIMBI_PARITY_PLACEMENT=local SIMBI_PARITY_SRUN=0 SIMBI_PARITY_NODES=1
.venv/bin/python -m pytest -q -rs -m simulation \
    simbi/simulation/tests/test_coupled_rk3.py \
    simbi/simulation/tests/test_coupled_launch.py
```

Check that `hardware_single`, `hardware_double`, and `hardware_subcycled_workers` all ran. The Python suite includes both successful advances and expected refusals. Confirm the local workers used distinct GPUs. A multi-node run requires its own [scheduler check](book/parallel.md#scheduler-execution-across-hosts).
