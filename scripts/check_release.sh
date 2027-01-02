#!/usr/bin/env bash
# =============================================================================
# check_release.sh
#
# run CPU acceptance in a dedicated clean checkout and verify a wheel in a
# separate runtime environment. workspace/release-<revision> holds the evidence.
# usage:
#  bash scripts/check_release.sh
# =============================================================================
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
revision=$(git rev-parse HEAD)
out="$PWD/workspace/release-$revision"
if [[ -n $(git status --porcelain) || -e simbi_configs/science || -L simbi_configs/science ]]; then
    echo "Use a clean, public checkout without a linked science tree." >&2
    exit 1
fi
if [[ -e "$out/summary.json" ]]; then
    echo "Preserve the existing summary at $out and use a fresh checkout." >&2
    exit 1
fi
unset PYTHONPATH PYTHONHOME PYTEST_ADDOPTS PYTEST_PLUGINS VIRTUAL_ENV UV_PROJECT_ENVIRONMENT
unset SIMBI_BUILD_GIT_SHA SIMBI_BUILD_GIT_DIRTY SIMBI_PARITY_RESULTS SIMBI_F32_DEVICE
unset SIMBI_PARITY_EXPERIMENTAL SIMBI_LAUNCH_EXPERIMENTAL SIMBI_LEGACY_RZ_CHECKPOINT
export SIMBI_PARITY_PLACEMENT=local SIMBI_PARITY_SRUN=0 SIMBI_PARITY_NODES=1
export CARGO_BUILD_JOBS=2 CARGO_INCREMENTAL=0 RUST_TEST_THREADS=2 RAYON_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg SIMBI_PARITY_BACKEND=cpu
export SIMBI_PARITY_MIN_FREE_GB=25
mkdir -p "$out"
uv sync --locked --no-install-project --python 3.13
export VIRTUAL_ENV="$PWD/.venv" PATH="$PWD/.venv/bin:$PATH"
export PYO3_PYTHON="$VIRTUAL_ENV/bin/python"
uv pip check
{
    echo "$revision"
    rustc -Vv
    cargo -V
    uv --version
    python --version
    maturin --version
} | tee "$out/toolchain.log"

# honor the workspace target and any explicit CARGO_TARGET_DIR.
target=$(cd src && cargo metadata --locked --format-version 1 --no-deps |
    python -c 'import json, sys; print(json.load(sys.stdin)["target_directory"])')
mkdir -p "$target"
python - "$target" "$out" <<'PY'
import shutil, sys, tempfile
for path in {*sys.argv[1:], tempfile.gettempdir()}:
    available = shutil.disk_usage(path).free / 2**30
    print(f"{available:.1f} GiB free at {path}")
    if available < 45:
        raise SystemExit("allow 30 GiB for a cold build plus a 15 GiB reserve")
PY

(
    cd src
    cargo tree --locked -p symbi-substrate --edges normal,build --prefix none > "$out/substrate.tree"
    if grep -E '^(symbi-io|hdf5[^ ]*) ' "$out/substrate.tree"; then
        echo "The standalone substrate must build independently of checkpoint I/O." >&2
        exit 1
    fi
    cargo check --release --locked -p symbi-sim --no-default-features --all-targets -j 2
    cargo check --release --locked --workspace --all-targets -j 2
    # compile the device test entry points on the CPU runner. the CUDA runner
    # owns linking, kernel compilation and execution on hardware.
    cargo check --release --locked --tests -j 2 -p symbi -p symbi-substrate -p symbi-xpu \
        --features symbi/cuda,symbi/coupled-device
    args=(--locked --profile sci -j 2 --no-fail-fast)
    cargo test "${args[@]}" --lib -p symbi-admission -p symbi-march -p symbi-io \
        -p symbi-hydro -p symbi-sim -p symbi-fabric -p symbi-refinement -p symbi-py -p symbi-xpu
    cargo test "${args[@]}" -p symbi --lib coupled::
    cargo test "${args[@]}" -p symbi \
        --test timestep_agreement --test guard_ledger_transaction --test stage_pipeline_law \
        --test retry_guard --test gas_fallback_admissibility --test mhd_fallback_admissibility \
        --test rmhd_fallback_admissibility --test nmhd_periodic_conservation \
        --test refinement_conservation --test reflux_captured_operands \
        --test balanced_hlle_flux --test sealed_column_balanced --test refinement_entropy_floor \
        --test decomp_refine_balanced_nested \
        --test exact_device_sum --test mhd_slip_tiles --test worker_device_scope \
        --test wb_cost_gpu --test body_gravity_evolve \
        --test rmhd_poynting_transfer --test coupled_field_precision --test rmhd_coupled_rk3 \
        --test rollback_restores_the_step_entry --test grmhd_step_rollback \
        --test refinement_retry_transaction --test refinement_balanced_rollback \
        --test checkpoint_audit_processes --test checkpoint_processes \
        --test worker_retry_exclusion_processes
) 2>&1 | tee "$out/rust.log"

python dev.py install --jobs 2 2>&1 | tee "$out/install.log"
python -m scripts.verify_cpu --out "$out" --jobs "${SIMBI_CPU_JOBS:-4}"
test "$(git rev-parse HEAD)" = "$revision"

# preserve the editable build's linker, deployment target and interpreter.
python - "$out" <<'PY' 2>&1 | tee "$out/packages.log"
import subprocess, sys
from dev import venv_env
env = venv_env()
for args in (["sdist", "--manifest-path", "src/crates/symbi-py/Cargo.toml"],
             ["build", "--release", "--locked", "-i", sys.executable]):
    subprocess.run(["maturin", *args, "--out", sys.argv[1]], env=env, check=True)
PY

unset VIRTUAL_ENV
runtime="$out/runtime"
UV_PROJECT_ENVIRONMENT="$runtime" uv sync --locked --no-dev --no-install-project --python "$PYO3_PYTHON"
wheel=("$out"/*.whl)
uv pip install --python "$runtime/bin/python" --no-deps "${wheel[@]}"
uv pip check --python "$runtime/bin/python"
"$runtime/bin/python" -I scripts/verify_distribution.py "$out" 2>&1 | tee "$out/distribution.log"
