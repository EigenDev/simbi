#!/usr/bin/env bash
# =============================================================================
# check_ci.sh
#
# check public test discovery and run the suites independent of a native build.
# usage:
#  bash scripts/check_ci.sh
# =============================================================================
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
unset PYTHONHOME PYTHONPATH PYTEST_ADDOPTS PYTEST_PLUGINS SIMBI_PARITY_RESULTS
export MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=4
export CARGO_INCREMENTAL=0 RUST_TEST_THREADS=2
uv sync --locked --no-install-project --python 3.13
uv pip check --python .venv/bin/python
.venv/bin/python -m unittest discover -s .githooks/tests -v
.venv/bin/python -m pytest --collect-only -q -m "" | tail -30
.venv/bin/python -m pytest -q --tb=short tests simbi/cli/tests simbi/expression/tests simbi/reader/tests simbi/viz/tests \
    simbi/simulation/tests/test_launch_resources.py simbi/simulation/tests/test_launch_device_binding.py
cd src
cargo test --locked -j 2 --profile sci --lib \
    -p symbi-admission -p symbi-march -p symbi-seed -p symbi-ir \
    -p symbi-geometry -p symbi-hydro -p symbi-discretize
