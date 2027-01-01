# Checking a release

SIMBI 0.10.0 is in development. Keep the numerical methods fixed while qualifying
the candidate. Record the full commit ID with each result. A result from a different
revision needs a new run before it can qualify the release.

## Pull requests

[CPU checks](.github/workflows/ci.yml) runs on pull requests and pushes to
`main` and `develop`. It installs the locked Python dependencies, lists the
public test suite without an extension, checks the Git hooks, runs selected
Python tests, and tests seven Rust libraries independently of the generated
kernel library. The workflow pins Python 3.13, uv 0.12.23 and Rust 1.98.0.

To repeat these checks in a fresh checkout with uv and rustup installed, run
the following from the repository root.

```bash
rustup toolchain install 1.98.0 --profile minimal
RUSTUP_TOOLCHAIN=1.98.0 bash scripts/check_ci.sh
```

## CPU acceptance and packages

Use a dedicated, clean checkout of the candidate on Linux or macOS with the
[build prerequisites](book/installation.md#what-you-need). Allow several hours.
Plan for at least 120 GiB free for a cold build, tests, and evidence. The run
uses two Cargo jobs and four concurrent groups of simulations. Set
`SIMBI_CPU_JOBS=1` for a smaller machine. The script manages the checkout's
`.venv` and installs an editable CPU build.

```bash
set -euo pipefail
git rev-parse HEAD
rustup toolchain install 1.98.0 --profile minimal
RUSTUP_TOOLCHAIN=1.98.0 bash scripts/check_release.sh
```

The script checks all Rust workspace targets in release mode and runs selected
library, conservation, retry, and rollback tests. It builds the CPU extension
and runs [CPU acceptance](CAPABILITIES.md#checking-a-cpu-candidate). Every
collected simulation needs an outcome. Review the device-only exclusions.

It then builds a source archive and a platform-specific CPU wheel. The wheel
goes into a separate environment with only the locked runtime dependencies.
The installed `simbi` command evolves the Martí–Müller problem for one step.
The check reads the final checkpoint and verifies the build ID, clock,
iteration, finite primitives, and positive pressure and density.

Find results in `workspace/release-<full commit ID>/`.

| File | Use |
| --- | --- |
| `summary.json` | Check the revision, package version, test counts, exclusions, and SHA-256 digests of the two packages and both lockfiles. |
| `cpu.json`, logs, group receipts | Investigate failures and audit individual cases. Keep these local. They include host details and paths. |
| `*.tar.gz`, `*.whl` | Preserve the exact artifacts checked. A CPU wheel targets the build platform and Python ABI. |

For an Actions run, configure the repository variable `SIMBI_CPU_RUNNER` with
the label of a trusted, disposable runner with sufficient disk, CPU, memory,
and runtime. Restrict the `cpu-acceptance` environment to protected release
branches and reviewers. Select **Run workflow** on `main` or `develop` and
enable **Run full CPU acceptance**. Only the summary is uploaded. Keep a local
copy of the packages and evidence if the runner will be destroyed. Pull
requests use the standard hosted runner.

## Historical restart check

The optional archive test verifies that an old cylindrical checkpoint with
an ambiguous plane operator is refused. The fixture can be generated from
a public ancestor. Run this in Bash from the candidate checkout, with space
for a separate native build. Keep the two environments separate.

```bash
set -euo pipefail
fixture=$(mktemp -d)
git clone --no-checkout https://github.com/EigenDev/simbi.git "$fixture/old"
(
    cd "$fixture/old"
    git checkout --detach f0276eaef31ed3653978a7680709cd83a3f8b91f
    uv sync --locked --no-install-project --python 3.13
    .venv/bin/python dev.py install --jobs 2
    .venv/bin/python - <<'PY'
from pathlib import Path
from simbi.simulation.runner import run
from simbi_configs.examples.isothermal.isothermal_rz_pulse import IsothermalRzPulse

problem = IsothermalRzPulse(resolution=(16, 16), end_time=0.01,
                            checkpoint_interval=0.004, data_directory=Path("pulse"))
run(problem, compute_mode="cpu", max_steps=100)
PY
)
legacy=("$fixture"/old/pulse/*.final.h5)
test "${#legacy[@]}" -eq 1
test -f "${legacy[0]}"
SIMBI_LEGACY_RZ_CHECKPOINT="${legacy[0]}" .venv/bin/python -m pytest -q -m simulation \
    simbi/simulation/tests/archive_plane_operator.py
```

The second command uses the candidate extension. To include the fixture in
a full CPU run, pass `--legacy "${legacy[0]}"` to `scripts.verify_cpu`.
The separate `--projects` option adds local science integrations for owners
of that checkout. Each requested suite must be present and run.

## Before tagging v0.10.0

1. Review the [release notes](RELEASE_NOTES.md), particularly numerical changes
   and restart compatibility. Resolve any unexpected test failure.
2. Prepare the version commit with `uv version --no-sync 0.10.0` and
   `uv lock --check`. Review the changes to `pyproject.toml` and `uv.lock`.
   Replace the development heading in the notes with the release date.
3. Run the checks on that exact commit. Save the CPU summary and package
   hashes. Record the owner's scientific qualification for the intended
   problems and the [hardware results](CAPABILITIES.md#checking-coupled-rk3-on-cuda)
   for each backend, precision, and placement claimed in the release.
4. Tag the qualified commit only after owner approval. Verify the tag resolves
   to the recorded revision and the artifacts match their recorded digests.
   Tagging and publication are manual.
