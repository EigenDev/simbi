# Coming back to SIMBI

This part of the book is written for someone who has been away from the code for a long time,
including me. It assumes you remember finite-volume methods and Rust in general. It assumes you
remember nothing about how SIMBI is put together. Read it in order the first time back. Later, the
[glossary](glossary.md) and the [workspace map](workspace.md) are the pages to keep open.

## What SIMBI is

SIMBI is a finite-volume code for astrophysical gas dynamics. It evolves Newtonian, isothermal,
special-relativistic, and general-relativistic hydrodynamics and magnetohydrodynamics on Cartesian
and curvilinear grids, with static mesh refinement, immersed bodies, domain decomposition across
GPUs, and CPU worker processes.

The project has two halves.

- **SIMBI** is the simulator a scientist uses: the Python package `simbi`, its configuration
  classes, its command line (`simbi run ...`), the checkpoint reader, and the plotting tools.
- **SYMBI** (*Symbolic SIMBI*) is the Rust backend and the domain-specific language embedded in it,
  designed so the code reads as close to the chalkboard derivation as possible. The crates are named `symbi-*`. The physics is written once, generically over a scalar
  type, and traced into a graph that becomes CPU code at build time and CUDA or HIP code at run
  time.

A Python configuration describes a problem. The binding crate `symbi-py` turns it into a Rust
problem, and the Rust side does everything after that: validation of the combination, allocation,
initialization, the time march, checkpoints. Python reads the checkpoints back for analysis.

## Where things are

| Path | Contents |
|---|---|
| `simbi/` | The Python package: configuration, CLI, reader, analysis, visualization |
| `src/` | The Cargo workspace root (`src/Cargo.toml`) |
| `src/crates/` | The 29 Rust crates; `src/crates/README.md` introduces them |
| `book/` | This book (mdBook source; `book.toml` sits at the repository root) |
| `simbi_configs/` | Example problem configurations |
| `dev.py` | Build and install wrapper around maturin |
| `pyproject.toml` | Python packaging, pytest configuration and markers |

Cargo commands run from `src/`. File paths in the SYMBI chapters start at `src/crates/`.

## The sources of truth

When the book and the code disagree, the code wins, and the tests say what the code is supposed to
do. A few places are authoritative for a whole topic.

- **The stage order** of a Runge-Kutta stage is the `STAGE_PIPELINE` table in `symbi-march`. Every
  driver folds that table. See [How a step runs](stepping.md).
- **The step policy** (timestep agreement, retry, freeze, clock advance) is the step transaction in
  `symbi-sim/src/step_transaction.rs`, built on `symbi-march/src/timestep.rs`. Every driver uses
  it.
- **What a kernel reads and writes** is its `Effects`, derived from the kernel graph by `symbi-ir`.
  Nobody writes these by hand.
- **Which configurations run** is decided at admission. An unsupported combination is refused with
  a message naming it. The refusal tests list what is unsupported, and the acceptance tests list
  what has been verified.
- **The checkpoint layout** is written by `symbi-sim` and `symbi-io` and read by `simbi/reader`.
  [The checkpoint format](checkpoint-format.md) specifies it.

## Rebuilding from nothing

The code was last built with Rust 1.98 (edition 2024), Python 3.13, pyo3 0.29, Cranelift 0.116, and
HDF5 linked statically through `hdf5-metno`. A newer toolchain will usually work. If it does not,
install the old one with rustup (`rustup toolchain install 1.98`) before changing any code.

```sh
# python environment and editable extension build (release, about ten minutes)
uv venv
./dev.py install            # add --cuda or --hip for a GPU build

# the fast test suite (simulation tests excluded by default)
.venv/bin/python -m pytest -q

# the suite that evolves real grids through the built extension
.venv/bin/python -m pytest -q -m simulation
```

The simulation suite refuses to run against an extension built from a different or uncommitted
tree. Commit, install, then run it.

For Rust work, use the `sci` profile. It is the dev profile at `opt-level = 1`, a few times faster
to run than dev and much faster to build than release, and it gives the same results:

```sh
cd src
cargo check --workspace --all-targets          # does everything compile?
CARGO_INCREMENTAL=0 cargo test --profile sci -p symbi-ir
CARGO_INCREMENTAL=0 cargo test --profile sci -p symbi --test stage_pipeline_law
```

Name the test target with `--test`. Building every test binary of the top crate at once links
hundreds of large binaries and can exhaust memory. Run one cargo process at a time, and check disk
space first: a full set of test builds occupies tens of gigabytes under `src/target`.

## Reading order

1. [Why Rust](why-rust.md): why the backend is written the way it is.
2. [Why a graph](why-graph.md): why the physics becomes a graph, and what that buys.
3. [Glossary](glossary.md): every abbreviation and term of art.
4. [The workspace](workspace.md): what each crate does and which depends on which.
5. [Governing equations](equations.md): what is being solved, in what variables.
6. [The discretization](discretization.md): reconstruction, Riemann solvers, time integration,
   flux correction, and recovery.
7. [Constrained transport](constrained-transport.md): the magnetic field on faces and edges.
8. [The compiler](compiler.md): from physics source to running kernel.
9. [How a step runs](stepping.md): the stage table, the step transaction, and the drivers.
10. [The checkpoint format](checkpoint-format.md): what is on disk.
11. [Verification](verification.md): how the code is tested and what a passing test means.

The guided [SYMBI walkthrough](../symbi.md) follows single calculations through the same machinery
and is a good companion once these chapters are familiar.
