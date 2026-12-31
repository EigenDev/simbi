# Installation

## What you need

- A Rust toolchain (cargo), the easy way is [rustup](https://rustup.rs)
- Python 3.13 or newer
- A C compiler and CMake to build the bundled HDF5 library
- For NVIDIA GPU execution, a driver providing `libcuda` and the CUDA toolkit's `libnvrtc`
- For AMD GPU execution, ROCm providing `libamdhip64` and `libhiprtc`
- On Linux, `patchelf` (uv and maturin will tell you if it is missing)

Kernels compile at run time with NVRTC on NVIDIA devices and hipRTC on AMD
devices. SIMBI loads the runtime compiler for the selected backend.

## The uv way (recommended)

uv builds the Rust extension through maturin and installs it into an isolated environment.

```bash
# create an isolated environment
uv venv

# build and install the package
uv pip install .

# include the optional plotting and CLI dependencies
uv pip install ".[visual,cli]"
```

Use `--no-sync` to run the copy you just built.

```bash
uv run --no-sync simbi run sedov --mode cpu
```

To install the `simbi` command as a standalone uv-managed tool:

```bash
uv tool install .
```

The `simbi` command will then be available without activating the project environment.

## Working on SIMBI itself?

Keep dependency installation and native compilation separate during development.
`uv sync` normally installs the current project too; because SIMBI's build backend is
maturin, that implicitly compiles the Rust extension. Use `--no-install-project` so uv
installs maturin and the other development dependencies without building SIMBI:

```bash
uv sync --no-install-project
source .venv/bin/activate
```

Build the desired backend explicitly through the project helper:

```bash
python dev.py install            # editable cpu build
python dev.py install --cuda     # editable nvidia cuda build
python dev.py install --hip      # editable amd rocm/hip build
```

With `.venv` active, invoke Python tools directly.

```bash
python -m pytest
simbi run sedov --mode cpu
```

Outside an activated environment, suppress uv's automatic synchronization so it
leaves the built project alone:

```bash
uv run --no-sync pytest
uv run --no-sync simbi run sedov --mode cpu
```

Run `uv sync --no-install-project` again after dependency changes. Run
`python dev.py install` again after Rust, AOT, PyO3, or backend-feature changes.
Pure Python changes take effect immediately.

To catch release-only compile errors before linking the extension, run this from the repository root.

```bash
cargo check --locked --release --manifest-path src/Cargo.toml -p symbi-py
```

## GPU builds

GPU builds go through `dev.py`, a thin wrapper around maturin. Select CUDA for
NVIDIA or HIP for AMD:

```bash
./dev.py install --cuda
./dev.py install --hip
```

The CPU and GPU extensions coexist as separate modules (`cpu_ext` and `gpu_ext`), so you can keep
both installed and pick the backend at run time with `--mode cpu` or `--mode gpu`. The CPU path
threads with rayon, so size it with `RAYON_NUM_THREADS` if you want to pin it.

On a fresh clone, pass `--with-cpu` to the GPU install if you also want `--mode cpu`.
The CLI exits with an error when the requested extension is missing. CUDA and HIP share the
module name `gpu_ext`, so the last GPU build selects the GPU backend.

## Cleaning up

```bash
./dev.py clean           # remove cargo artifacts; preserve installed extensions
./dev.py clean --all     # also remove repository python caches
./dev.py install --cuda  # rebuild the nvidia backend
./dev.py install --hip   # rebuild the amd backend
```

The AOT bake writes its generated kernel source, registry, and neutral
`*.ir.json` inspection artifacts to Cargo's `OUT_DIR`, normally beneath
`src/target/<profile>/build/symbi-aot-<hash>/out/`. Different profiles, feature
sets, and build hashes may retain more than one copy. These are disposable build
artifacts, not source data; `./dev.py clean` (or `cargo clean`) removes them.

---

[Previous · What can I do with SIMBI?](overview.md)  |  [Next · Running a simulation](running.md)
