# The workspace

The Rust code is one Cargo workspace, `src/Cargo.toml`, with 29 crates under `src/crates/` and about
270,000 lines of Rust. The Python package `simbi/` adds about 31,000 lines of library code and
67,000 lines of tests. `src/crates/README.md` gives a short guide to where to start for common
tasks. This chapter is the complete map: what each crate is responsible for, what it depends on,
and why the boundaries sit where they do.

## Workspace settings

- **Edition 2024**, resolver 3.
- **Warnings are errors** in every workspace crate (`[workspace.lints.rust] warnings = "deny"`).
  The lint is `deny` rather than `forbid`, so a deliberate `#[allow]` with a comment can override
  it at one site.
- `symbi-carrier` also denies `panic!`, `unwrap`, and `expect` through Clippy. The algebra the
  physics is written in never panics.

### Profiles

| Profile | Settings | Why |
|---|---|---|
| `release` | thin LTO, one codegen unit | inlining across the dispatch path from the kernel sets through the device layer |
| `release` for `symbi-py` | 256 codegen units | the extension crate monomorphizes the whole workspace; at one unit it was the serial bottleneck of the build, and it holds only dispatch glue |
| `dev` | no debug info | full DWARF for this heavily monomorphized code overflowed LLVM's stack and produced a target directory of about 200 GB |
| `sci` | dev with `opt-level = 1`, output in `target/sci` | long physics tests; level 1 inlines the scalar arithmetic of the generic kernels while sharing generic instances between crates. Debug assertions stay on |

Optimization level 2 and above re-instantiate generic code in every dependent crate, which is why
the test profile stops at 1.

### Build scripts

- `symbi-aot/build.rs` traces and generates every production kernel (see [the compiler](compiler.md)).
- `symbi-xpu/build.rs` links CUDA or ROCm for a GPU build and records the library path in the
  binary.
- `symbi-py/build.rs` embeds the git commit and whether the tree was dirty, which the simulation
  test suite checks against the checkout.

### GPU features

`cuda` and `hip` each imply `gpu`. The features pass downward through the crates that have device
code (`symbi-xpu`, `symbi-grid`, `symbi-exec`, `symbi-sim`, `symbi-substrate`, `symbi-refinement`,
`symbi`, `symbi-py`). A GPU build of the extension registers the module `gpu_ext` instead of
`cpu_ext`.

## The crates

Sizes count the `.rs` files and lines under each crate's `src/`.

### Foundations

These depend on nothing else in the workspace, or only on each other.

| Crate | Responsibility | Size |
|---|---|---|
| `symbi-algebra` | Tensors with index variance, domains, memory layout, boundary kinds, marker traits. No dependencies at all. | 16 files, 5.5k lines |
| `symbi-abi` | The typed names shared by tracing and dispatch (`FieldRef`, `FieldBind`, `ScalarRef`, `ScalarBind`, `MeshScalar`), each minted once and parsed back. | 5, 2.2k |
| `symbi-carrier` | The scalar algebra physics is written against (`Scalar`, `Mask`, `Selectable`, `Dual`) with `f64`, `f32`, and `Dual` evaluations. | 4, 1.8k |
| `symbi-admission` | Run admission rules over plain values: horizon containment, excision requests, perturbed-velocity counts. | 1, 0.8k |
| `symbi-seed` | Where an initial value from Python goes: one row per cell or face, axis 0 fastest. | 3, 0.7k |
| `symbi-march` | The stage table, gates and spans, operator placement, Shu-Osher step plans, timestep agreement, stopping, checkpoint cadence, and the diagnostics table. | 14, 4.1k |
| `symbi-fabric` | The process-to-process runtime of a decomposed run: wire frames, receive grants, endpoint state machines, a TCP mesh, and a rendezvous. Standard library only; it moves bytes and the bit patterns of `f64` values. | 20, 5.8k |
| `symbi-expr` | User expressions as DAGs, linearized into instructions for a register machine. | 7, 2.6k |
| `symbi-afterglow` | Synchrotron afterglows: the Sari-Piran-Narayan spectrum, equal-arrival-time integration, Monte Carlo photon transfer, in CGS with units checked at compile time. Independent of every other crate. | 15, 4.9k |

### Devices, geometry, and the compiler

| Crate | Responsibility | Size |
|---|---|---|
| `symbi-xpu` | Memory, execution, and synchronization on CPU, CUDA, and HIP, dispatched at compile time with no trait objects. Owns the NVRTC and hipRTC calls. | 15, 3.4k |
| `symbi-geometry` | Coordinate maps; metrics in 3+1 form for the flat charts and the Schwarzschild and Kerr Kerr-Schild spacetimes; finite-volume volumes, areas, and centroids; connection sources. | 29, 7.5k |
| `symbi-grid` | `Field`, which owns a memory block over a domain; views; centering on cells, faces, and edges; ghosts. | 5, 1.5k |
| `symbi-ir` | The computation-graph IR: the `Gv` tracing carrier, the graph, the passes, the CPU, CUDA, HIP, and interpreter backends, and IR rendering. | 87, 27.4k |
| `symbi-jit` | Cranelift compilation of scalarized kernels to native CPU code, bit-identical with the interpreter. Unsupported constructs return `JitError::Unsupported` and fall back to the interpreter. | 10, 2.5k |

### Physics

| Crate | Responsibility | Size |
|---|---|---|
| `symbi-hydro` | Equations of state, primitive and conserved states, the regimes, the Riemann solvers (HLLE, HLLC with HLLC+, HLLD), sources, admissibility, viscosity, and the spatial metric. Generic over `S: Scalar`. | 76, 23.5k |
| `symbi-ib` | Immersed bodies: kinematics, signed-distance and CSG shapes, volume penalization, accretion, drains, horizon excision, and bonded assemblies. | 22, 8.7k |
| `symbi-source-compile` | Source descriptions into programs: `SourceSpec`, typed source effects and their additive combination, the expression bridge, simulation laws, mesh motion, GPU source emission. | 37, 9.5k |
| `symbi-discretize` | Traces the physics at `S = Gv` into stencil graphs. Every production kernel (recovery, flux, wave speed, Godunov update, ghost fill, CT curl, immersed source) is built here. | 94, 25.2k |

### Building and running kernels

| Crate | Responsibility | Size |
|---|---|---|
| `symbi-aot` | The build-time kernel library. Its `build.rs` and `bake/*.rs` write CPU Rust, a launch manifest, and a neutral IR blob for each kernel into one registry. | 3, 0.7k in `src/`; 13k with the bake code |
| `symbi-exec` | The backend-neutral dispatch engine and the CPU parallel policy (cache-blocked covers). | 12, 3.0k |
| `symbi-substrate` | The live kernel set of each regime (isothermal, adiabatic, RHD, RMHD, MHD), the `SimSubstrate` front door, and the shared dispatch of bindings, parameters, CFL, ghost fill, and runtime sources. | 72, 22.6k |

### Running a simulation

| Crate | Responsibility | Size |
|---|---|---|
| `symbi-sim` | The hub. `FieldStore` and `SimState`; the `KernelSet` and `RegimeSubstrate` traits; RK stage execution; the step transaction and retry guard; the ledgers; the census; decomposition and the atlas; tracers; checkpoints; workers. | 147, 47.5k |
| `symbi-launch` | Places a worker on its partition and prepares its peer exchanges (`simbi launch`). | 6, 0.9k |
| `symbi-refinement` | Fixed mesh refinement: one `SimState` and kernel set per level, flux and EMF registers, conservative restriction and prolongation, subcycling. | 65, 20.8k |
| `symbi` | The user-facing Rust crate: the builder, `evolve`, the `Problem` surface, the prelude, and re-exports. Most of the workspace's integration tests live here. | 48, 8.8k |

### Output and the Python bridge

| Crate | Responsibility | Size |
|---|---|---|
| `symbi-io` | Schema-driven serialization. One tree feeds the HDF5 backend, a JSON schema, and the display table; on-disk names derive from the regime. | 9, 2.1k |
| `symbi-display` | The terminal dashboard (ratatui) and a headless text renderer. | 18, 4.9k |
| `symbi-afterglow-io` | Reads SIMBI checkpoints of any geometry and dimension into the afterglow's Cartesian cells. | 1, 0.5k |
| `symbi-py` | The pyo3 extension (`cpu_ext`, or `gpu_ext`). Parses the configuration dictionary, drains the Python generators, releases the GIL, and dispatches by regime, dimension, geometry, spacetime, EOS, and precision to a driver. | 59, 20.1k |

## The layers

Ordering the crates by the longest path through their normal dependencies gives ten layers. Each
crate depends only on crates in lower layers.

| Layer | Crates |
|---|---|
| 0 | algebra, abi, admission, afterglow, expr, fabric, march, seed |
| 1 | carrier, xpu |
| 2 | geometry, grid, ir |
| 3 | aot, hydro, jit |
| 4 | exec, ib, io, source-compile |
| 5 | afterglow-io, discretize, display, sim |
| 6 | launch, substrate |
| 7 | refinement |
| 8 | symbi |
| 9 | symbi-py |

Build dependencies change the order in which crates compile. The build script of `symbi-aot`
runs `symbi-discretize`, which needs the physics, so the true build order is longer:
discretize compiles before aot, aot before exec, exec before sim, and sim before substrate and
launch.

## Why the boundaries sit where they do

**The physics depends on the carrier alone.** `symbi-hydro` sees `Scalar` and the geometry, and
nothing about graphs, devices, or drivers. The same solver runs as numbers in a unit test and as a
traced graph in the bake.

**The kernel library has no physics at run time.** `symbi-aot` depends on the algebra, the carrier,
and the IR when the program runs. The physics reaches it only through its build script. A change
to a Riemann solver changes the baked kernels; nothing else links the solver.

**The simulation state sits below the kernels that drive it.** `symbi-sim` defines the `KernelSet`
trait, and `symbi-substrate` implements it for each regime. The drivers in `symbi-sim`,
`symbi-refinement`, and `symbi` call the trait, so a driver never depends on a regime and a regime
never depends on a driver.

**Refinement and the single grid are siblings.** Both march through the same stage folds and step
transaction in `symbi-sim`. A refinement hierarchy adds its own work at the stage's hook points.

**The process fabric knows no physics.** `symbi-fabric` moves frames of bytes. What a frame means is
decided in `symbi-sim` and `symbi-launch`.

**The afterglow code is independent.** `symbi-afterglow` uses no other crate, so it can be reused
or tested without the simulator. `symbi-afterglow-io` is the only bridge between them.

## The Python package

| Subpackage | Responsibility |
|---|---|
| `simulation/` | The problem and run API. `SimbiProblem` (a pydantic model), `ProblemParam` (a field with CLI metadata), `run`, `validate_problem`, the launcher for worker runs, checkpoint merging on restart, run results and diagnostics. |
| `types/` | The configuration enums (`Regime`, `Spacetime`, `CoordSystem`, `Solver`, `Reconstruction`, `Limiter`, `Eos`, `CtMethod`, `TimeStepping`, `BoundaryCondition`, `CellSpacing`, `TracerScheme`, refinement modes) and body dataclasses. |
| `expression/` | The Python expression language for sources, boundaries, census reductions, and equilibria, serialized for `symbi-expr`. |
| `reader/` | The HDF5 checkpoint reader and derived quantities, including spatial metrics and observers on curved backgrounds. |
| `viz/` | Plotting and animation: the `plot` and `animate` API, transforms, refinement compositing, panels, and styling. |
| `cli/` | The `simbi` command and its subcommands `run`, `launch`, `plot`, `afterglow`, and `attach`. |
| `afterglow/` | Afterglow post-processing: light curves, sky maps, polarization, and spectra. |
| `analysis/` | Offline diagnostics for accretion runs and A/B comparisons between runs. |
| `functional/` | Small functional utilities and analytic solutions (Bondi, Michel). |
| `libs/` | Where the compiled extensions are installed. |

### From a configuration class to a run

1. A problem is a subclass of `SimbiProblem`. Its fields are `ProblemParam`s, and it yields its
   initial primitive state from a generator, one row per cell with axis 0 fastest. Optional methods
   supply magnetic face values, sources, census expressions, immersed bodies, a passive scalar, and
   tracers.
2. `simbi run <config>` imports the script, generates command-line flags from the fields marked
   `cli=True`, and constructs the problem.
3. `runner.run` merges a restart checkpoint if one is given, builds the plain dictionary the backend
   reads (`to_execution_dict`), imports `cpu_ext` or `gpu_ext` (setting `HSA_XNACK=1` first on a
   GPU run), checks the extension's `FEATURES`, and calls `run_simulation`.
4. In Rust, `symbi-py` parses the dictionary, validates it, records the provenance (the build
   identity and a hash of the configuration), drains the generators into buffers, releases the
   GIL, and dispatches to a driver: one grid, tiles, a refinement hierarchy, or worker processes.
5. The run returns its diagnostics, which Python wraps as a `RunResult`.

Validation of a configuration's physics combinations happens in `symbi-py` and the Rust admission
code, so the error a user sees names the combination that was refused.
