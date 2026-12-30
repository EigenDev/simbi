# Why Rust

SIMBI began as a C++ code, and its physics was published from the C++ version. The compute backend
is now Rust. I rewrote it for two reasons. I wanted the challenge of learning a language that
refuses to compile a large class of mistakes. And I wanted to find out whether Rust could carry a
well-posed, robust astrophysical gas dynamics code, a domain that has been written almost entirely
in Fortran and C++. It can. The rest of this chapter records what Rust contributes, where its
costs fall, and which parts of the design exist because of the language.

## The question behind the rewrite

A gas dynamics code is a long chain of conventions. A velocity is stored either as a physical
component or as a coordinate component. A metric is either the covariant $\gamma_{ij}$ or the
contravariant $\gamma^{ij}$. A flux is either a flux density or an integrated flux. A field is
either the stage-entry state or the live state. In C++ these distinctions usually live in variable
names and comments, and a swap compiles. The resulting run produces a plausible answer with the
wrong physics.

The rewrite tested a specific claim: if the type system carries these conventions, a large share
of the errors that survive review in a scientific code become compile errors, and the remaining
errors concentrate in places that tests can target.

## What the language carries

### Conventions as types

The spatial metric takes its two halves as distinct types, `Gamma` (lowers an index) and
`GammaInv` (raises one). Passing them in the wrong order fails to compile. The crate documents
that refusal as a `compile_fail` doctest in `symbi-hydro/src/spatial_metric.rs`, so the test suite
checks that the mistake stays impossible:

```rust,ignore
let g = Gamma::<f64, 3>::new(Matrix::identity());
let gi = GammaInv::<f64, 3>::new(Matrix::identity());
let _m = SpatialMetric::new(gi, g); // refused: covariant where contravariant is required
```

The same pattern appears for vector bases (`Normalized`, `Physical`, `FaceNormal` in
`symbi-algebra`), for field identities (`FieldRef::cons_den()` and `FieldRef::un_den()` name the
live and step-entry density as different values), and for admissibility. An `Admissible<T, L>` in
`symbi-hydro/src/admissibility.rs` holds a private witness, so the only way to obtain one is to
pass the law's check. A state that was merely recovered has no conversion into an admissible one.

### Ordering as types

A stage that a driver splits across tiles must resume where it stopped, on the store it stopped
on. The stage folds in `symbi-sim/src/stage.rs` return small tokens (`FluxAhead`, `UpdateDue`,
`AfterUpdate`, `RecoveryDue`, `Recovered`) that the next fold requires as an argument. A driver
that skips a span, or resumes a different store, either fails to compile or fails the token's
store check on the first call. The ordering of a Runge-Kutta stage is a protocol, and the
protocol is written in the signatures.

### Dimension, components, and precision as parameters

Most of the simulation state is generic over `const D: usize` (grid dimension), `const DOF: usize`
(vector components carried), and `Sc: Scalar` (the floating-point type). One source text serves 1D,
2D, and 3D grids; 2.5D configurations that carry three components on a two-axis grid; and both
`f32` and `f64`. The compiler generates a specialized copy for every combination in use, so the generic code
costs nothing at run time.

### One physics text, several meanings

The `Scalar` trait in `symbi-carrier` is the central design decision. Physics is written once,
generically over `S: Scalar`. Evaluated with `f64`, it computes numbers. Evaluated with the
carrier `Gv`, it records a computation graph instead (the [compiler chapter](compiler.md) follows
that graph to CPU, CUDA, and HIP code). A dual-number carrier gives derivatives.

For this to work, generic physics must never branch on a value, because a traced value has no
value yet. The trait enforces it. `Scalar` has no `PartialOrd`. Comparisons return `S::Mask`, which
is `bool` for `f64` and a graph node for `Gv`, and selections go through masked selects. Native
`<` on a generic scalar fails to compile. The rule that makes physics traceable is checked by the
compiler, not by review.

### Memory safety where it matters

About 60 of the roughly 890 library source files contain `unsafe` code. They sit in the
simulation state's raw field views (`symbi-sim`), the device layer (`symbi-xpu`), the per-regime
kernel sets (`symbi-substrate`), the terminal display, the executor, and the JIT. The physics crate
uses it for one purpose: `unsafe impl FieldElement` on the state structs, a promise that a
conserved or primitive state is laid out as consecutive scalars so a field can be viewed as an
array of states. The physics, reconstruction, and Riemann solvers are otherwise safe Rust. A data
race in a threaded kernel, a use after free of a device buffer, or an aliased mutable view of a
field is a compile error everywhere outside those files. When something goes wrong in memory, the
search starts in a short list.

Ownership also states allocation lifetimes. A GPU buffer is owned by the storage type that
allocated it, and `MemoryStorage` declares whether it is host-resident and whether a device can
access it (`IS_HOST_RESIDENT`, `IS_DEVICE_ACCESSIBLE`). The host tile scheduler asserts these
constants before it touches a store from a thread pool.

### Named refusals

Rust's enums make it natural to give each unsupported case a name. Fusing two kernels that write
the same field returns `FusionError::WriteConflict { runtime_path }`, and fusing kernels with
different tile layouts returns `FusionError::TileSpecMismatch { a, b }`. Across the code,
unsupported configurations are refused at admission with a message naming the combination, and
tests assert those messages. A refusal with a name is part of the interface. A silent fallback is
a wrong answer.

### One build system

Cargo gives the workspace one dependency graph, one test runner, feature flags, and build scripts.
The build script of `symbi-aot` traces every physics kernel at compile time and generates the
CPU code the rest of the workspace links against (see [the compiler](compiler.md)). In C++ that
would be a separate code generator with its own build step.

## What it costs

- **Compile time.** Monomorphization over dimension, components, precision, regime, and chart, plus
  thousands of generated kernels, makes builds slow. A release extension build takes several
  minutes. The repository keeps a `sci` profile (the dev profile at `opt-level = 1`) that compiles
  far faster than release while running the scientific tests fast enough to use.
- **Binary size.** The generated kernel registry dominates the size of the Python extension and of
  each test binary. Test binaries are consolidated so that the linker builds a few large ones
  instead of hundreds.
- **GPU code generation.** Rust has no mature path for writing CUDA or HIP kernels directly. SYMBI
  generates CUDA and HIP source from its IR at run time and compiles it with NVRTC or hipRTC. That
  workaround became an advantage: CPU and GPU kernels come from one graph, and the CPU evaluation
  is a bitwise reference for the GPU.
- **Generic signatures.** Code generic over `D`, `DOF`, `Mem`, `Sc`, and a kernel set carries long
  `where` clauses. The noise is the price of compiling one text for every configuration.
- **The Python boundary.** The extension module is a `cdylib` built with pyo3 and maturin. Very
  large dynamic libraries can hit linker limits on macOS, so the binding crate keeps its exported
  surface small and delegates to ordinary Rust crates.

## What the experiment showed

The answer to the question at the top of this chapter is yes. The conventions that cause most
silent errors in a finite-volume code (index placement, vector basis, time level, stage order,
precision, memory residency) are carried by types in SIMBI, and the mistakes they would allow are
compile errors. The physics of the published C++ code carried over, and the backend serves CPU,
CUDA, and HIP from one description of it.

Types do not establish physical correctness. A Riemann solver can be well-typed and wrong. That
part of the work still belongs to tests with known answers, convergence studies, conservation
checks, and comparisons across drivers, described in [verification](verification.md).
