# SYMBI and the Rust backend

In SYMBI, the physics is written once, generically over a carrier type, and traced into an intermediate
representation (IR). I like this part of the design because it lets the code stay close to the
mathematics while serving several backends. The IR becomes native CPU code at build time, CUDA or
HIP source at run time, or, for Python source terms, machine code compiled at startup with
Cranelift. Evaluating the same kernel with `f64` also gives the tests a reference for comparing CPU,
GPU, and JIT results bit for bit.

The compiler performs common-subexpression elimination, constant-power strength
reduction, lazy scheduling for sufficiently
expensive conditional branches, and select vectorization for suitable
branch-free kernel bodies. A `KernelProgram` owns its graph and writes as one
value; its derived `Effects` record reads, writes, in-place access, and stencil
reach. Checked composition uses those effects to preserve ordering and reject
unlawful parallel combinations, while the baked manifest is the sole authority
for runtime buffer roles. Generated kernels compute only the values needed by
their outputs.

## Follow one calculation

Start with [two boxes of cooling gas](symbi/laws.md). Then take [a passive dye across a face](symbi/operators.md), trace [the computation graph](symbi/graph.md) and follow [a step that can fail](symbi/steps.md). The last two chapters cover [execution plans](symbi/execution.md) and [how to check an extension](symbi/verification.md).

The file paths in these chapters start at `src/crates` and the Cargo commands run from `src`.

## A tour of the crates

- **`symbi-ir`** holds the kernel IR, graph passes, and CPU/CUDA/HIP code generation
- **`symbi-hydro`** is the physics: regimes, equations of state, and the Riemann solvers
- **`symbi-jit`** is the Cranelift JIT for runtime-authored kernels (your Python source expressions)
- **`symbi`** is the user-facing Rust crate: the builder API, scientific `Problem` surface, prelude, and orchestration entry points
- **`symbi-sim`** holds simulation state, shared stage/step machinery,
  checkpoint I/O, census, tracers, the flat-decomposed driver, and run-owned
  diagnostic evidence. It sits below the concrete integrators in the dependency
  graph
- **`symbi-discretize`** traces the carrier-generic physics into the IR
- **`symbi-aot`** bakes those traced kernels at build time
- **`symbi-exec`** is the CPU executor and its cache-blocked cover
- **`symbi-expr`** compiles the source expressions you write in Python (this is where the strength reduction lives)
- **`symbi-geometry`** holds the metrics, coordinate charts, and the `Spacetime` implementations
- **`symbi-io`** does the HDF5 checkpoints, and **`symbi-display`** is the live TUI
- **`symbi-substrate`** assembles the per-regime kernel sets (flux, c2p, godunov, cfl, ghost fill)
- **`symbi-refinement`** is the fixed refinement hierarchy and its evolution driver: prolongation, restriction, flux registers, and subcycling
- **`symbi-ib`** is the immersed-body layer: body state, motion, and accretion ledgers
- **`symbi-xpu`** is the device layer: memory, streams, and kernel launches
- **`symbi-afterglow`** does the radiation transport and observables
- **`symbi-py`** is the thin pyo3 bridge that becomes the `cpu_ext` and `gpu_ext` Python modules

Fields use a structure-of-arrays layout so CPU accesses can vectorize and GPU accesses can
coalesce. On the CPU, kernels run over cache-blocked tiles whose contiguous axis spans a full grid
row, giving the vectorized kernel bodies long unit-stride ranges. Time stepping goes through the
`KernelSet` trait, which gives the driver one interface to the simulation state. A multi-GPU run
treats each subdomain as its own simulation state and exchanges halos between neighboring tiles in
lockstep. It uses the same halo machinery as the refinement hierarchy.

The IR is precision-agnostic: the same graph renders to `f64` or `f32` at the target's launch
precision, and the Cranelift path is generic over the scalar type as well. CUDA and HIP share the
kernel definitions and have small target-specific implementations for the runtime and token
mapping.

## Performance

For one concrete reference point, in double precision on my Apple M4 Pro laptop with eight performance cores, a second-order 3D Newtonian linear-wave problem using HLLE at 256³ sustains about 38 million zone-cycles per second (MZCS). A 2D Kelvin–Helmholtz problem with HLLE runs at about 70 MZCS. Your problems will have their own numbers; set `SYMBI_PROFILE=1` to see where the time goes in a particular run.

## Version history

| Version | Changes |
|---------|---------|
| **v0.9.0** (current) | Full rewrite of the compute backend from C++ to Rust (traced-IR kernels, LLVM + NVRTC + hipRTC + Cranelift); production NVIDIA CUDA and AMD HIP support; GR spacetimes + horizon excision; constrained-transport MHD; viscosity + resistivity; two-way rigid-body immersed walls (CSG shapes, spin, energy-conserving coupling); single-node multi-GPU domain decomposition; static mesh refinement; live TUI |
| **v0.8.0** | Minimized compiler warnings |
| **v0.7.0** | Added mypy type checking and the immersed boundary method |
| **v0.6.0** | Fixed git tag ordering, general refactoring |
| **v0.5.0** | Performance optimizations |
| **v0.4.0** | Code restructuring |
| **v0.3.0** | Improved code organization |
| **v0.2.0** | Memory contiguity optimizations |
| **v0.1.0** | Initial release |

---

[Previous · Afterglow analysis](afterglow.md)  |  [Next · A gas that cools](symbi/laws.md)
