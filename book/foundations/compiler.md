# The compiler

SYMBI turns physics written as ordinary generic Rust into kernels for the CPU, CUDA, and HIP. This
chapter follows one kernel from source to launch. The guided chapters
[The computation graph](../symbi/graph.md) and [Execution plans](../symbi/execution.md) walk the
same path through examples.

```mermaid
flowchart TB
    hydro["symbi-hydro<br/>physics, generic over S: Scalar"]
    disc["symbi-discretize<br/>trace a KernelProgram: graph and named writes"]
    ir["symbi-ir passes<br/>scalarize, CSE, lazy selects, binding"]
    rs["name_generated.rs<br/>CPU Rust, generic over the scalar"]
    js[("name.ir.json<br/>the graph, serialized")]
    mf["name.manifest.json<br/>buffer and parameter ABI"]
    host["host memory<br/>call the CPU function, whole or over a cache-blocked cover"]
    dev["device memory<br/>render CUDA or HIP C, compile with NVRTC or hipRTC, cache, launch"]
    hydro -->|"evaluate at S = Gv"| disc
    disc -->|"build time, symbi-aot/build.rs"| ir
    ir --> rs
    ir --> js
    ir --> mf
    rs -->|"symbi-exec, by kernel name"| host
    js -->|"symbi-exec, at run time"| dev
    mf --> host
    mf --> dev
```

## The carrier

Physics is written against the `Scalar` trait of `symbi-carrier`. A *carrier* is a type that
implements it, and each carrier gives the same source a different meaning.

| Carrier | Meaning |
|---|---|
| `f64`, `f32` | numbers: the host evaluation, and the reference for every other backend |
| `Gv` | a graph: each operation records a node |
| `Dual<S>` | value and derivative (forward-mode differentiation), used for metric derivatives |

The trait's design keeps generic physics traceable:

- **No ordering, no branches.** `Scalar` has no `PartialOrd`. Comparisons (`cmp_lt`, `cmp_le`, ...)
  return `S::Mask`, which is `bool` for numbers and a graph node for `Gv`. Conditionals are
  expressed as `select(mask, a, b)`, which evaluates both arms, or as `cond(mask, then, else)`,
  which records a real branch so only the taken arm runs.
- **Bounded iteration.** `iterate(max_steps, body, converged)` expresses Newton iterations and other
  loops. A host carrier returns early. A traced carrier records a fixed number of steps, each
  `acc = select(converged, acc, body(acc))`. After convergence the accumulator stays put on both,
  so host and traced kernels agree even on inputs that do not converge.
- **Exact small powers.** `powi(n)` traces to exponentiation by squaring, because CUDA's `powf` of a
  negative base is NaN while the host `powi` is exact.
- **Register regions.** `scope(body)` marks a region whose temporaries die at its end, which bounds
  register pressure in large kernels.
- **No panics.** `symbi-carrier` denies `panic!`, `unwrap`, and `expect`.

`Selectable` extends `select` to tuples and tensors, so a solver can select whole states.

## Tracing

`Gv<'t>` is a graph value branded with the lifetime of its trace. Values from two traces cannot be
combined, and a value cannot escape its trace; `compile_fail` doctests check both. A generation
stamp backs the brand at run time. The active trace is a thread-local slot, restored on exit even
when a panic unwinds through it.

A kernel is traced with `trace_kernel`, which hands the builder a `TraceCx` capability:

- `cx.field(key, bind)` reads a field at the cell being computed;
- `cx.field_shifted(key, bind, ndim, axis, offset)` reads a neighbor, as integer coordinate
  arithmetic $x_a + \text{offset}$ followed by a load;
- `cx.scalar(name)` declares a runtime scalar parameter (`gamma`, `dt`, `a0`, ...);
- `cx.coord(axis)` gives the integer cell coordinate, so geometry is computed inside the kernel from
  the cell index.

The builder returns its writes, each a `KernelWrite { key, destination, value }` naming an output, the
buffer it goes to, and the graph node that supplies it. For example, the adiabatic recovery binds the
conserved density, momenta, and energy, plus the scalar `gamma`, builds a `Cons<Gv, D>`, calls the same
`to_primitive` the host runs, and writes `prim_rho` and the other primitives plus a status.

The result is a `KernelProgram`: the graph and its writes, inseparable. Construction checks that
every write points into the graph, output keys are unique, and no two writes share a destination.

## The graph

The IR in `symbi-ir/src/graph.rs` is a directed acyclic graph of typed nodes. Element types are
`F64`, `F32`, `I32`, `U32`, and `Bool`, in tensors of literal or generic shape. The operations are
constants and parameters; tensor construction, indexing, and broadcast; elementwise arithmetic,
transcendentals, comparisons, casts, and bit operations; reductions; `Select`; `LoadAt` (a field read
at computed coordinates); first-class functions and bounded folds; `IterateInline` (a bounded loop
over several accumulators with an optional early exit); `Scope`; and `IfElse`.

Nodes are **hash-consed**: structurally identical nodes are created once, so sharing is built into
the graph. All iteration is statically bounded, so every graph terminates.

A traced kernel also carries:

- **the launch grade**, a fingerprint of the domain it runs over (axis names and bounds). Kernels
  must have equal grades to fuse;
- **the numerical policy**, `StrictIeee` by default. No production kernel relaxes it;
- **an optional tile spec**, the shared-memory halo per axis for GPU tiling. It is off unless the
  build sets `SYMBI_GPU_SMEM`;
- **an optional output support**, a region outside which the outputs are exactly zero, used to bound
  reductions and launches.

## Passes

At build time each kernel goes through, in order:

1. **Scalarize.** Lower the tensor graph to a list of scalar statements (`let`, mutable
   accumulators, `for`, `if`, `break`, scopes) over scalar expressions. Nodes no output needs are
   dropped first; the isothermal flux, for instance, loses the whole energy subgraph.
2. **CSE.** Common subexpression elimination on the scalar code: one bottom-up hashing pass counts
   repeated subexpressions and a second promotes them to `__cse_<n>` bindings. It is linear in the
   kernel size. The quadratic version it replaced took minutes and tens of gigabytes on the RMHD
   kernels.
3. **Lazy select.** A select whose arms carry at least 32 units of exclusive work (transcendentals
   and divisions dominate the weight) becomes a real branch, with the work of each arm sunk into
   it. The result is identical on every backend.
4. **Binding.** Buffers are assigned in a canonical order: pure inputs, then outputs in write
   order, with in-place fields among the outputs.

The CPU backend adds two more:

5. **Unswitch.** The most-used select whose condition depends only on scalar parameters (such as the
   limiter choice) splits the kernel into two specialized copies and a dispatcher that branches once
   per call.
6. **Mask form.** Float comparisons and selects are written as `S::cmp_*` and `S::select`, which the
   compiler can vectorize. Arms with transcendentals or several divisions keep a branch; on the HLLC
   star fan the branch-free form was 2.6 times slower. Kernels with statement control flow are left
   as they are.

Two analyses run over the scalar code. **Stencil reach** gives the per-field, per-axis reach of every
neighbor read; it sets the ghost width, the tile overlap, and the exchange width, and a law test over
every baked kernel checks that the allocated halo covers it. **Pressure** counts the peak number of
simultaneously live bindings, an upper bound on register pressure that kernel tests can assert.

**Splice** inserts one graph into another, binding the source's parameters to nodes of the target.
Fusion and the composition of user sources into the Godunov kernel are built on it.

## Effects and fusion

`Effects` is the read and write set of a kernel, each read with a footprint: `Point` (the cell
alone), `Bounded` (a per-axis reach), or `Unbounded`. A program reports every read as `Unbounded`
until it is analyzed, which is the sound default; analysis sharpens the footprints with the reach.
Between two kernels, the shared resources yield dependences named `Raw`, `War`, and `Waw`.

`try_fuse` merges two kernels into one launch. It checks, in order, and refuses with a named error:

1. both kernels have tagged launch grades, and the grades are equal;
2. the numerical policies are equal;
3. the tile specs are equal;
4. each input name binds one field, and each parameter has one role and type;
5. no resource is written by both (`WriteConflict`), and output keys are distinct;
6. a field one writes and the other reads is allowed only when the writer holds it in place and the
   reader reads it at the cell center alone. The reader then sees the shared pre-state, which is the
   semantics of two kernels from the same stage.

The last rule merges independent kernels of one stage. It does not chain a producer into a
consumer: a fused consumer would read the producer's input, not its output.

A `Composition` records programs in sequence and in parallel; `parallel` succeeds only when every
cross dependence is lawful, and `fusion_windows` lists adjacent parallel pairs that may fuse. At
build time, behind the Cargo features `snapshot-fusion` and `recovery-fusion`, the bake traces gas
and dye operator pairs, composes them in parallel, fuses the single window, and emits the fused
kernel beside the separate ones. At run time `symbi-exec` times both in alternating rounds
(separate, fused, fused, separate). A round counts for fusion only when the slower fused sample
beats the faster separate one, fusion needs a strict majority, and ties keep the separate
kernels. The decision is cached per launch layout and thread-pool context.

## Code generation

### CPU

Each kernel becomes a generic Rust function,

```rust,ignore
pub fn {name}<S: Scalar + OrderedNumeric + Send + Sync>(
    inputs: &[CpuField<S>], outputs: &mut [CpuFieldMut<S>],
    grid: &[u32], dom_lo: &[i32], ints: &[i32], scalars: &[S]);
```

One function serves `f32` and `f64`. Index arithmetic is `i32` with one conversion at the slice.
Constants render as `S::from_f64(...)`. Two variants are written: a parallel one that tiles the
domain internally over rayon, and a `_serial` one, a plain nested loop that the cache-blocked cover
executor calls per block. Both use bounds-checked field access. A tile writes only its own cells.
An in-place stencil can read its own cell or a donor outside the full launch's write window.

### CUDA and HIP

GPU source is rendered at run time from the IR file, at the precision of the run's scalar. One
blob serves both precisions and both vendors. The kernel is `extern "C" __global__`, one thread per
cell, with `__launch_bounds__(512)` (which removed register spills on MI250X for 3D HLLC+ with PLM).
Each field is passed as a small view struct of data pointer, lower corner, strides, and extent;
the host struct is `#[repr(C)]` with its size and offsets asserted at compile time.

Two caches avoid repeated work: rendered source per kernel and precision, and compiled modules
keyed by a hash of the source. Both are per process. NVRTC is given only the target architecture;
hipRTC is given `--offload-arch` when `SYMBI_HIP_ARCH` is set.

Floating-point contraction, the fusion of $a b + c$ into one fused multiply-add with a single
rounding, differs between backends:

| Backend | Option passed | Contraction |
|---|---|---|
| generated Rust (CPU) | none needed | none: Rust evaluates the multiply and the add as separately rounded operations |
| Cranelift JIT | none needed | none: the JIT emits separate operations |
| NVRTC (`symbi-xpu/src/nvrtc.rs`) | `--gpu-architecture=compute_XY` only | NVRTC's documented default, `--fmad=true` |
| hipRTC (`symbi-xpu/src/hiprtc.rs`) | `--offload-arch=<SYMBI_HIP_ARCH>` when set, otherwise nothing | no explicit `-ffp-contract`. Clang documents `fast-honor-pragmas` as the HIP default ([Clang user manual, `-ffp-contract`](https://clang.llvm.org/docs/UsersManual.html#cmdoption-ffp-contract)); what the ROCm runtime compiler does with no option has not been verified on hardware |

GPU results can therefore differ from the CPU in the last bits of any expression with a multiply
feeding an add. The difference is bounded by one rounding per fused operation, and it compounds
over a run like any other round-off. A bitwise CPU-GPU comparison holds only with contraction
disabled on the device for the run being compared; an agreement test at a tolerance has to state
the bound it assumes.

### The IR file

`{name}.ir.json` is a versioned, flat serialization of the prepared kernel (`WIRE_VERSION = 3`). The
scalar expressions are stored as post-order arrays with integer references, so the JSON nesting
depth stays constant however deep the algebra is. Floating-point constants are stored as bit
patterns. A version mismatch is refused. Rendering the deserialized file gives exactly what rendering
the in-memory kernel gives.

## The kernel library

`symbi-aot/build.rs` calls the bake modules (`base_kernels`, `curved_kernels`, `hydro_kernels`,
`magnetic_kernels`, `chart_kernels`, and the modules they use for Godunov stages, induction,
boundaries, bodies, relativity, and transfers), and then writes the registry. A `Geom` value names
the chart, component count, axes, spacing, and spacetime a kernel is traced for.

For each kernel the build writes the CPU file, the IR file, and the manifest, plus the serial
variant. The generated `kernels_registry.rs`

- includes every CPU kernel,
- embeds every IR file as a `{NAME}_IR` string constant,
- lists every kernel name, sorted, with duplicates refused,
- provides `cpu_table::<S>()`, one function pointer per kernel,
- and holds the manifests.

At run time, `kernel_exists`, `cpu_kernel_by_name::<S>`, `manifest_by_name`, and `ir_by_name` look a
kernel up. The build script reruns when the bake code or the source of `symbi-ir`,
`symbi-discretize`, `symbi-hydro`, `symbi-geometry`, `symbi-grid`, or `symbi-algebra` changes.

### Names

Kernel names follow `{prefix}{suffixes}_{ndim}d[_dir]`. One module, `symbi-discretize/src/kernel_slug.rs`,
defines the suffixes for chart, component layout, plane, spacetime, and solver, and both the bake and
the run-time dispatch compose names through it. Mesh spacing is a runtime scalar (`map_kind_{ax}`)
rather than part of the name. The refinement transfer kernels have typed names (`KernelId`).

### Gates over the library

- `symbi/tests/dispatch_kernel_coverage.rs`: every configuration the CLI can request resolves to a
  baked kernel.
- `symbi/tests/solver_coverage_gate.rs`: every regime, dimension, chart, and solver combination has
  its face flux.
- `symbi-aot/tests/halo_law.rs`: the halo of every kernel covers its reach.
- `symbi-aot/tests/ir_blobs_render.rs`: every IR file deserializes and renders.
- In debug builds, a runtime audit checks that every stage-local field a kernel reads was written
  earlier in the same stage. That catches a skipped producer whose consumer would silently read zeros.

## User expressions

Sources, boundary values, census maps, and equilibria written in Python reach Rust as expression
DAGs (`symbi-expr`). Before any consumer sees them, a strength-reduction pass rewrites `pow(x, c)`
for small integer and half-integer $c$ into multiplications, divisions, and square roots, so the
reference interpreter and the compiled kernel compute the same thing. The DAG then runs through the
carrier algebra at `Gv` (`symbi-source-compile`), becoming a `SourceProgram` that is spliced into
the Godunov or ghost-fill kernel like a built-in source. Admission checks that a contribution
targets a declared conserved quantity and reads only the permitted vocabulary.

On the host, the kernel with the spliced source is compiled with Cranelift (`symbi-jit`). The JIT
supports a defined subset and returns `JitError::Unsupported` for anything outside it, in which case
the run falls back to the baked kernel plus an interpreted source pass. Cranelift output is
bit-identical to the interpreter: plain IEEE operations, no contraction, and math functions routed
to the Rust standard library. On a device, the same program is rendered and compiled like a baked
kernel.

## Execution

**Layout.** Every component of every field is its own array (structure of arrays). Strides put axis
0 fastest (`CONTIGUOUS_AXIS = 0`), which is also the thread axis on a GPU. A field is passed as a
slice with its lower corner and strides.

**Host dispatch.** `symbi-exec` resolves a kernel by name. For host memory it calls the CPU
function, either over the whole window or through the cover executor. The cover partitions the
window into blocks: windows below 32k cells run whole; otherwise the transverse axes are blocked at
8 and the contiguous axis spans the full row, halved until each thread has at least four blocks.
On an M4 Pro, 3D linear-wave throughput went from 28.9 MZCS with $8^3$ blocks to 38.5 MZCS with
$256 \times 8 \times 8$. The blocks form a partition, and outputs are asserted not to alias inputs, so a cover gives
the same bits as the whole window.

**Thread pools.** A march runs inside its own rayon pool. When the tiles of a decomposed run execute
together, each tile is one task, and inside a task a small window runs as one serial block on
that thread.

**Reductions.** Host reductions use private partial results per slab, folded in slab order, so they
are reproducible for any thread count. Device reductions use atomics, which reassociate additions,
and report that they did. An exact summation (a long accumulator, correctly rounded once) is
available on both, and the conservation ledgers use it.

**Devices.** `symbi-xpu` dispatches at compile time with no trait objects. `MemoryStorage` describes
an allocation:

| Storage | Host-accessible | Device-accessible | Notes |
|---|---|---|---|
| `HostMemory` | yes | no | cache-line aligned |
| `HostOpaque` | no | no | host stand-in for device-local memory, to test the discipline without a GPU |
| CUDA `UnifiedMemory` | yes | yes | `cuMemAllocManaged` |
| `HipManaged` | yes | yes | needs `HSA_XNACK=1` to migrate |
| `HipDeviceLocal` | no | yes | `hipMalloc`, reached by explicit copies |

Host views require a host-accessible memory space at compile time, so host code cannot touch a
device-local field. `cuda` and `hip` are mutually exclusive features. Launches go on one stream
asynchronously; a host read waits on a device synchronization.

## Where it lives

| Piece | Code |
|---|---|
| Carrier and laws | `symbi-carrier/src/lib.rs`, `symbi-carrier/src/dual.rs` |
| Tracing | `symbi-ir/src/gv.rs`, `symbi-ir/src/gv/` |
| Graph | `symbi-ir/src/graph.rs` |
| Passes | `symbi-ir/src/passes/` |
| Effects, fusion, composition | `symbi-ir/src/effects.rs`, `symbi-ir/src/gv/fusion.rs`, `symbi-ir/src/composition.rs` |
| Backends and wire format | `symbi-ir/src/backends/` |
| Divergence proof | `symbi-ir/src/proof/` |
| Kernel builders | `symbi-discretize/src/gv/` |
| Bake and registry | `symbi-aot/build.rs`, `symbi-aot/bake/`, `symbi-aot/src/registry.rs` |
| Dispatch, cover, pools, plans | `symbi-exec/src/` |
| Devices | `symbi-xpu/src/` |
| User expressions | `symbi-expr/src/`, `symbi-source-compile/src/`, `symbi-jit/src/` |
