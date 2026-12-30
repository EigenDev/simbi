# Why a graph

SIMBI's backend is built on graphs at two scales. Inside a kernel, the physics becomes a directed
acyclic graph of arithmetic. Between kernels, the stage is a graph of operators connected by the
data they exchange. Everything that makes the code portable, checkable, and (eventually) self-fusing
follows from treating both as mathematical objects instead of as text.

I chose graphs because they are mathematically interesting, and because the mathematics pays.
Once the physics is a graph, questions that a code usually answers by convention ("how many ghost
cells does this kernel need?", "can these two kernels run in one launch?", "is the divergence of
this field really zero?") become questions about the graph, and a program can answer them. The
ambition of SIMBI, to write the physics once and run it anywhere, rests on that.

This chapter explains what the two graphs are, what the mathematics behind them gives, and what it
costs. [The compiler](compiler.md) and [How a step runs](stepping.md) describe the machinery in
detail.

## The expression graph

### Generic code is a term

The physics in `symbi-hydro` is written over a scalar type `S` that supports a fixed set of
operations: arithmetic, comparisons that return masks, `select`, `sqrt`, bounded iteration, and a few
more (`symbi-carrier`). A function such as the ideal-gas pressure,

$$p = (\gamma - 1)\left(E - \frac{|\mathbf m|^2}{2\rho}\right),$$

written generically, is a *term* over those operations. It says what to compute and nothing about
what a number is.

A type that implements the operations is an *interpretation* of the term. In algebraic language,
the operations define a signature, the generic code is an element of the free algebra over that
signature, and each carrier is an algebra into which the term is evaluated:

| Carrier | Interpretation of $a + b$ | The term becomes |
|---|---|---|
| `f64`, `f32` | floating-point addition | a number |
| `Dual<S>` | $(a + b,\ a' + b')$ | a number and its derivative |
| `Gv` | a new node `Add(a, b)` | a graph |

Evaluating at `Gv` is special: it produces the term itself, as data. Every other interpretation can
then be applied to that data later, on a different machine, in a different language. That is the
step that makes the code portable. The physics is traced once, and the graph it leaves is rendered
into Rust for the CPU, into C for CUDA and HIP, and into Cranelift instructions for the JIT. All of
them are evaluations of one term, so they compute the same thing up to the rounding rules of each
target.

```mermaid
flowchart TB
    T["generic physics, written over S: Scalar"]
    T -->|"S = f64, f32"| N["a number"]
    T -->|"S = Dual"| D["a value and its derivative"]
    T -->|"S = Gv"| G[("the graph")]
    G --> R["CPU Rust<br/>built in"]
    G --> C["CUDA C<br/>at run time"]
    G --> H["HIP C<br/>at run time"]
    G --> J["Cranelift<br/>at run time"]
    G --> A["analyses<br/>reach, effects,<br/>pressure, proof"]
```

*One term, several interpretations. Only the `Gv` interpretation keeps the term as data, and every
backend and analysis is a further interpretation of that data.*

The restrictions on `Scalar` exist to keep this true. A Rust `if` on a value would take one branch
at trace time and bake that choice into the graph, so the trait has no ordering: comparisons
produce masks, and branches are `select` (both arms recorded) or `cond` (a real branch recorded in
the graph). A Rust loop would unroll to whatever count the trace happened to see, so loops are
`iterate` with a fixed bound and a convergence mask. Generic code that compiles against `Scalar`
therefore means the same thing under every carrier.

### Sharing is structural

Tracing the pressure produces a list of nodes, each an operation on earlier nodes:

```text
n1  = Param(gamma)       n10 = Mul(n7, n7)
n2  = Const(1)           n11 = Mul(n8, n8)
n3  = Sub(n1, n2)        n12 = Mul(n9, n9)
n4  = Field(rho)         n13 = Add(n10, n11)
n5  = Field(E)           n14 = Add(n13, n12)   |m|^2
n6  = Const(0.5)         n15 = Div(n14, n4)    |m|^2 / rho
n7  = Field(m_x)         n16 = Mul(n6, n15)    kinetic
n8  = Field(m_y)         n17 = Sub(n5, n16)    internal
n9  = Field(m_z)         p   = Mul(n3, n17)
```

Each node names an operation and its operands. Nothing is a string; every node is typed, and every
operand is a reference to another node.

```mermaid
flowchart TB
    g(["gamma"])
    one(["1"])
    E(["E"])
    half(["0.5"])
    mx(["m_x"]):::shared
    rho(["rho"]):::shared
    mx --> sq["mul: m_x m_x"]
    sq --> q["div: m_x^2 / rho"]
    rho --> q
    half --> k["mul: kinetic"]
    q --> k
    E --> e["sub: internal"]
    k --> e
    g --> gm["sub: gamma - 1"]
    one --> gm
    gm --> p{{"p"}}
    e --> p
    mx --> vx{{"v_x = m_x / rho"}}
    rho --> vx
    classDef shared stroke-width:3px
```

*The same graph in one dimension, with the velocity $v_x$ that the flux needs beside the pressure.
The inputs `rho` and `m_x` (heavy outline) are single nodes with several consumers. Hash-consing guarantees the same of any repeated
subexpression: had both outputs computed $m_x^2/\rho$, the `div` node would appear once.*

Nodes are **hash-consed** (`symbi-ir/src/graph.rs`). Before a node is created, the graph looks up
its operation and operands in a structural cache, and returns the existing node if there is one. Two
structurally equal expressions are therefore the same node. In the language of term rewriting, the
graph is the quotient of the expression tree by syntactic equality, built incrementally. When the
flux needs $|\mathbf m|^2/\rho$ again for the kinetic energy and the velocity needs $\mathbf m/\rho$,
the shared parts exist once. Common subexpression elimination is a property of construction, and the
later CSE pass on scalar code only has to find what the tensor form hid.

### Analyses are interpretations too

The same idea, evaluating the graph into something other than numbers, gives the analyses that
replace hand-maintained facts. Each is a walk over the graph that propagates a value from a
lattice, which is abstract interpretation in the sense of Cousot & Cousot (1977).

**Reach.** A field read at offset $(\delta_1, \ldots, \delta_D)$ from the cell contributes that offset;
an operation takes the union of its operands' offsets. The result, per field and per axis, is the
stencil reach of the kernel (`stencil_reach` in `symbi-ir/src/passes/stencil_reach.rs`). The ghost
width of a tile, the overlap of a cache block, and the width of a halo exchange are read from it.
A law test checks every baked kernel against its allocated halo. Changing the reconstruction from
PLM to PPM changes the reach, and the exchange widens with no other edit.

**Effects.** The read and write sets of a kernel, each read tagged with its footprint (`Point`,
`Bounded(reach)`, or `Unbounded`), form a lattice with `Unbounded` as the safe top. They decide
whether two kernels can share a launch.

**Register pressure.** The maximum number of values alive at once along the scalarized program is
an upper bound on registers, and tests can assert it for kernels where spills matter.

**Cost.** Lazy selects weigh the exclusive work of each arm (transcendentals and divisions
dominate) and turn an expensive select into a real branch.

**Derivatives.** Evaluating the metric at `Dual` gives $\partial_i g_{ab}$ exactly, from the same code
that gives $g_{ab}$. The geometric source of GR hydrodynamics is built this way; an axis the metric
does not depend on gets an identically zero derivative, so the conjugate momentum is conserved
exactly, not to truncation error.

None of these numbers is written down by a person. Each is derived from the physics as written, so
it cannot drift away from it.

### Proof

The strongest use of the graph is proof. Constrained transport rests on the identity
$\nabla\cdot(\nabla\times\mathbf E) = 0$. In discrete form, the curl is a signed sum of edge values onto
faces, and the divergence a signed sum of face values onto cells. The mesh is a cell complex, the
two sums are its incidence matrices, and the identity is the statement $\partial \circ \partial = 0$
for that complex: every edge enters the boundary of a cell twice, with opposite orientations.

![A square cell with an electric field at each corner and a magnetic flux on each face. Each corner
carries a plus sign on one adjacent face and a minus sign on the other.](figures/ct-cell.svg)

*In two dimensions the edges of the complex are the cell corners, where $E_z$ lives. Each corner
field updates the two faces it touches, and those faces enter the cell's divergence with opposite
signs, so every corner cancels. The derivation is the same in 3D, one edge at a time.*

`symbi-ir/src/proof/` checks this on the actual kernel. The curl kernel's graph is linear in the
edge reads, with coefficients that are polynomials in the scalar parameters ($\Delta t$, inverse
widths). The checker extracts it as a linear form, a map from each read $(\text{field}, \text{offset})$ to
its polynomial coefficient, applies the divergence stencil symbolically by shifting offsets, and
checks that the result is the zero polynomial. A test that samples random fields could miss a
cancellation that holds only approximately; this one cannot. The tests `symbi-discretize/tests/rmhd_ct_curl*_divb_symbolic.rs` run the checker on the curl of
every chart (Cartesian in 2D and 3D, spherical, both cylindrical planes, and the curved-spacetime
forms with the lapse and face weights), and each has a companion test that injects a defect (a
broken telescoping, a residual term, a wrong lapse offset, a missing weight) and confirms the
checker rejects it.

A text-generating code generator cannot do this: the string `"a - b"` carries no algebra. The
graph does.

### Portability as data

The prepared graph is serialized to `{name}.ir.json` at build time. Expressions are stored as
post-order arrays with integer references, and floating-point constants as bit patterns, so the
file is exact and its nesting depth is constant. At run time a GPU process reads the graph, renders
it for its vendor and precision, compiles it, and caches the module. One file serves CUDA and HIP,
single and double precision. A new backend is a new renderer over the same graph; nothing in the
physics changes.

## The operator graph

### A stage is a partial order

A Runge-Kutta stage is fourteen operators: snapshot, wave speeds, flux, edge field, update,
curl, sources, recovery, correction, ghost fill, and others. Each declares the version of each field
set it reads and the version it replaces (`symbi-march/src/stage/graph.rs`). From the declarations,
three kinds of edge arise between operators $A$ and $B$:

| Dependence | Condition | Meaning |
|---|---|---|
| read after write | $B$ reads the version $A$ produces | $A$ before $B$ |
| write after read | $B$ replaces a version $A$ reads | $A$ before $B$ |
| write after write | $A$ and $B$ replace the same version | forbidden |

The edges define a partial order on the operators. A valid stage is a *linear extension* of that
order: a sequence that respects every edge. `STAGE_PIPELINE` is computed, at compile time, by a
`const fn` topological sort over a bitmask adjacency, with ties between independent operators
broken by phase kind so that the result is unique and independent of the order the declarations
are written in. The same `const` evaluation asserts that there are no cycles, that every version
has one producer, and that the stage opens only from the fields a stage may assume. An illegal
pipeline does not compile.

```mermaid
flowchart TB
    snap["snapshot_stage"]
    ws["wave_speeds"]
    flux["flux"]
    ef["efield"]
    god["godunov_stage"]
    semf["stage_emf"]
    aemf["axis_emf"]
    curl["stage_curl"]
    src["source_apply"]
    body["body_source"]
    c2p["c2p"]
    fofc["fofc"]
    chi["chi_update"]
    ghost["ghost_fill"]
    ws -->|wave speeds| flux
    flux -->|fluxes| ef
    flux -->|fluxes| god
    snap -.->|"cons: copied before overwritten"| god
    ef -->|edge field| semf
    god -->|cons| semf
    semf -->|edge field| aemf
    aemf -->|edge field| curl
    curl -->|cons| src
    src -->|cons| body
    body -->|cons| c2p
    c2p -->|prims, status| fofc
    fofc -->|cons, prims, fluxes| chi
    chi -->|prims| ghost
```

*The Hasse diagram of the stage, computed from the declarations in `symbi-march/src/stage.rs`
(plain pipeline). The declarations imply 32 dependent pairs of operators; these 14 edges imply all
the others. Solid edges carry data (read after write). The dashed edge is write after read: the
update overwrites the conserved state only after the snapshot has copied it. `snapshot_stage` has no
path to or from `wave_speeds`, `flux`, or `efield`, so it is independent of all three.*

### Splitting and fusing are graph questions

The partial order answers the two scheduling questions a multi-tile, multi-device code faces.

**Where must a stage stop?** Some operators need every tile to act together: the vote on troubled
cells, the reconciliation of an axis ring, a batched launch across tiles. Cutting the linear
extension at those points gives the stage spans. Because the spans are segments of one order, any
sequence of spans replays exactly the phases of the whole stage. A test checks that for all 128
combinations of gates on both pipelines.

**What may share a launch?** Two operators with no path between them in the partial order are
*independent*: they form an antichain. Independent kernels over the same domain can be merged into
one launch without changing any result. That is the rule `try_fuse` implements (equal launch
grades, no write conflict, and a shared field read only at the cell center), and `fusion_windows`
lists the adjacent independent pairs of a composition.

```mermaid
flowchart LR
    subgraph IND["independent: one launch, same results"]
        direction TB
        a["kernel A<br/>reads U, writes X"]
        b["kernel B<br/>reads U, writes Y"]
    end
    subgraph DEP["producer and consumer: fusion recomputes a halo"]
        direction TB
        f["flux<br/>reach r_p"] -->|"faces read with reach r_c"| u["update"]
    end
```

*Left: no path between A and B, so they can be merged as they are. Right: an edge, so a fused kernel
must recompute the producer over the consumer's footprint, with reach $r_p + r_c$.*

## Where the graph leads

Fusing operators connected by an edge, a producer into its consumer, is the harder and more valuable
case. A GPU spends much of a stage moving intermediate fields through global memory; keeping the
flux in registers between its computation and the update would remove a full write and read of every
face.

The graph says exactly what that costs. If a producer has reach $r_p$ and its consumer reads the
producer's output with reach $r_c$, a fused kernel must evaluate the producer on the consumer's
footprint: reaches compose by addition, the fused kernel has reach $r_p + r_c$, and a tile of $n$
cells per axis recomputes the producer on $n + 2r_c$ cells instead of $n$. In 3D the redundant work
is a fraction

$$\frac{(n + 2r_c)^3 - n^3}{n^3} \approx \frac{6r_c}{n}$$

of the producer's cost, traded against the memory traffic it saves. Choosing which edges to fuse is
then a partition of the operator graph into convex subgraphs, one per kernel, minimizing modeled
traffic plus recomputation, subject to register pressure and the reach each tile can afford. Every
quantity in that problem, reach, effects, pressure, and cost, is already an analysis of the graph.
The physics would not change; a planner would read both graphs and produce a schedule. This is
future work. The present code fuses independent kernels only, behind build features, and keeps a
fused kernel only when timing shows it is faster.

## Is the restriction a mistake?

Bounded loops and selects that evaluate both arms look like limits imposed by the graph. They are
the execution model of the hardware SIMBI targets, written down.

A GPU runs a warp of 32 or 64 threads in lockstep. When the threads of a warp disagree at a branch,
the warp executes both sides with the disagreeing lanes masked off, and a loop runs until its
slowest lane finishes. `select` states the first fact and a bounded `iterate` the second. Neither
costs more than the divergent branch or loop it replaces. Two details keep the cost lower still:

- The generated CPU and CUDA code emits a real `break` (`symbi-ir/src/backends/cpu.rs`,
  `symbi-ir/src/backends/cuda/statement.rs`), so a converged cell stops iterating; the bound is a
  ceiling, and the freeze rule keeps converged values fixed where lanes run on.
- An expensive select becomes a real branch, automatically through lazy selects or explicitly
  through `cond`. On the CPU, the mask form is what lets the compiler vectorize; the one place it
  measured slower (the HLLC star fan, 2.6 times) keeps its branch.

The bound on a primitive recovery is also a physical statement. A recovery that has not converged
in its bound has failed, and the failure has to be handled (by flux correction, a retry, or a halt)
whatever the loop structure. Requiring the arm a select discards to stay finite is a cost in care,
and it is also why the solvers have no silent sources of NaN.

The real boundary is elsewhere. The expression graph covers pointwise and fixed-stencil physics:
reconstruction, Riemann solvers, recovery, sources, edge fields. Work whose structure depends on
the whole grid or on the data, such as implicit solves, tree or FFT gravity, regridding, sorting, or
particles, does not fit inside a traced cell kernel. It belongs one level up, as an operator in the
stage graph with its own host logic or library kernels. An implicit radiation solver, for example,
would trace its matrix-free Jacobian products as kernels, and its Krylov iteration would be an
operator. Finite-volume gas dynamics is almost entirely the first kind of work, which is why the
design fits.

Systems built on the same idea make the same split: JAX (`lax.cond`, `lax.scan`, and
`lax.while_loop` outside differentiation), Halide, Devito, and the UFL language of Firedrake and
FEniCS all keep symbolic per-point mathematics and place global control flow outside it.

## What it costs

The graph is not free, and the costs shape the code.

- **Both arms of a select are evaluated.** A discarded arm must stay finite, so solvers guard every
  denominator that could vanish on the branch not taken. Expensive arms use `cond` instead.
- **Every loop is bounded.** A Newton iteration has a maximum count, and the traced kernel runs that
  many steps with converged lanes frozen. Host and device agree, but the device pays for the bound
  when it diverges.
- **The trait is strict.** Code that needs data-dependent control flow beyond `select`, `cond`,
  and `iterate` cannot be written against `Scalar` and has to live outside the traced physics.
- **Build time and size.** Tracing and baking thousands of kernel variants takes minutes, and the
  embedded IR adds about 200 MB to the extension. The build tolerates both in exchange for kernels
  that exist for every supported combination, checked at build time.
- **The graph is only as good as its declarations.** The operator graph is derived from what each
  operator says it reads and writes. A debug-build audit checks every read in a stage against the
  writes before it, so an undeclared dependency fails loudly rather than silently reading stale
  data.

## Further reading

- P. Cousot and R. Cousot, "Abstract interpretation: a unified lattice model for static analysis of
  programs," *POPL* (1977): analyses as evaluations into lattices.
- E. Goto, "Monocopy and associative algorithms in extended Lisp," University of Tokyo technical
  report (1974); J.-C. Filliâtre and S. Conchon, "Type-safe modular hash-consing," *ML Workshop*
  (2006): structural sharing by construction.
- A. N. Hirani, *Discrete Exterior Calculus*, PhD thesis, Caltech (2003): the cell complex behind
  $\partial \circ \partial = 0$ and constrained transport.
- C. R. Evans and J. F. Hawley, *ApJ* 332, 659 (1988): constrained transport.
- J. Ragan-Kelley et al., "Halide," *PLDI* (2013): separating an algorithm from its schedule, the
  model for the fusion planner.
