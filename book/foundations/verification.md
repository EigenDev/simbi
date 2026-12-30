# Verification

A simulation code fails in a particular way: it produces a plausible answer. A wrong sign in a
geometric source, a velocity read in the wrong basis, or a stale ghost cell all give a flow that
looks like a flow. The testing in SIMBI is organized around that failure. Every test is asked
what wrong-but-plausible behavior it would catch, and a test that cannot answer is rewritten or
removed.

This chapter describes the methods. The commands to run the suites are in
[Coming back to SIMBI](returning.md#rebuilding-from-nothing).

## The layers

| Layer | Where | What it establishes |
|---|---|---|
| Unit tests | `#[cfg(test)]` modules beside the code | an algorithm on inputs chosen to discriminate |
| Compile-fail doctests | `///` comments with `compile_fail` | a misuse stays a compile error |
| Kernel and law tests | `symbi-discretize/tests`, `symbi-aot/tests`, `symbi-ir/tests` | a traced kernel computes its formula; a compiler pass preserves the graph's meaning |
| Integration tests | `symbi/tests` (about 480 files) | a configuration evolves correctly through a real driver |
| Python tests | `simbi/**/tests` (about 320 files) | configuration, reader, and visualization; with `-m simulation`, real runs through the extension |

Two pytest settings shape the Python suite. `filterwarnings = ["error"]` makes every warning a
failure. The `simulation` marker is excluded by default, so `pytest -m simulation` has to be asked
for, and it refuses to run against an extension that does not match the committed tree.

## Rules for a test

### A test needs a known answer

Prefer an answer that can be computed on paper: an exact solution, a conserved total, a
symmetry, an identity. The [cooling boxes](../symbi/laws.md) are an example. Two laws with the same
initial rate give different pressures after one cooling time, $e^{-1}$ against $1/2$, so a test
of the initial rate alone would miss a switch between them. Choose inputs that separate the
correct behavior from its likely mistakes. Two cells with different pressures catch code that
always reads the first cell. A translating flow catches a source that cools kinetic energy along
with thermal energy.

### A gate asserts its own premise

A test that silently stops exercising its target passes forever. If a test is about first-order
flux correction, it asserts that correction fired. If it compares a fused kernel with the
separate ones, it asserts that the fused kernel ran. If it checks a refined level, it asserts
that the refined region changed. The failure message says the setup no longer tests anything.

### A test is never softened

When a test fails, one of three things is true, and the response depends on which.

1. **The code is wrong.** Fix the code. The test does not move.
2. **The premise stopped holding**, for example because an improved scheme no longer triggers the
   fallback the test exercised. Sharpen the setup until it exerts the original pressure.
3. **The tolerance was never justified.** Only then may it change, and the test records the new
   measurement and the numerical or physical argument for the new bound.

Loosening a tolerance because the code drifted, shrinking a grid or an end time until a failure
has no time to develop, weakening `<` to `<=`, dropping a parameter case, or marking a test
ignored are all forbidden. Each leaves the appearance of coverage without its substance.

### A bug fix starts with a failing test

Reproduce the defect in a test, observe it fail, fix the code, observe it pass. When a
failing-before run is impractical, demonstrate the test's power with a targeted mutation instead:
reintroduce the defect on purpose and show that the test fails.

## Mutation testing

A test suite earns trust by failing when the code is wrong. For a change that matters, deliberately
break the implementation in the specific ways the change protects against and run the tests.
Each mutant should be killed (cause a failure). A mutant that survives marks a gap. A mutation
table records each mutant, what it changed, and how many tests failed. Mutants are applied to a
copy of the file and reverted by restoring that copy. Restoring a file can leave its old
modification time, and cargo then reuses the mutant build, so a restored file is touched and the
rebuild is checked for a `Compiling` line.

## Parity across drivers and backends

The same problem can run on one grid, on tiles in one process, on CPU worker processes, across
GPUs, and on a refinement hierarchy. The drivers share the stage table and the step transaction, so
for a configuration they all support, they should agree **bitwise**. The decomposition tests
(`decomp_*_equivalence.rs`), the worker process tests, and `cross_driver_matrix.rs` compare complete
fields with exact equality. Exact equality is the right standard when the arithmetic is the same.
A percentage tolerance between drivers once hid a real bug, so a tolerance there needs an argument
for why the arithmetic differs.

The CPU evaluation of a kernel is the reference for the GPU. Both come from one graph, so a
difference points to code generation, floating-point contraction, or memory handling, not to the
physics. Fused multiply-add contraction is a known source of bit differences on HIP. A bitwise
claim across CPU and GPU holds only with contraction controlled.

Parity establishes agreement and nothing more. Two drivers can agree on a wrong answer. Every
capability also keeps an independent check against a known solution.

## Unchanged generated code

A change that should not alter any kernel (a refactor, a file split, a new builder that delegates
to an old one) can be checked before any numerical test runs. The build writes a neutral IR file,
`*.ir.json`, for every kernel. Hash all of them before and after. Identical hashes mean identical
kernels. Compare the IR rather than the generated Rust text, since the text can vary between bakes
of the same source.

## Coverage of dispatch

Every kernel a configuration can request must have been baked. `symbi/tests/dispatch_kernel_coverage.rs`
walks the dispatch table and fails on any configuration whose kernel is missing, so a missing
kernel shows up in CI instead of as a panic in someone's run.

## Comparing runs

- Compare at a **matched physical time**, and assert that each run reached it. A step limit is a
  safety budget. A run that stopped at its budget has not reached the comparison time, and
  stopping at the budget says nothing by itself about a collapsing timestep.
- Keep **sampled** values (what a checkpoint holds at its cadence) separate from **every-stage**
  guarantees (what an assertion checked on every stage).
- Keep **accepted-attempt** diagnostics separate from **rejection history**. Cells frozen in a
  rejected attempt belong to the retry count, not to the accepted stage.
- Check finiteness before computing a minimum or maximum. A NaN makes every comparison false and
  can let a bound check pass.

## What a result claims

A verification report states the exact revision, feature set, commands, test counts, and hardware.
It distinguishes, in increasing strength:

1. reading the source;
2. a type check against stub libraries (for example HIP without a GPU);
3. a CPU stand-in for a device path;
4. real compilation for the device;
5. execution on the hardware.

A capability verified on a previous revision is a regression risk on the current one, not a
result. Zero selected tests, skipped hardware tests, and a stale installed extension are not
verification of anything.
