# symbi-hydro

The fluid physics: equations of state, primitive and conservative states,
Riemann solvers, source terms, and checks for physically admissible states.
Regimes include Newtonian, isothermal, relativistic, and magnetized fluids.

The physics is generic over `S: Scalar`. With `S = f64`, you can evaluate it
numerically and call it directly from a test. With `S = Gv`, the same operations
record a computation graph that becomes a kernel. This lets the CPU, CUDA, and
HIP implementations share the equations.

## Dependencies

The library depends on algebra, carriers and geometry. Tests also use
`symbi-ir` to check traced expressions. Checkpoint I/O, kernel generation
for the full solver and the Python extension build separately.

## Testing a local change

Test a formula directly with `f64` as described in
[Writing physics](WRITING_PHYSICS.md). From `src/`, choose the command
that matches the change.

| Scope | Command |
|---|---|
| Equation of state unit tests | `cargo test --locked -p symbi-hydro --lib eos::tests::` |
| All hydro tests, including integration tests and examples in the docs | `cargo test --locked -p symbi-hydro` |

Replace `eos::tests::` with the relevant module path for another law.
Check the names in the output since Cargo accepts a filter that selects
zero tests. When a change affects a solver, also run its simulation checks.

## Start here

`state.rs` and `regime.rs` define fluid states and regimes. `riemann/` has the
solvers, `eos.rs` has the closures, and `source_term.rs` defines source terms.

`state_law.rs` is a small example of the generic style. It converts primitives
to conserved variables across regimes and backgrounds. The sponge source uses it
to share one configuration format across Newtonian, relativistic, and curved
spacetime calculations.

## Notes

An ordinary `if` can't branch on a traced value because that value isn't known
when the graph is recorded. Use `S::branch`, `S::select`, or a `GvMask`.

The kernels receive the equation of state as a value. If another part of the code
fixes it through a type parameter, the two choices can disagree and corrupt the
initial conditions. When changing EOS selection, check `substrate_param()` and
`gamma()` too.

Stored velocity is physical in Newtonian regimes. The Valencia formulation's
contravariant `v^i` is for general relativity only.
