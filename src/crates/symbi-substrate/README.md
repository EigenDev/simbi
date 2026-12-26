# symbi-substrate

Kernel sets for each fluid regime. This connects simulation state to the kernels,
provides their buffers and parameters, and arranges the calls.

`SimSubstrate` is the main interface. The isothermal, adiabatic, relativistic,
and magnetized regimes have their own kernel sets. They share routines for CFL
reduction, ghost filling, and runtime sources.

## Dependencies

Uses `symbi-sim` for `FieldStore` and `symbi-exec` to launch kernels. The
top-level `symbi` crate drives it. Time integration and refinement are handled
by the crates above it.

## Start here

`regimes/regime_substrate.rs` maps regimes to kernel sets.
`regimes/substrate.rs` contains the concrete implementations.

## Following a kernel launch

The dispatch functions bind the recorded inputs and outputs. For magnetic updates, start with the constrained transport operation that produces the field of interest.

| Operation | Implementation |
| --- | --- |
| Choose a wave or acceleration limit | [cfl.rs](src/regimes/substrate_kernels/dispatch/cfl.rs) |
| Select a face flux and bind the gas update | [flux.rs](src/regimes/substrate_kernels/dispatch/flux.rs), [godunov.rs](src/regimes/substrate_kernels/dispatch/godunov.rs) |
| Build and combine edge electric fields | [edges.rs](src/regimes/mhd_substrate/edges.rs), [predictor.rs](src/regimes/mhd_substrate/predictor.rs) |
| Advance face fields and reconstruct the cell field | [curl.rs](src/regimes/mhd_substrate/curl.rs) |
| Rebuild a corrected stage from its snapshots | [snapshot.rs](src/regimes/mhd_substrate/snapshot.rs), [correction.rs](src/regimes/mhd_substrate/correction.rs) |
| Apply the magnetic slip operator and solve the coupled system | [slip_operator.rs](src/regimes/mhd_substrate/slip_operator.rs), [slip_solve.rs](src/regimes/mhd_substrate/slip_solve.rs) |

## Notes

Pointwise sources run inside the Godunov kernel. Tests check that this gives
bit-exact results against running them separately. When adding a source, check
whether it belongs in that kernel or needs a separate pass.
