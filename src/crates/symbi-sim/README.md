# symbi-sim

Simulation data and routines shared by the drivers. `FieldStore` and `SimState`
hold the data in structure-of-arrays form. This crate also handles Runge-Kutta
stage bookkeeping, checkpoint reading and writing, domain decomposition across
devices, radial census diagnostics, and passive tracers.

The `KernelSet` and `RegimeSubstrate` traits describe how a simulation uses its
kernels. They're defined here and implemented in higher-level crates, so both the
substrate and time integrators can use the same interface without depending on
each other. The enums that classify a run also live here.

## Dependencies

Uses algebra, geometry, grid, hydro, IO, IR, and the execution abstraction. It
doesn't depend on a concrete kernel set or executor.

## Start here

[state.rs](src/state.rs) shows what a simulation owns. It exposes the state
types through `symbi_sim::state`. [substrate_seam.rs](src/substrate_seam.rs)
defines the kernel interfaces. [driver.rs](src/driver.rs) contains stepping
routines shared by the single-grid and refined drivers.

## Where to find a state operation

| Question | Implementation |
| --- | --- |
| How does a grid become a simulation? | [Builder and initialization](src/state/builder.rs), [partition allocation](src/state/allocation.rs) |
| Which cell does an index refer to? | [Physical coordinates and axes](src/state/geometry.rs), [leaf and covered cells](src/state/ownership.rs) |
| Which boundaries are legal on an axis? | [Boundary types and validation](src/state/boundaries.rs) |
| How do stored fields become a cell state? | [Gas arrays](src/state/gas.rs), [cell reads and writes](src/state/cells.rs), [isothermal sound speed](src/state/isothermal.rs) |
| Where do the staggered fields live? | [Magnetic storage and snapshots](src/state/magnetic.rs) |
| What does an immersed body exchange with the gas? | [Body data and transfers](src/state/bodies.rs), [magnetic slip workspace](src/state/magnetic_slip.rs) |
| What survives between Runge-Kutta stages? | [Stage workspace](src/state/workspace.rs) |
| How are ghost cells prepared for a checkpoint? | [Checkpoint halo](src/state/halo.rs) |
| How are fields measured or displayed? | [Diagnostics](src/state/diagnostics.rs), [display sampling](src/state/sampling.rs) |

## Following a distributed step

The schedule describes which cells cross each tile boundary. The worker uses the exchange plan at the points required by the stage. During a retry, the worker restores the saved fields before advancing the clock.

| Operation | Implementation |
| --- | --- |
| Construct a halo schedule and select the fields to send | [schedule.rs](src/decomp/schedule.rs), [fields.rs](src/decomp/fields.rs) |
| Exchange cell halos and reconcile shared magnetic faces | [exchange.rs](src/decomp/exchange.rs), [faces.rs](src/decomp/faces.rs) |
| Advance tiles in one process | [march.rs](src/decomp/march.rs) |
| Agree on a worker timestep and handle a rejected attempt | [march.rs](src/worker/march.rs), [attempt.rs](src/worker/attempt.rs), [guard.rs](src/worker/guard.rs) |
| Coordinate a stage and exchange its data | [stage.rs](src/worker/stage.rs), [exchange.rs](src/worker/exchange.rs) |
| Combine conservation receipts and census totals | [receipts.rs](src/worker/receipts.rs), [reductions.rs](src/worker/reductions.rs) |
| Transfer discrete tracer ownership or advance continuous positions | [transport.rs](src/tracers/transport.rs), [advection.rs](src/tracers/advection.rs) |
| Migrate tracers between tiles | [migration.rs](src/decomp/migration.rs) |
| Stream a checkpoint and restore it across a new partition | [stream.rs](src/checkpoint/stream.rs), [partitioned_restore.rs](src/checkpoint/partitioned_restore.rs) |

## Notes

When adding a step to either driver, check whether the other needs it too. Shared
routines belong in `driver.rs`.

Checkpoint time and logarithmic output cadence have separate anchors. A restart
resumes the existing cadence instead of starting a new one.
