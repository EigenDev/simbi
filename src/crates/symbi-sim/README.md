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

The default `checkpoint` feature enables the HDF5 reader, writer and distributed
restart. An application that owns its I/O can select `default-features = false`.
The substrate uses that configuration. Geometry and cell and face ownership live
in [partition.rs](src/partition.rs) and work in either configuration.

Run `cargo test -p symbi-sim --no-default-features --lib` from `src` to test
the engine without HDF5. Cargo combines features across packages, so a workspace
build also includes the checkpoint support requested by the refinement driver.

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

## How a tile stage runs

For a flat grid, start with the [execution plan](../symbi-march/src/placement/execution.rs).
It checks the active operators and their inputs on **every tile** held by
the process. A run can group the flux calculation across tiles, then the
update, then primitive recovery. The first unsatisfied dependency ends
that group. Each stage checks the freshness of its inputs again.

Both the [in-process driver](src/decomp/stages.rs) and the
[worker](src/worker/placement.rs) bind the same [tile batch](src/tile_schedule/batch.rs).
A completion token tells the stage where to resume on each tile. The
[collective stage](src/collective_stage.rs) exchanges troubled flags
before either side corrects a shared face.

A [worker waiting for a halo](src/worker/overlap.rs) can start faces
whose stencils fit inside the tile. For an eligible magnetic operator,
it can also compute interior edge electric fields. Upwind constrained
transport needs the corresponding wave speeds first. Boundary work
waits for the incoming cells and physical ghost fill. A custom flux hook
keeps the edge calculation after the hook.

On a refined grid, each [level](../symbi-refinement/src/refinement/hierarchy/tiles/layout.rs)
binds its own tile order, devices and exchange schedule. Substeps and
retries reuse those routes and read the fields of the active attempt.

### Checking a scheduling change

Set `SYMBI_TILE_SCHEDULE` before starting the process. The default,
`auto`, takes the longest eligible group. Use `order` for a reference,
then `flux`, `flux+update` or `together` to permit successively more work
across host tiles. A single tile, a one-thread pool or device storage
keeps tile order. Shared polar rings have a separate synchronization
point before the curl.

Read `tile_work` on the flat run diagnostics or worker report. Its
`plan` describes what the run could group. The counters record stages
that actually grouped each operator, including work on rejected attempts.
The worker also counts stages that overlapped face or edge work with
communication. Compare the final fields and accepted times as well as
the counters.

From the Rust workspace, the following tests exercise the placement
rules, local hook order and fine-level exchanges.

```sh
cargo test -p symbi-march --lib placement
cargo test -p symbi --test worker_processes local::
cargo test -p symbi --test decomp_refine_fofc_one_sided
```

## Notes

When adding a step to either driver, check whether the other needs it too. Shared
routines belong in `driver.rs`.

Checkpoint time and logarithmic output cadence have separate anchors. A restart
resumes the existing cadence instead of starting a new one.
