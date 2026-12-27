# Execution plans

Suppose a simulation spends time copying the state at the beginning of each step. The gas and the dye live in separate arrays. A fused loop can dispatch once and walk both sets of arrays together. It still has to move every byte. On a large grid, memory bandwidth can dominate the cost of the extra dispatch.

## Prepare once

A Rust caller can enable the two host candidates with Cargo features. From `src`, run

```sh
cargo test --profile sci -p symbi \
    --features symbi-substrate/recovery-fusion,symbi-substrate/snapshot-fusion \
    --test recovery_plan --test snapshot_plan
```

Enabling a feature makes its kernels available. To select a schedule, prepare the kernel set after allocating and seeding the store. For a dyed, two-component Newtonian ideal gas on a Cartesian plane, the setup looks like this.

```rust,ignore
use std::num::NonZeroUsize;
use symbi_exec::plan::HostPlans;

let mut plans = HostPlans::<2>::default();
let rounds = NonZeroUsize::new(9).unwrap();
let snapshot = kernels.prepare_snapshot(&sim, &mut plans, rounds)?;
let recovery = kernels.prepare_recovery(&sim, &mut plans, rounds)?;
```

The isothermal kernel set supports the snapshot candidate. The recovery candidate uses the adiabatic closure. These methods prepare host kernels. A Python run does not opt into calibration by building the Rust features alone.

The first request for a layout measures both launch orders on scratch outputs. A round counts in favor of fusion only when the slower fused sample beats the faster separate sample. A strict majority selects fusion. Ties keep the separate operators.

## What can be reused?

A cache entry identifies the candidate, scalar type, allocation and launch bounds, caller's thread-pool context and blocking policy. Two stores of equal shape with different lower corners can require different entries. A new field address alone is fine. Dispatch binds the live fields and the gas parameters every time.

Share a `HostPlans` within a process when preparing several stores. Prepare each tile and each level on its own domain. A change in the active launch layout selects the separate operators until you prepare that context. Dropping the cache keeps the decisions already attached to kernel sets.

When the worker scheduler can run recovery across tiles concurrently, also call

```rust,ignore
let tile_recovery = kernels.prepare_tile_recovery(&sim, &mut plans, rounds)?;
```

The ordered stage and a concurrent tile task can see different blocking policies in the same process. A worker can use both on a single step. The tile preparation enters the task context to measure that schedule. The initial recovery keeps its own decision.

## Measure the entire march

Start by comparing the fields after an identical number of stages. Then count launches to make sure the candidate ran. Finally time the march at a common physical endpoint. Include initialization if the intended workload consists of many short runs. Report calibration separately when timing a long run.

The worker test runs six unequal tiles on two local processes. Both the tile order and the concurrent schedule must reproduce the local reference. The test also checks the dispatch savings when the candidates are available.

```sh
cargo test --profile sci -p symbi \
    --features symbi-substrate/recovery-fusion,symbi-substrate/snapshot-fusion \
    --test worker_processes planned_dye -- --nocapture
```

A host decision applies to the host layout where it was measured. For a device, measure after its producers have completed and include synchronization. Keep the device identity, allocation type, compiler and precision with the measurements.

[Previous · A step that can fail](steps.md) | [Next · Checking an extension](verification.md)
