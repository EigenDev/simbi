# The computation graph

The simplest pair of operators to trace is a copy. At the start of an RK2 step, hold the conserved gas in one set of fields and the dye in another. The corrector needs both values from the same instant.

## Read a kernel from its outputs

Open `symbi-discretize/src/gv/godunov/correction.rs` and find `gas_snapshot`. A field read gives the tracer a typed input. Each `KernelWrite` names a destination and the graph node that supplies its value. For a copy, that node is the input itself.

In `chi.rs`, `dye_snapshot` makes a single connection from `FieldRef::cons_chi()` to `FieldRef::un_chi()`. The first is the live conserved dye. The second is the held dye. A component name alone would leave the time level ambiguous.

| Question | Where to look |
|---|---|
| What value is computed? | The graph rooted at each write |
| Which fields does it touch? | The program's read and write effects |
| Which neighboring cells are needed? | Stencil reach |
| Which cells does it visit? | The launch domain |
| Which allocation supplies each field? | The manifest and the executor's field bindings |

## Can two operators share one loop?

The gas snapshot reads gas and writes held gas. The dye snapshot reads dye and writes held dye. The writes are disjoint, and neither operation consumes the other's output. The compiler can put them side by side. Fusing them also requires matching launch domains.

This distinction matters in practice. The step snapshot covers the allocation, ghosts included. Primitive recovery covers the interior. Both may operate on the same arrays. A loop bounded by the interior would leave stale ghost values in a full snapshot.

In `symbi-aot/build.rs`, follow `emit_fusion_candidates`. The builder traces a pair on a common domain, checks parallel composition, obtains a fusion window and emits a fused candidate. The original kernels remain available for independent dispatch. A candidate is a legal way to do the work. The cost depends on the machine and the layout.

Try the small compiler tests first.

```sh
cargo test --profile sci -p symbi-discretize --test snapshot_fusion --test recovery_fusion
```

The snapshot tests check every port and reject unequal domains. The recovery tests exercise a different case. The gas and dye both read density, and the fused kernel can share that input. The gas recovery also writes a status field. Dropping that output would deprive the driver of the information it needs to handle a failed recovery.

[Previous · From cells to faces](operators.md) | [Next · A step that can fail](steps.md)
