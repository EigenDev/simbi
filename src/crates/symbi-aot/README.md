# symbi-aot

The kernel library generated ahead of time. During the build, `build.rs` traces
and lowers each kernel in the kernel matrix. It emits a Rust function, a launch
manifest and a serialized, backend-neutral graph from the same prepared kernel.
The graph can be rendered as CUDA or HIP code at runtime without tracing the
physics again.

## Choosing a lookup

- Use `kernel_exists(name)` for a name check.
- Use `cpu_kernel_by_name::<S>(name)` to run the generated function on slices.
  `NamedKernel` also binds fields and scalars by name.
- Use `manifest_by_name(name)` for ordered fields, their write roles, scalar
  types and output support. The manifest is decoded once per registration.
- Use `ir_by_name(name)` for device rendering and `IR_BLOBS` for graph audits.

All lookups share one name index. The function and manifest tables link
independently of the graphs. The combined `kernel_by_name::<S>(name)` remains
available for callers that need both the CPU function and its IR.

## Dependencies

At build time, this sits above `symbi-discretize`. At runtime, it sits just above
the IR.

## Start here

[build.rs](build.rs) calls the kernel families in `bake/`. For a
Godunov stage, start with [the regime table](bake/godunov.rs). Each
row pairs a registry prefix with a regime specification and its stress
law. The specification determines whether to update energy.

[The hydro registrations](bake/hydro_kernels.rs) choose the source
families to compile. The bake and the runtime use the same
[`FusedSourceKind`](../symbi-source-compile/src/simulation_laws.rs)
for the name and rate programs. Each admission produces both the fused
stage and the separate additive kernel.

## Notes

Generating the full library takes a few minutes. Use `cargo check -p symbi-hydro`
and targeted kernel runs for quicker feedback while working on the physics.
