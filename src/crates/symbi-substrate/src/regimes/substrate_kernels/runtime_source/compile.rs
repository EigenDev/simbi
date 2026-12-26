// =============================================================================
// compile.rs
//
// compile a fused stage for CPU execution.
//
// usage:
//   cargo check -p symbi-substrate
// =============================================================================

use super::{
    AdmittedSources, ExecPolicy, FieldBind, FieldStore, FusedCpuKernel, Geometry, MemoryStorage,
    OrderedNumeric, RuntimeSource, Scalar, ScalarBind, ScalarRef, alloc_layout,
    dispatch_runtime_ir, exec_layout, geom_scalar, kernel_geom, motion_scalar, policy_for,
    resolve_path,
};

/// build the fused godunov+source host kernel from a runtime user source: trace the combined
/// `GvKernel` (the `GodunovStage` trace, fed the loaded `SourceProgram`s)
/// and Cranelift-JIT it. `None` when a node falls outside the JIT subset -> the caller runs the
/// two-pass. `geo` must match the AOT godunov the two-pass uses, so the fused and two-pass results
/// stay bit-equivalent.
pub(super) fn build_fused_cpu_kernel<const D: usize>(
    coords: symbi_discretize::Coords,
    spacing: &[symbi_discretize::Spacing],
    axes: &[usize],
    ncomp: usize,
    has_energy: bool,
    geo: symbi_discretize::gv::GeoSource,
    built: &AdmittedSources,
    n_bodies: usize,
) -> Option<FusedCpuKernel> {
    let program = symbi_discretize::gv::GodunovStage {
        coords,
        spacetime: symbi_discretize::Spacetime::Minkowski,
        spacing,
        axes,
        ndim: D as u8,
        ncomp,
        has_energy,
        source: geo,
        mag_from_bcell: false,
        n_bodies,
        weighted_geo_source: false,
    }.trace(built);
    // an out-of-JIT-subset node -> `None` -> the caller runs the two-pass (the safe fallback). not
    // an error: the gate is "compile when possible, else interpret", never miscompile.
    let kernel = symbi_jit::compile_gv_kernel(&program, D).ok()?;
    // reads and writes are born-typed FieldBind; an open bind reaching this path is a
    // wiring bug (these kernels are closed-vocabulary), so demand `Ref` loudly.
    let bind_ref = |b: &FieldBind| match b {
        FieldBind::Ref(f) => *f,
        other => {
            panic!(
                "fused runtime source: manifest path '{}' is not a known FieldRef",
                other.name()
            )
        }
    };
    Some(FusedCpuKernel {
        kernel,
        in_refs: program
            .kernel()
            .field_inputs()
            .iter()
            .map(|(_, rt)| bind_ref(rt))
            .collect(),
        out_refs: program
            .writes()
            .iter()
            .map(|write| bind_ref(&write.destination))
            .collect(),
        // the producer's GvKernel scalar names (raw strings) are classified to typed binds once at
        // build (off the per-stage host resolve).
        scalar_params: program
            .kernel()
            .scalar_params()
            .iter()
            .map(|s| ScalarBind::from_name(s.as_str()))
            .collect(),
    })
}

fn build_source_only_cpu_kernel<const D: usize>(
    coords: symbi_discretize::Coords,
    spacing: &[symbi_discretize::Spacing],
    axes: &[usize],
    ncomp: usize,
    has_energy: bool,
    built: &AdmittedSources,
) -> Option<FusedCpuKernel> {
    let program = symbi_discretize::gv::source_apply_gv(
        coords, spacing, axes, D as u8, ncomp, has_energy, built,
    );
    let kernel = symbi_jit::compile_gv_kernel(&program, D).ok()?;
    let bind_ref = |b: &FieldBind| match b {
        FieldBind::Ref(f) => *f,
        other => {
            panic!(
                "compiled runtime source: manifest path '{}' is not a known FieldRef",
                other.name()
            )
        }
    };
    Some(FusedCpuKernel {
        kernel,
        in_refs: program
            .kernel()
            .field_inputs()
            .iter()
            .map(|(_, rt)| bind_ref(rt))
            .collect(),
        out_refs: program
            .writes()
            .iter()
            .map(|write| bind_ref(&write.destination))
            .collect(),
        scalar_params: program
            .kernel()
            .scalar_params()
            .iter()
            .map(|s| ScalarBind::from_name(s.as_str()))
            .collect(),
    })
}

/// the gate for the compiled standalone source pass: host memory and `Sc == f64` and the
/// source-only kernel compiled. `None` -> the per-cell evaluation path (the fallback).
pub(crate) fn source_only_cpu_kernel<'a, const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    rs: &'a RuntimeSource,
) -> Option<&'a FusedCpuKernel>
where
    Sc: Scalar + OrderedNumeric,
    Mem: MemoryStorage,
{
    if Mem::IS_DEVICE_ACCESSIBLE {
        return None;
    }
    if std::any::TypeId::of::<Sc>() != std::any::TypeId::of::<f64>() {
        return None;
    }
    let (coords, spacing, axes) = sim_gv_geom(sim);
    rs.source_cpu
        .get_or_init(|| {
            symbi_sim::driver::prof("jit_build", || {
                build_source_only_cpu_kernel::<D>(
                    coords,
                    &spacing,
                    &axes,
                    DOF,
                    rs.has_energy,
                    rs.sources(),
                )
            })
        })
        .as_ref()
}

/// dispatch the compiled standalone source pass: `cons += weight * S(u_stage)` as one native
/// kernel over the interior, with the same cover tiling every other kernel gets. scalar
/// resolution mirrors the fused dispatcher minus the godunov/body binds: the kernel's `dt`
/// scalar carries the SSP `weight` (exactly what the aot `source_apply` twin receives).
pub(super) fn dispatch_source_only_cpu<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    sk: &FusedCpuKernel,
    rs: &RuntimeSource,
    weight: f64,
) where
    Sc: Scalar + OrderedNumeric,
    Mem: MemoryStorage,
{
    debug_assert!(
        !Mem::IS_DEVICE_ACCESSIBLE,
        "compiled runtime source is the host path"
    );
    let pre = sim.fields.prim.pre_field();
    let in_bases: Vec<*const f64> = sk
        .in_refs
        .iter()
        .map(|&fref| resolve_path(sim, pre, None, 0, fref).as_ptr() as *const f64)
        .collect();
    let out_bases: Vec<*mut f64> = sk
        .out_refs
        .iter()
        .map(|&fref| resolve_path(sim, pre, None, 0, fref).as_mut_ptr() as *mut f64)
        .collect();
    let t = sim.time;
    // the map-aware face parameters: on a log axis the decade slope stands in the `dx` slot
    let (x_lo_phys, dx_phys) =
        kernel_geom(&sim.geom.x_lo, &sim.geom.dx, &sim.geom.maps, sim.geom.coords, sim.motion.a);
    let scalars: Vec<f64> = sk.scalar_params.iter().map(|bind| {
        let ScalarBind::Ref(sref) = bind else {
            panic!("compiled runtime source: unexpected spec scalar {bind:?}");
        };
        match *sref {
            ScalarRef::Dt => weight,
            ScalarRef::Time => t,
            ScalarRef::UserParam(i) => rs.params.get(i as usize).copied()
                .unwrap_or_else(|| panic!("compiled runtime source: param p{i} not provided")),
            other => motion_scalar(&sim.motion, sim.geom.coords, D, other)
                .or_else(|| geom_scalar(&x_lo_phys, &dx_phys, &sim.geom.maps, &sim.geom.index_offset, other))
                .unwrap_or_else(|| panic!(
                    "compiled runtime source: unresolved scalar {other:?} (dt|mesh_*|dx_k|x_lo_k|t|p{{i}})"
                )),
        }
    }).collect();
    let (alo, aext, _vol) = alloc_layout(&sim.geom.allocated);
    let (grid, dlo) = exec_layout(&sim.geom.interior);
    // safety: same contract as the fused dispatcher — shared allocated layout, in-place cons.*
    // read-before-write per cell, cell-disjoint blocks.
    unsafe {
        match policy_for(&sim.geom.interior, Mem::IS_DEVICE_ACCESSIBLE) {
            ExecPolicy::Cover(block) => sk.kernel.run_cover_raw(
                &grid, &dlo, &alo, &aext, &block, &in_bases, &scalars, &out_bases,
            ),
            ExecPolicy::Whole => sk
                .kernel
                .run_parallel_raw(&grid, &dlo, &alo, &aext, &in_bases, &scalars, &out_bases),
        }
    }
}

/// resolve one source param name to its value at a cell: `rho`, `vel_k` (k < DOF), `x_k` (k < D),
/// `t` (sim time), or `p{i}` (the config's tunable params).
pub(crate) fn resolve_runtime_param<const D: usize, const DOF: usize>(
    name: &str,
    rho: f64,
    vel: &[f64; DOF],
    pre: f64,
    x: &[f64; D],
    t: f64,
    params: &[f64],
) -> f64 {
    if name == "rho" {
        return rho;
    }
    if name == "pre" {
        return pre;
    }
    if name == "t" {
        return t;
    }
    if let Some(k) = name.strip_prefix("vel_") {
        return vel[k.parse::<usize>().expect("vel_ index")];
    }
    if let Some(k) = name.strip_prefix("x_") {
        return x[k.parse::<usize>().expect("x_ index")];
    }
    if let Some(i) = name.strip_prefix('p') {
        if let Ok(i) = i.parse::<usize>() {
            return *params
                .get(i)
                .unwrap_or_else(|| panic!("runtime source: param p{i} not provided"));
        }
    }
    panic!("runtime source: unresolved cell param '{name}' (rho | vel_k | pre | x_k | t | p{{i}})");
}

/// the GPU pass: JIT-build a substrate kernel from the loaded DAGs and launch it on-device. the
/// kernel is `source_apply_gv` (the same builder build.rs AOT-bakes), invoked at runtime
/// over the user `SourceProgram`s; the IR is built once (lazily; geometry known only at dispatch),
/// NVRTC-compiled + module-cached by a content-addressed name, then re-launched every stage with
/// fresh `(dt=weight, t, p{i})` scalars. bit-identical-by-construction to the CPU interpreter pass.
pub(super) fn apply_runtime_source_gpu<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    rs: &RuntimeSource,
    weight: f64,
) where
    Sc: Scalar + OrderedNumeric,
    Mem: MemoryStorage,
{
    let (name, ir) = rs
        .gpu_ir
        .get_or_init(|| build_runtime_source_ir(sim, rs.sources(), rs.has_energy));
    let t = sim.time;
    // resolve each kernel scalar by name (the IR's declared order): dt = the SSP stage weight, the
    // lazily-declared geom centroid params (x_lo_k / dx_k), sim time t, and the user knobs p{i}.
    // (rho / vel_k / x_k are per-cell field reads inside the kernel.)
    dispatch_runtime_ir(sim, name, ir, &sim.geom.interior, |bind| {
        let ScalarBind::Ref(sref) = bind else {
            panic!("runtime source gpu: unexpected spec scalar {bind:?}");
        };
        match *sref {
            // dt = the SSP stage weight at this call site.
            ScalarRef::Dt => Sc::from_f64(weight),
            ScalarRef::Time => Sc::from_f64(t),
            ScalarRef::UserParam(i) => Sc::from_f64(
                *rs.params
                    .get(i as usize)
                    .unwrap_or_else(|| panic!("runtime source gpu: param p{i} not provided")),
            ),
            other => geom_scalar(&sim.geom.x_lo, &sim.geom.dx, &sim.geom.maps, &sim.geom.index_offset, other)
                .map(Sc::from_f64)
                .unwrap_or_else(|| panic!(
                    "runtime source gpu: unresolved scalar {other:?} (dt | t | x_lo_k | dx_k | p{{i}})"
                )),
        }
    });
}

/// lower the runtime `SourceProgram`s into the substrate source kernel and serialize its neutral IR,
/// reading the live sim geometry (coords / spacing / axis-roles) and the regime's `has_energy`.
/// returns `(content-addressed kernel name, ir blob)`. the kernel name is baked into the IR
/// (`run_gpu` asserts they agree), so it is content-derived: build a probe IR with a fixed name,
/// hash it (captures the whole graph + manifest), rebuild with that hash as the name — identical
/// sources reuse one JIT module, distinct sources get distinct modules.
fn build_runtime_source_ir<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    built: &AdmittedSources,
    has_energy: bool,
) -> (String, String)
where
    Sc: Scalar + OrderedNumeric,
    Mem: MemoryStorage,
{
    let (coords, spacing, axes) = sim_gv_geom(sim);
    let program =
        symbi_discretize::source_apply_gv(coords, &spacing, &axes, D as u8, DOF, has_energy, built);
    gv_kernel_to_ir(&program, D as u8, &format!("rt_user_source_{D}d"))
}

/// extract the substrate geometry (coords / per-axis spacing / axis-roles) from the live sim — the
/// shared head of every runtime GvKernel build (source and boundary).
pub(crate) fn sim_gv_geom<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
) -> (
    symbi_discretize::Coords,
    Vec<symbi_discretize::Spacing>,
    Vec<usize>,
)
where
    Sc: Scalar + OrderedNumeric,
    Mem: MemoryStorage,
{
    use symbi_discretize::{Coords, Spacing};
    use symbi_geometry::AxisMap;
    let coords = match sim.geom.coords {
        Geometry::Cartesian => Coords::Cartesian,
        Geometry::Spherical => Coords::Spherical,
        Geometry::Cylindrical => Coords::Cylindrical,
    };
    let spacing: Vec<Spacing> = (0..D)
        .map(|d| match &sim.geom.maps {
            Some(maps) => match maps[d] {
                AxisMap::Uniform { .. } => Spacing::Uniform,
                AxisMap::Log { .. } => Spacing::Log,
                AxisMap::Geometric { .. } => Spacing::Uniform,
            },
            None => Spacing::Uniform,
        })
        .collect();
    (coords, spacing, sim.geom.axes.to_vec())
}

/// serialize a runtime-built GvKernel to a `(content-addressed name, neutral IR)` pair. the name is
/// baked into the IR (`run_gpu` asserts they agree), so it is content-derived: build a probe IR with
/// a fixed name, hash it, rebuild with that hash. shared by the source + boundary IR builders.
pub(crate) fn gv_kernel_to_ir(
    program: &symbi_ir::KernelProgram,
    ndim: u8,
    prefix: &str,
) -> (String, String) {
    use std::hash::{Hash, Hasher};
    use symbi_ir::emit::{Precision, Target, TargetConfig};
    use symbi_ir::{KernelEmitInputs, prepare, prepared_to_ir};
    let gvk = program.kernel();
    let writes = program.writes().as_slice();
    let mk_ir = |nm: &str| {
        let inputs = KernelEmitInputs {
            kernel_name: nm,
            ndim,
            // inert token: `prepare` does not bake the target into the neutral `Prepared` IR
            // (it carries no target field — one blob renders every backend).
            // the live render target is `GpuBackend::TARGET` in `run_gpu`; this stays a fixed
            // value only so the content-hash below is stable.
            target: TargetConfig {
                target: Target::Cuda,
                precision: Precision::F64,
            },
            coalesce_layout: symbi_discretize::kernel_coalesces_layout(nm),
            field_inputs: gvk.field_inputs(),
            scalar_params: gvk.scalar_params(),
            field_writes: writes,
            coord_components: gvk.coord_components(),
            device_preamble: &[],
            tile_spec: None,
        };
        let mut prepared = prepare(gvk.graph(), &inputs);
        prepared.numerical_policy = gvk.numerical_policy();
        prepared_to_ir(&prepared)
    };
    let probe = mk_ir(&format!("{prefix}_probe"));
    let mut h = std::collections::hash_map::DefaultHasher::new();
    probe.hash(&mut h);
    let name = format!("{prefix}_{:016x}", h.finish());
    let ir = mk_ir(&name);
    (name, ir)
}
