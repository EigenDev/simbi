// =============================================================================
// apply.rs
//
// dispatch source contributions over the active domain.
//
// usage:
//   cargo check -p symbi-substrate
// =============================================================================

use super::{
    ExecPolicy, Field, FieldStore, FusedCpuKernel, MemorySpace, MemoryStorage, OrderedNumeric,
    RuntimeSource, Scalar, ScalarBind, ScalarRef, alloc_layout, apply_runtime_source_gpu,
    body_scalar, dispatch_source_only_cpu, exec_layout, geom_scalar, kernel_geom, motion_scalar,
    policy_for, resolve_path, resolve_runtime_param, source_only_cpu_kernel,
};

/// route a runtime source for one SSP stage: host -> the per-cell IR interpreter, device -> the
/// nvrtc-jit substrate kernel (a per-cell host scan on unified gpu memory thrashes via page faults
/// — forbidden, so the device path runs the same DAG as a real on-device kernel). regime-generic.
pub fn dispatch_runtime_source<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    rs: &RuntimeSource,
    weight: f64,
) where
    Sc: Scalar + OrderedNumeric,
    Mem: MemoryStorage,
{
    if Mem::IS_DEVICE_ACCESSIBLE {
        apply_runtime_source_gpu(sim, rs, weight);
    } else if let Some(sk) = source_only_cpu_kernel(sim, rs) {
        dispatch_source_only_cpu(sim, sk, rs, weight);
    } else {
        apply_runtime_source(sim.host_only("the interpreted runtime source"), rs, weight);
    }
}

/// the CPU per-cell pass: read the stage-input state from `u_stage` (S taken at the stage input —
/// the invariant the fused/AOT pass also obeys), evaluate the user source per cell, and add
/// `weight * S` to the target conserved field in place. host-memory only.
fn apply_runtime_source<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    rs: &RuntimeSource,
    weight: f64,
) where
    Sc: Scalar + OrderedNumeric,
    Mem: MemorySpace,
{
    assert!(
        !Mem::IS_DEVICE_ACCESSIBLE,
        "apply_runtime_source is the host path; device routes through apply_runtime_source_gpu",
    );
    use rayon::prelude::*;

    let u = sim.stage_input();
    let t = sim.time;
    // pressure is read from `prim.pre` (the c2p-computed field) — at the source-apply phase prim is
    // still the stage input, consistent with rho/vel from `u_stage`. `None` on iso (no pressure slot);
    // an iso source can't reference `pre` (the carrier only binds it when has_energy).
    let pre_field = sim.fields.prim.pre_field();
    let fields: Vec<String> = rs.eval.fields().map(|s| s.to_string()).collect();
    // capture only the `Sync` sub-fields; `&rs` cannot be captured because `RuntimeSource` is
    // `!Sync` (it transitively holds the IR `Graph`, which carries `proc_macro2::Span`/`Rc`
    // provenance). the `SourceEvaluator`
    // is graph-free (scalarized `LoweredFn`s only) and thread-safe, so the per-cell eval is sound.
    let eval = &rs.eval;
    let rs_params = &rs.params;

    // the pure-op + single-writer model (op/executor separation). each cell's op reads the
    // stage input and computes its source contribution `s`; the only field mutation is
    // `Field::add_assign_checked` — the audited writer, whose bounds check is release-active. the op
    // never writes a field directly, so there is exactly one place writes happen and they are
    // checked. parallelism is a flat `par_iter` over the interior coords: each coord is handled by
    // exactly one thread (disjoint cells), so the read-modify-write is race-free by construction,
    // and a bad index panics loudly (a silent out-of-bounds would corrupt the heap).
    let coords: Vec<[isize; D]> = sim.geom.interior.iter().collect();
    coords.par_iter().for_each(|&c| {
        let rho = (*u.den.at(c)).to_f64();
        let vel: [f64; DOF] = std::array::from_fn(|k| (*u.mom[k].at(c)).to_f64() / rho);
        let pre = pre_field.map_or(0.0, |f| (*f.at(c)).to_f64());
        let x = sim.geom.expression_point(c);
        for field in &fields {
            let params = eval.params_for(field).expect("runtime source: params_for");
            // build the param inputs by index into a stack buffer — no per-cell heap alloc on the
            // JIT path. sources have a handful of params (rho, vel_k, pre, x_k, t, p_i); 32 is ample.
            const MAX_PARAMS: usize = 32;
            const MAX_OUT: usize = 8;
            assert!(
                params.len() <= MAX_PARAMS,
                "runtime source: > {MAX_PARAMS} params"
            );
            let mut inbuf = [0.0f64; MAX_PARAMS];
            for (i, p) in params.iter().enumerate() {
                inbuf[i] = resolve_runtime_param::<D, DOF>(p, rho, &vel, pre, &x, t, rs_params);
            }
            let inputs = &inbuf[..params.len()];

            // compute the source contribution `out[0..n_out]`: the native JIT path when the field
            // compiled (allocation-free), else the interpreter fallback (allocates; only when
            // a node fell outside the JIT subset).
            let mut out = [0.0f64; MAX_OUT];
            let n_out = if let Some(jit) = eval.jit_components(field) {
                for (k, cf) in jit.iter().enumerate() {
                    cf.call(inputs, &mut out[k..k + 1]);
                }
                jit.len()
            } else {
                let values: Vec<(&str, f64)> = params
                    .iter()
                    .zip(inputs)
                    .map(|(n, v)| (n.as_str(), *v))
                    .collect();
                let s = eval.eval(field, &values).expect("runtime source: eval");
                out[..s.len()].copy_from_slice(&s);
                s.len()
            };

            match field.as_str() {
                "mom" => {
                    // the structural gate: a `mom` overlay emits either the spatial dim D
                    // components (an in-plane force on a 2.5D MHD grid where DOF=3 > D — the
                    // out-of-plane momentum is left untouched) or the full regime DOF (raw, or
                    // hydro where D == DOF). any other count is a config `dim` mismatch and fails
                    // here, loudly (a silent mis-index would scatter momentum into the wrong
                    // components). (D/DOF are known only at dispatch.)
                    assert!(
                        n_out == D || n_out == DOF,
                        "runtime source 'mom' emits {n_out} components; expected the spatial dim \
                         {D} (in-plane force) or the regime DOF {DOF} (full momentum) — config \
                         `dim` mismatch",
                    );
                    for k in 0..n_out {
                        sim.fields.cons.mom[k].add_assign_checked(c, Sc::from_f64(weight * out[k]));
                    }
                }
                "nrg" => {
                    let f = sim.fields.cons.nrg_field().expect(
                        "runtime source 'nrg' on a regime without an energy equation \
                         (should have been rejected at build_user_source)",
                    );
                    f.add_assign_checked(c, Sc::from_f64(weight * out[0]));
                }
                "den" => {
                    sim.fields
                        .cons
                        .den
                        .add_assign_checked(c, Sc::from_f64(weight * out[0]));
                }
                other => panic!(
                    "runtime source: unsupported target field '{other}' (expected mom | nrg | den)"
                ),
            }
        }
    });
}

/// dispatch the fused godunov+source host kernel: bind each manifest path to the sim's `Field`
/// buffer (the in-place `cons.*` resolve to the same `Field` -> one base aliased into both the input
/// and output lists — the read-before-write `run_parallel_raw` permits), resolve the scalars by
/// name, and map the kernel over the interior in parallel. replaces (plain AOT godunov +
/// `apply_runtime_source`) with one compiled+fused launch. host + f64 only (the caller's gate proves
/// both). `pre` is the regime's pressure override for `resolve_path` (energy: `prim.pre`; iso: `cs^2*rho`).
pub(crate) fn dispatch_fused_runtime_cpu<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    pre: &Field<Sc, D, Mem>,
    fk: &FusedCpuKernel,
    // `None` for a body-only fused kernel (no user source, so no `p{i}` knobs to resolve).
    rs: Option<&RuntimeSource>,
    dt: f64,
    a0: f64,
    ac: f64,
    // the regime EOS parameter, bound to the fused body's `gamma`/`cs` scalar (Gamma for adiabatic).
    // unused when the kernel carries no body fold (iso, or no bodies) — no `gamma` scalar to resolve.
    gamma: f64,
) where
    Sc: Scalar + OrderedNumeric,
    Mem: MemoryStorage,
{
    debug_assert!(
        !Mem::IS_DEVICE_ACCESSIBLE,
        "fused runtime host path on device memory"
    );
    debug_assert_eq!(
        std::any::TypeId::of::<Sc>(),
        std::any::TypeId::of::<f64>(),
        "fused runtime host path requires Sc = f64",
    );

    // buffer bases. the f64 reinterpret is sound: the gate proved Sc = f64, so the `Field<Sc>`
    // backing buffer is f64. in-place cons.* appear in both in_paths and out_paths -> the same
    // `Field` -> the same base (intended alias); all other inputs (u_n.*, flux.*, prim.pre) are
    // distinct + read-only.
    let in_bases: Vec<*const f64> = fk
        .in_refs
        .iter()
        .map(|&fref| resolve_path(sim, Some(pre), None, 0, fref).as_ptr() as *const f64)
        .collect();
    let out_bases: Vec<*mut f64> = fk
        .out_refs
        .iter()
        .map(|&fref| resolve_path(sim, Some(pre), None, 0, fref).as_mut_ptr() as *mut f64)
        .collect();

    // scalars by name (the godunov+source manifest order): dt = sim dt (the kernel forms ac*dt
    // internally), a0/ac = the SSP convex coefficients, mesh_hdil from the homologous motion, the
    // lazy centroid/spacing geom scalars, t = sim time, and the user knobs p{i}.
    let t = sim.time;
    // the map-aware face parameters: on a log axis the decade slope stands in the `dx` slot
    let (x_lo_phys, dx_phys) =
        kernel_geom(&sim.geom.x_lo, &sim.geom.dx, &sim.geom.maps, sim.geom.coords, sim.motion.a);
    // the immersed-body params (packed by the same side-car the standalone `body_source` reads), so the
    // fused body wrap resolves `body_{idx}_{field}` identically to the two-pass. `None` -> body_scalar
    // returns zero (an inert slot), matching the MAX_SOURCE_BODIES bake.
    let bodies = sim.immersed.as_ref().map(|im| &im.bodies);
    let scalars: Vec<f64> = fk.scalar_params.iter().map(|bind| {
        let ScalarBind::Ref(sref) = bind else {
            panic!("fused runtime source: unexpected spec scalar {bind:?}");
        };
        match *sref {
            ScalarRef::Dt => dt,
            ScalarRef::A0 => a0,
            ScalarRef::Ac => ac,
            ScalarRef::Time => t,
            ScalarRef::UserParam(i) => rs.and_then(|r| r.params.get(i as usize).copied())
                .unwrap_or_else(|| panic!("fused runtime source: param p{i} not provided")),
            // the fused body fold declares these: the EOS parameter and the per-body params.
            ScalarRef::Gamma | ScalarRef::Cs => gamma,
            ScalarRef::Body { idx, field } => {
                if matches!(field, symbi_ir::BodyScalar::Sink)
                    && super::super::params::penalize_owns_accretion::<D, DOF, Mem, Sc>(sim)
                {
                    0.0
                } else {
                    body_scalar::<D>(bodies, idx, field)
                }
            }
            other => motion_scalar(&sim.motion, sim.geom.coords, D, other)
                .or_else(|| geom_scalar(&x_lo_phys, &dx_phys, &sim.geom.maps, &sim.geom.index_offset, other))
                .unwrap_or_else(|| panic!(
                    "fused runtime source: unresolved scalar {other:?} (dt|a0|ac|mesh_hdil|dx_k|x_lo_k|t|gamma|body_*|p{{i}})"
                )),
        }
    }).collect();

    let (alo, aext, _vol) = alloc_layout(&sim.geom.allocated);
    let (grid, dlo) = exec_layout(&sim.geom.interior);
    // the same cache-tiling policy the AOT kernels get through `dispatch_fields_each`: a big window
    // is fanned over a disjoint block cover so the godunov flux-divergence stencil's neighbor reads
    // (which run along the slow memory axes) stay L1-resident, avoiding a stream from main memory. without this
    // the fused stage is the one kernel in the step that never tiles. bit-identical: the cover
    // partitions the window, so each cell is computed once by the same kernel on the same inputs.
    //
    // safety: every base points into a buffer allocated over the shared `allocated` (alo, aext)
    // layout; the only aliasing is the intended in-place cons.* (read-before-write per cell);
    // distinct cells write distinct indices on distinct threads (blocks are cell-disjoint).
    unsafe {
        match policy_for(&sim.geom.interior, Mem::IS_DEVICE_ACCESSIBLE) {
            ExecPolicy::Cover(block) => fk.kernel.run_cover_raw(
                &grid, &dlo, &alo, &aext, &block, &in_bases, &scalars, &out_bases,
            ),
            ExecPolicy::Whole => fk
                .kernel
                .run_parallel_raw(&grid, &dlo, &alo, &aext, &in_bases, &scalars, &out_bases),
        }
    }
}
