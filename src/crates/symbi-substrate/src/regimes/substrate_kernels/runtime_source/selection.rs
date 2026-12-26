// =============================================================================
// selection.rs
//
// select a compiled source kernel for the active physics.
//
// usage:
//   cargo check -p symbi-substrate
// =============================================================================

use super::{
    AdmittedSources, FieldStore, FusedCpuKernel, MAX_SOURCE_BODIES, MemoryStorage, OnceLock,
    OrderedNumeric, RuntimeSource, Scalar, build_fused_cpu_kernel, sim_gv_geom,
    source_only_cpu_kernel,
};

/// the gate for the fused host path: returns the cached `FusedCpuKernel` only when it applies —
/// host memory and `Sc == f64` (the JIT reads/writes raw f64 buffers) and `SYMBI_FUSE=1` or the
/// source-only kernel missed the jit subset (the two-pass with a compiled source pass is the
/// default) and the kernel compiled. any failure returns `None` -> the caller runs the two-pass
/// (plain AOT godunov + the source pass). builds + caches on first call (geometry known only here). both
/// `godunov_stage` and `source_apply` call this with the same `geo` so they agree on whether the
/// fused path is live this stage (the cache makes the second call free).
pub(crate) fn fused_runtime_cpu_kernel<'a, const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    rs: &'a RuntimeSource,
    geo: symbi_discretize::gv::GeoSource,
    // whether to fold the immersed body into the fused stage. true only on the Newtonian (adiabatic)
    // regime — `body_evolved_gv` is softened newtonian gravity + Bondi accretion, valid on the
    // non-relativistic conserved state. iso (cs from prim.pre, separate baked path) and rhd (relativistic
    // cons) pass false; their bodies are handled elsewhere / unsupported.
    fold_body: bool,
) -> Option<&'a FusedCpuKernel>
where
    Sc: Scalar + OrderedNumeric,
    Mem: MemoryStorage,
{
    if Mem::IS_DEVICE_ACCESSIBLE {
        return None;
    }
    // the JIT buffer ABI is f64; a non-f64 carrier (f32, Gv) keeps the two-pass.
    if std::any::TypeId::of::<Sc>() != std::any::TypeId::of::<f64>() {
        return None;
    }
    // the two-pass default needs the compiled source-only pass to be viable —
    // the per-cell interpreter harness (~93 ns/zone-cycle) must never be the
    // default. a source outside the jit subset keeps the fused kernel.
    if !fuse_override() && source_only_cpu_kernel(sim, rs).is_some() {
        return None;
    }
    let (coords, spacing, axes) = sim_gv_geom(sim);
    // fold the immersed body only when the caller asks (Newtonian). baked at MAX_SOURCE_BODIES to match the
    // standalone `body_source` kernel; 0 leaves the body out (iso, rhd, or no bodies).
    let n_bodies = if fold_body && sim.immersed.is_some() {
        MAX_SOURCE_BODIES
    } else {
        0
    };
    rs.fused_cpu
        .get_or_init(|| {
            symbi_sim::driver::prof("jit_build", || {
                build_fused_cpu_kernel::<D>(
                    coords,
                    &spacing,
                    &axes,
                    DOF,
                    rs.has_energy,
                    geo,
                    rs.sources(),
                    n_bodies,
                )
            })
        })
        .as_ref()
}

/// whether the fused stage absorbed the immersed-body source this run — the predicate the standalone
/// `body_source` pass checks to avoid double-applying it. true only when the fused host kernel is live
/// and it was built with the body fold (energy regime + bodies present); false on iso, on device / non-f64
/// (two-pass), and on any JIT-subset miss. same `geo` the caller's `godunov_stage` uses.
pub(crate) fn body_fused_in<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    rs: &RuntimeSource,
    geo: symbi_discretize::gv::GeoSource,
    fold_body: bool,
) -> bool
where
    Sc: Scalar + OrderedNumeric,
    Mem: MemoryStorage,
{
    fold_body
        && sim.immersed.is_some()
        && fused_runtime_cpu_kernel(sim, rs, geo, fold_body).is_some()
}

/// build+cache the body-only fused godunov kernel: godunov + geo + the immersed-body wrap, with no
/// user source. this is the no-runtime-source path — a gravity/accretion run that would otherwise
/// two-pass the body. cached on the kernel-set (not a RuntimeSource, since there is none). host+f64 +
/// energy regime + bodies present; `None` otherwise (nothing to fold, or the two-pass fallback). the
/// body is baked at MAX_SOURCE_BODIES to match the standalone `body_source` (unused slots zero via mass = 0).
/// the fused-vs-two-pass policy: the two-pass —
/// llvm-compiled aot godunov + the standalone aot body pass + the compiled
/// cranelift source-only pass — is the default. fusing puts all the stage compute
/// under cranelift (no slp, simpler scheduling); the two-pass pays one extra
/// memory sweep for llvm-quality compute, and measures faster (bondi 25.1 vs
/// 16.2 MZCS with the source-only pass compiled). SYMBI_FUSE=1 opts back into
/// the fused kernel (the a/b override); SYMBI_UNFUSE=1 vetoes it.
pub(crate) fn fuse_override() -> bool {
    static FUSE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FUSE.get_or_init(|| {
        std::env::var("SYMBI_FUSE")
            .map(|v| v == "1")
            .unwrap_or(false)
            && std::env::var("SYMBI_UNFUSE")
                .map(|v| v != "1")
                .unwrap_or(true)
    })
}

pub(crate) fn resolve_body_only_fused<'a, const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    cache: &'a OnceLock<Option<FusedCpuKernel>>,
    has_energy: bool,
    geo: symbi_discretize::gv::GeoSource,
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
    if !has_energy || sim.immersed.is_none() {
        return None;
    }
    // the body-only two-pass (aot godunov + the standalone aot body pass) is
    // always compiled, so the default is unconditionally two-pass.
    if !fuse_override() {
        return None;
    }
    let (coords, spacing, axes) = sim_gv_geom(sim);
    cache
        .get_or_init(|| {
            build_fused_cpu_kernel::<D>(
                coords,
                &spacing,
                &axes,
                DOF,
                has_energy,
                geo,
                &AdmittedSources::none(),
                MAX_SOURCE_BODIES,
            )
        })
        .as_ref()
}
