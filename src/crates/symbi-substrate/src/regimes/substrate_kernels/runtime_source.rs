// =============================================================================
// regimes/substrate_kernels/runtime_source.rs
//
// runtime user sources, regime-agnostic. one mechanism for every
// regime: a spec-validated `RuntimeSource` (DAGs + params + has_energy) drives the CPU
// per-cell interpreter, the lazily-JIT'd fused host kernel, and the device NVRTC kernel,
// all from the same `SourceProgram`s. also the `dispatch_runtime_ir` device path for any
// runtime-built IR (sources + driven boundaries) and the shared GvKernel->IR plumbing.
// =============================================================================

mod apply;
pub use apply::dispatch_runtime_source;
pub(crate) use apply::dispatch_fused_runtime_cpu;

mod compile;
use compile::{build_fused_cpu_kernel, dispatch_source_only_cpu, apply_runtime_source_gpu};
pub(crate) use compile::{
    source_only_cpu_kernel, resolve_runtime_param, sim_gv_geom, gv_kernel_to_ir,
};

mod selection;
pub(crate) use selection::{
    fused_runtime_cpu_kernel, body_fused_in, fuse_override, resolve_body_only_fused,
};

use symbi_algebra::{Domain, OrderedNumeric};

use symbi_carrier::Scalar;

use symbi_geometry::Geometry;

use symbi_grid::Field;

use symbi_ir::{FieldBind, FieldRef, ScalarRef};

use symbi_source_compile::{AdmittedSources, BoundaryPrescription, SourceEvaluator};

use symbi_xpu::{MemorySpace, MemoryStorage};

use std::sync::{Arc, OnceLock};

use symbi_aot::KernelInvocation;

use crate::regimes::substrate_gpu::dispatch;

use symbi_sim::state::FieldStore;

use super::binding::{bind_manifest, parse_manifest, resolve_path};

use super::exec::{ExecPolicy, policy_for};

use super::layout::{alloc_layout, exec_layout};

use super::params::{ScalarBind, geom_scalar, kernel_geom, motion_scalar, source_body_scalar};

use symbi_ib::collection::MAX_SOURCE_BODIES;

/// dispatch a runtime-built IR kernel — one whose neutral IR blob was produced at sim
/// startup (not AOT-baked into the registry), e.g., a python-authored user source lowered
/// via `source_apply_gv` -> `prepared_to_ir`. binds the kernel's buffers by its
/// own manifest (`kernel_bindings_from_ir`) through `resolve_path`, and its scalar params
/// by name through `resolve_scalar`, then launches on-device (render + nvrtc-jit, cached by
/// `name`). device-only: the host path runs the per-cell interpreter, so the cpu arm here is
/// unreachable. the manifest folds in-place fields (cons.*: read + write) into the output
/// group, so there is no input/output aliasing.
pub fn dispatch_runtime_ir<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    name: &str,
    ir: &str,
    exec: &Domain<D>,
    resolve_scalar: impl Fn(&ScalarBind) -> Sc,
) where
    Sc: Scalar + OrderedNumeric,
    Mem: MemoryStorage,
{
    assert!(
        Mem::IS_DEVICE_ACCESSIBLE,
        "dispatch_runtime_ir is the gpu source path; the host path uses the per-cell interpreter",
    );
    // the buffer manifest + scalar kinds come from the IR itself — this kernel is not in the
    // AOT registry, so `kernel_bindings(name)` / `kernel_scalar_kinds(name)` cannot resolve it.
    // the IR manifest is born typed (`ScalarBind`) — a straight read, no string parse at load.
    let bindings = parse_manifest(name, symbi_ir::kernel_bindings_from_ir(ir));
    let kinds = symbi_ir::kernel_scalar_params_typed_from_ir(ir);

    // bind fields by manifest (the shared `bind_manifest` helper — same split as
    // `dispatch_named_inner`). the source kernel reads u_stage.* + cons.* and writes cons.*
    // in-place (the manifest folds in-place fields into the output group, so no aliasing).
    // a driven boundary may write `prim.pre`; supply the sim's real pressure field as the override.
    // (iso prescribes no pressure — has_energy=false — so `None` is never bound there.)
    let pre = sim.fields.prim.pre_field();
    let (inputs, outputs) = bind_manifest(&bindings, |fref| resolve_path(sim, pre, None, 0, fref));
    let inputs_slice: &[&Field<Sc, D, Mem>] = &inputs;
    let outputs_slice: &[&Field<Sc, D, Mem>] = &outputs;

    // resolve scalars by the IR's declared order. the source kernel is FLOAT-only (dt, geom
    // x_lo/dx, t, p{i}); an unexpected int param is a loud bug (a silent mis-route would corrupt
    // the scalar order).
    let mut scalars: Vec<Sc> = Vec::with_capacity(kinds.len());
    for (bind, is_int) in kinds.iter() {
        assert!(
            !*is_int,
            "dispatch_runtime_ir('{name}'): unexpected int scalar param {bind:?}"
        );
        scalars.push(resolve_scalar(bind));
    }

    // build the invocation over device buffers via the one whole-buffer binding constructor
    // (shared with `dispatch_fields`; the disjoint-write guard runs here too — runtime sources
    // fold in-place cons.* into the output group only, so inputs/outputs stay disjoint). cell-
    // centered: the shared allocated layout, replicated per field for the constructor.
    let (grid, dlo) = exec_layout(exec);
    let shared = alloc_layout(&sim.geom.allocated);
    let layouts: smallvec::SmallVec<[([i32; D], [u32; D], usize); 16]> = std::iter::repeat(shared)
        .take(inputs_slice.len() + outputs_slice.len())
        .collect();
    let buffers = super::exec::disjoint_host_buffers(name, inputs_slice, outputs_slice, &layouts);
    let inv = KernelInvocation {
        buffers,
        grid: &grid,
        dom_lo: &dlo,
        ints: &[],
        scalars: &scalars,
    };
    dispatch::<Sc, Mem, _>(inv, ir, name, |_, _, _, _, _, _| {
        unreachable!("dispatch_runtime_ir is device-only; the cpu arm cannot be reached")
    });
}

// =============================================================================
// runtime user sources, regime-agnostic.
//
// one mechanism for every regime. the regime supplies only `has_energy` (from its static
// `RegimeSpec`, stamped at attach by the kernel-set, which is the authority); the
// splice / per-cell interpreter / runtime IR build / dispatch are carrier- and regime-generic.
// each kernel-set holds an `Option<Arc<RuntimeSource>>`, validates the config against its own
// spec at attach via `expr_bridge::build_user_source(cfg, &SPEC)` (rejecting relativistic
// force/cooling, cooling-without-energy, bad targets before attach), and routes `source_apply`
// here. the conserved set + DOF the kernel reads come from the sim, so iso (no energy, no `nrg`
// write) and the energy regimes share this code unchanged.
// =============================================================================

/// the admitted programs a `RuntimeSource` holds: the source contributions the checked
/// contribution door returned, or the driven-boundary prescription the boundary door
/// returned. each kernel builder takes the witness it needs, so an admitted source cannot
/// be dispatched as a prescription or the reverse.
pub(crate) enum RuntimePrograms {
    Sources(AdmittedSources),
    Boundary(BoundaryPrescription),
}

/// a runtime-loaded user source. holds the admitted DAGs (`built`) as the single source of
/// truth: the CPU pass drives `eval` (the per-cell IR interpreter), the GPU pass JIT-builds a
/// substrate kernel from `built` (lazily, cached in `gpu_ir`). `params` are the DAG's `p{i}` knobs;
/// `has_energy` is the attaching regime's authority (drives the `nrg` write).
pub struct RuntimeSource {
    pub eval: SourceEvaluator,
    pub(crate) built: RuntimePrograms,
    pub params: Vec<f64>,
    pub(crate) has_energy: bool,
    pub(crate) gpu_ir: OnceLock<(String, String)>,
    /// the fused host path: the godunov+source `GvKernel` Cranelift-JIT'd into one
    /// native kernel, lazily built on first host dispatch (geometry known only then), cached for the
    /// run. `Some(None)` = built but out-of-JIT-subset -> dispatch falls back to the two-pass. a
    /// `CompiledKernel` is a bare code ptr (`Send + Sync`), so this field does not make `RuntimeSource`
    /// any less `Sync` than `built` already does.
    fused_cpu: OnceLock<Option<FusedCpuKernel>>,
    /// the compiled standalone source pass (the two-pass twin of `fused_cpu`): the source-only
    /// `GvKernel` (`source_apply_gv`, the same builder the gpu path uses) cranelift-JIT'd
    /// into one native kernel dispatched over the interior like any other — replacing the per-cell
    /// evaluation harness, whose per-cell coord/param/lookup orchestration measured 93 ns/zone-cycle
    /// on the bondi sponge (vs ~4 for a compiled kernel over the same math). `Some(None)` = out of
    /// jit subset -> the per-cell path remains the fallback.
    source_cpu: OnceLock<Option<FusedCpuKernel>>,
}

/// a runtime-JIT'd fused godunov+source host kernel + the manifest to bind it: the input/output
/// field runtime-paths (`resolve_path` keys, in buffer order) and the scalar-param names.
pub(crate) struct FusedCpuKernel {
    kernel: symbi_jit::CompiledKernel,
    /// `field_inputs` as typed refs in in-buffer order (parsed once at build; e.g., `cons.den`,
    /// `u_n.mom_0`, `mass_flux[0]`) — the host bind path is string-free.
    in_refs: Vec<FieldRef>,
    /// write targets as typed refs in out-buffer order (the in-place `cons.*` targets).
    out_refs: Vec<FieldRef>,
    /// scalar params as typed binds in scalar order (parsed once at build; `dt`, `a0`, `ac`,
    /// `mesh_hdil`, `dx_k`, `x_lo_k`, `t`, `p{i}`) — the host resolve is string-free.
    scalar_params: Vec<ScalarBind>,
}

impl RuntimeSource {
    /// scalar inputs per target in the host interpreter's stack buffer.
    pub const MAX_INPUTS: usize = 32;

    /// build from admitted user contributions, the witness the checked contribution door
    /// returns. `has_energy` comes from the attaching kernel-set's `RegimeSpec` (e.g.,
    /// `NEWTONIAN_SPEC.has_energy` / `ISO_NEWTONIAN_SPEC.has_energy`) — the set is the regime.
    pub fn new(built: AdmittedSources, params: Vec<f64>, has_energy: bool) -> Arc<Self> {
        let eval = SourceEvaluator::from_built(&built);
        Self::hold(eval, RuntimePrograms::Sources(built), params, has_energy)
    }

    /// build from a driven-boundary prescription: the per-slot programs a ghost fill assigns
    /// the primitive state from. the same holder as a source, since the host fill evaluates
    /// per cell and the device fill builds its kernel from the same programs.
    pub fn prescription(
        built: BoundaryPrescription,
        params: Vec<f64>,
        has_energy: bool,
    ) -> Arc<Self> {
        let eval = SourceEvaluator::from_prescription(&built);
        Self::hold(eval, RuntimePrograms::Boundary(built), params, has_energy)
    }

    /// the admitted source contributions this holder carries. a holder built from a
    /// boundary prescription has none, and reaching for them is a dispatch wiring fault.
    pub(crate) fn sources(&self) -> &AdmittedSources {
        match &self.built {
            RuntimePrograms::Sources(sources) => sources,
            RuntimePrograms::Boundary(_) => {
                panic!("a driven-boundary prescription was dispatched as a source contribution")
            }
        }
    }

    /// the driven-boundary prescription this holder carries; the mirror of [`Self::sources`].
    pub(crate) fn prescribed(&self) -> &BoundaryPrescription {
        match &self.built {
            RuntimePrograms::Boundary(prescription) => prescription,
            RuntimePrograms::Sources(_) => {
                panic!("a source contribution was dispatched as a driven-boundary prescription")
            }
        }
    }

    fn hold(
        eval: SourceEvaluator,
        built: RuntimePrograms,
        params: Vec<f64>,
        has_energy: bool,
    ) -> Arc<Self> {
        Arc::new(Self {
            eval,
            built,
            params,
            has_energy,
            gpu_ir: OnceLock::new(),
            fused_cpu: OnceLock::new(),
            source_cpu: OnceLock::new(),
        })
    }

    /// the fused host-kernel build state, for tests/introspection: `None` = never attempted (the
    /// fused path was not taken — wrong carrier, device memory, or `fuse_runtime` off); `Some(true)`
    /// = the godunov+source kernel JIT-compiled and the fused path is live; `Some(false)` = it fell
    /// outside the JIT subset and the dispatch fell back to the two-pass. the fused-vs-two-pass
    /// equivalence check asserts `Some(true)` so a silent fallback can't make `fused == two-pass`
    /// pass vacuously.
    pub fn fused_cpu_state(&self) -> Option<bool> {
        self.fused_cpu.get().map(|o| o.is_some())
    }

    /// standalone host kernel selection. an empty cache records no attempt.
    pub fn standalone_cpu_state(&self) -> Option<bool> {
        self.source_cpu.get().map(Option::is_some)
    }

    /// withhold the compiled standalone source kernel, so the host pass runs the per-cell
    /// interpreter, the path a source outside the compiled subset takes: a test facility for
    /// comparing the two evaluators. false where the compiled kernel was already built
    pub fn interpret_on_host(&self) -> bool {
        self.source_cpu.set(None).is_ok()
    }
}
