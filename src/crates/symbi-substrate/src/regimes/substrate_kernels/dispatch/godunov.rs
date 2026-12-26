// =============================================================================
// godunov.rs
//
// bind conservative updates with separate or fused sources.
//
// usage:
//   dispatch_godunov(sim, pre, prefix, dt, a0, ac);
// =============================================================================

use super::super::layout::spacetime_slug;
use super::super::params::{ScalarBind, geom_scalar, kernel_geom, motion_scalar, scalars_for};
use super::cfl::gas_plane_suffix;
use super::dispatch_named;
use std::collections::HashMap;
use symbi_algebra::OrderedNumeric;
use symbi_carrier::Scalar;
use symbi_grid::Field;
use symbi_ir::ScalarRef;
use symbi_sim::state::FieldStore;
use symbi_xpu::MemoryStorage;

/// the single godunov-update dispatch every hydro regime shares (the EOS-generic builder is
/// already unified; this unifies the field-gathering + the curvilinear binding order + the
/// scalar tail, so each regime inherits them). `rk2=false` is the forward-Euler step (inputs
/// = curvilinear-prefix ++ per-comp flux dirs); `rk2=true` interleaves the u_n snapshot per
/// component. outputs are the in-place cons in writes order [den, mom.., nrg?]. curvilinear:
/// the geometric source's reads (pre + prim.vel for the ndim>=2 inertial) lead the inputs
/// and the scalars become [x_lo,dx.., dt] — exactly the gen's binding order. `prefix` picks
/// the regime kernel; `pre` is the geometric-source pressure (self.pre / prim.pre).
pub fn dispatch_godunov<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    pre: &Field<Sc, D, Mem>,
    prefix: &str,
    dt: f64,
    a0: f64,
    ac: f64,
    // the EOS parameter (adiabatic gamma / iso cs). the GR-hydro covariant-energy godunov needs the
    // gamma to reconstruct the effective inertia rho h W^2 = h D^2/rho for the geodesic momentum
    // source; the GR-hydro kernels are the ones declaring it, so this arm serves them.
    eos_param: f64,
) where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let geom = &sim.geom;
    let name = godunov_kernel_name(sim, prefix);
    // scalars by name: dt + the SSP Shu-Osher convex coefficients (a0, ac) + the per-axis grid
    // scalars. the single stage kernel `cons = a0*u_n + ac*fe` serves every explicit SSP scheme
    // — the driver feeds the per-stage (a0, ac); forward-Euler is (0, 1). the kernel's declared
    // order drives it (cartesian [dt, a0, ac, dx..]; curvilinear [x_lo,dx.., dt, a0, ac]) — no
    // geometry branch at the call site. the buffer manifest (cons in-place + the u_n snapshot
    // reads, per-comp flux dirs, the curvilinear source's vel reads incl the axis-role gather for
    // DOF>NDIM) comes from the artifact via dispatch_named.
    // mesh motion: the divergence + the curvilinear geometric source run over
    // physical geometry (expanding axes scaled by a), and mesh_hdil carries
    // the physical volume-growth rate; all exact identities on a static mesh.
    let (x_lo_phys, dx_phys) = kernel_geom(
        &geom.x_lo,
        &geom.dx,
        &geom.maps,
        sim.geom.coords,
        sim.motion.a,
    );
    let scalars = scalars_for(&name, |bind| {
        let ScalarBind::Ref(sref) = bind else {
            panic!("dispatch_godunov: unexpected spec scalar {bind:?}");
        };
        match *sref {
            ScalarRef::Dt => Sc::from_f64(dt),
            ScalarRef::A0 => Sc::from_f64(a0),
            ScalarRef::Ac => Sc::from_f64(ac),
            // the EOS param, bound by the GR-hydro covariant-energy godunov (rho h W^2 = h D^2/rho).
            ScalarRef::Gamma | ScalarRef::Cs => Sc::from_f64(eos_param),
            // the GR lapse mass M (alpha = sqrt(1-2M/r)), carried on `geom.spacetime_scalars` from
            // the metric. a `_schw` kernel declares it, and this arm serves that family.
            ScalarRef::SchwarzschildMass => Sc::from_f64(
                geom.spacetime_scalars.iter()
                    .find(|(n, _)| n == "schwarzschild_mass")
                    .map(|(_, v)| *v)
                    .expect("dispatch_godunov: kernel needs schwarzschild_mass but the metric supplied none"),
            ),
            ScalarRef::KerrSpin => Sc::from_f64(
                geom.spacetime_scalars.iter()
                    .find(|(n, _)| n == "kerr_spin")
                    .map(|(_, v)| *v)
                    .expect("dispatch_godunov: kernel needs kerr_spin but the metric supplied none"),
            ),
            other => Sc::from_f64(
                motion_scalar(&sim.motion, sim.geom.coords, D, other)
                    .or_else(|| geom_scalar(&x_lo_phys, &dx_phys, &sim.geom.maps, &sim.geom.index_offset, other))
                    .unwrap_or_else(|| panic!("dispatch_godunov: unexpected scalar {other:?}")),
            ),
        }
    });
    dispatch_named(sim, pre, None, 0, &name, &geom.interior, &[], &scalars);
}

/// **S3b — the additive source pass**: `cons += weight * S(u_stage)`, the
/// general (non-fused) source execution. dispatches the AOT-baked standalone
/// `{prefix}_source_with_{slug}{sfx}_{D}d` kernel (the `gen_source_apply` bake),
/// reading the source-eval state from the per-stage `u_stage` snapshot and the
/// add-base in-place from `cons` — see `symbi_discretize::gv::source_apply_gv`.
///
/// `weight` is the SSP stage weight `ac*dt` (the kernel's `dt` scalar). this is
/// bit-for-bit `ac*dt` identical to the term the fused stage adds, so a sim run
/// `plain-godunov + this pass` reproduces the fused run exactly, stage by stage and
/// over a whole trajectory. the binding's
/// scalars (`gm`, `xm_k`, `g_ext_k`, ...) + the lazily-declared centroid scalars
/// (`x_lo_k`, `dx_k`) cover every spec param — a missing one panics, so the
/// vocabulary mismatch surfaces in place of a zero-fill.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_source_apply<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    prefix: &str,
    binding: &FusedSourceBinding,
    weight: f64,
) where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let geom = &sim.geom;
    let sfx = gas_plane_suffix(geom, DOF);
    let name = format!("{prefix}_source_with_{}{sfx}_{D}d", binding.source_id);
    // the centroid reads face positions through the runtime axis map: the map's face-0 start and
    // its decade slope or first width, the binding the fused source stage reads
    let (x_lo_k, dx_k) = kernel_geom(&geom.x_lo, &geom.dx, &geom.maps, geom.coords, sim.motion.a);
    let scalars = scalars_for(&name, |bind| {
        match bind {
            // the name is `dt` but the value is the SSP stage weight ac*dt at this call site.
            ScalarBind::Ref(ScalarRef::Dt) => Sc::from_f64(weight),
            // lazily-declared centroid params (x_lo_k, dx_k).
            ScalarBind::Ref(sref) => geom_scalar(
                &x_lo_k,
                &dx_k,
                &sim.geom.maps,
                &sim.geom.index_offset,
                *sref,
            )
            .map(Sc::from_f64)
            .unwrap_or_else(|| {
                panic!("dispatch_source_apply: unexpected scalar {sref:?} for kernel '{name}'")
            }),
            // open spec scalars (gm, xm_k, g_ext_k, ...) — the spec's string-keyed map.
            ScalarBind::Spec(s) => binding
                .scalars
                .get(&**s)
                .map(|v| Sc::from_f64(*v))
                .unwrap_or_else(|| {
                    panic!(
                        "dispatch_source_apply: unexpected spec scalar '{s}' for kernel '{name}'"
                    )
                }),
        }
    });
    // the source manifest reads u_stage.* + cons.* and writes cons.* in place; the
    // `pre` arg is unused by this kernel (no prim.pre binding) — pass cons.den.
    dispatch_named(
        sim,
        &sim.fields.cons.den,
        None,
        0,
        &name,
        &geom.interior,
        &[],
        &scalars,
    );
}

/// **declarative fused-source binding** for a substrate kernel-set.
/// the kernel-set holds an `Option<FusedSourceBinding>`; when `Some`, `godunov_euler` /
/// `godunov_rk2` route through `dispatch_godunov_with_sources` (the AOT-baked fused
/// kernel); when `None`, the unfused `dispatch_godunov` (backwards-compat default).
///
/// the `source_id` slug must match an AOT-emitted variant from `symbi-aot/build.rs::
/// gen_godunov_euler_fused` for this regime/ndim (e.g., `"uniform_accel"`). `scalars`
/// covers every spec-declared scalar param the spec's `SourceProgram` declares
/// (`g_ext_k`, `gm`, `xm_k`, `body_radius`, ...) — a missing one surfaces as a panic at
/// `dispatch_godunov_with_sources`'s resolver, in place of a silent zero-fill.
#[derive(Clone, Debug)]
pub struct FusedSourceBinding {
    pub source_id: String,
    pub scalars: HashMap<String, f64>,
}

impl FusedSourceBinding {
    /// shorthand: `FusedSourceBinding::new("uniform_accel", &[("g_ext_0", -9.81)])`.
    pub fn new(source_id: impl Into<String>, scalars: &[(&str, f64)]) -> Self {
        Self {
            source_id: source_id.into(),
            scalars: scalars.iter().map(|(k, v)| (k.to_string(), *v)).collect(),
        }
    }

    /// construct from the `(source_id, scalar_pairs)` tuple
    /// `symbi_source_compile::SimulationLaws::derive_fused_binding()` returns. closes the
    /// data-driven loop: a `SimulationLaws` declaration becomes a substrate-ready
    /// binding without the caller hand-spelling param names.
    pub fn from_pair((source_id, pairs): (&'static str, Vec<(String, f64)>)) -> Self {
        Self {
            source_id: source_id.to_string(),
            scalars: pairs.into_iter().collect(),
        }
    }
}

/// route the godunov dispatch through the fused-source kernel if the kernel-set
/// has a binding configured, else through the unfused kernel. one chokepoint for
/// every regime's `godunov_euler` / `godunov_rk2` so each set stays a thin
/// declarative wrapper — `match &self.fused_source { ... }` lives here once for
/// every regime.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_godunov_maybe_fused<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    pre: &Field<Sc, D, Mem>,
    prefix: &str,
    dt: f64,
    a0: f64,
    ac: f64,
    eos_param: f64,
    fused_source: Option<&FusedSourceBinding>,
) where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    match fused_source {
        None => dispatch_godunov(sim, pre, prefix, dt, a0, ac, eos_param),
        Some(b) => {
            dispatch_godunov_with_sources(sim, pre, prefix, dt, a0, ac, &b.source_id, &b.scalars)
        }
    }
}

/// the baked kernel `dispatch_godunov` launches on `sim` for the regime `prefix`
pub fn godunov_kernel_name<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    prefix: &str,
) -> String
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    let geom = &sim.geom;
    let sfx = if matches!(prefix, "adiabatic" | "iso") {
        match symbi_discretize::kernel_slug::newtonian_lift_suffix(geom.coords, DOF, D) {
            "" => gas_plane_suffix(geom, DOF),
            lift => lift,
        }
    } else {
        gas_plane_suffix(geom, DOF)
    };
    // the spacetime tag: flat -> "", Schwarzschild -> "_schw" (the lapse-densitized GR kernel).
    // orthogonal to the spatial `sfx`.
    let st_sfx = spacetime_slug(geom.spacetime);
    format!("{prefix}_godunov_stage{sfx}{st_sfx}_{D}d")
}

/// the baked kernel `dispatch_godunov_with_sources` launches on `sim` for the source `source_id`
pub fn godunov_with_sources_kernel_name<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    prefix: &str,
    source_id: &str,
) -> String
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    let sfx = gas_plane_suffix(&sim.geom, DOF);
    format!("{prefix}_godunov_stage_with_{source_id}{sfx}_{D}d")
}

/// **fused-source godunov dispatch.** the same metadata-driven path as
/// `dispatch_godunov`, but selects the AOT-baked fused kernel
/// `{prefix}_godunov_{kind}_with_{source_id}{sfx}_{D}d` and feeds it the spec source's
/// scalar parameters (e.g., `g_ext_0 = -9.81` for `uniform_acceleration_sources`)
/// alongside the standard `dt` + geometry scalars.
///
/// `source_id` must match the AOT-emitted name suffix from
/// `symbi_aot::build.rs::gen_godunov_euler_fused` — e.g., `"uniform_accel"` for the
/// uniform_acceleration overlay family. `source_scalars` maps the spec's declared
/// scalar params (whatever names `build_source` declared — `g_ext_k`, `gm`, `xm_k`,
/// `body_radius`, etc.) to their per-step values. unknown / missing names panic via
/// `scalars_for`'s loud resolver, which surfaces the vocabulary mismatch at the call
/// site in place of a junk fill.
///
/// the buffer manifest still comes from the artifact (resolve_path on the fused
/// kernel's recorded bindings), so the same in-place cons.{den, mom_*, nrg} writes
/// + per-axis flux reads bind automatically; the fused variant extends the scalar
/// list alone, over the identical buffer set.
///
/// callers that want the unfused kernel keep using `dispatch_godunov`. one launch
/// replaces two (godunov + body_source) on the AOT-baked fused configs.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_godunov_with_sources<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    pre: &Field<Sc, D, Mem>,
    prefix: &str,
    dt: f64,
    a0: f64,
    ac: f64,
    source_id: &str,
    source_scalars: &HashMap<String, f64>,
) where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let geom = &sim.geom;
    let name = godunov_with_sources_kernel_name(sim, prefix, source_id);
    // map-aware: the kernel rebuilds face positions from (x_lo, dx, map kind), where `dx` is the
    // log decade-slope on a log axis. `kernel_geom` returns `physical_geom` verbatim without maps.
    let (x_lo_phys, dx_phys) = kernel_geom(
        &geom.x_lo,
        &geom.dx,
        &geom.maps,
        sim.geom.coords,
        sim.motion.a,
    );
    let scalars = scalars_for(&name, |bind| {
        match bind {
            ScalarBind::Ref(ScalarRef::Dt) => Sc::from_f64(dt),
            ScalarBind::Ref(ScalarRef::A0) => Sc::from_f64(a0),
            ScalarBind::Ref(ScalarRef::Ac) => Sc::from_f64(ac),
            ScalarBind::Ref(sref) => motion_scalar(&sim.motion, sim.geom.coords, D, *sref)
                .or_else(|| geom_scalar(&x_lo_phys, &dx_phys, &sim.geom.maps, &sim.geom.index_offset, *sref))
                .map(Sc::from_f64)
                .unwrap_or_else(|| panic!(
                    "dispatch_godunov_with_sources: unexpected scalar {sref:?} (not dt, not geom) for kernel '{name}'"
                )),
            // open spec scalars (g_ext_k, gm, xm_k, body_radius, ...).
            ScalarBind::Spec(s) => source_scalars.get(&**s)
                .map(|v| Sc::from_f64(*v))
                .unwrap_or_else(|| panic!(
                    "dispatch_godunov_with_sources: unexpected spec scalar '{s}' (not in source_scalars {:?}) for kernel '{name}'",
                    source_scalars.keys().collect::<Vec<_>>(),
                )),
        }
    });
    dispatch_named(sim, pre, None, 0, &name, &geom.interior, &[], &scalars);
}
