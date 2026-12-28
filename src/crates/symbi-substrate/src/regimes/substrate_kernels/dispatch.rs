// =============================================================================
// regimes/substrate_kernels/dispatch.rs
//
// bind field buffers and scalar parameters in the order recorded by the
// kernel manifest. the shared launch path and recovery checks live here.
// the child modules select the kernels for each physical operation.
//
// usage:
//   use crate::regimes::substrate_kernels::dispatch_flux;
// =============================================================================

mod body_sources;
mod cfl;
mod constraints;
mod excision;
mod feedback;
mod flux;
mod godunov;
mod ledger;
mod penalty;
mod shapes;
mod viscosity;

pub use body_sources::{
    dispatch_body_source, dispatch_body_source_face_work, dispatch_body_source_iso,
    dispatch_body_source_iso_closure, dispatch_body_source_wb, dispatch_godunov_with_body_source,
    shell_accretion_rates,
};
pub(crate) use cfl::composite_max_reduce;
pub use cfl::{
    body_gravity_limited_dt, body_peak_acceleration, cfl_wave_speed, gravity_limited_dt,
    wave_speed_kernel_name,
};
pub use constraints::{
    ConstraintParams, constraint_projection, fofc_exterior_mask, fofc_source_theta,
};
pub use excision::{
    dispatch_excise, dispatch_excise_finalize, dispatch_excise_sweep,
    dispatch_fofc_evidence_outside_sphere, dispatch_fofc_flag_unexcised, excise_pass_count_for,
};
pub use feedback::{dispatch_body_feedback, dispatch_body_feedback_iso};
pub(crate) use flux::{dispatch_flux_on, face_motion};
pub use flux::{
    FluxSpec, dispatch_flux, dispatch_flux_with_motion, face_flux_kernel_name,
    stationary_flux_applies,
};
pub use godunov::{
    FusedSourceBinding, dispatch_godunov, dispatch_godunov_maybe_fused,
    dispatch_godunov_with_sources, dispatch_source_apply, godunov_kernel_name,
    godunov_with_sources_kernel_name,
};
pub use ledger::{LedgerReduce, ledger_batch_dispatch, ledger_reduce};
pub use penalty::{dispatch_outward_wall, dispatch_penalize, dispatch_penalize_with_stiffness};
pub use viscosity::{
    AZIMUTHAL_SHEAR_SAFETY, adiabatic_alpha_nu_max, apply_azimuthal_shear,
    azimuthal_boundary_rates, azimuthal_shear_limit, azimuthal_shear_limited_dt,
    azimuthal_viscous_rate, dispatch_viscous, dispatch_viscous_alpha, dispatch_viscous_azimuthal,
};

use super::binding::{
    bind_by_manifest, bind_manifest, free_payload, kernel_bindings, resolve_path,
};
use super::params::{ScalarBind, geom_scalar, kernel_geom, motion_scalar, scalars_for};
use crate::regimes::substrate_gpu::field_max_reduce;
use symbi_algebra::{Domain, OrderedNumeric};
use symbi_carrier::Scalar;
use symbi_grid::Field;
use symbi_ir::{FieldBind, FieldRef, ScalarRef};
use symbi_sim::state::FieldStore;
use symbi_xpu::{MemorySpace, MemoryStorage};

/// the world axis a 2D penalization kernel's single torque slot books into
fn planar_torque_axis(coords: symbi_geometry::Geometry) -> usize {
    let coords = match coords {
        symbi_geometry::Geometry::Cartesian => symbi_discretize::Coords::Cartesian,
        symbi_geometry::Geometry::Spherical => symbi_discretize::Coords::Spherical,
        symbi_geometry::Geometry::Cylindrical => symbi_discretize::Coords::Cylindrical,
    };
    symbi_discretize::gv_penalize::planar_torque_world_axis(coords)
}

/// the FOFC admissible-boundary projection dispatch (GR-hydro): blend the spliced first-order
/// conserved toward the admissible stage-input anchor exactly onto partial-G, so every cell it touches
/// is admissible. field binds mirror `fofc_select` (x_* the live cons in place, us_* the stage input);
/// the metric + grid scalars resolve exactly as for the source-CFL. runs ahead of the freeze-count
/// c2p, so the freeze tier afterwards fires on a genuinely inadmissible anchor — an SSP-admissibility
/// violation, the real poison. curved GR-hydro only.
/// run a baked admissible-boundary projection with no diagnostic channels — the
/// curved-hydro (RHD) path, which books no ledger evidence.
pub fn fofc_project<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    prefix: &str,
    keying: symbi_discretize::kernel_slug::ChartKeying,
    eos_param: f64,
    u_stage: &symbi_sim::state::ConsFieldsGeneric<D, DOF, Mem, Sc>,
    cons: &symbi_sim::state::ConsFieldsGeneric<D, DOF, Mem, Sc>,
    prim: &symbi_sim::state::PrimFieldsGeneric<D, DOF, Mem, Sc>,
    bcell: Option<[&Field<Sc, D, Mem>; 3]>,
) where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let geom = &sim.geom;
    let chart =
        symbi_discretize::kernel_slug::fofc_project_chart(keying, geom.coords, &geom.axes, DOF, D);
    let name = symbi_discretize::kernel_slug::fofc_project_name(prefix, chart, geom.spacetime, D);
    fofc_project_named(sim, name, eos_param, u_stage, cons, prim, bcell, &[]);
}

/// run the GRMHD admissible-boundary projection and reduce its diagnostic
/// channels into the projection-ledger receipt. the baked kernel emits the
/// four diagnostic outputs (`xd_theta`, `xd_d_den`, `xd_d_nrg_seg`,
/// `xd_d_nrg_raise`) alongside the candidate writes; this binds scratch for
/// them, runs the kernel, and — on host memory — reduces the interior into a
/// [`symbi_sim::projection_ledger::ProjectionReceipt`] the caller returns for the sim to book. a device run
/// writes the diagnostics and returns `None`: the ledger is a host evidence
/// diagnostic, so no per-substage device reduction runs.
pub fn fofc_project_ledger<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    prefix: &str,
    keying: symbi_discretize::kernel_slug::ChartKeying,
    eos_param: f64,
    u_stage: &symbi_sim::state::ConsFieldsGeneric<D, DOF, Mem, Sc>,
    cons: &symbi_sim::state::ConsFieldsGeneric<D, DOF, Mem, Sc>,
    prim: &symbi_sim::state::PrimFieldsGeneric<D, DOF, Mem, Sc>,
    bcell: Option<[&Field<Sc, D, Mem>; 3]>,
) -> Option<symbi_sim::projection_ledger::ProjectionReceipt>
where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let geom = &sim.geom;
    // the chart segment is derived from the grid: a caller that types it by hand gets to
    // type it wrong, and both of them did. the caller states which grid property its family
    // keys on, a two-valued choice the type system carries. the name itself is built by the
    // same function the bake calls.
    let chart =
        symbi_discretize::kernel_slug::fofc_project_chart(keying, geom.coords, &geom.axes, DOF, D);
    let name = symbi_discretize::kernel_slug::fofc_project_name(prefix, chart, geom.spacetime, D);
    let diag: [Field<Sc, D, Mem>; 4] =
        std::array::from_fn(|_| Field::zeros(&geom.allocated).expect("projection diag field"));
    let extra: Vec<(&str, &Field<Sc, D, Mem>)> = vec![
        ("xd_theta", &diag[0]),
        ("xd_d_den", &diag[1]),
        ("xd_d_nrg_seg", &diag[2]),
        ("xd_d_nrg_raise", &diag[3]),
    ];
    fofc_project_named(sim, name, eos_param, u_stage, cons, prim, bcell, &extra);
    if Mem::IS_DEVICE_ACCESSIBLE {
        return None;
    }
    let views: [_; 4] = std::array::from_fn(|k| diag[k].view());
    let (mut theta, mut d_den, mut d_seg, mut d_raise) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for c in geom.interior.iter() {
        theta.push((*views[0].at(c)).to_f64());
        d_den.push((*views[1].at(c)).to_f64());
        d_seg.push((*views[2].at(c)).to_f64());
        d_raise.push((*views[3].at(c)).to_f64());
    }
    Some(symbi_sim::projection_ledger::receipt_from_diagnostics(
        &theta, &d_den, &d_seg, &d_raise,
    ))
}

/// the projection dispatch body, shared by the production door above and the
/// anchor-experiment dispatch (which supplies its own kernel name plus the
/// diagnostic-channel slots).
#[allow(clippy::too_many_arguments)]
pub(crate) fn fofc_project_named<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    name: String,
    eos_param: f64,
    u_stage: &symbi_sim::state::ConsFieldsGeneric<D, DOF, Mem, Sc>,
    cons: &symbi_sim::state::ConsFieldsGeneric<D, DOF, Mem, Sc>,
    prim: &symbi_sim::state::PrimFieldsGeneric<D, DOF, Mem, Sc>,
    bcell: Option<[&Field<Sc, D, Mem>; 3]>,
    extra_slots: &[(&str, &Field<Sc, D, Mem>)],
) where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let geom = &sim.geom;
    // the typed cell-centered B `BCell(k)` and the stage-input primitive gas state
    // (`PrimRho` / `PrimVel(k)` / `PrimPre`, the eulerian-rebuilt anchor's source) bind by
    // variant; the free scratch slots are x_* -> live cons (read + write in place), us_* ->
    // stage input (read), and the per-site diagnostic channels. the cell B is read-only: the
    // magnetized residual needs the field, and constrained transport owns the staggered
    // value shared with the neighbor, so the blend leaves it fixed and div(B) survives.
    let slot = |b: &FieldBind| -> &Field<Sc, D, Mem> {
        match b {
            FieldBind::Ref(FieldRef::BCell(k)) => bcell.unwrap_or_else(|| {
                panic!(
                    "fofc_project: kernel '{name}' reads '{}' but no cell-B was supplied — the \
                     magnetized admissibility residual requires it",
                    b.name()
                )
            })[*k as usize],
            FieldBind::Ref(FieldRef::PrimRho) => &prim.rho,
            FieldBind::Ref(FieldRef::PrimVel(k)) => &prim.vel[*k as usize],
            FieldBind::Ref(FieldRef::PrimPre) => {
                prim.pre_field().expect("fofc_project: pressure field")
            }
            other => {
                let s = free_payload("fofc_project", other);
                if let Some((_, f)) = extra_slots.iter().find(|(k, _)| *k == s) {
                    f
                } else if let Some(c) = s.strip_prefix("us_") {
                    crate::regimes::fofc::fofc_comp(u_stage, prim, c)
                } else if let Some(c) = s.strip_prefix("x_") {
                    crate::regimes::fofc::fofc_comp(cons, prim, c)
                } else {
                    panic!("fofc_project: unknown slot '{s}'")
                }
            }
        }
    };
    // metric mass/spin + grid scalars, resolved as in cfl_wave_speed.
    let (x_lo_phys, dx_phys) =
        kernel_geom(&geom.x_lo, &geom.dx, &geom.maps, geom.coords, sim.motion.a);
    let resolve = |bind: &ScalarBind| -> Sc {
        let sref = match bind {
            ScalarBind::Ref(sref) => sref,
            other => panic!("fofc_project: unexpected spec scalar {other:?}"),
        };
        match *sref {
            ScalarRef::SchwarzschildMass => Sc::from_f64(
                geom.spacetime_scalars
                    .iter()
                    .find(|(n, _)| n == "schwarzschild_mass")
                    .map(|(_, v)| *v)
                    .expect("fofc_project: needs schwarzschild_mass"),
            ),
            ScalarRef::KerrSpin => Sc::from_f64(
                geom.spacetime_scalars
                    .iter()
                    .find(|(n, _)| n == "kerr_spin")
                    .map(|(_, v)| *v)
                    .expect("fofc_project: needs kerr_spin"),
            ),
            ScalarRef::Gamma => Sc::from_f64(eos_param),
            other => Sc::from_f64(
                motion_scalar(&sim.motion, geom.coords, D, other)
                    .or_else(|| {
                        geom_scalar(&x_lo_phys, &dx_phys, &geom.maps, &geom.index_offset, other)
                    })
                    .unwrap_or_else(|| panic!("fofc_project: unexpected scalar {other:?}")),
            ),
        }
    };
    let scalars = scalars_for(&name, &resolve);
    let (inputs, outputs) = bind_by_manifest(&name, slot);
    super::exec::dispatch_fields_each::<Sc, Mem, D>(
        &name,
        &geom.interior,
        &inputs,
        &outputs,
        &[],
        &scalars,
    );
}

/// probe the density finiteness over the allocated domain (interior + ghosts) via the
/// `state_finite_{D}d` kernel; returns `false` if any zone is non-finite. the fail-loud backstop that
/// survives FOFC recovery — FOFC keeps the interior finite, and this covers the ghost band. the
/// probe reads the allocated domain less a covered core no evolved cell reads
/// (`CompositeOwnership::decision_excluded`).
pub fn state_finite_over_allocated<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    pre: &Field<Sc, D, Mem>,
    scratch: &Field<Sc, D, Mem>,
) -> bool
where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let name = format!("state_finite_{D}d");
    dispatch_named(
        sim,
        pre,
        Some(scratch),
        0,
        &name,
        &sim.geom.allocated,
        &[],
        &[],
    );
    sim.composite_ownership
        .decision_regions(&sim.geom.allocated)
        .iter()
        .map(|region| field_max_reduce(scratch, region))
        .fold(f64::NEG_INFINITY, f64::max)
        <= 0.5
}

/// every stage-local field a kernel reads must have been written by an earlier dispatch of the
/// same stage; every one it writes joins the ledger. see `FieldRef::is_stage_local` for which
/// fields those are and why the persistent ones are exempt.
///
/// this catches a case that survives a name-level coverage gate: both the producer kernel and the
/// consumer kernel exist, and the substrate elected to skip the producer for this configuration.
/// the consumer then reads a zero-initialized buffer, which for a wave-speed pair means an HLL fan
/// with zero dissipation — the run continues, every kernel present, on a silently non-dissipative
/// sweep that grows a grid-scale checkerboard many dynamical times later.
///
/// debug builds only: it is a bug detector, and the physics stands on its own invariants, so the
/// per-dispatch set operations stay out of a production step.
#[cfg(debug_assertions)]
fn audit_stage_local_reads<'a, const D: usize, const DOF: usize, Mem, Sc>(
    sim: &'a FieldStore<D, DOF, Mem, Sc>,
    name: &str,
    bindings: &[(symbi_ir::FieldRef, bool)],
    mut resolve: impl FnMut(symbi_ir::FieldRef) -> &'a Field<Sc, D, Mem>,
) where
    Sc: Scalar + OrderedNumeric,
    Mem: MemoryStorage,
{
    // the buffer's own address is the identity: the several wire names for one field
    // (`prim.mag[k]` / `bcell[k]` / `cons.mag_k`) all resolve to that one reference, so aliases
    // compare equal without a canonical spelling.
    let id = |f: &Field<Sc, D, Mem>| f as *const _ as usize;
    let mut ledger = sim.workspace.stage_writes.lock().unwrap();
    // the ledger exists for the duration of a stage; outside one, the check has no window.
    let Some(written) = ledger.as_mut() else {
        return;
    };
    for &(fref, is_output) in bindings {
        if is_output || !fref.is_stage_local() {
            continue;
        }
        assert!(
            written.contains(&id(resolve(fref))),
            "'{name}' reads the stage-local field {fref:?}, which nothing has written this stage. \
             the pass that produces it did not run for this configuration, so the kernel is \
             consuming a zero-initialized buffer"
        );
    }
    for &(fref, is_output) in bindings {
        if is_output {
            written.insert(id(resolve(fref)));
        }
    }
}

#[cfg(not(debug_assertions))]
#[inline(always)]
fn audit_stage_local_reads<'a, const D: usize, const DOF: usize, Mem, Sc>(
    _sim: &'a FieldStore<D, DOF, Mem, Sc>,
    _name: &str,
    _bindings: &[(symbi_ir::FieldRef, bool)],
    _resolve: impl FnMut(symbi_ir::FieldRef) -> &'a Field<Sc, D, Mem>,
) where
    Sc: Scalar + OrderedNumeric,
    Mem: MemoryStorage,
{
}

/// bind a kernel's buffers by its recorded manifest, then dispatch. the buffer order +
/// input/output split come from the artifact (`kernel_bindings`), so no caller hand-builds
/// a per-kernel layout. `exec` is the kernel's iteration domain; `pre`/`scratch`/`dir` feed
/// `resolve_path` for the non-sim-field buffers.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_named<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    pre: &Field<Sc, D, Mem>,
    scratch: Option<&Field<Sc, D, Mem>>,
    dir: usize,
    name: &str,
    exec: &Domain<D>,
    ints: &[i32],
    scalars: &[Sc],
) where
    Sc: Scalar + OrderedNumeric,
    Mem: MemoryStorage,
{
    let bindings = kernel_bindings(name);
    let (inputs, outputs) = bind_manifest(&bindings, |fref| {
        resolve_path(sim, Some(pre), scratch, dir, fref)
    });
    audit_stage_local_reads(sim, name, &bindings, |fref| {
        resolve_path(sim, Some(pre), scratch, dir, fref)
    });
    // per-buffer layout: every buffer's (lo, extent, vol) comes from its own `Field::domain()`
    // inside `dispatch_fields_each` — bit-identical to a shared layout for cell-centered fields
    // (where `f.domain() == sim.geom.allocated`), and what lets a staggered field (the CT
    // `bface[dir]`, whose domain differs) bind by the same manifest path as every cell field.
    // this is the structural cure: the manifest orders every buffer list and each dispatch reads
    // its layout per buffer. `dispatch_fields_each` carries the target-aware
    // cover/whole policy internally (host block-split when a serial twin exists; one whole launch
    // on device), so the scheduling seam is unchanged.
    super::exec::dispatch_fields_each::<Sc, Mem, D>(name, exec, &inputs, &outputs, ints, scalars);
}

/// the stage recovery's status over the store's decision cells, reduced where the status lives:
/// the largest recovery code, zero when every cell recovered
pub fn recovery_status<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
) -> u8
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    symbi_exec::engine::device_sync::<Mem>();
    sim.composite_ownership
        .decision_regions(&sim.geom.interior)
        .iter()
        .map(|region| symbi_exec::engine::field_reduce(&sim.fields.c2p_error, region, symbi_ir::emit::ReductionOp::Max))
        .fold(0.0, f64::max) as u8
}
