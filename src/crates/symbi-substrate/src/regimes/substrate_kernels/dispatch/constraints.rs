// =============================================================================
// constraints.rs
//
// bind projection parameters and correction masks for constrained cells.
//
// usage:
//   conserved_component(state, suffix, context);
// =============================================================================

use super::super::binding::{bind_by_manifest, free_payload};
use super::super::layout::spacetime_slug;
use super::super::params::{ScalarBind, geom_scalar, kernel_geom, motion_scalar, scalars_for};
use symbi_algebra::OrderedNumeric;
use symbi_carrier::Scalar;
use symbi_grid::Field;
use symbi_ir::{FieldBind, FieldRef, ScalarRef};
use symbi_sim::state::FieldStore;
use symbi_xpu::MemoryStorage;

/// compute the grmhd geometric-source replay fraction from a source-free low-order
/// anchor and the corresponding full-source candidate. the output is the per-cell
/// `theta` field consumed through the weighted Godunov kernel's scratch binding.
fn conserved_component<'a, const D: usize, const DOF: usize, Mem, Sc>(
    state: &'a symbi_sim::state::ConsFieldsGeneric<D, DOF, Mem, Sc>,
    suffix: &str,
    context: &str,
) -> &'a Field<Sc, D, Mem>
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    if suffix == "den" {
        &state.den
    } else if suffix == "nrg" {
        state
            .nrg_field()
            .expect("grmhd source theta requires energy")
    } else if let Some(raw) = suffix.strip_prefix("mom_") {
        let kk: usize = raw
            .parse()
            .unwrap_or_else(|_| panic!("fofc_source_theta: bad momentum slot '{context}'"));
        &state.mom[kk]
    } else {
        panic!("fofc_source_theta: unknown conserved slot '{context}'")
    }
}

pub fn fofc_source_theta<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    anchor: &symbi_sim::state::ConsFieldsGeneric<D, DOF, Mem, Sc>,
    candidate: &symbi_sim::state::ConsFieldsGeneric<D, DOF, Mem, Sc>,
    bcell: [&Field<Sc, D, Mem>; 3],
    theta: &Field<Sc, D, Mem>,
) where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let geom = &sim.geom;
    let sfx = super::super::mhd_geom_suffix(geom.coords, &geom.axes);
    let name = format!(
        "rmhd_fofc_source_theta{sfx}{}_{D}d",
        spacetime_slug(geom.spacetime)
    );
    // the cell-centered B binds by its typed `BCell(k)`; the anchor `a_*`, candidate `x_*`,
    // and `theta` slots are free scratch.
    let slot = |b: &FieldBind| -> &Field<Sc, D, Mem> {
        if let FieldBind::Ref(FieldRef::BCell(kk)) = b {
            return bcell[*kk as usize];
        }
        let path = free_payload("fofc_source_theta", b);
        if let Some(suffix) = path.strip_prefix("a_") {
            conserved_component(anchor, suffix, path)
        } else if let Some(suffix) = path.strip_prefix("x_") {
            conserved_component(candidate, suffix, path)
        } else if path == "theta" {
            theta
        } else {
            panic!("fofc_source_theta: unknown slot '{path}'")
        }
    };
    let (x_lo_phys, dx_phys) =
        kernel_geom(&geom.x_lo, &geom.dx, &geom.maps, geom.coords, sim.motion.a);
    let resolve = |bind: &ScalarBind| -> Sc {
        let ScalarBind::Ref(sref) = bind else {
            panic!("fofc_source_theta: unexpected spec scalar {bind:?}");
        };
        match *sref {
            ScalarRef::SchwarzschildMass => Sc::from_f64(
                geom.spacetime_scalars
                    .iter()
                    .find(|(name, _)| name == "schwarzschild_mass")
                    .map(|(_, value)| *value)
                    .expect("fofc_source_theta: needs schwarzschild_mass"),
            ),
            ScalarRef::KerrSpin => Sc::from_f64(
                geom.spacetime_scalars
                    .iter()
                    .find(|(name, _)| name == "kerr_spin")
                    .map(|(_, value)| *value)
                    .expect("fofc_source_theta: needs kerr_spin"),
            ),
            other => Sc::from_f64(
                motion_scalar(&sim.motion, geom.coords, D, other)
                    .or_else(|| {
                        geom_scalar(&x_lo_phys, &dx_phys, &geom.maps, &geom.index_offset, other)
                    })
                    .unwrap_or_else(|| panic!("fofc_source_theta: unexpected scalar {other:?}")),
            ),
        }
    };
    let scalars = scalars_for(&name, &resolve);
    let (inputs, outputs) = bind_by_manifest(&name, slot);
    super::super::exec::dispatch_fields_each::<Sc, Mem, D>(
        &name,
        &geom.interior,
        &inputs,
        &outputs,
        &[],
        &scalars,
    );
}

/// the state-constraint projection dispatch: enforce the whole declared family in one operation.
///
/// binds `a_*` to the admissible anchor (the stage input), `x_*` to the live candidate (projected in
/// place), `bc_*` to the cell-centered B the magnetized residual reads and leaves fixed, and writes
/// the joint blend `theta` plus the `binding` member index for the per-constraint injection budget.
///
/// each member's parameter arrives as a runtime scalar, so one baked kernel serves every
/// configuration. neutral values (`f_min = 0`, `sigma_max = +inf`, `den_min = 0`) leave a member
/// declared, applicable and reporting a real residual while it stays slack — a state deliberately
/// distinct from a member that structurally sits outside the regime.
#[allow(clippy::too_many_arguments)]
pub fn constraint_projection<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    anchor: &symbi_sim::state::ConsFieldsGeneric<D, DOF, Mem, Sc>,
    candidate: &symbi_sim::state::ConsFieldsGeneric<D, DOF, Mem, Sc>,
    bcell: [&Field<Sc, D, Mem>; 3],
    theta: &Field<Sc, D, Mem>,
    binding: &Field<Sc, D, Mem>,
    floors: ConstraintParams,
) where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let geom = &sim.geom;
    let sfx = super::super::mhd_geom_suffix(geom.coords, &geom.axes);
    let name = format!(
        "rmhd_constraint_projection{sfx}{}_{D}d",
        spacetime_slug(geom.spacetime)
    );
    // the cell-centered B binds by its typed `BCell(k)`; the anchor `a_*`, candidate `x_*`,
    // `theta`, and `binding` slots are free scratch.
    let slot = |b: &FieldBind| -> &Field<Sc, D, Mem> {
        if let FieldBind::Ref(FieldRef::BCell(kk)) = b {
            return bcell[*kk as usize];
        }
        let path = free_payload("constraint_projection", b);
        if let Some(c) = path.strip_prefix("a_") {
            conserved_component(anchor, c, path)
        } else if let Some(c) = path.strip_prefix("x_") {
            conserved_component(candidate, c, path)
        } else if path == "theta" {
            theta
        } else if path == "binding" {
            binding
        } else {
            panic!("constraint_projection: unknown slot '{path}'")
        }
    };
    let (x_lo_phys, dx_phys) =
        kernel_geom(&geom.x_lo, &geom.dx, &geom.maps, geom.coords, sim.motion.a);
    let metric_scalar = |name: &str| -> f64 {
        geom.spacetime_scalars
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| *value)
            .unwrap_or_else(|| panic!("constraint_projection: needs {name}"))
    };
    let resolve = |bind: &ScalarBind| -> Sc {
        match bind {
            ScalarBind::Spec(key) if &**key == "floor_temperature" => {
                Sc::from_f64(floors.floor_temperature)
            }
            ScalarBind::Spec(key) if &**key == "ceiling_magnetization" => {
                Sc::from_f64(floors.ceiling_magnetization)
            }
            ScalarBind::Spec(key) if &**key == "floor_density" => {
                Sc::from_f64(floors.floor_density)
            }
            ScalarBind::Ref(ScalarRef::SchwarzschildMass) => {
                Sc::from_f64(metric_scalar("schwarzschild_mass"))
            }
            ScalarBind::Ref(ScalarRef::KerrSpin) => Sc::from_f64(metric_scalar("kerr_spin")),
            ScalarBind::Ref(sref) => Sc::from_f64(
                motion_scalar(&sim.motion, geom.coords, D, *sref)
                    .or_else(|| {
                        geom_scalar(&x_lo_phys, &dx_phys, &geom.maps, &geom.index_offset, *sref)
                    })
                    .unwrap_or_else(|| panic!("constraint_projection: unexpected scalar {sref:?}")),
            ),
            other => panic!("constraint_projection: unexpected scalar {other:?}"),
        }
    };
    let scalars = scalars_for(&name, &resolve);
    let (inputs, outputs) = bind_by_manifest(&name, slot);
    super::super::exec::dispatch_fields_each::<Sc, Mem, D>(
        &name,
        &geom.interior,
        &inputs,
        &outputs,
        &[],
        &scalars,
    );
}

/// the run's declared constraint parameters. neutral by default: a floor applies once a caller asks
/// for it, so every floor in force is one the run declared.
#[derive(Clone, Copy, Debug)]
pub struct ConstraintParams {
    /// minimum `p / rho`. numerical (stands in for truncation error); 0 disables.
    pub floor_temperature: f64,
    /// maximum `|B|^2 / rho`; +inf disables.
    pub ceiling_magnetization: f64,
    /// minimum rest-mass density. a physical model term (vacuum), distinct from the numerical
    /// aids above; 0 disables.
    pub floor_density: f64,
}

impl Default for ConstraintParams {
    fn default() -> Self {
        Self {
            floor_temperature: 0.0,
            ceiling_magnetization: f64::INFINITY,
            floor_density: 0.0,
        }
    }
}

/// drop the causally disconnected cells from an anchor-failure mask: nothing inside the outer
/// horizon reaches the exterior, and an excised cell is frozen at the vacuum floor the horizon
/// fill writes, so neither says anything about whether the timestep was admissible. the
/// threshold is `max(r_+, r_exc)` on the kerr-schild radius — the same surface the
/// source-admissibility CFL masks on, so the veto and the timestep bound agree cell for cell.
pub fn fofc_exterior_mask<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    r_exc: f64,
    bad: &Field<Sc, D, Mem>,
    exterior: &Field<Sc, D, Mem>,
) where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let geom = &sim.geom;
    let sfx = super::super::mhd_geom_suffix(geom.coords, &geom.axes);
    let name = format!(
        "rmhd_fofc_exterior{sfx}{}_{D}d",
        spacetime_slug(geom.spacetime)
    );
    let (x_lo_phys, dx_phys) =
        kernel_geom(&geom.x_lo, &geom.dx, &geom.maps, geom.coords, sim.motion.a);
    let metric_scalar = |name: &str| -> f64 {
        geom.spacetime_scalars
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| *value)
            .unwrap_or_else(|| panic!("fofc_exterior_mask: needs {name}"))
    };
    let resolve = |bind: &ScalarBind| -> Sc {
        match bind {
            ScalarBind::Spec(name) if &**name == "excision_radius" => Sc::from_f64(r_exc),
            ScalarBind::Ref(ScalarRef::SchwarzschildMass) => {
                Sc::from_f64(metric_scalar("schwarzschild_mass"))
            }
            ScalarBind::Ref(ScalarRef::KerrSpin) => Sc::from_f64(metric_scalar("kerr_spin")),
            ScalarBind::Ref(sref) => Sc::from_f64(
                motion_scalar(&sim.motion, geom.coords, D, *sref)
                    .or_else(|| {
                        geom_scalar(&x_lo_phys, &dx_phys, &geom.maps, &geom.index_offset, *sref)
                    })
                    .unwrap_or_else(|| panic!("fofc_exterior_mask: unexpected scalar {sref:?}")),
            ),
            other => panic!("fofc_exterior_mask: unexpected scalar {other:?}"),
        }
    };
    let scalars = scalars_for(&name, &resolve);
    // both slots are free scratch.
    let slot = |b: &FieldBind| match free_payload("fofc_exterior_mask", b) {
        "bad" => bad,
        "exterior" => exterior,
        path => panic!("fofc_exterior_mask: unknown slot '{path}'"),
    };
    let (inputs, outputs) = bind_by_manifest(&name, slot);
    super::super::exec::dispatch_fields_each::<Sc, Mem, D>(
        &name,
        &geom.interior,
        &inputs,
        &outputs,
        &[],
        &scalars,
    );
}
