// =============================================================================
// body_sources.rs
//
// apply body source terms to the gas and measure shell accretion.
//
// usage:
//   dispatch_body_source(sim, dt, gamma);
// =============================================================================

use super::super::params::{
    ScalarBind, body_scalar, geom_scalar, kernel_geom, motion_scalar, resolve_body_scalars,
    scalars_for,
};
use super::cfl::gas_plane_suffix;
use super::dispatch_named;
use symbi_algebra::OrderedNumeric;
use symbi_carrier::Scalar;
use symbi_grid::Field;
use symbi_ir::ScalarRef;
use symbi_sim::state::FieldStore;
use symbi_xpu::MemoryStorage;

/// the GR horizon accretion diagnostic: run the shell-flux emit `shell_{quantity}_flux[_kerr]_{D}d`
/// over the per-cell outward boundary flux of `Omega = { r_ks < diagnostic_radius }` and add the
/// interior's contributions exactly. returns the partial of rest mass and covariant (killing)
/// energy per unit time leaving through the diagnostic shell; the accretion rate is its negation.
/// the `mass_flux` / `nrg_flux` fields are the ones the godunov just consumed, so the diagnostic is
/// divergence-theorem-consistent with the flow the scheme applied -- and with the covariant energy,
/// `edot` is `diagnostic_radius`-invariant at steady state. cartesian kerr-schild, either spin.
pub fn shell_accretion_rates<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    pre: &Field<Sc, D, Mem>,
    scratch: &Field<Sc, D, Mem>,
    diagnostic_radius: f64,
) -> symbi_sim::driver::HorizonPartial
where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let geom = &sim.geom;
    let (x_lo_phys, dx_phys) =
        kernel_geom(&geom.x_lo, &geom.dx, &geom.maps, geom.coords, sim.motion.a);
    let resolve = |bind: &ScalarBind| -> Sc {
        match bind {
            ScalarBind::Spec(sp) if &**sp == "diagnostic_radius" => Sc::from_f64(diagnostic_radius),
            ScalarBind::Ref(ScalarRef::KerrSpin) => Sc::from_f64(
                geom.spacetime_scalars
                    .iter()
                    .find(|(n, _)| n == "kerr_spin")
                    .map(|(_, v)| *v)
                    .unwrap_or(0.0),
            ),
            ScalarBind::Ref(sref) => Sc::from_f64(
                motion_scalar(&sim.motion, geom.coords, D, *sref)
                    .or_else(|| {
                        geom_scalar(&x_lo_phys, &dx_phys, &geom.maps, &geom.index_offset, *sref)
                    })
                    .unwrap_or_else(|| panic!("shell_accretion: unexpected scalar {sref:?}")),
            ),
            other => panic!("shell_accretion: unexpected spec scalar {other:?}"),
        }
    };
    let chart = if sim.geom.spacetime == symbi_geometry::Spacetime::KerrKS {
        "_kerr"
    } else {
        ""
    };
    let mut partial = symbi_sim::driver::HorizonPartial::default();
    for quantity in ["mass", "nrg"] {
        let name = format!("shell_{quantity}_flux{chart}_{D}d");
        let scalars = scalars_for(&name, &resolve);
        dispatch_named(
            sim,
            pre,
            Some(scratch),
            0,
            &name,
            &geom.interior,
            &[],
            &scalars,
        );
        // the emit writes the outward contribution; the exact sum telescopes to the net outward
        // flux through the shell, the same for every partition of the interior
        let sum = symbi_exec::engine::field_sum_exact(
            scratch
                .host()
                .expect("the horizon shell's exact sum runs on host-dereferenceable storage"),
            &geom.interior,
        );
        match quantity {
            "mass" => partial.mass = sum,
            _ => partial.nrg = sum,
        }
    }
    partial
}

/// the well-balanced forward body source: gravity as the (curvilinear: area-weighted)
/// equilibrium-pressure difference at the cell faces, paired with the balanced
/// reconstruction per chart (gravity-only -- the production drain lives in the
/// penalization stack, whose kernels are untouched by balance).
pub fn dispatch_body_source_wb<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    dt: f64,
    gamma: f64,
    reach: i64,
) where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    assert!(
        !sim.has_passive_scalar(),
        "the well-balanced body source carries no dye drain: it is gravity-only, and a dyed \
         run would silently keep its dye where the analytic source drains it"
    );
    let chart = symbi_discretize::kernel_slug::coord_suffix(sim.geom.coords);
    let name = format!("body_source_wb{chart}_{D}d_r{reach}");
    let scalars = resolve_body_scalars(sim, dt, gamma, &name);
    let pre = sim
        .fields
        .prim
        .pre_field()
        .expect("adiabatic body source needs prim.pre");
    dispatch_named(sim, pre, None, 0, &name, &sim.geom.interior, &[], &scalars);
}

pub fn dispatch_body_source<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    dt: f64,
    gamma: f64,
) where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let sfx = gas_plane_suffix(&sim.geom, DOF);
    // the dyed twin drains `cons.chi` by the same factor it drains `cons.den`, so a sink swallows
    // gas and its dye together and the surviving concentration is unchanged.
    let dye = if sim.has_passive_scalar() {
        "_dyed"
    } else {
        ""
    };
    let name = format!("body_source{sfx}{dye}_{D}d");
    let scalars = resolve_body_scalars(sim, dt, gamma, &name);
    // the kernel reads no prim.pre; pass cons.den as the (unused) pre override.
    dispatch_named(
        sim,
        &sim.fields.cons.den,
        None,
        0,
        &name,
        &sim.geom.interior,
        &[],
        &scalars,
    );
}

/// the body pass of a single static potential on an adiabatic axisymmetric plane: the momentum
/// source of [`dispatch_body_source`] with gravity's energy work taken from this stage's face mass
/// fluxes. reads `flux[d].den` on the cell's own faces, so the flux pass of the same stage precedes
/// it; the operator has no reduction and needs no synchronization of its own.
pub fn dispatch_body_source_face_work<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    dt: f64,
    gamma: f64,
) where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let name = format!(
        "body_source_face_work{}_{D}d",
        gas_plane_suffix(&sim.geom, DOF)
    );
    let scalars = resolve_body_scalars(sim, dt, gamma, &name);
    dispatch_named(
        sim,
        &sim.fields.cons.den,
        None,
        0,
        &name,
        &sim.geom.interior,
        &[],
        &scalars,
    );
}

/// isothermal forward body source: like `dispatch_body_source` but the kernel reads
/// `prim.pre` (= cs^2(x)*rho) for the sound speed and updates only den/mom (no energy).
/// `pre` is the substrate's iso pressure field, bound as the `prim.pre` override.
pub fn dispatch_body_source_iso<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    pre: &Field<Sc, D, Mem>,
    dt: f64,
) where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let sfx = gas_plane_suffix(&sim.geom, DOF);
    let name = format!("body_source_iso{sfx}_{D}d");
    // the iso kernel declares dt + grid + per-body scalars only (cs comes from the
    // prim.pre field, so gamma stays out of the manifest); `resolve_body_scalars`
    // walks the manifest and resolves exactly what is declared.
    let scalars = resolve_body_scalars(sim, dt, 0.0, &name);
    dispatch_named(sim, pre, None, 0, &name, &sim.geom.interior, &[], &scalars);
}

/// isothermal forward body source of a gas that stores no pressure (isothermal MHD): like
/// `dispatch_body_source_iso` with the sound speed read from the closure field `iso.cs2`.
/// cartesian charts.
pub fn dispatch_body_source_iso_closure<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    dt: f64,
) where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    assert_eq!(
        sim.geom.coords,
        symbi_geometry::Geometry::Cartesian,
        "the closure-field isothermal body source is baked for cartesian charts"
    );
    let name = format!("body_source_iso_closure_{D}d");
    let scalars = resolve_body_scalars(sim, dt, 0.0, &name);
    // the kernel reads no prim.pre; pass cons.den as the (unused) pre override.
    dispatch_named(
        sim,
        &sim.fields.cons.den,
        None,
        0,
        &name,
        &sim.geom.interior,
        &[],
        &scalars,
    );
}

/// dispatch the immersed-body-fused godunov stage `{prefix}_godunov_stage_with_body_source...`:
/// gravity + accretion are folded into the godunov update (additive convention, `ac*dt` weight) —
/// a single launch carrying the body source. resolves the stage scalars (dt/a0/ac/motion/geom) +
/// the EOS param (`gamma` adiabatic / `cs` iso) + the per-body params from the live side-car (the
/// bodies move, so this reads their current state each step, keeping the binding fresh).
pub fn dispatch_godunov_with_body_source<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    pre: &Field<Sc, D, Mem>,
    prefix: &str,
    dt: f64,
    a0: f64,
    ac: f64,
    eos_param: f64,
) where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let geom = &sim.geom;
    let sfx = gas_plane_suffix(geom, DOF);
    let name = format!("{prefix}_godunov_stage_with_body_source{sfx}_{D}d");
    let (x_lo_phys, dx_phys) =
        kernel_geom(&geom.x_lo, &geom.dx, &geom.maps, geom.coords, sim.motion.a);
    let bodies = sim.immersed.as_ref().map(|im| &im.bodies);
    let scalars = scalars_for(&name, |bind| {
        let v: f64 = match bind {
            ScalarBind::Ref(ScalarRef::Dt) => dt,
            ScalarBind::Ref(ScalarRef::A0) => a0,
            ScalarBind::Ref(ScalarRef::Ac) => ac,
            ScalarBind::Ref(ScalarRef::Gamma) | ScalarBind::Ref(ScalarRef::Cs) => eos_param,
            ScalarBind::Ref(ScalarRef::Body { idx, field }) => {
                if matches!(field, symbi_ir::BodyScalar::Sink)
                    && super::super::params::penalize_owns_accretion::<D, DOF, Mem, Sc>(sim)
                {
                    0.0
                } else {
                    body_scalar::<D>(bodies, *idx, *field)
                }
            }
            ScalarBind::Ref(sref) => motion_scalar(&sim.motion, geom.coords, D, *sref)
                .or_else(|| {
                    geom_scalar(
                        &x_lo_phys,
                        &dx_phys,
                        &sim.geom.maps,
                        &sim.geom.index_offset,
                        *sref,
                    )
                })
                .unwrap_or_else(|| {
                    panic!(
                        "dispatch_godunov_with_body_source: unexpected scalar {sref:?} for '{name}'"
                    )
                }),
            ScalarBind::Spec(s) => {
                panic!(
                    "dispatch_godunov_with_body_source: unexpected spec scalar '{s}' for '{name}'"
                )
            }
        };
        Sc::from_f64(v)
    });
    dispatch_named(sim, pre, None, 0, &name, &geom.interior, &[], &scalars);
}
