// =============================================================================
// regimes/substrate_kernels/dispatch.rs
//
// the per-physics dispatch chokepoints every hydro regime shares: cfl wave-speed,
// the metadata-driven `dispatch_named` (+ its cover-aware inner), the body source /
// feedback, the face flux, and the godunov stage (plain + fused-source variants).
// each binds buffers + scalars by the kernel's recorded manifest and routes a single
// invocation through the executor seam (exec.rs); the manifest is the sole source of
// buffer order.
// =============================================================================

use symbi_algebra::{Domain, OrderedNumeric};
use symbi_carrier::Scalar;
use symbi_grid::Field;
use symbi_ir::{FieldBind, FieldRef, ScalarRef};
use symbi_xpu::{MemorySpace, MemoryStorage};

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::kernels::support::{FaceDomain, cfl_from_lambda};
use crate::regimes::substrate_gpu::field_max_reduce;
use symbi_sim::state::FieldStore;

use super::binding::{
    bind_by_binds, bind_by_manifest, bind_manifest, free_payload, kernel_bindings,
    resolve_feedback_slot, resolve_path, resolve_penalize_slot,
};
use super::exec::{dispatch_fields, dispatch_fields_runtime_ir};
use super::layout::{gr_chart_dof_tag, penalize_name, plane_suffix, spacetime_slug};
use super::params::{
    ScalarBind, body_scalar, faces_stationary, geom_scalar, kernel_geom, motion_scalar, resolve_body_scalars,
    scalars_for,
};
use super::types::Solver;

static CFL_DIAGNOSTIC_CALLS: AtomicU64 = AtomicU64::new(0);

/// the world axis a 2D penalization kernel's single torque slot books into
fn planar_torque_axis(coords: symbi_geometry::Geometry) -> usize {
    let coords = match coords {
        symbi_geometry::Geometry::Cartesian => symbi_discretize::Coords::Cartesian,
        symbi_geometry::Geometry::Spherical => symbi_discretize::Coords::Spherical,
        symbi_geometry::Geometry::Cylindrical => symbi_discretize::Coords::Cylindrical,
    };
    symbi_discretize::gv_penalize::planar_torque_world_axis(coords)
}

pub(crate) fn composite_max_reduce<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    field: &Field<Sc, D, Mem>,
) -> f64
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    sim.composite_ownership
        .evolution_regions(&sim.geom.interior)
        .iter()
        .map(|region| field_max_reduce(field, region))
        .fold(f64::NEG_INFINITY, f64::max)
}

fn plummer_peak_acceleration(mass: f64, softening: f64) -> f64 {
    if mass <= 0.0 || softening <= 0.0 {
        return 0.0;
    }
    2.0 * mass / (3.0 * 3.0_f64.sqrt() * softening * softening)
}

fn compact_peak_acceleration(mass: f64, softening: f64) -> f64 {
    if mass <= 0.0 || softening <= 0.0 {
        return 0.0;
    }
    // Inside the compact sphere, |g| h^2 / M = (5/2)u - (3/2)u^3.
    // Its unique maximum on [0, 1] is at u = sqrt(5/9), with value
    // 5 sqrt(5) / 9.  Outside h the Newtonian field decreases monotonically.
    5.0 * 5.0_f64.sqrt() * mass / (9.0 * softening * softening)
}

/// the step of a gas whose transport allows `hydro_dt` at cfl number `cfl` under the peak
/// acceleration `peak_acceleration` across the narrowest width: the transport and acceleration
/// rates compose into one quadratic bound, at most `hydro_dt`; a zero acceleration leaves
/// `hydro_dt`
pub fn gravity_limited_dt(
    hydro_dt: f64,
    cfl: f64,
    peak_acceleration: f64,
    min_physical_width: f64,
) -> f64 {
    if peak_acceleration == 0.0 {
        return hydro_dt;
    }
    let transport_rate = cfl / hydro_dt;
    let acceleration_rate = peak_acceleration / min_physical_width;
    let discriminant = transport_rate * transport_rate + 4.0 * acceleration_rate * cfl;
    (2.0 * cfl / (transport_rate + discriminant.sqrt())).min(hydro_dt)
}

pub fn body_gravity_limited_dt<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    hydro_dt: f64,
    cfl: f64,
    min_physical_width: f64,
) -> f64
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    gravity_limited_dt(hydro_dt, cfl, body_peak_acceleration(sim), min_physical_width)
}

/// the summed peak accelerations of the softened immersed bodies, zero without bodies
pub fn body_peak_acceleration<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
) -> f64
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    sim
        .immersed
        .as_ref()
        .map(|immersed| {
            (0..immersed.bodies.len())
                .map(|body| {
                    let body = immersed.bodies.get(body);
                    body.softening()
                        .map(|softening| match body.softening_kind {
                            symbi_ib::SofteningKind::Plummer => {
                                plummer_peak_acceleration(body.mass, softening)
                            }
                            symbi_ib::SofteningKind::Compact => {
                                compact_peak_acceleration(body.mass, softening)
                            }
                        })
                        .unwrap_or(0.0)
                })
                .sum::<f64>()
        })
        .unwrap_or(0.0)
}

#[cfg(test)]
mod body_gravity_cfl_tests {
    use super::{compact_peak_acceleration, gravity_limited_dt, plummer_peak_acceleration};

    #[test]
    fn plummer_peak_matches_the_analytic_maximum() {
        let mass = 2.5;
        let softening = 0.4;
        let radius = softening / 2.0_f64.sqrt();
        let direct = mass * radius / (radius * radius + softening * softening).powf(1.5);
        let peak = plummer_peak_acceleration(mass, softening);
        assert!((peak - direct).abs() <= 16.0 * f64::EPSILON * peak);
        for ii in 0..1000 {
            let sampled_radius = softening * 4.0 * (ii as f64 + 0.5) / 1000.0;
            let sampled = mass * sampled_radius
                / (sampled_radius * sampled_radius + softening * softening).powf(1.5);
            assert!(sampled <= peak * (1.0 + 16.0 * f64::EPSILON));
        }
    }

    #[test]
    fn compact_peak_matches_the_force_law_maximum() {
        let mass = 2.5;
        let softening = 0.4;
        let radius = softening * (5.0_f64 / 9.0).sqrt();
        let direct =
            symbi_discretize::ibm::compact_gravity([radius, 0.0, 0.0], mass, softening)[0].abs();
        let peak = compact_peak_acceleration(mass, softening);
        assert!((peak - direct).abs() <= 16.0 * f64::EPSILON * peak);
        for ii in 0..1000 {
            let sampled_radius = softening * 4.0 * (ii as f64 + 0.5) / 1000.0;
            let sampled =
                symbi_discretize::ibm::compact_gravity([sampled_radius, 0.0, 0.0], mass, softening)
                    [0]
                .abs();
            assert!(sampled <= peak * (1.0 + 16.0 * f64::EPSILON));
        }
    }

    #[test]
    fn gravity_cap_satisfies_the_combined_transport_bound() {
        let hydro_dt = 0.02;
        let cfl = 0.4;
        let acceleration = 80.0;
        let width = 0.015625;
        let dt = gravity_limited_dt(hydro_dt, cfl, acceleration, width);
        let transport_rate = cfl / hydro_dt;
        let bounded_courant = transport_rate * dt + acceleration * dt * dt / width;
        assert!(dt < hydro_dt);
        assert!((bounded_courant - cfl).abs() <= 32.0 * f64::EPSILON * cfl);
    }

    #[test]
    fn absent_gravity_leaves_the_hydrodynamic_step_unchanged() {
        assert_eq!(gravity_limited_dt(0.02, 0.4, 0.0, 0.01), 0.02);
    }
}

/// the chart segment of a gas kernel name on `geom` for a state of `dof` velocity components:
/// the plane the grid declares selects the geometry, the component count the layout. two
/// components on a cylindrical 2D grid are (v_r, v_z) on the (r, z) plane and (v_r, v_phi) on
/// the (r, phi) disk, two different sets of equations, so such a grid names its plane
fn gas_plane_suffix<const D: usize>(geom: &symbi_sim::state::PartitionGeometry<D>, dof: usize) -> &'static str {
    assert!(
        !(geom.coords == symbi_geometry::Geometry::Cylindrical && D == 2 && dof == 2) || geom.plane_declared,
        "a cylindrical 2D grid of two velocity components declares no plane: its kernels evolve (v_r, v_z) on the (r, z) plane          or (v_r, v_phi) on the (r, phi) disk. declare it at construction with `.cyl_plane(CylPlane::Rz)` or `.cyl_plane(CylPlane::RPhi)`;          a grid built before this rule evolved the (r, phi) disk"
    );
    plane_suffix(geom.coords, dof, &geom.axes)
}

/// the baked wave-speed map `cfl_wave_speed` launches on `sim` for the regime `prefix`: the
/// chart segment follows the plane the grid declares and the velocity layout it stores
pub fn wave_speed_kernel_name<const D: usize, const DOF: usize, Mem, Sc>(sim: &FieldStore<D, DOF, Mem, Sc>, prefix: &str, eos: symbi_discretize::EosArm) -> String
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    let geom = &sim.geom;
    format!("{prefix}_wave_speed_map{}{}{}_{D}d", eos.suffix(), gas_plane_suffix(geom, DOF), spacetime_slug(geom.spacetime))
}

/// the single CFL dispatch every hydro regime shares: run `{prefix}_wave_speed_map{sfx}` over
/// the per-cell wave speeds (the regime's only contribution is which map — i.e., its wave
/// speed), reduce by max, form `dt = cfl / lambda_max`. the scalar tail is the shared
/// `[gamma, <widths>]` (Cartesian inv_dx, else interleaved x_lo,dx — matching the kernel's
/// cfl_inv_widths dispatch). the field buffers (rho, the per-axis velocities — for the
/// axis-role grids the gridded `vel[axes[d]]` — and pre) are bound by the
/// kernel's recorded manifest via `dispatch_named`; `pre` overrides "prim.pre" (iso's
/// substrate-owned pressure). `prefix` is "iso" (iso + adiabatic share the map) or "rhd".
pub fn cfl_wave_speed<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    pre: &Field<Sc, D, Mem>,
    scratch: &Field<Sc, D, Mem>,
    prefix: &str,
    // the eos closure arm: the taub-mathews (`_tm`) twins are baked for the rhd
    // flat-cartesian family only; every other regime passes `IdealGamma` (empty
    // suffix, names unchanged).
    eos: symbi_discretize::EosArm,
    gamma: f64,
    cfl_number: f64,
    // the GR source-admissibility CFL kernel to fold in after the wave-speed map (the wu 2017
    // lambda_S; None on a flat background or a regime without a covariant source). it reads the flux
    // rate already in the scratch and adds the source rate in place before the reduction.
    source_cfl: Option<&str>,
    // the horizon-excision radius (0 = unexcised): the source-cfl kernel zeroes its rate on the
    // excised r_ks < r_exc level set, so dt is set by the live cells alone, and the kernel binds
    // the radius as a spec scalar.
    excision_radius: f64,
) -> f64
where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let geom = &sim.geom;
    if eos == symbi_discretize::EosArm::TaubMathews {
        // the tm wave-speed maps are baked for every flat DOF == D chart
        // (cartesian + the curvilinear cells); the tm twins span that family,
        // leaving curved spacetimes and the swirl momentum lift to the ideal-gamma maps.
        assert!(
            prefix == "rhd" && DOF == D && geom.spacetime == symbi_geometry::Spacetime::Minkowski,
            "the taub-mathews wave-speed map is baked for the flat rhd family \
             (minkowski, ncomp == ndim) only"
        );
    }
    let name = wave_speed_kernel_name(sim, prefix, eos);
    // scalars by name: gamma + the per-axis CFL widths. the kernel's declared set drives it
    // (cartesian declares `inv_dx_d`, curvilinear `x_lo_d`/`dx_d`), which keeps the geometry
    // branch inside the manifest. mesh motion: physical geometry scalars (widths and centroids
    // — exact identities at a = 1; expanding axes only) pair with the per-axis
    // hubble/translation rates for the in-kernel relative speed `|s - v_g|`.
    let (x_lo_phys, dx_phys) = kernel_geom(
        &geom.x_lo,
        &geom.dx,
        &geom.maps,
        sim.geom.coords,
        sim.motion.a,
    );
    let resolve = |bind: &ScalarBind| -> Sc {
        let sref = match bind {
            ScalarBind::Ref(sref) => sref,
            ScalarBind::Spec(sp) if &**sp == "excision_radius" => {
                return Sc::from_f64(excision_radius);
            }
            other => panic!("cfl_wave_speed: unexpected spec scalar {other:?}"),
        };
        match *sref {
            ScalarRef::Gamma => Sc::from_f64(gamma),
            // the GR lapse mass M (the Banyuls-Font coordinate-speed parameter), from the metric.
            ScalarRef::SchwarzschildMass => Sc::from_f64(
                geom.spacetime_scalars.iter()
                    .find(|(n, _)| n == "schwarzschild_mass")
                    .map(|(_, v)| *v)
                    .expect("cfl_wave_speed: kernel needs schwarzschild_mass but the metric supplied none"),
            ),
            ScalarRef::KerrSpin => Sc::from_f64(
                geom.spacetime_scalars.iter()
                    .find(|(n, _)| n == "kerr_spin")
                    .map(|(_, v)| *v)
                    .expect("cfl_wave_speed: kernel needs kerr_spin but the metric supplied none"),
            ),
            other => Sc::from_f64(
                motion_scalar(&sim.motion, sim.geom.coords, D, other)
                    .or_else(|| geom_scalar(&x_lo_phys, &dx_phys, &sim.geom.maps, &sim.geom.index_offset, other))
                    .unwrap_or_else(|| panic!("cfl_wave_speed: unexpected scalar {other:?}")),
            ),
        }
    };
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
    let diagnose_cfl = std::env::var_os("SIMBI_CFL_DIAGNOSTICS").is_some();
    let flux_max = diagnose_cfl.then(|| composite_max_reduce(sim, scratch));
    // fold the source-admissibility rate into the same scratch before the reduction (in place).
    if let Some(scfl) = source_cfl {
        let ss = scalars_for(scfl, &resolve);
        dispatch_named(sim, pre, Some(scratch), 0, scfl, &geom.interior, &[], &ss);
    }
    let mut lambda_max = composite_max_reduce(sim, scratch);
    if diagnose_cfl {
        let call = CFL_DIAGNOSTIC_CALLS.fetch_add(1, Ordering::Relaxed);
        if call == 0 || call.is_multiple_of(100) {
            let source_increment = (lambda_max - flux_max.unwrap_or(0.0)).max(0.0);
            eprintln!(
                "cfl diagnostic: call={call} flux_max={:.9e} total_max={lambda_max:.9e} \
                 max_increment_bound={source_increment:.9e} dt={:.9e}",
                flux_max.unwrap_or(0.0),
                cfl_from_lambda(lambda_max, cfl_number),
            );
        }
    }
    // ghost-band fail-loud: a poisoned boundary (a driven-inflow expression producing NaN, a broken
    // bc) leaves a non-finite ghost, and first-order flux correction acts on the interior, which is
    // also the reach of the finiteness guard folded into the wave-speed map above. probe the density
    // over the allocated domain and force the rate to +inf (dt -> 0, the driver halts) when any zone
    // is non-finite. legitimate boundaries fill finite ghosts, so the halt fires on real poison.
    if !state_finite_over_allocated(sim, pre, scratch) {
        lambda_max = f64::INFINITY;
    }
    cfl_from_lambda(lambda_max, cfl_number)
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
/// [`ProjectionReceipt`] the caller returns for the sim to book. a device run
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
                    .or_else(|| geom_scalar(&x_lo_phys, &dx_phys, &geom.maps, &geom.index_offset, other))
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
    let sfx = super::mhd_geom_suffix(geom.coords, &geom.axes);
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
                    .or_else(|| geom_scalar(&x_lo_phys, &dx_phys, &geom.maps, &geom.index_offset, other))
                    .unwrap_or_else(|| panic!("fofc_source_theta: unexpected scalar {other:?}")),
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
    let sfx = super::mhd_geom_suffix(geom.coords, &geom.axes);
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
                    .or_else(|| geom_scalar(&x_lo_phys, &dx_phys, &geom.maps, &geom.index_offset, *sref))
                    .unwrap_or_else(|| panic!("constraint_projection: unexpected scalar {sref:?}")),
            ),
            other => panic!("constraint_projection: unexpected scalar {other:?}"),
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
    let sfx = super::mhd_geom_suffix(geom.coords, &geom.axes);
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
                    .or_else(|| geom_scalar(&x_lo_phys, &dx_phys, &geom.maps, &geom.index_offset, *sref))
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
    super::exec::dispatch_fields_each::<Sc, Mem, D>(
        &name,
        &geom.interior,
        &inputs,
        &outputs,
        &[],
        &scalars,
    );
}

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
                    .or_else(|| geom_scalar(&x_lo_phys, &dx_phys, &geom.maps, &geom.index_offset, *sref))
                    .unwrap_or_else(|| panic!("shell_accretion: unexpected scalar {sref:?}")),
            ),
            other => panic!("shell_accretion: unexpected spec scalar {other:?}"),
        }
    };
    let chart = if sim.geom.spacetime == symbi_geometry::Spacetime::KerrKS { "_kerr" } else { "" };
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
            scratch.host().expect("the horizon shell's exact sum runs on host-dereferenceable storage"),
            &geom.interior,
        );
        match quantity {
            "mass" => partial.mass = sum,
            _ => partial.nrg = sum,
        }
    }
    partial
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

/// the outward-only wall on grid axis `axis`, the high wall when `high`, over its face plane, after
/// the stage's flux on that axis. a tile whose interior stops short of the wall dispatches nothing
pub fn dispatch_outward_wall<const D: usize, const DOF: usize, Mem, Sc>(sim: &FieldStore<D, DOF, Mem, Sc>, axis: usize, high: bool)
where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let g = &sim.geom;
    let (lo, hi) = (g.interior.spaces[axis].lo, g.interior.spaces[axis].hi);
    let whole = g.whole_interior(axis);
    let face = if high { hi } else { lo };
    let on_wall = if high { hi + g.index_offset[axis] == whole.1 } else { lo + g.index_offset[axis] == whole.0 };
    if !on_wall {
        return;
    }
    let mut plane = g.interior.clone();
    plane.spaces[axis].lo = face;
    plane.spaces[axis].hi = face + 1;
    let name = format!("outward_wall_{axis}_{}{}_{D}d", if high { "high" } else { "low" }, gas_plane_suffix(g, DOF));
    let pre = sim.fields.prim.pre_field().expect("the outward-only wall reads the adiabatic pressure");
    dispatch_named(sim, pre, None, axis, &name, &plane, &[], &[]);
}

/// the stage recovery's status over the store's decision cells, reduced where the status lives:
/// the largest recovery code, zero when every cell recovered
pub fn recovery_status<const D: usize, const DOF: usize, Mem, Sc>(sim: &FieldStore<D, DOF, Mem, Sc>) -> u8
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

/// how a ledger channel's integrand reduces over its domain
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LedgerReduce {
    /// the exact sum, the same for every visit order and memory
    Sum,
    /// the minimum, exact in any order
    Min,
}

/// one conservation-ledger channel (`symbi_discretize::ledger_gv`) on the axisymmetric plane with
/// the azimuthal velocity: its integrand into `scratch` over `domain`, then the reduction where the
/// data lives. `target` binds the locate channels' value and `sign` the wall's outward sign
pub fn ledger_reduce<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    scratch: &Field<Sc, D, Mem>,
    channel: symbi_discretize::LedgerChannel,
    domain: &Domain<D>,
    target: f64,
    sign: f64,
    op: LedgerReduce,
) -> f64
where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    use symbi_discretize::LedgerChannel as C;
    let name = format!("{}{}_{D}d", channel.stem(), gas_plane_suffix(&sim.geom, DOF));
    let g = &sim.geom;
    let (x_lo, dx) = kernel_geom(&g.x_lo, &g.dx, &g.maps, g.coords, 1.0);
    let bodies = sim.immersed.as_ref().map(|im| &im.bodies);
    let scalars = scalars_for(&name, |bind| {
        Sc::from_f64(match bind {
            ScalarBind::Spec(s) => match &**s {
                "ledger_target" => target,
                "outward_sign" => sign,
                other => panic!("ledger kernel '{name}': unexpected scalar {other}"),
            },
            ScalarBind::Ref(ScalarRef::Body { idx, field }) => body_scalar::<D>(bodies, *idx, *field),
            ScalarBind::Ref(sref) => geom_scalar(&x_lo, &dx, &g.maps, &g.index_offset, *sref)
                .unwrap_or_else(|| panic!("ledger kernel '{name}': unexpected scalar {sref:?}")),
        })
    });
    let axis = match channel {
        C::WallMass { axis } | C::WallMassIn { axis } | C::WallEnergy { axis } | C::WallPotential { axis } | C::WallAngular { axis } => axis,
        _ => 0,
    };
    dispatch_named(sim, &sim.fields.cons.den, Some(scratch), axis, &name, domain, &[], &scalars);
    symbi_exec::engine::device_sync::<Mem>();
    match op {
        LedgerReduce::Sum => symbi_exec::engine::field_sum_exact(scratch, domain).value(),
        LedgerReduce::Min => symbi_exec::engine::field_reduce(scratch, domain, symbi_ir::emit::ReductionOp::Min),
    }
}

/// one batch of conservation-ledger channels (`symbi_discretize::ledger_batch_gv`) on the
/// axisymmetric plane with the azimuthal velocity: every channel's integrand over `domain` into
/// `slots[k]`, the scratch field of the batch's slot `lb_{k}`, in one launch. the launch enters the
/// same in-order queue as the reductions that read the slots, so the reductions' own
/// synchronization orders the host read after it. `targets` binds the locate channels' values and
/// `sign` the wall's outward sign
pub fn ledger_batch_dispatch<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    slots: &[Field<Sc, D, Mem>],
    batch: symbi_discretize::LedgerBatch,
    domain: &Domain<D>,
    targets: [f64; 2],
    sign: f64,
) where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    use symbi_discretize::LedgerBatch as B;
    let name = format!("{}{}_{D}d", batch.stem(), gas_plane_suffix(&sim.geom, DOF));
    let g = &sim.geom;
    let (x_lo, dx) = kernel_geom(&g.x_lo, &g.dx, &g.maps, g.coords, 1.0);
    let bodies = sim.immersed.as_ref().map(|im| &im.bodies);
    let scalars = scalars_for(&name, |bind| {
        Sc::from_f64(match bind {
            ScalarBind::Spec(s) => match &**s {
                "ledger_target_density" => targets[0],
                "ledger_target_specific" => targets[1],
                "outward_sign" => sign,
                other => panic!("ledger kernel '{name}': unexpected scalar {other}"),
            },
            ScalarBind::Ref(ScalarRef::Body { idx, field }) => body_scalar::<D>(bodies, *idx, *field),
            ScalarBind::Ref(sref) => geom_scalar(&x_lo, &dx, &g.maps, &g.index_offset, *sref)
                .unwrap_or_else(|| panic!("ledger kernel '{name}': unexpected scalar {sref:?}")),
        })
    });
    let axis = match batch {
        B::Wall { axis, .. } => axis,
        _ => 0,
    };
    assert!(slots.len() >= batch.channels().len(), "ledger kernel '{name}': {} slots for {} channels", slots.len(), batch.channels().len());
    let (inputs, outputs) = bind_by_manifest(&name, |b| match b {
        FieldBind::Ref(fref) => resolve_path(sim, Some(&sim.fields.cons.den), None, axis, *fref),
        other => {
            let slot = free_payload("ledger batch", other);
            let k: usize = slot
                .strip_prefix("lb_")
                .and_then(|k| k.parse().ok())
                .unwrap_or_else(|| panic!("ledger kernel '{name}': unknown manifest slot '{slot}'"));
            &slots[k]
        }
    });
    super::exec::dispatch_fields_each::<Sc, Mem, D>(&name, domain, &inputs, &outputs, &[], &scalars);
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
    let name = format!("body_source_face_work{}_{D}d", gas_plane_suffix(&sim.geom, DOF));
    let scalars = resolve_body_scalars(sim, dt, gamma, &name);
    dispatch_named(sim, &sim.fields.cons.den, None, 0, &name, &sim.geom.interior, &[], &scalars);
}

/// dispatch the constant-nu viscous operator (`viscous_iso_2d`):
/// accumulate `dt div(tau)` into `cons.mom` over the interior. isothermal, 2D
/// cartesian; the caller gates on `nu > 0`. reads `prim.rho` / `prim.vel` (current
/// post-c2p) at the halo-1 3x3 stencil and writes `cons.mom` at the center cell —
/// hazard-free in place because the stencil is on the read-only primitives.
/// horizon excision (cartesian kerr-schild 2d): freeze every cell inside the
/// excision sphere |x| < r_exc about the chart origin at a cold vacuum floor, then
/// rebuild the conserved state with the cell's own metric. runs as the store's fill
/// pass count of the fill/writeback pair + one conserved rebuild, dispatched over
/// the sphere's index bbox. inside the horizon every characteristic points inward,
/// so the frozen cells are numerical padding, causally sealed off from the exterior.
pub fn dispatch_excise<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    gamma: f64,
    r_exc: f64,
    rho_atmosphere: f64,
    pre_atmosphere: f64,
) where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    symbi_sim::driver::prof("excise", || {
        for _ in 0..excise_pass_count_for(sim, r_exc) {
            dispatch_excise_inner(
                sim,
                gamma,
                r_exc,
                rho_atmosphere,
                pre_atmosphere,
                ExcisePhase::Sweep,
            );
        }
        dispatch_excise_inner(
            sim,
            gamma,
            r_exc,
            rho_atmosphere,
            pre_atmosphere,
            ExcisePhase::Finalize,
        );
    });
}

/// a single fill pass (fill + writeback) — the decomposed loop drives the passes itself
/// and exchanges halos around them, so both drivers run the pass count the store
/// reports and the tiled sequence stays bit-identical to the monolithic one.
pub fn dispatch_excise_sweep<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    gamma: f64,
    r_exc: f64,
    rho_atmosphere: f64,
    pre_atmosphere: f64,
) where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    symbi_sim::driver::prof("excise", || {
        dispatch_excise_inner(
            sim,
            gamma,
            r_exc,
            rho_atmosphere,
            pre_atmosphere,
            ExcisePhase::Sweep,
        )
    });
}

/// the conserved rebuild of the excised cells, once after the last sweep.
pub fn dispatch_excise_finalize<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    gamma: f64,
    r_exc: f64,
    rho_atmosphere: f64,
    pre_atmosphere: f64,
) where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    symbi_sim::driver::prof("excise", || {
        dispatch_excise_inner(
            sim,
            gamma,
            r_exc,
            rho_atmosphere,
            pre_atmosphere,
            ExcisePhase::Finalize,
        )
    });
}

/// the number of fill passes the excision region needs. identical across tiles of
/// one run (the spacing and radius are global), so the decomposed loop can take
/// any tile's.
pub fn excise_pass_count_for<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    r_exc: f64,
) -> usize
where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    if r_exc <= 0.0 {
        return 0;
    }
    // one pass. the fill is pointwise: every excised cell is set to the vacuum floor from its own
    // state, so the pass is idempotent and repeating it reproduces the same field exactly (gated
    // by `excision_freezes_the_vacuum_floor_and_is_idempotent`). the count is
    // a function of the store because a fill that propagated values inward would need as many
    // passes as the region is cells deep, and a halo exchange between each of them on the
    // decomposed driver.
    let _ = sim;
    1
}

/// the freeze acts outside the euclidean sphere `|x| < radius` about the chart origin, by cell
/// center, over the interior of a uniform cartesian grid: the decision evidence of a legacy
/// euclidean-sphere retry exclusion
pub fn dispatch_fofc_evidence_outside_sphere<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    radius: f64,
    freeze: &Field<Sc, D, Mem>,
    evidence: &Field<Sc, D, Mem>,
) where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let geom = &sim.geom;
    assert!(
        geom.coords == symbi_geometry::Geometry::Cartesian && geom.maps.is_none(),
        "the euclidean-sphere retry exclusion is defined on a uniform cartesian grid"
    );
    let name = format!("fofc_evidence_outside_sphere_{D}d");
    let (x_lo_k, dx_k) = kernel_geom(&geom.x_lo, &geom.dx, &geom.maps, geom.coords, sim.motion.a);
    let resolve = |bind: &ScalarBind| -> Sc {
        Sc::from_f64(match bind {
            ScalarBind::Spec(s) if &**s == "retry_exclusion_radius" => radius,
            ScalarBind::Ref(sref) => geom_scalar(&x_lo_k, &dx_k, &geom.maps, &geom.index_offset, *sref)
                .unwrap_or_else(|| panic!("fofc_evidence_outside_sphere: unexpected scalar {sref:?}")),
            other => panic!("fofc_evidence_outside_sphere: unexpected scalar {other:?}"),
        })
    };
    let scalars = scalars_for(&name, &resolve);
    super::dispatch_fields_each::<Sc, Mem, D>(&name, &geom.interior, &[freeze], &[evidence], &[], &scalars);
}

/// the troubled-cell flag over the interior from the recovery status, with every cell of the
/// excised region `r_ks < r_exc` dropped: the excision fill overwrites those cells, so they start
/// no first-order correction. the mask is the fill's own, on the same charts the fill is baked for;
/// the status channel is read and left untouched.
pub fn dispatch_fofc_flag_unexcised<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    r_exc: f64,
    flag: &Field<Sc, D, Mem>,
) where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let geom = &sim.geom;
    let name = match geom.coords {
        symbi_geometry::Geometry::Cartesian if D == 2 || D == 3 => format!("fofc_flag_unexcised_{D}d"),
        symbi_geometry::Geometry::Spherical if D == 1 || D == 2 => format!("fofc_flag_unexcised_sph_{D}d"),
        other => panic!("excision is baked for the 2d/3d cartesian and 1d/2d spherical kerr-schild charts, not {other:?} at {D}d"),
    };
    let spin = geom
        .spacetime_scalars
        .iter()
        .find(|(n, _)| n == "kerr_spin")
        .map(|(_, v)| *v)
        .unwrap_or(0.0);
    let (x_lo_k, dx_k) = kernel_geom(&geom.x_lo, &geom.dx, &geom.maps, geom.coords, sim.motion.a);
    let resolve = |bind: &ScalarBind| -> Sc {
        Sc::from_f64(match bind {
            ScalarBind::Ref(ScalarRef::KerrSpin) => spin,
            ScalarBind::Spec(s) if &**s == "excision_radius" => r_exc,
            ScalarBind::Spec(s) if &**s == "kerr_spin" => spin,
            ScalarBind::Ref(sref) => geom_scalar(&x_lo_k, &dx_k, &geom.maps, &geom.index_offset, *sref)
                .unwrap_or_else(|| panic!("fofc_flag_unexcised: unexpected scalar {sref:?}")),
            other => panic!("fofc_flag_unexcised: unexpected scalar {other:?}"),
        })
    };
    let scalars = scalars_for(&name, &resolve);
    super::dispatch_fields_each::<Sc, Mem, D>(&name, &geom.interior, &[&sim.fields.c2p_error], &[flag], &[], &scalars);
}

#[derive(Clone, Copy, PartialEq)]
enum ExcisePhase {
    Sweep,
    Finalize,
}

fn dispatch_excise_inner<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    gamma: f64,
    r_exc: f64,
    rho_atmosphere: f64,
    pre_atmosphere: f64,
    phase: ExcisePhase,
) where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let geom = &sim.geom;
    let spherical = geom.coords == symbi_geometry::Geometry::Spherical;
    assert!(
        match geom.coords {
            symbi_geometry::Geometry::Cartesian => D == 2 || D == 3,
            symbi_geometry::Geometry::Spherical => D == 1 || D == 2,
            _ => false,
        },
        "excision is baked for the 2d/3d cartesian and 1d/2d spherical kerr-schild charts, \
         not {:?} at {D}d",
        geom.coords
    );
    assert!(
        matches!(
            geom.spacetime,
            symbi_geometry::Spacetime::SchwarzschildKS | symbi_geometry::Spacetime::KerrKS
        ),
        "excision requires a horizon-penetrating kerr-schild chart"
    );
    // the spin widens the excised region: r_ks < r_exc is the oblate spheroid with
    // equatorial semi-major axis sqrt(r_exc^2 + a^2) and polar semi-axis r_exc.
    let spin = geom
        .spacetime_scalars
        .iter()
        .find(|(n, _)| n == "kerr_spin")
        .map(|(_, v)| *v)
        .unwrap_or(0.0);
    let semi_xy = (r_exc * r_exc + spin * spin).sqrt();

    // the region's index bbox, one cell of margin so every cell whose sampling point is inside is
    // covered, clamped to the interior.
    //
    // a spherical chart's excised region is an exact slab of innermost radial cells — r is a
    // coordinate, so the region is axis-aligned and every transverse axis is covered in full. the
    // radial extent is found by scanning cell faces rather than inverting the index map, because
    // the radial axis may be log-spaced, which makes `x_lo + i dx` an index coordinate rather than
    // a radius. the spin leaves the extent alone: the cartesian chart's oblate spheroid is this
    // chart's r = const surface.
    //
    // a cartesian chart's region is a sphere (a = 0) or an oblate spheroid staircased across the
    // lattice: the polar (z) semi-axis is r_exc and the equatorial axes carry the spin widening
    // sqrt(r_exc^2 + a^2), a 2d grid being the equatorial slice.
    //
    // positions live on the whole grid: a tile's cell i sits at whole-grid index i + index_offset,
    // so the region's whole-grid bounds shift back by the offset onto the tile's interior.
    let spaces: [symbi_algebra::Space; D] = std::array::from_fn(|a| {
        let s = &geom.interior.spaces[a];
        let off = geom.index_offset[a];
        if spherical {
            if a > 0 {
                return s.clone();
            }
            // the axis map when the radial axis is non-uniform (log / geometric); the plain
            // affine face otherwise. inverting `x_lo + i dx` would read an index coordinate as a
            // radius on a log grid.
            let face = |i: isize| match &geom.maps {
                Some(m) => m[0].face(i + off),
                None => geom.x_lo[0] + (i + off) as f64 * geom.dx[0],
            };
            let mut hi = s.lo;
            while hi < s.hi && face(hi) < r_exc {
                hi += 1;
            }
            return symbi_algebra::Space {
                name: s.name,
                lo: s.lo,
                hi: (hi + 1).min(s.hi),
            };
        }
        let ext = if D == 3 && a == 2 { r_exc } else { semi_xy };
        let lo_x = (-ext - geom.x_lo[a]) / geom.dx[a];
        let hi_x = (ext - geom.x_lo[a]) / geom.dx[a];
        let lo = (lo_x.floor() as isize - 1 - off).clamp(s.lo, s.hi);
        let hi = (hi_x.ceil() as isize + 2 - off).clamp(s.lo, s.hi);
        symbi_algebra::Space {
            name: s.name,
            lo,
            hi,
        }
    });
    if spaces.iter().any(|sp| sp.lo >= sp.hi) {
        return;
    }
    let bbox = Domain::new(spaces);

    // the kernel-space geometry pair. the kernel's face map is `x_lo + i dx` on a uniform axis and
    // `x_lo * 10^(i dx)` on a log one, so `dx` carries the axis map's own parameter — the log
    // slope where the axis is logarithmic. passing the raw `geom.dx` fed the log map a linear
    // width, which put every cell center far outside the excision surface and silently masked
    // nothing. every other dispatch converts through here; on a uniform axis the conversion is the
    // identity, which is why cartesian charts read the same either way.
    let (x_lo_k, dx_k) = kernel_geom(&geom.x_lo, &geom.dx, &geom.maps, geom.coords, sim.motion.a);
    let resolve = |bind: &ScalarBind| -> Sc {
        Sc::from_f64(match bind {
            ScalarBind::Ref(ScalarRef::Gamma) => gamma,
            ScalarBind::Ref(ScalarRef::SchwarzschildMass) => geom
                .spacetime_scalars
                .iter()
                .find(|(n, _)| n == "schwarzschild_mass")
                .map(|(_, v)| *v)
                .expect("excise: the kerr-schild metric supplies schwarzschild_mass"),
            ScalarBind::Ref(ScalarRef::KerrSpin) => spin,
            ScalarBind::Spec(s) if &**s == "excision_radius" => r_exc,
            ScalarBind::Spec(s) if &**s == "excision_rho" => rho_atmosphere,
            ScalarBind::Spec(s) if &**s == "excision_pre" => pre_atmosphere,
            ScalarBind::Ref(sref) => geom_scalar(&x_lo_k, &dx_k, &geom.maps, &geom.index_offset, *sref)
                .unwrap_or_else(|| panic!("excise: unexpected scalar {sref:?}")),
            other => panic!("excise: unexpected scalar {other:?}"),
        })
    };
    // the magnetized state rides the DOF-lifted momentum set (DOF = 3 on the 2d
    // equatorial slice); the gas fill carries rho + DOF velocities + pre either way.
    // the staggered faces stay CT-owned and keep their values through the fill, so
    // the densitized div(B) invariant survives excision identically. the magnetized p2c
    // additionally reads the cell B (the face average) to fold the ideal-MHD stress
    // into (D, S_i, tau).
    let mhd = sim.fields.mhd.is_some();
    if !mhd {
        assert_eq!(DOF, D, "hydro excision needs the full velocity DOF");
    }
    let (fill_name, wb_name, p2c_name) = if spherical {
        (
            format!("excise_fill_sph_{D}d"),
            format!("excise_writeback_sph_{D}d"),
            format!("excise_p2c_sph_ks_{D}d"),
        )
    } else {
        (
            if mhd && D == 2 {
                "excise_fill_dof3_2d".to_string()
            } else {
                format!("excise_fill_{D}d")
            },
            if mhd && D == 2 {
                "excise_writeback_dof3_2d".to_string()
            } else {
                format!("excise_writeback_{D}d")
            },
            if mhd {
                format!("excise_p2c_mhd_cart_ks_{D}d")
            } else {
                format!("excise_p2c_cart_ks_{D}d")
            },
        )
    };
    let fill_scalars = scalars_for(&fill_name, &resolve);
    let wb_scalars = scalars_for(&wb_name, &resolve);
    let p2c_scalars = scalars_for(&p2c_name, &resolve);

    // the primitive set is rho + DOF velocities + pre; the conserved set den + DOF momenta + nrg.
    let pre = sim
        .fields
        .prim
        .pre_field()
        .expect("excision requires prim.pre (GR)");
    let mut prim: Vec<&Field<Sc, D, Mem>> = vec![&sim.fields.prim.rho];
    for kk in 0..DOF {
        prim.push(&sim.fields.prim.vel[kk]);
    }
    prim.push(pre);
    let nf = DOF + 2;
    let scratch = feedback_scratch(sim, nf);
    let scratch_refs: Vec<&Field<Sc, D, Mem>> = (0..nf).map(|kk| &scratch[kk]).collect();

    match phase {
        // one sweep of fill (prim -> scratch) + writeback (scratch -> prim): the
        // parallel stencil reads the sweep's input buffer throughout. the
        // caller drives the sweep count (excise_pass_count_for).
        ExcisePhase::Sweep => {
            dispatch_fields::<Sc, Mem, D>(
                &fill_name,
                &geom.allocated,
                &bbox,
                &prim,
                &scratch_refs,
                &[],
                &fill_scalars,
            );
            dispatch_fields::<Sc, Mem, D>(
                &wb_name,
                &geom.allocated,
                &bbox,
                &scratch_refs,
                &prim,
                &[],
                &wb_scalars,
            );
        }
        // the conserved rebuild: prim (+ cell B when magnetized) reads, cons
        // in-place (live cells pass through).
        ExcisePhase::Finalize => {
            let mut p2c_in = prim.clone();
            if let Some(mhd_fields) = sim.fields.mhd.as_ref() {
                for kk in 0..3 {
                    p2c_in.push(&mhd_fields.bcell[kk]);
                }
            }
            let mut cons: Vec<&Field<Sc, D, Mem>> = vec![&sim.fields.cons.den];
            for kk in 0..DOF {
                cons.push(&sim.fields.cons.mom[kk]);
            }
            cons.push(
                sim.fields
                    .cons
                    .nrg_field()
                    .expect("excision requires cons.nrg (GR)"),
            );
            dispatch_fields::<Sc, Mem, D>(
                &p2c_name,
                &geom.allocated,
                &bbox,
                &p2c_in,
                &cons,
                &[],
                &p2c_scalars,
            );
        }
    }
}

pub fn dispatch_viscous<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    dt: f64,
    nu: f64,
) where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    // the viscous stencils are 3-point centered differences carrying a single width per axis, so
    // they require uniform spacing. on a graded axis a centered difference over unequal intervals
    // drops to first order and the second derivative it feeds is inconsistent, which a per-cell
    // width substitution leaves standing; an unequal-spacing stencil is what recovers it.
    assert!(
        sim.geom.maps.is_none(),
        "viscosity on a graded mesh: the shear stencil is a centered difference over a single \
         per-axis width, which is inconsistent on non-uniform spacing; use uniform spacing or an \
         unequal-spacing viscous stencil"
    );
    let geom = &sim.geom;
    // cartesian uses the flat face-difference kernel (2D/3D); every curvilinear
    // chart routes through the single general orthogonal kernel (scale-factor form),
    // which reads the cell geometry, so the geom scalars resolve as usual.
    // the adiabatic regime (has_energy) books the viscous heating too (div(tau.v) onto nrg), so it
    // selects the energy-carrying kernel; the isothermal regime keeps the momentum-only iso kernel.
    let has_energy = sim.fields.cons.nrg_field().is_some();
    let name: String = match geom.coords {
        symbi_geometry::Geometry::Cartesian => {
            assert!(D == 2 || D == 3, "cartesian viscosity is baked for 2D/3D");
            let base = if has_energy {
                format!("viscous_adiabatic_{D}d")
            } else {
                symbi_ir::KernelId::ViscousIso { ndim: D as u8 }
                    .name()
                    .to_string()
            };
            // 2.5D MHD (DOF=3 momentum on a 2-axis grid) selects the DOF-aware `_dof3` kernel, which
            // diffuses all three momentum components (the toroidal velocity) + the energy heating;
            // hydro / full 3D MHD (DOF==D) keep the base name.
            if DOF != D {
                assert!(
                    D == 2 && DOF == 3,
                    "the only DOF>ndim viscous case is 2.5D MHD (D=2, DOF=3)"
                );
                format!("{base}_dof{DOF}")
            } else {
                base
            }
        }
        symbi_geometry::Geometry::Cylindrical | symbi_geometry::Geometry::Spherical => {
            // the energy regime carries the div(tau . u) heating through the same
            // orthogonal scale-factor operator; iso keeps the momentum-only kernel.
            // DOF == D == 2: the in-plane 2D operator (the r-phi disk / r-theta
            // meridian). DOF = 3 on a 2-axis grid: the 2.5D plane family keyed on
            // the grid-axis set (cyl r-phi / cyl r-z / spherical meridian), all
            // three physical momenta. D == 3: the full 3D chart operator.
            let base = if has_energy { "adiabatic" } else { "iso" };
            match (D, DOF) {
                // the plane the grid declares: the disk, the meridian, or the (r, z) section
                // of a state storing (v_r, v_z)
                (2, 2) => format!("viscous_{base}_ortho{}_2d", gas_plane_suffix(geom, DOF)),
                (2, 3) => format!(
                    "viscous_{base}_ortho{}_2d_dof3",
                    super::layout::mhd_geom_suffix(geom.coords, &geom.axes)
                ),
                (3, 3) => format!(
                    "viscous_{base}_ortho{}_3d",
                    super::layout::mhd_geom_suffix(geom.coords, &geom.axes)
                ),
                _ => panic!("curvilinear viscosity: unsupported (D = {D}, DOF = {DOF})"),
            }
        }
    };
    let name: &str = &name;
    let scalars = super::params::scalars_for(name, |bind| match bind {
        ScalarBind::Ref(ScalarRef::Dt) => Sc::from_f64(dt),
        ScalarBind::Spec(s) if &**s == "nu" => Sc::from_f64(nu),
        ScalarBind::Ref(sref) => Sc::from_f64(
            super::params::geom_scalar(&geom.x_lo, &geom.dx, &geom.maps, &geom.index_offset, *sref)
                .unwrap_or_else(|| panic!("viscous: unexpected scalar {sref:?}")),
        ),
        other => panic!("viscous: unexpected scalar {other:?}"),
    });
    // the kernel reads no prim.pre; pass cons.den as the (unused) pre override.
    dispatch_named(
        sim,
        &sim.fields.cons.den,
        None,
        0,
        name,
        &geom.interior,
        &[],
        &scalars,
    );
}

/// the integer arguments of the azimuthal shear kernels: the local index of each domain face
/// closed with zero torque (`want = ZeroTorque`, an axis included) or passing a continued stress
/// (`want = ContinuedShear`), and an index no cell holds elsewhere. a cut or a periodic seam
/// is an interior face
fn azimuthal_face_ints<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    model: &symbi_hydro::viscous::AzimuthalShear,
    want: symbi_hydro::viscous::ViscousFace,
) -> [i32; 4]
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    use symbi_hydro::viscous::ViscousFace;
    use symbi_sim::state::BoundaryType;
    const NOWHERE: i32 = i32::MIN;
    let edge = |axis: usize, high: bool| -> i32 {
        let span = &sim.geom.interior.spaces[axis];
        let kind = if high { sim.boundaries.hi(axis) } else { sim.boundaries.lo(axis) };
        let local = if high { span.hi - 1 } else { span.lo } as i32;
        match kind {
            BoundaryType::CoarseFine | BoundaryType::Periodic => NOWHERE,
            BoundaryType::Axis if want == ViscousFace::ZeroTorque => local,
            BoundaryType::Axis => NOWHERE,
            _ if model.faces[axis][usize::from(high)] == want => local,
            _ => NOWHERE,
        }
    };
    [edge(0, false), edge(0, true), edge(1, false), edge(1, true)]
}

/// the integer and float arguments of one azimuthal shear kernel, each named by its manifest
fn azimuthal_params<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    name: &str,
    model: &symbi_hydro::viscous::AzimuthalShear,
    dt: f64,
) -> (Vec<i32>, Vec<Sc>)
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    use symbi_hydro::viscous::ViscousFace;
    let geom = &sim.geom;
    let law = &model.law;
    // a graded axis binds the map's face-0 start and its decade slope or first width
    let (x_lo, dx) = kernel_geom(&geom.x_lo, &geom.dx, &geom.maps, geom.coords, sim.motion.a);
    let zero = azimuthal_face_ints(sim, model, ViscousFace::ZeroTorque);
    let open = azimuthal_face_ints(sim, model, ViscousFace::ContinuedShear);
    super::params::resolve_params(
        name,
        |bind| match bind {
            ScalarBind::Spec(s) => match &**s {
                "zero_lo_0" => zero[0],
                "zero_hi_0" => zero[1],
                "zero_lo_1" => zero[2],
                "zero_hi_1" => zero[3],
                "open_lo_0" => open[0],
                "open_hi_0" => open[1],
                "open_lo_1" => open[2],
                "open_hi_1" => open[3],
                other => panic!("azimuthal shear: unexpected int param {other}"),
            },
            other => panic!("azimuthal shear: unexpected int param {other:?}"),
        },
        |bind| match bind {
            ScalarBind::Ref(ScalarRef::Dt) => Sc::from_f64(dt),
            ScalarBind::Spec(s) => Sc::from_f64(match &**s {
                "mu_scale" => law.scale,
                "mu_radius" => law.radius,
                "mu_radius_power" => law.radius_power,
                "mu_density" => law.density,
                "mu_density_power" => law.density_power,
                other => panic!("azimuthal shear: unexpected scalar {other}"),
            }),
            ScalarBind::Ref(sref) => Sc::from_f64(
                super::params::geom_scalar(&x_lo, &dx, &geom.maps, &geom.index_offset, *sref)
                    .unwrap_or_else(|| panic!("azimuthal shear: unexpected scalar {sref:?}")),
            ),
        },
    )
}

/// the azimuthal shear's post-step update: momentum and, on an energy closure, total energy
pub fn dispatch_viscous_azimuthal<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    model: &symbi_hydro::viscous::AzimuthalShear,
    dt: f64,
) where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    let sfx = gas_plane_suffix(&sim.geom, DOF);
    let closure = if sim.fields.cons.nrg_field().is_some() { "adiabatic" } else { "iso" };
    let name = format!("viscous_azimuthal_{closure}{sfx}_{D}d");
    let (ints, scalars) = azimuthal_params(sim, &name, model, dt);
    dispatch_named(sim, &sim.fields.cons.den, None, 0, &name, &sim.geom.interior, &ints, &scalars);
}

/// the largest inverse timestep bound of the azimuthal shear over this tile, `max sum K / (rho
/// R_c^2 V)`. an exact maximum reduction, independent of the partition
pub fn azimuthal_viscous_rate<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    model: &symbi_hydro::viscous::AzimuthalShear,
    scratch: &Field<Sc, D, Mem>,
) -> f64
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    let name = format!("viscous_azimuthal_rate{}_{D}d", gas_plane_suffix(&sim.geom, DOF));
    let (ints, scalars) = azimuthal_params(sim, &name, model, 0.0);
    dispatch_named(sim, &sim.fields.cons.den, Some(scratch), 0, &name, &sim.geom.interior, &ints, &scalars);
    composite_max_reduce(sim, scratch)
}

/// the torque and the stress work rate entering this tile through its continued domain faces,
/// read from the same stresses the update applies. run ahead of the update, whose primitives
/// they share. each sum is the exact reduction of the tile's cells, which merges with the other
/// tiles' before it rounds
pub fn azimuthal_boundary_rates<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    model: &symbi_hydro::viscous::AzimuthalShear,
    scratch: &Field<Sc, D, Mem>,
) -> (symbi_algebra::ExactSum, symbi_algebra::ExactSum)
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    let sfx = gas_plane_suffix(&sim.geom, DOF);
    let channel = |which: &str| {
        let name = format!("viscous_azimuthal_{which}{sfx}_{D}d");
        let (ints, scalars) = azimuthal_params(sim, &name, model, 0.0);
        dispatch_named(sim, &sim.fields.cons.den, Some(scratch), 0, &name, &sim.geom.interior, &ints, &scalars);
        symbi_exec::engine::device_sync::<Mem>();
        symbi_exec::engine::field_sum_exact(scratch, &sim.geom.interior)
    };
    (channel("boundary_torque"), channel("boundary_work"))
}

/// the fraction of the forward euler maximum-principle bound the azimuthal shear steps at. the
/// gate measures the operator stable at the bound itself; the margin leaves room for the frozen
/// density the bound assumes
pub const AZIMUTHAL_SHEAR_SAFETY: f64 = 0.5;

/// the azimuthal shear's maximum-principle step bound, `None` without a shear model or at a zero
/// viscous rate
pub fn azimuthal_shear_limit<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    model: Option<&symbi_hydro::viscous::AzimuthalShear>,
    scratch: &Field<Sc, D, Mem>,
) -> Option<f64>
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    let rate = azimuthal_viscous_rate(sim, model?, scratch);
    (rate > 0.0).then(|| AZIMUTHAL_SHEAR_SAFETY / rate)
}

/// `dt` capped by the azimuthal shear's maximum-principle bound; without the model, `dt`
pub fn azimuthal_shear_limited_dt<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    model: Option<&symbi_hydro::viscous::AzimuthalShear>,
    scratch: &Field<Sc, D, Mem>,
    dt: f64,
) -> f64
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    azimuthal_shear_limit(sim, model, scratch).map_or(dt, |limit| dt.min(limit))
}

/// the azimuthal shear's post-step operator: the boundary ledger's rates from the stresses
/// about to act, then the update
pub fn apply_azimuthal_shear<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    model: &symbi_hydro::viscous::AzimuthalShear,
    scratch: &Field<Sc, D, Mem>,
    ledger: &std::sync::Mutex<(f64, f64)>,
    rate_sums: Option<&std::sync::Mutex<Option<(symbi_algebra::ExactSum, symbi_algebra::ExactSum)>>>,
    dt: f64,
) where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    use symbi_hydro::viscous::ViscousFace;
    if model.faces.iter().flatten().any(|f| *f == ViscousFace::ContinuedShear) {
        let (torque, work) = azimuthal_boundary_rates(sim, model, scratch);
        let mut held = ledger.lock().expect("viscous ledger");
        held.0 += torque.value() * dt;
        held.1 += work.value() * dt;
        // this application's exact rates, for a receipt merged across the tiles of a grid, where
        // the kernel set keeps them
        if let Some(rate_sums) = rate_sums {
            *rate_sums.lock().expect("viscous rate sums") = Some((torque, work));
        }
    }
    dispatch_viscous_azimuthal(sim, model, dt);
}

/// dispatch the alpha viscous operator (`viscous_iso_alpha_2d`):
/// like `dispatch_viscous` but with a spatially varying `nu(x) = alpha cs^2 /
/// Omega_k(r)` about the central body. resolves the body position/mass (body 0),
/// the sound speed (the `cs`/`gamma` eos slot), and `alpha`. requires a body.
/// nu_max for the adiabatic alpha viscous CFL cap: nu(x) = alpha (gamma p/rho) / Omega_K(r)
/// is bounded by alpha gamma (p/rho)_max / Omega_K(r_max) — the largest sound speed anywhere
/// times the slowest orbit (the farthest domain corner from body 0, matching the kernel's
/// radial law). the (p/rho) maximum is a host interior scan (the alpha kernels are host-only);
/// returns 0 (cap inert) with no body or a device-resident state.
pub fn adiabatic_alpha_nu_max<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    alpha: f64,
    gamma: f64,
) -> f64
where
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
{
    if !Mem::IS_HOST_ACCESSIBLE {
        return 0.0;
    }
    let Some(im) = sim.immersed.as_ref() else {
        return 0.0;
    };
    if im.bodies.is_empty() {
        return 0.0;
    }
    let b = im.bodies.get(0);
    if b.mass <= 0.0 {
        return 0.0;
    }
    let Some(pre) = sim.fields.prim.pre_field() else {
        return 0.0;
    };
    let geom = &sim.geom;
    let mut ratio_max = 0.0_f64;
    for region in sim.composite_ownership.evolution_regions(&geom.interior) {
        for c in region.iter() {
            let p = pre.view().at(c).to_f64();
            let r = sim.fields.prim.rho.view().at(c).to_f64();
            if !p.is_finite() || !r.is_finite() || r <= 0.0 {
                return f64::INFINITY;
            }
            ratio_max = ratio_max.max(p / r);
        }
    }
    // the farthest in-plane corner from the body (Omega_K is set by the in-plane radius alone).
    let plane = D.min(2);
    let mut r_max = 0.0_f64;
    for corner in 0..(1usize << D) {
        let mut d2 = 0.0;
        for a in 0..plane {
            // the whole grid's corners: the slowest orbit is the grid's, whichever tile holds it
            let (lo, hi) = geom.whole_interior(a);
            let idx = if corner & (1 << a) != 0 { hi } else { lo };
            let x = geom.x_lo[a] + geom.dx[a] * (idx as f64);
            let d = x - b.position[a];
            d2 += d * d;
        }
        r_max = r_max.max(d2.sqrt());
    }
    if r_max <= 0.0 {
        return 0.0;
    }
    let omega_min = (b.mass / (r_max * r_max * r_max)).sqrt();
    alpha * gamma * ratio_max / omega_min
}

pub fn dispatch_viscous_alpha<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    dt: f64,
    alpha: f64,
    cs: f64,
) where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    // the viscous stencils are 3-point centered differences carrying a single width per axis, so
    // they require uniform spacing. on a graded axis a centered difference over unequal intervals
    // drops to first order and the second derivative it feeds is inconsistent, which a per-cell
    // width substitution leaves standing; an unequal-spacing stencil is what recovers it.
    assert!(
        sim.geom.maps.is_none(),
        "viscosity on a graded mesh: the shear stencil is a centered difference over a single \
         per-axis width, which is inconsistent on non-uniform spacing; use uniform spacing or an \
         unequal-spacing viscous stencil"
    );
    let im = sim
        .immersed
        .as_ref()
        .expect("alpha viscosity requires a central body");
    assert!(
        !im.bodies.is_empty(),
        "alpha viscosity requires a central body"
    );
    let bodies = &im.bodies;
    let geom = &sim.geom;
    // cartesian forms nu from the body-position distance; cylindrical uses R itself
    // (the central mass is on the axis), so the two kernels share every scalar apart
    // from body_0_pos, which the cartesian kernel alone declares.
    // the adiabatic (energy-carrying) gas reads the local cs^2 = gamma p / rho per
    // stencil cell; the isothermal kernels read the closure field cs^2 per stencil cell. the 2.5D
    // magnetized gas (DOF = 3 on a 2-axis grid) selects the DOF-aware variant.
    let has_energy = sim.fields.cons.nrg_field().is_some();
    let name: String = match geom.coords {
        symbi_geometry::Geometry::Cartesian if has_energy => {
            assert!(
                D == 2 || D == 3,
                "adiabatic alpha viscosity is baked for cartesian 2D/3D"
            );
            if DOF == 3 && D == 2 {
                "viscous_adiabatic_alpha_2d_dof3".to_string()
            } else {
                format!("viscous_adiabatic_alpha_{D}d")
            }
        }
        symbi_geometry::Geometry::Cartesian => {
            assert!(
                D == 2 || D == 3,
                "cartesian alpha viscosity is baked for 2D/3D"
            );
            symbi_ir::KernelId::ViscousIsoAlpha { ndim: D as u8 }
                .name()
                .to_string()
        }
        // every curvilinear chart routes through the single general orthogonal alpha
        // kernel; nu(R) is formed from the radial coordinate the cell already carries.
        symbi_geometry::Geometry::Cylindrical | symbi_geometry::Geometry::Spherical => {
            let base = if has_energy { "adiabatic" } else { "iso" };
            match (D, DOF) {
                (2, 2) => format!("viscous_{base}_alpha_ortho{}_2d", gas_plane_suffix(geom, DOF)),
                (2, 3) => format!(
                    "viscous_{base}_alpha_ortho{}_2d_dof3",
                    super::layout::mhd_geom_suffix(geom.coords, &geom.axes)
                ),
                (3, 3) => format!(
                    "viscous_{base}_alpha_ortho{}_3d",
                    super::layout::mhd_geom_suffix(geom.coords, &geom.axes)
                ),
                _ => panic!("curvilinear alpha viscosity: unsupported (D = {D}, DOF = {DOF})"),
            }
        }
    };
    let name: &str = &name;
    let scalars = super::params::scalars_for(name, |bind| match bind {
        ScalarBind::Ref(ScalarRef::Dt) => Sc::from_f64(dt),
        ScalarBind::Ref(ScalarRef::Gamma) | ScalarBind::Ref(ScalarRef::Cs) => Sc::from_f64(cs),
        ScalarBind::Ref(ScalarRef::Body { idx, field }) => {
            Sc::from_f64(super::params::body_scalar::<D>(Some(bodies), *idx, *field))
        }
        ScalarBind::Ref(sref) => Sc::from_f64(
            super::params::geom_scalar(&geom.x_lo, &geom.dx, &geom.maps, &geom.index_offset, *sref)
                .unwrap_or_else(|| panic!("viscous alpha: unexpected scalar {sref:?}")),
        ),
        ScalarBind::Spec(s) if &**s == "alpha" => Sc::from_f64(alpha),
        other => panic!("viscous alpha: unexpected spec scalar {other:?}"),
    });
    // the adiabatic kernels read the pressure through `prim.pre` for the local cs^2 = gamma p / rho;
    // the isothermal kernels read the closure field and bind no pressure
    let pre = sim.fields.prim.pre_field().unwrap_or(&sim.fields.cons.den);
    dispatch_named(
        sim,
        pre,
        None,
        0,
        name,
        &geom.interior,
        &[],
        &scalars,
    );
}

/// the exact sum of a body-feedback field over `domain`: the long accumulator on either memory, so
/// the partials of a split grid merge into the whole grid's sum and round once
fn feedback_sum<const D: usize, Mem, Sc>(field: &Field<Sc, D, Mem>, domain: &Domain<D>) -> symbi_algebra::ExactSum
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    symbi_exec::engine::field_sum_exact(field, domain)
}

/// dispatch the backward body feedback (`body_feedback_2d`): run the per-cell per-body
/// force[ndim]/torque[3]/mass/energy kernel into MAX_SOURCE_BODIES*(D+5) scratch fields, reduce each
/// (device sum over the interior), assemble each body's BodyDelta (the drag force, accretion
/// torque, emergent mass, and accretion power), and accumulate into the immersed side-car's
/// diagnostics. 2D only (the torque is the z-component); no-op otherwise.
pub fn dispatch_body_feedback<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    dt: f64,
    gamma: f64,
) where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    if D < 2 {
        return; // body feedback is emitted for ndim >= 2 (torque is degenerate in 1D)
    }
    // cartesian grids take the split path: the gravity reaction reduces globally over
    // one streamed field, the drain-weighted quantities over the sink support box —
    // the combined kernel wrote MAX_SOURCE_BODIES*(D+5) full-domain scratch fields per step
    // (~800 mb of traffic at 128^3) to integrate quantities supported on the sink.
    // curvilinear grids keep the combined kernel: the support box is a coordinate
    // ball spanning a non-rectangular index region, which the box restriction requires.
    if sim.geom.coords == symbi_geometry::Geometry::Cartesian {
        dispatch_body_feedback_split(sim, dt, gamma);
        return;
    }
    let geom = &sim.geom;
    let sfx = gas_plane_suffix(geom, DOF);
    let name = format!("body_feedback{sfx}_{D}d");
    let scalars = resolve_body_scalars(sim, dt, gamma, &name);
    // per body: force[ndim], torque[3], mass, energy (the adiabatic kernel carries the energy slot).
    let per_body = D + 5;
    let n_out = symbi_ib::MAX_SOURCE_BODIES * per_body;

    // reduction scratch, cached on the workspace across calls (allocated on the
    // first feedback dispatch, which a sim carrying bodies is what reaches). the
    // kernel assign-writes every interior cell before the reduce, so the buffer
    // arrives fully defined.
    let scratch = feedback_scratch(sim, n_out);
    // bound by manifest: cons.den, mom_0.., nrg (pure reads) -> the per-body
    // `fb_{b}_*` reduction slots.
    let (inputs, outputs) = bind_by_manifest(&name, |b| match b {
        FieldBind::Ref(fref) => resolve_path(sim, None, None, 0, *fref),
        other => resolve_feedback_slot(other, per_body, scratch),
    });
    dispatch_fields::<Sc, Mem, D>(
        &name,
        &geom.allocated,
        &geom.interior,
        &inputs,
        &outputs,
        &[],
        &scalars,
    );

    // sum each scratch field over the interior -> the per-body force[ndim] / torque[3] / mass.
    let sums: Vec<symbi_algebra::ExactSum> = scratch.iter().map(|s| feedback_sum(s, &geom.interior)).collect();
    if let Some(ref im) = sim.immersed {
        for b in 0..symbi_ib::MAX_SOURCE_BODIES {
            let base = b * per_body;
            // a bare drain/gravity sink has no wall surface, so no form-drag (normal) split.
            let mut delta = symbi_ib::ExactBodyDelta::<D>::new(b);
            for g in 0..D {
                delta.force[g] = sums[base + g].clone();
            }
            for t in 0..3 {
                delta.torque[t] = sums[base + D + t].clone();
            }
            delta.mass = sums[base + D + 3].clone();
            delta.energy = sums[base + D + 4].clone();
            im.diagnostics.accumulate_exact(&delta);
        }
    }
}

/// the workspace-cached feedback reduction scratch: `n` full-domain fields,
/// allocated once on the first feedback dispatch and reused every call (the
/// per-call alloc + zero moved ~800 mb/step at 128^3 for nothing — the kernels
/// assign-write their whole dispatch region before the reduction reads it).
/// the OnceLock is sized by the first caller; both feedback paths of one sim
/// request the same `n`, asserted here.
fn feedback_scratch<'s, const D: usize, const DOF: usize, Mem, Sc>(
    sim: &'s FieldStore<D, DOF, Mem, Sc>,
    n: usize,
) -> &'s [Field<Sc, D, Mem>]
where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    // every body pass shares this OnceLock (feedback grav D, drain D+5,
    // penalize D+2, excise 4, the per-body feedback reduction MAX_SOURCE_BODIES x
    // (D+5)): allocate the family maximum once, so the first caller's size covers
    // every later pass — the feedback reduction is the largest member, which puts
    // its MAX_SOURCE_BODIES factor inside the max.
    let n_alloc = n.max(symbi_ib::MAX_SOURCE_BODIES * (D + 5));
    let scratch = sim.workspace.body_scratch.get_or_init(|| {
        (0..n_alloc)
            .map(|_| {
                Field::<Sc, D, Mem>::zeros(&sim.geom.allocated).expect("feedback scratch alloc")
            })
            .collect()
    });
    assert!(
        scratch.len() >= n,
        "feedback scratch holds {} fields, dispatch needs {n}",
        scratch.len(),
    );
    &scratch[..n]
}

/// the split feedback path (cartesian): per active body, a gravity-reaction pass
/// reduced over the full interior (one field streamed, D outputs) and a drain pass
/// both dispatched and reduced over the sink's support bounding box (D+5 outputs). the
/// box derives from the drain kernel's declared output support — the artifact
/// carries the ball inside which every integrand can be nonzero (tanh saturation
/// makes it exactly zero beyond; the support-law sampler validates the claim on
/// the compiled kernel). inert body slots are free. sums match the combined kernel up
/// to floating-point reassociation over the smaller region (the omitted terms are
/// exact zeros).
fn dispatch_body_feedback_split<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    dt: f64,
    gamma: f64,
) where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let Some(im) = sim.immersed.as_ref() else {
        return;
    };
    let geom = &sim.geom;
    let sfx = gas_plane_suffix(geom, DOF);
    let grav_name = format!("body_feedback_grav{sfx}_{D}d");
    let drain_name = format!("body_feedback_drain{sfx}_{D}d");
    let per_drain = D + 5;

    // slot-0 scalar resolution rebound to body `b`: the single-body kernels declare
    // `body_0_*`; each active body's dispatch feeds its own parameters through them.
    // `bind_value` is the single bind -> f64 map — the kernel's scalar arguments and
    // the support-ball evaluation below read the same values by construction.
    let bodies = &im.bodies;
    // the cell centroids read face positions through the runtime axis map, so a graded axis binds
    // the map's face-0 start and its decade slope or first width; the positions are comoving
    // (a = 1), the grid's own values on an axis without a map
    let (x_lo_k, dx_k) = kernel_geom(&geom.x_lo, &geom.dx, &geom.maps, geom.coords, 1.0);
    let bind_value = |bind: &ScalarBind, b: usize| -> f64 {
        let ScalarBind::Ref(sref) = bind else {
            panic!("body kernel: unexpected spec scalar {bind:?}");
        };
        match *sref {
            ScalarRef::Dt => dt,
            ScalarRef::Gamma | ScalarRef::Cs => gamma,
            ScalarRef::Body { idx: 0, field } => {
                if matches!(field, symbi_ir::BodyScalar::Sink)
                    && super::params::penalize_owns_accretion::<D, DOF, Mem, Sc>(sim)
                {
                    0.0
                } else {
                    body_scalar::<D>(Some(bodies), b as u8, field)
                }
            }
            other => geom_scalar(&x_lo_k, &dx_k, &geom.maps, &geom.index_offset, other)
                .unwrap_or_else(|| panic!("body kernel: unexpected scalar param {other:?}")),
        }
    };
    let resolve = |name: &str, b: usize| -> Vec<Sc> {
        scalars_for(name, |bind| Sc::from_f64(bind_value(bind, b)))
    };

    // reduction scratch, shared across bodies and both passes and cached on the
    // workspace across calls (assign-write + reduce cover one region, so the
    // buffer arrives fully defined).
    let scratch = feedback_scratch(sim, per_drain);

    // both passes bind by manifest onto the same fields: the gravity pass reads cons.den
    // and writes the D force slots; the drain pass reads den, mom_0.., nrg and writes the
    // force / torque / mass / energy slots of body slot 0.
    let feedback_slot = |b: &FieldBind| match b {
        FieldBind::Ref(fref) => resolve_path(sim, None, None, 0, *fref),
        other => resolve_feedback_slot(other, per_drain, scratch),
    };
    let (den_in, g_out) = bind_by_manifest(&grav_name, feedback_slot);
    let (full_in, d_out) = bind_by_manifest(&drain_name, feedback_slot);

    for b in 0..bodies.len() {
        let body = bodies.get(b);
        // a wall-only body (rigid fragment) exchanges momentum through the
        // penalization receipts alone. its gravity-reaction integrand is
        // identically zero (a non-gravitating body resolves mass = 0) and it
        // has no drain, so the whole reduction pass is skipped: same totals,
        // no full-interior dispatch per fragment.
        if !body.has_gravity() && !body.has_accretion() {
            continue;
        }
        let mut delta = symbi_ib::ExactBodyDelta::<D>::new(b);
        if body.has_gravity() {
            // gravity reaction: global support, reads cons.den only.
            let g_scalars = resolve(&grav_name, b);
            dispatch_fields::<Sc, Mem, D>(
                &grav_name,
                &geom.allocated,
                &geom.interior,
                &den_in,
                &g_out,
                &[],
                &g_scalars,
            );
            for g in 0..D {
                delta.force[g] = feedback_sum(&scratch[g], &geom.interior);
            }
        }

        // drain-weighted quantities: support-box dispatch + reduce. the box derives
        // from the drain kernel's declared output support:
        // evaluate the ball with this body's own scalar table (the same values the
        // kernel receives), convert to index space, clamp to the interior. a
        // non-accreting body has a sink whose every drain output is identically zero,
        // and a body outside the domain has an empty intersection — both skip the
        // pass ahead of Domain construction (an empty Space panics). a kernel that
        // declares its support open integrates over the full interior — sound, and
        // conservative of the physics.
        let bbox = body.accretion_radius().and_then(|_| {
            // the index box below assumes uniform spacing; a graded axis dispatches over the full
            // interior, where the mask is zero beyond the ball
            if geom.maps.is_some() {
                return Some(geom.interior.clone());
            }
            let names = super::binding::kernel_scalar_names(&drain_name);
            let ball = super::binding::kernel_output_support(&drain_name).and_then(|support| {
                support.eval_ball(&|pname: &str| {
                    let (_, bind) = names.iter().find(|(n, _)| n == pname).unwrap_or_else(|| {
                        panic!("support param '{pname}' not in '{drain_name}' scalar manifest")
                    });
                    bind_value(bind, b)
                })
            });
            let Some((center, r_cut)) = ball else {
                return Some(geom.interior.clone());
            };
            assert_eq!(center.len(), D, "support ball rank != grid dim");
            let spaces: [symbi_algebra::Space; D] = std::array::from_fn(|a| {
                let s = &geom.interior.spaces[a];
                // index anchor: `x = x_lo + i*dx` with i the whole-grid index (stagger_coord),
                // a tile's cell i sitting at whole-grid index i + index_offset.
                let off = geom.index_offset[a];
                let lo_x = (center[a] - r_cut - geom.x_lo[a]) / geom.dx[a];
                let hi_x = (center[a] + r_cut - geom.x_lo[a]) / geom.dx[a];
                let lo = (lo_x.floor() as isize - off).clamp(s.lo, s.hi);
                let hi = (hi_x.ceil() as isize + 1 - off).clamp(s.lo, s.hi);
                symbi_algebra::Space {
                    name: s.name,
                    lo,
                    hi,
                }
            });
            spaces
                .iter()
                .all(|sp| sp.lo < sp.hi)
                .then(|| Domain::new(spaces))
        });
        if let Some(bbox) = bbox {
            let d_scalars = resolve(&drain_name, b);
            dispatch_fields::<Sc, Mem, D>(
                &drain_name,
                &geom.allocated,
                &bbox,
                &full_in,
                &d_out,
                &[],
                &d_scalars,
            );
            // the drag adds to the gravity reaction exactly
            for g in 0..D {
                delta.force[g].merge(&feedback_sum(&scratch[g], &bbox));
            }
            for t in 0..3 {
                delta.torque[t] = feedback_sum(&scratch[D + t], &bbox);
            }
            delta.mass = feedback_sum(&scratch[D + 3], &bbox);
            delta.energy = feedback_sum(&scratch[D + 4], &bbox);
        }
        // a bare drain/gravity sink has no wall surface, so no form-drag (normal) split.
        im.diagnostics.accumulate_exact(&delta);
    }
}

/// dispatch the [Drain]-stack immersed-boundary penalization: per accreting
/// body, run `penalize_drain_{D}d` over the kernel's
/// declared support ball (evaluated with this body's scalar table, clamped to
/// the interior), in place on cons, with the per-cell exchange deltas reduced
/// into the diagnostics accumulator — the same feedback stream the sink path
/// feeds, so Mdot(t)/F_acc(t) land in the body history unchanged. cartesian +
/// adiabatic only (the baked envelope). `c_drain` is the dimensionless acoustic
/// crossing factor; spherical drains additionally enforce the free-fall-rate floor.
pub fn dispatch_penalize<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    dt: f64,
    gamma: f64,
    c_drain: f64,
) where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    // the hydrodynamic path: no magnetic field, so the Alfven stiffness is zero.
    let sim = sim.host_only("the immersed-body drain");
    dispatch_penalize_with_stiffness(sim, dt, gamma, c_drain, symbi_sim::state::local_c_a2_max(sim));
}

/// the penalization with the domain's Alfven stiffness `max |B|^2 / rho` supplied by the caller,
/// the magnetized kernel set having reduced it in the store's memory space; a decomposed run's
/// cross-tile override takes precedence.
pub fn dispatch_penalize_with_stiffness<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    dt: f64,
    gamma: f64,
    c_drain: f64,
    c_a2: f64,
) where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    symbi_sim::driver::prof("penalize", || {
        dispatch_penalize_inner(sim.host_only("the immersed-body drain"), dt, gamma, c_drain, c_a2);
    });
}

/// a runtime-built + cranelift-JIT'd penalization kernel for an arbitrary CSG shape — the host
/// form of the shaped wall. the shape geometry is baked into the kernel as constants; the body
/// position + porous dials stay runtime scalars, so a moving body reuses the same compiled kernel.
/// every orthogonal chart (the mask distance is physical: the coordinate centroid maps to cartesian
/// inside the kernel), both the energy-bearing and isothermal regimes; the JIT buffer ABI is raw
/// f64. the device form renders the same GvKernel to CUDA (see `ShapedIr`).
struct ShapedPenalizeKernel {
    kernel: symbi_jit::CompiledKernel,
    scalar_params: Vec<super::params::ScalarBind>,
    /// the kernel's field reads in buffer-index order, the order the raw driver binds inputs.
    field_binds: Vec<FieldBind>,
}

/// the device (CUDA) form of the shaped porous kernel: the serialized backend-neutral IR blob
/// (rendered + NVRTC-compiled + cached by the dispatch engine at launch, at the launch precision),
/// a stable kernel name (the engine's render cache keys on it, so it is unique per distinct shape),
/// the blob's own field manifest in buffer-index order (the dispatch binds by it, as the AOT
/// path binds by the baked manifest), and the scalar manifest resolved through the shared
/// per-body resolver. the device sibling of `ShapedPenalizeKernel`; the shape geometry is
/// baked into the graph as constants, so a moving body reuses the one blob.
struct ShapedIr {
    name: String,
    ir: String,
    binds: Vec<(FieldBind, bool)>,
    scalar_params: Vec<super::params::ScalarBind>,
}

/// build the shaped porous GvKernel + its write manifest for one (chart, dim, dof, regime, spin)
/// combination — the sole trace front end shared by the host (cranelift) and device (CUDA) paths.
/// the mask distance is physical: the kernel maps the coordinate centroid to Cartesian (baked per
/// chart), so a spherical / cylindrical grid measures the true distance to the shape.
fn shaped_penalize_gv(
    coords: symbi_discretize::Coords,
    ndim: usize,
    dof: usize,
    has_energy: bool,
    spin: bool,
    shape: &symbi_ib::sdf::SdfExpr<f64, 3>,
) -> symbi_ir::KernelProgram {
    match (has_energy, spin) {
        (true, false) => {
            symbi_discretize::penalize_porous_gv_shaped(coords, ndim, dof, shape, false)
        }
        (true, true) => {
            symbi_discretize::penalize_porous_gv_spinning(coords, ndim, dof, shape, false)
        }
        (false, false) => {
            symbi_discretize::penalize_porous_iso_gv_shaped(coords, ndim, dof, shape, false)
        }
        (false, true) => {
            symbi_discretize::penalize_porous_iso_gv_spinning(coords, ndim, dof, shape, false)
        }
    }
}

/// build (or fetch from the process cache) the device IR for a shaped porous wall. mirrors
/// `shaped_penalize_kernel` but emits the backend-neutral blob (`prepare` + `prepared_to_ir`, the
/// same lowering the AOT registry bakes in build.rs) for a device backend. keyed by the
/// shape's structural repr + dimension, so a moving body reuses that one blob. the kernel name
/// embeds a per-shape id so the engine's render cache (keyed by name) returns this shape's own
/// descriptor; the module cache is content-addressed, so it is safe regardless.
fn shaped_penalize_ir(
    coords: symbi_discretize::Coords,
    ndim: usize,
    dof: usize,
    has_energy: bool,
    spin: bool,
    shape: &symbi_ib::sdf::SdfExpr<f64, 3>,
) -> std::sync::Arc<ShapedIr> {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, OnceLock, RwLock};
    static CACHE: OnceLock<RwLock<HashMap<String, Arc<ShapedIr>>>> = OnceLock::new();
    static NEXT_ID: AtomicU64 = AtomicU64::new(0);
    let cache = CACHE.get_or_init(|| RwLock::new(HashMap::new()));
    let key = format!("{coords:?}|{ndim}|{dof}|{has_energy}|{spin}|{shape:?}");
    if let Some(k) = cache.read().unwrap().get(&key) {
        return k.clone();
    }
    let mut w = cache.write().unwrap();
    if let Some(k) = w.get(&key) {
        return k.clone();
    }
    let program = shaped_penalize_gv(coords, ndim, dof, has_energy, spin, shape);
    let gvk = program.kernel();
    let writes = program.writes().as_slice();
    // a unique name per distinct shape: the render cache aliases on the name.
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let name = format!("penalize_shaped_{id}");
    // the same lowering the AOT registry bakes (build.rs emit_gv): penalize buffers each carry
    // their own layout (coalesce_layout = false, matching the AOT penalize path); the smem tile
    // path is gated off. the neutral blob renders to the launch precision at dispatch time.
    let inputs = symbi_ir::KernelEmitInputs {
        kernel_name: &name,
        ndim: ndim as u8,
        target: symbi_ir::emit::TargetConfig {
            target: symbi_ir::emit::Target::Cuda,
            precision: symbi_ir::emit::Precision::F64,
        },
        coalesce_layout: false,
        field_inputs: gvk.field_inputs(),
        scalar_params: gvk.scalar_params(),
        field_writes: writes,
        coord_components: gvk.coord_components(),
        device_preamble: &[],
        tile_spec: None,
    };
    let mut prepared = symbi_ir::prepare(gvk.graph(), &inputs);
    prepared.numerical_policy = gvk.numerical_policy();
    let ir = symbi_ir::prepared_to_ir(&prepared);
    let binds = symbi_ir::kernel_bindings_from_ir(&ir);
    let built = Arc::new(ShapedIr {
        name,
        ir,
        binds,
        scalar_params: gvk
            .scalar_params()
            .iter()
            .map(|s| super::params::ScalarBind::from_name(s.as_str()))
            .collect(),
    });
    w.insert(key, built.clone());
    built
}

/// build (or fetch from the process cache) the shaped porous kernel for a distinct geometry. keyed
/// by the shape's structural repr + dimension: the same shape across bodies or across steps of a
/// moving body compiles once. `None` if the shape is unbounded (a complement) or falls outside the
/// cranelift JIT subset.
fn shaped_penalize_kernel(
    coords: symbi_discretize::Coords,
    ndim: usize,
    dof: usize,
    has_energy: bool,
    spin: bool,
    shape: &symbi_ib::sdf::SdfExpr<f64, 3>,
    precision: symbi_ir::emit::Precision,
) -> Option<std::sync::Arc<ShapedPenalizeKernel>> {
    use std::sync::{Arc, OnceLock, RwLock};
    static CACHE: OnceLock<RwLock<HashMap<String, Option<Arc<ShapedPenalizeKernel>>>>> =
        OnceLock::new();
    let cache = CACHE.get_or_init(|| RwLock::new(HashMap::new()));
    // the compiled cranelift artifact is precision-specific (f32 vs f64 codegen), so the scalar
    // width joins the shape/dim/regime in the cache key.
    let key = format!("{coords:?}|{ndim}|{dof}|{has_energy}|{spin}|{precision:?}|{shape:?}");
    if let Some(k) = cache.read().unwrap().get(&key) {
        return k.clone();
    }
    let mut w = cache.write().unwrap();
    if let Some(k) = w.get(&key) {
        return k.clone();
    }
    let program = shaped_penalize_gv(coords, ndim, dof, has_energy, spin, shape);
    let built = symbi_jit::compile_gv_kernel_prec(&program, ndim, precision)
        .ok()
        .map(|kernel| {
            Arc::new(ShapedPenalizeKernel {
                kernel,
                scalar_params: program
                    .kernel()
                    .scalar_params()
                    .iter()
                    .map(|s| super::params::ScalarBind::from_name(s.as_str()))
                    .collect(),
                field_binds: program
                    .kernel()
                    .field_inputs()
                    .iter()
                    .map(|(_, b)| b.clone())
                    .collect(),
            })
        });
    w.insert(key, built.clone());
    built
}

/// run the shaped porous wall for one body on either backend: on host, cranelift-JIT the shape
/// kernel and run it over raw f64 bases; on a device-accessible Mem, render that same GvKernel to
/// CUDA + NVRTC-dispatch it in place (f64 only). either way, bind the cons fields (in-place) + the
/// per-body delta scratch, resolve the kernel's scalar manifest through the shared per-body
/// resolver over the body's bounding-ball bbox, then reduce the deltas into the feedback
/// accumulator exactly as the AOT path does. self-contained so the AOT sphere loop is untouched.
#[allow(clippy::too_many_arguments)]
fn dispatch_penalize_shaped_body<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    im: &symbi_sim::state::ImmersedBodies<D>,
    b: usize,
    shape: &symbi_ib::sdf::SdfExpr<f64, 3>,
    n_delta: usize,
    n_torque: usize,
    scratch: &[Field<Sc, D, Mem>],
    bind_value: impl Fn(&super::params::ScalarBind, usize) -> f64,
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    // the chart the kernel bakes: the mask distance is physical (coordinate centroid mapped to
    // Cartesian), so spherical / cylindrical grids measure the true distance to the body.
    let coords = match sim.geom.coords {
        symbi_geometry::Geometry::Cartesian => symbi_discretize::Coords::Cartesian,
        symbi_geometry::Geometry::Spherical => symbi_discretize::Coords::Spherical,
        symbi_geometry::Geometry::Cylindrical => symbi_discretize::Coords::Cylindrical,
    };
    let cartesian = matches!(coords, symbi_discretize::Coords::Cartesian);
    let has_energy = sim.fields.cons.nrg_field().is_some();
    // the rotating kernel (runtime R(angle) mask + omega x r wall) is selected by a nonzero
    // prescribed spin or two-way coupling — a two-way body must run the spinning kernel even at
    // omega = 0 so the reaction torque can spin it up from rest.
    let body = im.bodies.get(b);
    let w = body.omega;
    let spin = w[0] != 0.0 || w[1] != 0.0 || w[2] != 0.0 || body.two_way_coupling;

    // the runtime precision the kernel is built/rendered at, from the sim's scalar: the host
    // cranelift codegen picks its float width from this and the device render honors it. f64 or
    // f32 (reduced-precision runs); anything else is unsupported.
    let precision = if std::any::TypeId::of::<Sc>() == std::any::TypeId::of::<f32>() {
        symbi_ir::emit::Precision::F32
    } else {
        assert!(
            std::any::TypeId::of::<Sc>() == std::any::TypeId::of::<f64>(),
            "arbitrary-shape immersed body {b}: only f32 / f64 scalars are supported",
        );
        symbi_ir::emit::Precision::F64
    };

    // the bbox. on a cartesian grid the shape's bounding ball floors/ceils to an index box: a
    // static body uses the tight ball at the body position (center pos+lc, radius lr); a spinning
    // body sweeps its shape through every orientation, so the mask reaches |lc| + lr from the
    // position (center pos). off-Cartesian the support is a coordinate ball spanning a
    // non-rectangular index region (a centered body masks a full theta/phi ring), so dispatch over
    // the whole interior — the mask is
    // an exact zero outside the physical ball by tanh saturation, so this is correct, just
    // unoptimized (the same choice the AOT sphere path makes off-Cartesian).
    // the index box assumes uniform spacing, so a graded axis dispatches over the whole interior
    let bbox = if cartesian && sim.geom.maps.is_none() {
        let (lc, lr) = shape.bounding_ball().expect("shaped body must be bounded");
        let pos = im.bodies.get(b).position;
        let min_dx = (0..D).map(|a| sim.geom.dx[a]).fold(f64::INFINITY, f64::min);
        let lc_norm = (0..D).map(|a| lc[a] * lc[a]).sum::<f64>().sqrt();
        let reach = if spin { lr + lc_norm } else { lr };
        let r_cut = reach + symbi_discretize::ibm::DRAIN_SUPPORT_WIDTHS * min_dx;
        let spaces: [symbi_algebra::Space; D] = std::array::from_fn(|a| {
            let s = &sim.geom.interior.spaces[a];
            let center = if spin { pos[a] } else { pos[a] + lc[a] };
            // whole-grid bounds, shifted onto the tile by its offset
            let off = sim.geom.index_offset[a];
            let lo_x = (center - r_cut - sim.geom.x_lo[a]) / sim.geom.dx[a];
            let hi_x = (center + r_cut - sim.geom.x_lo[a]) / sim.geom.dx[a];
            symbi_algebra::Space {
                name: s.name,
                lo: (lo_x.floor() as isize - off).clamp(s.lo, s.hi),
                hi: ((hi_x.ceil() as isize) + 1 - off).clamp(s.lo, s.hi),
            }
        });
        if spaces.iter().any(|sp| sp.lo >= sp.hi) {
            return; // the body's support does not intersect this partition's interior.
        }
        Domain::new(spaces)
    } else {
        sim.geom.interior.clone()
    };

    // iso carries no energy channel: the kernel leaves nrg alone, so it drops from the
    // bound cons fields (and the writes order the kernel was compiled with).
    let nrg = sim.fields.cons.nrg_field();
    if Mem::IS_DEVICE_ACCESSIBLE {
        // the device path renders that same shaped GvKernel to CUDA (the neutral IR the AOT
        // registry bakes for the analytic sphere), NVRTC-compiles + caches it per shape, and
        // dispatches it in place.
        let sk = shaped_penalize_ir(coords, D, DOF, has_energy, spin, shape);
        // bound by the blob's own manifest: the in-place cons fields (den, mom.., nrg) fold into
        // the output group, followed by the `pen_0_*` receipt slots in the kernel's declared
        // write order, so the input group is empty.
        let (inputs, outputs) = bind_by_binds(&sk.name, &sk.binds, |b| match b {
            FieldBind::Ref(fref) => resolve_path(sim, None, None, 0, *fref),
            other => resolve_penalize_slot(other, has_energy, scratch),
        });
        let scalars: Vec<Sc> = sk
            .scalar_params
            .iter()
            .map(|bind| Sc::from_f64(bind_value(bind, b)))
            .collect();
        dispatch_fields_runtime_ir::<Sc, Mem, D>(
            &sk.name,
            &sk.ir,
            &sim.geom.allocated,
            &bbox,
            &inputs,
            &outputs,
            &[],
            &scalars,
        );
    } else {
        use super::layout::{alloc_layout, exec_layout};
        let sk = shaped_penalize_kernel(coords, D, DOF, has_energy, spin, shape, precision)
            .unwrap_or_else(|| {
                panic!(
                    "arbitrary-shape immersed body {b}: shape unbounded or outside the JIT subset"
                )
            });
        // in-place cons bases (one buffer per field, read and written) + the delta scratch as
        // output bases, in the kernel's declared write order: den, mom_0.., nrg, then the
        // n_delta + n_torque scratch. the JIT buffer ABI is raw f64 on host.
        let cons_ptr = |f: &Field<Sc, D, Mem>| f.as_ptr() as *const f64;
        let cons_ptr_mut = |f: &Field<Sc, D, Mem>| f.as_ptr() as *mut f64;
        // the shaped kernel is JIT-built with dof = DOF, so it reads/writes all DOF momentum
        // components; the inputs bind in the kernel's own read order, the conserved state plus
        // the isothermal closure's sound-speed field on an energy-free regime. the delta scratch
        // stays D (the in-plane force).
        let in_bases: Vec<*const f64> = sk
            .field_binds
            .iter()
            .map(|bind| match bind {
                FieldBind::Ref(FieldRef::State {
                    slot: symbi_ir::StateSlot::Cons,
                    comp: symbi_ir::StateComp::Den,
                }) => cons_ptr(&sim.fields.cons.den),
                FieldBind::Ref(FieldRef::State {
                    slot: symbi_ir::StateSlot::Cons,
                    comp: symbi_ir::StateComp::Mom(k),
                }) => cons_ptr(&sim.fields.cons.mom[*k as usize]),
                FieldBind::Ref(FieldRef::State {
                    slot: symbi_ir::StateSlot::Cons,
                    comp: symbi_ir::StateComp::Nrg,
                }) => cons_ptr(nrg.expect("shaped penalize: energy read on an energy-free regime")),
                FieldBind::Ref(FieldRef::IsoCs2) => cons_ptr(
                    sim.fields
                        .cs2
                        .as_ref()
                        .expect("shaped penalize: the isothermal closure field on an isothermal regime"),
                ),
                other => panic!("shaped penalize: unexpected input '{}'", other.name()),
            })
            .collect();
        let mut out_bases: Vec<*mut f64> = Vec::with_capacity(D + 2 + n_delta + n_torque + D);
        out_bases.push(cons_ptr_mut(&sim.fields.cons.den));
        for c in 0..DOF {
            out_bases.push(cons_ptr_mut(&sim.fields.cons.mom[c]));
        }
        if let Some(n) = nrg {
            out_bases.push(cons_ptr_mut(n));
        }
        // includes the appended D force-normal scratch slots (the kernel emits them last).
        for s in scratch[..n_delta + n_torque + D].iter() {
            out_bases.push(cons_ptr_mut(s));
        }
        let scalars: Vec<f64> = sk
            .scalar_params
            .iter()
            .map(|bind| bind_value(bind, b))
            .collect();
        let (alo, aext, _vol) = alloc_layout(&sim.geom.allocated);
        let (grid, dlo) = exec_layout(&bbox);
        // safety: shared allocated layout; each cons.* field is bound as one base in
        // `in_bases` and `out_bases` (in-place, read-before-write per cell); every scratch output
        // is a distinct allocation; distinct cells write distinct flat indices on distinct threads.
        unsafe {
            sk.kernel
                .run_parallel_raw(&grid, &dlo, &alo, &aext, &in_bases, &scalars, &out_bases);
        }
    }

    // reduce the per-body deltas over the bbox exactly and book them, as the AOT path does.
    let mut delta = symbi_ib::ExactBodyDelta::<D>::new(b);
    delta.mass = feedback_sum(&scratch[0], &bbox);
    if sim.has_tracers() && body.has_accretion() {
        crate::regimes::substrate_gpu::device_sync::<Mem>();
        im.record_accretion_receipt(
            b,
            sim.geom.interior.iter().map(|coord| {
                if bbox.contains(coord) {
                    scratch[0].view().at(coord).to_f64()
                } else {
                    0.0
                }
            }),
        );
    }
    for a in 0..D {
        delta.force[a] = feedback_sum(&scratch[1 + a], &bbox);
    }
    if has_energy {
        delta.energy = feedback_sum(&scratch[D + 1], &bbox);
    }
    for k in 0..n_torque {
        let axis = if n_torque == 1 { planar_torque_axis(sim.geom.coords) } else { k };
        delta.torque[axis] = feedback_sum(&scratch[n_delta + k], &bbox);
    }
    // the appended form-drag (normal-projected) force from the shaped wall's SDF-gradient normal.
    for a in 0..D {
        delta.force_normal[a] = feedback_sum(&scratch[n_delta + n_torque + a], &bbox);
    }
    im.diagnostics.accumulate_exact(&delta);
}

fn dispatch_penalize_inner<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    dt: f64,
    gamma: f64,
    c_drain: f64,
    c_a2: f64,
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let Some(im) = sim.immersed.as_ref() else {
        return;
    };
    // the drain surface is baked for every chart (the mask distance maps the cell
    // centroid to Cartesian); porous / torque-free stay Cartesian until the
    // physical-frame normal is baked off-chart. no blanket curvilinear early return.
    let nrg = sim.fields.cons.nrg_field();
    let geom = &sim.geom;
    // the (r, z) axisymmetric section admits on-axis sphere bodies only: the
    // ring radius (slot 0 of the cartesian position/velocity) must be zero —
    // an off-axis "point" is a ring, a different object — and a CSG shape in
    // the section is a surface of revolution, a separate mask story.
    let rz =
        D == 2 && geom.coords == symbi_geometry::Geometry::Cylindrical && geom.axes[..2] == [0, 2];
    if rz {
        let bodies_chk = &im.bodies;
        for b in 0..bodies_chk.len() {
            assert!(
                im.shapes.get(b).and_then(|s| s.as_ref()).is_none(),
                "immersed body {b}: shaped CSG masks on the cylindrical r-z plane are unsupported \
                 (a section shape is a surface of revolution)",
            );
            let body = bodies_chk.get(b);
            assert!(
                body.position[0] == 0.0 && body.velocity[0] == 0.0,
                "immersed body {b} on the r-z plane must sit ON the symmetry axis with no radial \
                 motion: position[0] = {}, velocity[0] = {} (note: the cylindrical 2d DEFAULT \
                 plane is the r-z section — an (r, phi) disk sim must declare cyl_plane(RPhi))",
                body.position[0],
                body.velocity[0],
            );
        }
    }
    let n_delta = if nrg.is_some() { D + 2 } else { D + 1 };
    // the torque receipt slots after mass/force/energy: the moment of the
    // force receipt about the body center. rotation needs a plane, so 1d
    // books none and 2d only the z component.
    let n_torque = match D {
        3 => 3,
        2 => 1,
        _ => 0,
    };
    let bodies = &im.bodies;
    // the max Alfven speed squared c_a^2 = |B|^2 / rho over the interior lifts the wall relaxation
    // from the sound speed to the fast magnetosonic speed (bound to the kernel's `c_a2` scalar), so
    // the wall stays a signal-crossing stiff in the low-beta regions a magnetized body accumulates.
    // a magnetized sink's drain reads its local Alfven speed instead (the midpoint kernel below).
    // 0 off MHD, where the rate reduces to c_s exactly and a hydro run is unchanged.
    // under domain decomposition the max is a global property: the decomposed loop reduces the
    // per-tile maxima and publishes the global value (a per-tile local max would relax the same
    // wall cell at a different rate than the monolithic run). unset (the monolithic / single-gpu
    // path) => this grid's local max, which is the global max on a single grid.
    let c_a2_max: f64 = im.c_a2_override().unwrap_or(c_a2);
    // the mask centroid and widths read face positions through the runtime axis map, so a graded
    // axis binds the map's face-0 start and its decade slope or first width; the positions are
    // comoving (a = 1), the grid's own values on an axis without a map
    let (x_lo_k, dx_k) = kernel_geom(&geom.x_lo, &geom.dx, &geom.maps, geom.coords, 1.0);
    let bind_value = |bind: &ScalarBind, b: usize| -> f64 {
        let surface = bodies.get(b).spec.surface;
        match bind {
            ScalarBind::Ref(sref) => match *sref {
                ScalarRef::Dt => dt,
                ScalarRef::Gamma | ScalarRef::Cs => gamma,
                ScalarRef::Body { idx: 0, field } => body_scalar::<D>(Some(bodies), b as u8, field),
                other => geom_scalar(&x_lo_k, &dx_k, &geom.maps, &geom.index_offset, other)
                    .unwrap_or_else(|| panic!("penalize: unexpected scalar param {other:?}")),
            },
            ScalarBind::Spec(spec) if &**spec == "c_drain" => c_drain,
            ScalarBind::Spec(spec) if &**spec == "c_a2" => c_a2_max,
            // the porous dials, from the body's declared surface stack.
            ScalarBind::Spec(spec) => match (&**spec, surface) {
                ("porosity", symbi_ib::SurfaceSpec::Porous { porosity, .. }) => porosity,
                ("k_eta_n", symbi_ib::SurfaceSpec::Porous { k_eta_n, .. }) => k_eta_n,
                ("k_eta_t", symbi_ib::SurfaceSpec::Porous { k_eta_t, .. }) => k_eta_t,
                ("xi", symbi_ib::SurfaceSpec::TorqueFree { xi }) => xi,
                other => panic!("penalize: unexpected spec scalar {other:?}"),
            },
        }
    };
    // the force-normal receipt (form-drag / pressure) is appended after mass/force/energy/torque so
    // no existing slot index shifts: D slots at [n_delta + n_torque .. + D]. the kernels write it
    // last; the drain writes zero (no wall normal). the tangential (skin-friction) part is derived
    // downstream as force - force_normal.
    let scratch = feedback_scratch(sim, n_delta + n_torque + D);
    if sim.has_tracers() {
        im.reset_accretion_receipts(geom.interior.volume());
    }
    for b in 0..bodies.len() {
        // penalize every body that runs a surface stack (accretor or rigid wall); a body
        // with no mask (passive / purely gravitational) contributes no penalization.
        if bodies.get(b).mask_radius().is_none() {
            continue;
        }
        // an arbitrary-shape body runs the runtime-JIT'd shaped kernel (built + cached per distinct
        // geometry); a body with no shape is the analytic sphere via the AOT kernel below.
        if let Some(shape) = im.shapes.get(b).and_then(|s| s.as_ref()) {
            dispatch_penalize_shaped_body(
                sim,
                im,
                b,
                shape,
                n_delta,
                n_torque,
                scratch,
                &bind_value,
            );
            continue;
        }
        // A non-gravitating spherical surface has mass zero, so its free-fall
        // arm is zero and the same law reduces exactly to the acoustic rate.
        // the body's surface stack picks the baked kernel. the regime picks
        // the eos flavor: adiabatic recovers c_s from cons; iso reads the
        // constant `cs` param and carries the pressure in `prim.pre`. the porous
        // stack is baked for the adiabatic regime alone — an iso request fails
        // loud, so a run gets the surface physics it asked for.
        // the kernel name carries the chart suffix ("" / "_sph" / "_cyl"); Cartesian
        // reproduces the KernelId name exactly. the drain is the piece baked off-chart.
        let cart = symbi_geometry::Geometry::Cartesian;
        let coords_g = geom.coords;
        // a dyed run selects the twin that also drains `cons.chi`.
        let dye = if sim.has_passive_scalar() {
            "_dyed"
        } else {
            ""
        };
        // a magnetized sink's material drain runs the local-Alfven midpoint rate (second-order in
        // time), which reads the cell's own `bcell`. the drain leaves the field in place, so a rate
        // keyed on the domain-wide c_a2 max relaxes every sink cell at the emptiest cell's rate and
        // the whole interior evacuates in finite time; the local rate lets the inflow feed the
        // interior. the midpoint kernel is baked for the cartesian 3D grid and the 2.5D x-y grid: a
        // magnetic-slip body requires it, a magnetized drain on another chart is refused, and the
        // porous and torque-free surfaces keep the global-rate kernels.
        let has_slip = matches!(
            bodies.get(b).spec.magnetic,
            symbi_ib::MagneticSpec::Slip { .. }
        );
        let midpoint_baked = coords_g == cart && DOF == 3 && (D == 3 || D == 2);
        if has_slip {
            assert!(
                midpoint_baked,
                "the magnetic-slip midpoint drain is a cartesian kernel on a 3D grid or a 2.5D x-y \
                 grid; got coords {coords_g:?} D={D} DOF={DOF}"
            );
        }
        let magnetized_drain =
            sim.fields.mhd.is_some() && matches!(bodies.get(b).spec.surface, symbi_ib::SurfaceSpec::Drain);
        assert!(
            !magnetized_drain || midpoint_baked,
            "immersed body {b}: a magnetized drain relaxes at its local Alfven rate, a kernel baked \
             for the cartesian 3D grid and the 2.5D x-y grid; got coords {coords_g:?} D={D} DOF={DOF}"
        );
        let local_rate = has_slip || magnetized_drain;
        // the midpoint drain is baked with all three momentum components on either grid, so its
        // name carries the grid dimension alone; the isothermal twin reads the prescribed sound
        // speed and binds no energy slot.
        let name_owned: String = if local_rate {
            let closure = if nrg.is_some() { "" } else { "_iso" };
            format!("penalize_drain_midpoint{closure}{dye}_{D}d")
        } else {
            match (bodies.get(b).spec.surface, nrg.is_some()) {
            (symbi_ib::SurfaceSpec::Drain, true) => {
                penalize_name(&format!("penalize_drain{dye}"), coords_g, D, &geom.axes)
            }
            (symbi_ib::SurfaceSpec::Drain, false) => {
                penalize_name(&format!("penalize_drain_iso{dye}"), coords_g, D, &geom.axes)
            }
            (symbi_ib::SurfaceSpec::Porous { .. }, true) => {
                penalize_name(&format!("penalize_porous{dye}"), coords_g, D, &geom.axes)
            }
            (symbi_ib::SurfaceSpec::Porous { .. }, false) => penalize_name(
                &format!("penalize_porous_iso{dye}"),
                coords_g,
                D,
                &geom.axes,
            ),
            (symbi_ib::SurfaceSpec::TorqueFree { .. }, false) => penalize_name(
                &format!("penalize_torque_free_iso{dye}"),
                coords_g,
                D,
                &geom.axes,
            ),
            (symbi_ib::SurfaceSpec::TorqueFree { .. }, true) => penalize_name(
                &format!("penalize_torque_free{dye}"),
                coords_g,
                D,
                &geom.axes,
            ),
            }
        };
        // 2.5D MHD (DOF > D) selects the DOF-aware `_dof{DOF}` kernel that drains all momentum
        // components; hydro / full 3D MHD (DOF == D) keep the base name. the baked matrix covers
        // cartesian all-surfaces + curvilinear drain; anything else fails loud as an unbaked kernel.
        let name_owned = if DOF != D && !local_rate {
            format!("{name_owned}_dof{DOF}")
        } else {
            name_owned
        };
        let name: &str = &name_owned;
        // the reduction/dispatch box. on a Cartesian grid the kernel's declared
        // support ball clamps to an index box (identical to the feedback
        // drain). off Cartesian the support ball is a coordinate ball
        // spanning a non-rectangular index region (a centered accretor masks a full
        // phi-ring, whose index extent spans every phi cell), so dispatch
        // over the full interior — the mask is an exact zero outside the physical
        // ball by tanh saturation, so this is correct, just unoptimized.
        let names = super::binding::kernel_scalar_names(name);
        // the index box assumes uniform spacing, so a graded axis also dispatches over the full
        // interior
        let bbox = if coords_g != cart || geom.maps.is_some() {
            Some(geom.interior.clone())
        } else {
            super::binding::kernel_output_support(name)
                .and_then(|support| {
                    support.eval_ball(&|pname: &str| {
                        let (_, bind) = names
                            .iter()
                            .find(|(n, _)| n == pname)
                            .unwrap_or_else(|| panic!("support param '{pname}' not in '{name}'"));
                        bind_value(bind, b)
                    })
                })
                .and_then(|(center, r_cut)| {
                    let spaces: [symbi_algebra::Space; D] = std::array::from_fn(|a| {
                        let s = &geom.interior.spaces[a];
                        // whole-grid bounds, shifted onto the tile by its offset
                        let off = geom.index_offset[a];
                        let lo_x = (center[a] - r_cut - geom.x_lo[a]) / geom.dx[a];
                        let hi_x = (center[a] + r_cut - geom.x_lo[a]) / geom.dx[a];
                        let lo = (lo_x.floor() as isize - off).clamp(s.lo, s.hi);
                        let hi = (hi_x.ceil() as isize + 1 - off).clamp(s.lo, s.hi);
                        symbi_algebra::Space {
                            name: s.name,
                            lo,
                            hi,
                        }
                    });
                    spaces
                        .iter()
                        .all(|sp| sp.lo < sp.hi)
                        .then(|| Domain::new(spaces))
                })
        };
        let Some(bbox) = bbox else { continue };

        // bound by manifest. the cons fields are in-place (read + write), so the manifest carries
        // them as outputs: den, mom over all DOF (the `_dof{DOF}` kernel drains every momentum
        // component), nrg on an energy regime, the drained `cons.chi` on a dyed run, then the
        // `pen_0_*` receipt slots (mass, in-plane force, energy, torque, normal force).
        let (inputs, outputs) = bind_by_manifest(name, |b| match b {
            FieldBind::Ref(fref) => resolve_path(sim, None, None, 0, *fref),
            other => resolve_penalize_slot(other, nrg.is_some(), scratch),
        });
        let scalars = scalars_for(name, |bind| Sc::from_f64(bind_value(bind, b)));
        dispatch_fields::<Sc, Mem, D>(
            name,
            &geom.allocated,
            &bbox,
            &inputs,
            &outputs,
            &[],
            &scalars,
        );

        let mut delta = symbi_ib::ExactBodyDelta::<D>::new(b);
        delta.mass = feedback_sum(&scratch[0], &bbox);
        if sim.has_tracers() && bodies.get(b).has_accretion() {
            crate::regimes::substrate_gpu::device_sync::<Mem>();
            im.record_accretion_receipt(
                b,
                geom.interior.iter().map(|coord| {
                    if bbox.contains(coord) {
                        scratch[0].view().at(coord).to_f64()
                    } else {
                        0.0
                    }
                }),
            );
        }
        for a in 0..D {
            delta.force[a] = feedback_sum(&scratch[1 + a], &bbox);
        }
        if nrg.is_some() {
            delta.energy = feedback_sum(&scratch[D + 1], &bbox);
        }
        // torque: the 3d slots are (x, y, z); the single 2d slot is the moment about the axis
        // normal to the grid plane (y on the meridional x-z section of the spherical chart).
        for k in 0..n_torque {
            let axis = if n_torque == 1 { planar_torque_axis(geom.coords) } else { k };
            delta.torque[axis] = feedback_sum(&scratch[n_delta + k], &bbox);
        }
        // the appended form-drag (normal-projected) force: D slots after the torque block.
        for a in 0..D {
            delta.force_normal[a] = feedback_sum(&scratch[n_delta + n_torque + a], &bbox);
        }
        im.diagnostics.accumulate_exact(&delta);
    }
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
    dispatch_named(sim, &sim.fields.cons.den, None, 0, &name, &sim.geom.interior, &[], &scalars);
}

/// isothermal backward feedback: like `dispatch_body_feedback` but reads `prim.pre`
/// for the energy slot (manifest order: cons.den, mom_0.., prim.pre).
pub fn dispatch_body_feedback_iso<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    pre: &Field<Sc, D, Mem>,
    dt: f64,
) where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    if D < 2 {
        return;
    }
    let geom = &sim.geom;
    let sfx = gas_plane_suffix(geom, DOF);
    let name = format!("body_feedback_iso{sfx}_{D}d");
    let scalars = resolve_body_scalars(sim, dt, 0.0, &name);
    let per_body = D + 4;
    let n_out = symbi_ib::MAX_SOURCE_BODIES * per_body;

    let scratch: Vec<Field<Sc, D, Mem>> = (0..n_out)
        .map(|_| Field::<Sc, D, Mem>::zeros(&geom.allocated).expect("feedback scratch alloc"))
        .collect();
    // bound by manifest: cons.den, mom_0.., prim.pre (pure reads) -> the per-body
    // `fb_{b}_*` reduction slots.
    let (inputs, outputs) = bind_by_manifest(&name, |b| match b {
        FieldBind::Ref(fref) => resolve_path(sim, Some(pre), None, 0, *fref),
        other => resolve_feedback_slot(other, per_body, &scratch),
    });
    dispatch_fields::<Sc, Mem, D>(
        &name,
        &geom.allocated,
        &geom.interior,
        &inputs,
        &outputs,
        &[],
        &scalars,
    );

    let sums: Vec<symbi_algebra::ExactSum> = scratch.iter().map(|s| feedback_sum(s, &geom.interior)).collect();
    if let Some(ref im) = sim.immersed {
        for b in 0..symbi_ib::MAX_SOURCE_BODIES {
            let base = b * per_body;
            // a bare drain/gravity sink has no wall surface, so no form-drag (normal) split.
            let mut delta = symbi_ib::ExactBodyDelta::<D>::new(b);
            for g in 0..D {
                delta.force[g] = sums[base + g].clone();
            }
            for t in 0..3 {
                delta.torque[t] = sums[base + D + t].clone();
            }
            delta.mass = sums[base + D + 3].clone();
            im.diagnostics.accumulate_exact(&delta);
        }
    }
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
                    && super::params::penalize_owns_accretion::<D, DOF, Mem, Sc>(sim)
                {
                    0.0
                } else {
                    body_scalar::<D>(bodies, *idx, *field)
                }
            }
            ScalarBind::Ref(sref) => motion_scalar(&sim.motion, geom.coords, D, *sref)
                .or_else(|| geom_scalar(&x_lo_phys, &dx_phys, &sim.geom.maps, &sim.geom.index_offset, *sref))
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

/// the face-flux scheme as one value: solver x reconstruction x eos closure x the
/// scheme dials. these traveled as eight positional arguments, several of them
/// same-typed floats -- a transposition typechecked and silently dispatched a
/// different scheme. the per-call context (field store, sweep direction, the
/// primary eos scalar) stays positional; the scheme travels as this struct.
#[derive(Clone, Copy)]
pub struct FluxSpec {
    pub theta: f64,
    pub solver: Solver,
    pub recon: symbi_discretize::Recon,
    // the eos closure arm: the taub-mathews (`_tm`) flux twins are baked for the
    // rhd flat-cartesian family only; every other regime passes `IdealGamma`
    // (empty suffix, names unchanged). the gamma scalar stays bound on the tm
    // arm (bound-but-inert, uniform ABI).
    pub eos: symbi_discretize::EosArm,
    // the ppm convergence-gated flatten dials (onset, full), bound to the ppm
    // kernels' `flatten_onset`/`flatten_full` scalars. (0, 0) — or any
    // full <= onset — is the pure parabola; only the ppm kernels declare the
    // scalars, so the values are inert on every other reconstruction.
    pub flatten: (f64, f64),
    // whether the face reconstruction limits the state or its departure from local hydrostatic
    // equilibrium. an axis of the reconstruction, orthogonal to the solver, so every pairing is
    // dispatchable -- including the balanced HLLE the first-order redo needs.
    pub balance: symbi_discretize::coords::Balance,
    pub rusanov: bool,
}

impl FluxSpec {
    /// the positivity-preserving first-order redo derived from the evolution
    /// scheme: hlle at theta = 0 (pcm) on the plm kernel, flatten-free. the eos
    /// closure and the reconstruction balance are kept -- a gamma-law fallback
    /// against taub-mathews states would splice a different physics into the
    /// troubled faces, and a plain-reconstruction fallback under a balanced
    /// evolution would deposit the hydrostatic residual it was invoked to avoid.
    pub fn first_order(self) -> Self {
        Self {
            theta: 0.0,
            solver: Solver::Hlle,
            recon: symbi_discretize::Recon::Plm,
            flatten: (0.0, 0.0),
            ..self
        }
    }
}

/// whether the face flux of this scheme has a stationary twin (`_stationary`): the plain cartesian
/// adiabatic HLLE and HLLC fluxes under either reconstruction, on a flat chart-free layout. every
/// other family evaluates its face velocity in the general kernel
pub(crate) fn stationary_flux_baked(
    prefix: &str,
    solver_sfx: &str,
    balance: symbi_discretize::coords::Balance,
    eos: symbi_discretize::EosArm,
    geom_sfx: &str,
    spacetime: symbi_geometry::Spacetime,
) -> bool {
    prefix == "adiabatic"
        && matches!(solver_sfx, "" | "_hllc")
        && balance == symbi_discretize::coords::Balance::Plain
        && eos == symbi_discretize::EosArm::IdealGamma
        && geom_sfx.is_empty()
        && spacetime == symbi_geometry::Spacetime::Minkowski
}

pub fn dispatch_flux<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    pre: &Field<Sc, D, Mem>,
    prefix: &str,
    dir: usize,
    primary: f64,
    spec: FluxSpec,
) where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let motion = if stationary_flux_applies(sim, prefix, dir, spec) {
        symbi_discretize::coords::FaceMotion::Stationary
    } else {
        symbi_discretize::coords::FaceMotion::Moving
    };
    dispatch_flux_with_motion(sim, pre, prefix, dir, primary, spec, motion);
}

/// the face-flux kernel the dispatch along `dir` runs for scheme `spec` and face motion `motion`:
/// the name the bake gives it, resolved from the grid's chart, spacetime and momentum layout
pub fn face_flux_kernel_name<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    prefix: &str,
    dir: usize,
    spec: FluxSpec,
    face_motion: symbi_discretize::coords::FaceMotion,
) -> String
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    let FluxSpec { solver, recon, eos, balance, rusanov, .. } = spec;
    // the flux is geometry-independent apart from two things: the axis-role velocity layout
    // (DOF>NDIM, spherical swirl / cyl-axisymmetric) and the cartesian GR chart (`_cart`, an
    // off-diagonal metric with shift on every axis, distinct from the implicit spherical GR
    // default). flat cartesian + spherical GR stay unsuffixed. `DOF != D` is the flux-path
    // spelling of `dof > ndim` (the flux carries the momentum DOF at or above the grid dimension).
    let geom_sfx = gr_chart_dof_tag(sim.geom.coords, sim.geom.spacetime, DOF, D);
    // the FOFC first-order redo on a curved background runs the light-cone Lax-Friedrichs (rusanov)
    // fan — a distinct baked kernel (`_rusanov`), the provably admissibility-preserving low-order
    // scheme. rusanov is GR-only (a curved-spacetime kernel); the flat first-order redo is HLLE at
    // theta = 0 through the normal solver suffix.

    // a well-balanced reconstruction evaluates the body potential at cartesian positions, so it
    // is the one flux baked per chart; the chart segment therefore rides with the balance axis
    // and is empty for a plain reconstruction. keying it on the balance rather than on the solver
    // is what lets the first-order redo be balanced: that redo runs HLLE.
    let wb_chart = match balance {
        symbi_discretize::coords::Balance::Plain => "",
        symbi_discretize::coords::Balance::Hydrostatic => {
            // the balanced reconstruction's local profile is the gamma-law isentrope
            // (`LocalEquilibrium`: rho ~ [1 + (gamma-1) dphi/cs^2]^(1/(gamma-1))). that curve
            // is the eos's isentrope for a gamma law alone; under another closure
            // dp_eq/dphi departs from -rho_eq and the transform reintroduces the face jump it
            // exists to remove, silently, since the balance test exercises gamma = 5/3. refused
            // rather than approximated; a synge-gas balanced reconstruction needs its own profile.
            assert!(
                eos == symbi_discretize::EosArm::IdealGamma,
                "the well-balanced reconstruction is gamma-law only: its local profile is \
                 the ideal-gas isentrope, which is not an isentrope of the {eos:?} closure"
            );
            symbi_discretize::kernel_slug::coord_suffix(sim.geom.coords)
        }
    };
    let solver_sfx = if rusanov {
        "_rusanov"
    } else {
        solver.kernel_suffix()
    };
    // the GR path selects the metric-aware Valencia flux (`RhdGr`): its name carries the
    // spacetime slug (`rhd_face_flux{_schw|_ks}_{D}d_{dir}`), baked only for a curved
    // spacetime. flat (Minkowski) keeps the unsuffixed flux; `face_flux_name` appends the slug.
    let recon_sfx = recon.suffix();
    let eos_sfx = eos.suffix();
    symbi_discretize::kernel_slug::FaceFluxName {
        prefix,
        solver: solver_sfx,
        recon: recon_sfx,
        balance: balance.suffix(),
        chart: wb_chart,
        eos: eos_sfx,
        geom: geom_sfx,
        motion: face_motion.suffix(),
        spacetime: sim.geom.spacetime,
        ndim: D,
        dir,
        ..Default::default()
    }
    .build()
}

/// whether the stationary twin of this flux is baked and the faces swept along `dir` stand still
pub fn stationary_flux_applies<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    prefix: &str,
    dir: usize,
    spec: FluxSpec,
) -> bool
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    let geom_sfx = gr_chart_dof_tag(sim.geom.coords, sim.geom.spacetime, DOF, D);
    let solver_sfx = if spec.rusanov { "_rusanov" } else { spec.solver.kernel_suffix() };
    stationary_flux_baked(prefix, solver_sfx, spec.balance, spec.eos, geom_sfx, sim.geom.spacetime)
        && faces_stationary(&sim.motion, sim.geom.coords, D, dir)
}

/// the face flux along `dir` with the face motion `motion`: the general kernel, which evaluates
/// the grid velocity at every face, or its stationary twin, which takes it as zero. the twin is
/// refused unless it is baked for the scheme and the faces stand still
#[allow(clippy::too_many_arguments)]
pub fn dispatch_flux_with_motion<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    pre: &Field<Sc, D, Mem>,
    prefix: &str,
    dir: usize,
    primary: f64,
    spec: FluxSpec,
    face_motion: symbi_discretize::coords::FaceMotion,
) where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    assert!(
        face_motion == symbi_discretize::coords::FaceMotion::Moving || stationary_flux_applies(sim, prefix, dir, spec),
        "dispatch_flux: the stationary {prefix} flux along axis {dir} applies to a baked scheme on faces that stand \
         still; this sweep has a nonzero face-velocity scalar or no stationary twin"
    );
    let FluxSpec {
        theta,
        recon,
        eos,
        flatten,
        rusanov,
        ..
    } = spec;
    // the gas flux on a curved spacetime is baked for HLLE, with the rusanov fan as its
    // first-order fallback; any other solver refuses here by name, ahead of the kernel lookup
    if sim.geom.spacetime != symbi_geometry::Spacetime::Minkowski && !rusanov {
        if let Some(refusal) = spec.solver.curved_gas_refusal(symbi_sim::checkpoint::spacetime_name(sim.geom.spacetime)) {
            panic!("{refusal}");
        }
    }
    if eos == symbi_discretize::EosArm::TaubMathews {
        // the tm flux twins are chart-free like every DOF == D rhd flux (the
        // curvilinear factors ride godunov + the wave-speed map), but they are
        // baked for the flat spacetime and the plain momentum layout only.
        assert!(
            prefix == "rhd"
                && sim.geom.spacetime == symbi_geometry::Spacetime::Minkowski
                && DOF == D
                && !rusanov,
            "the taub-mathews flux twins are baked for the flat rhd family \
             (minkowski, ncomp == ndim) only"
        );
    }
    // the ppm face pair loads -3..+2 along the sweep and is baked for the flat
    // cartesian adiabatic family only; anything else must refuse here, loudly,
    // before an unbaked-kernel panic or a garbage ghost read could occur.
    if recon == symbi_discretize::Recon::Ppm {
        assert!(
            prefix == "adiabatic",
            "ppm reconstruction is baked for the adiabatic (newtonian ideal-gas) flux only; \
             the {prefix} flux family has no ppm twin"
        );
        assert!(
            sim.geom.coords == symbi_geometry::Geometry::Cartesian
                && sim.geom.spacetime == symbi_geometry::Spacetime::Minkowski
                && !rusanov,
            "ppm reconstruction is baked for the flat cartesian chart only"
        );
        assert!(
            sim.geom.ng >= 3,
            "ppm reconstruction loads -3..+2 along the sweep but the allocated ghost \
             width is {}; build the sim with .ghosts(3)",
            sim.geom.ng
        );
    }
    // HLLD is MHD-only by physics — the magnetosonic + Alfven + contact wave structure needs the
    // magnetic field. the (solver, regime) matrix is enforced at bind time in `with_solver`
    // (every non-MHD substrate set validates `Solver::valid_for` before storing `solver`, and the
    // iso path here hardcodes HLLE), so a `dispatch_flux` reaching here off MHD already carries an
    // MHD-free solver and the check is settled upstream.
    let face = sim.geom.interior.face_domain(dir);
    let name = face_flux_kernel_name(sim, prefix, dir, spec, face_motion);
    // scalars by name: the regime's `primary` (bound to `gamma`; iso passes ISO_GAMMA) + the
    // regime-generic `theta` (the theta-MC limiter compression; theta == 1 -> plain minmod).
    // name binding keeps a kernel's theta declaration from shifting a positional arg here.
    // mesh motion: physical face coordinates (expanding axes scaled by a)
    // pair with the hubble rate so `vface = H * r_phys`; the per-instance
    // (per-dir) rates gate the static curvilinear axes and route uniform
    // translation to axis 0. every binding is exactly identity/zero static.
    let a = sim.motion.a;
    // the flat flux reads physical face coordinates (mesh-motion vface); the GR flux reads the
    // radial face position through `gv_axis_face_at`, which — on a log-radial grid — needs the
    // log-aware kernel scalars (dx is the log slope), exactly as the shift/godunov dispatches. GR
    // runs a static mesh, so kernel_geom == physical_geom for the uniform case.
    let (x_lo_phys, dx_phys) = kernel_geom(
        &sim.geom.x_lo,
        &sim.geom.dx,
        &sim.geom.maps,
        sim.geom.coords,
        a,
    );
    // the flux is a per-direction kernel; it declares the moving-mesh rate for
    // its sweep axis as `mesh_adot_{dir}` (via MeshScalar) — the per-axis
    // convention + resolver the wave-speed and godunov dispatches use. every mesh
    // rate resolves through `motion_scalar` and every physical spacing through
    // `geom_scalar`.
    let scalars = scalars_for(&name, |bind| {
        let sref = match bind {
            ScalarBind::Ref(sref) => sref,
            // the ppm flatten dials ride the spec-scalar channel: the ppm
            // kernels alone declare them, so this arm is reached on the ppm
            // reconstruction.
            ScalarBind::Spec(spec) if &**spec == "flatten_onset" => {
                return Sc::from_f64(flatten.0);
            }
            ScalarBind::Spec(spec) if &**spec == "flatten_full" => {
                return Sc::from_f64(flatten.1);
            }
            // the clamp-free HLLC-LM kernel declares this scalar, so the arm is
            // reached on that solver.
            other => panic!("dispatch_flux: unexpected spec scalar {other:?}"),
        };
        match *sref {
            ScalarRef::Gamma => Sc::from_f64(primary),
            ScalarRef::Theta => Sc::from_f64(theta),
            // the well-balanced reconstruction reads the body params the forward source reads,
            // so what it balances against is the discrete force the scheme exerts rather than an
            // analytic profile that agrees with it to truncation order. a sim without an immersed
            // side-car resolves every slot to zero, which zeroes the potential and returns the
            // reconstruction to the plain one identically.
            ScalarRef::Body { idx, field } => {
                let bodies = sim.immersed.as_ref().map(|im| &im.bodies);
                Sc::from_f64(body_scalar::<D>(bodies, idx, field))
            }
            // the GR flux builds the in-kernel spatial metric at the face from the lapse mass M.
            ScalarRef::SchwarzschildMass => Sc::from_f64(
                sim.geom.spacetime_scalars.iter()
                    .find(|(n, _)| n == "schwarzschild_mass")
                    .map(|(_, v)| *v)
                    .expect("dispatch_flux: GR flux needs schwarzschild_mass but the metric supplied none"),
            ),
            ScalarRef::KerrSpin => Sc::from_f64(
                sim.geom.spacetime_scalars.iter()
                    .find(|(n, _)| n == "kerr_spin")
                    .map(|(_, v)| *v)
                    .expect("dispatch_flux: GR flux needs kerr_spin but the metric supplied none"),
            ),
            other => {
                // the stationary twin traces a zero face velocity and declares no mesh rate and
                // no axis position; a declared one means the bake and this dispatch disagree
                assert!(
                    face_motion == symbi_discretize::coords::FaceMotion::Moving,
                    "dispatch_flux: the stationary flux '{name}' declares the moving-face scalar {other:?}"
                );
                Sc::from_f64(
                    motion_scalar(&sim.motion, sim.geom.coords, D, other)
                        .or_else(|| geom_scalar(&x_lo_phys, &dx_phys, &sim.geom.maps, &sim.geom.index_offset, other))
                        .unwrap_or_else(|| panic!("dispatch_flux: unexpected scalar {other:?}")),
                )
            }
        }
    });
    // PoC: drive the flux dispatch over a `BlockGrid` cover of the face domain
    // (env `SYMBI_FLUX_BLOCK`), one launch per block. the blocks
    // partition `face` (the proven law), and the flux is a pure function of the
    // prim stencil per face cell, so every face flux is computed exactly once with
    // identical inputs -> bit-identical to the single dispatch. this validates the
    // block primitive on the real hydro path, generically: dispatch_flux is the one
    // path every regime shares on a uni-grid SimState and on each smr level alike.
    // the shared auto block policy is applied inside dispatch_named (universal).
    dispatch_named(sim, pre, None, dir, &name, &face, &[], &scalars);
}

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
            ScalarBind::Ref(sref) => geom_scalar(&x_lo_k, &dx_k, &sim.geom.maps, &sim.geom.index_offset, *sref)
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
pub fn godunov_kernel_name<const D: usize, const DOF: usize, Mem, Sc>(sim: &FieldStore<D, DOF, Mem, Sc>, prefix: &str) -> String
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
pub fn godunov_with_sources_kernel_name<const D: usize, const DOF: usize, Mem, Sc>(sim: &FieldStore<D, DOF, Mem, Sc>, prefix: &str, source_id: &str) -> String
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

#[cfg(test)]
mod shaped_penalize_binding_tests {
    use super::shaped_penalize_ir;
    use crate::regimes::substrate_kernels::binding::{bind_by_binds, resolve_penalize_slot};
    use symbi_algebra::{domain, index};
    use symbi_grid::Field;
    use symbi_ir::{FieldBind, FieldRef, StateComp, StateSlot};
    use symbi_xpu::HostMemory;

    const D: usize = 2;
    type HostField = Field<f64, D, HostMemory>;

    /// the device path binds the shaped porous kernel by the manifest its runtime IR
    /// carries, through the same `bind_by_binds` the baked kernels use. the in-place
    /// cons fields fold into the output group as den, mom.., nrg, followed by the
    /// receipt scratch in `resolve_penalize_slot` order (mass, force[D], energy,
    /// torque, normal force), and the input group is empty.
    #[test]
    fn shaped_penalize_runtime_ir_binds_cons_then_receipts_in_manifest_order() {
        let dom = domain([index("i").over(4), index("j").over(4)]);
        let field = || HostField::zeros(&dom).expect("alloc");
        let (den, mom, nrg) = (field(), [field(), field()], field());
        let n_delta = 1 + D + 1;
        let n_torque = symbi_discretize::gv_penalize::torque_axes(D).len();
        let scratch: Vec<HostField> = (0..n_delta + n_torque + D).map(|_| field()).collect();

        let shape = symbi_ib::sdf::SdfExpr::<f64, 3>::sphere([0.0; 3], 0.5);
        let sk = shaped_penalize_ir(
            symbi_discretize::Coords::Cartesian,
            D,
            D,
            true,
            false,
            &shape,
        );
        let binds = symbi_ir::kernel_bindings_from_ir(&sk.ir);
        assert_eq!(binds, sk.binds, "the cached manifest is the blob's own");

        let (inputs, outputs) = bind_by_binds(&sk.name, &binds, |b| match b {
            FieldBind::Ref(FieldRef::State {
                slot: StateSlot::Cons,
                comp,
            }) => match *comp {
                StateComp::Den => &den,
                StateComp::Mom(k) => &mom[k as usize],
                StateComp::Nrg => &nrg,
                StateComp::Chi => panic!("the shaped kernel carries no dye"),
            },
            other => resolve_penalize_slot::<f64, HostMemory, D>(other, true, &scratch),
        });

        assert!(
            inputs.is_empty(),
            "every cons field is in place, so the input group is empty; got {}",
            inputs.len()
        );
        let expected: Vec<&HostField> = std::iter::once(&den)
            .chain(mom.iter())
            .chain(std::iter::once(&nrg))
            .chain(scratch.iter())
            .collect();
        assert_eq!(outputs.len(), expected.len());
        for (ii, (got, want)) in outputs.iter().zip(&expected).enumerate() {
            assert!(
                std::ptr::eq(*got, *want),
                "output {ii} departs from the den, mom.., nrg, receipts order"
            );
        }
    }
}
