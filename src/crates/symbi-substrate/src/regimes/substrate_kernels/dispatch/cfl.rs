// =============================================================================
// cfl.rs
//
// reduce wave speeds and body accelerations into timestep limits.
//
// usage:
//   body_peak_acceleration(sim);
// =============================================================================

use super::super::layout::{plane_suffix, spacetime_slug};
use super::super::params::{ScalarBind, geom_scalar, kernel_geom, motion_scalar, scalars_for};
use super::{dispatch_named, state_finite_over_allocated};
use crate::kernels::support::cfl_from_lambda;
use crate::regimes::substrate_gpu::field_max_reduce;
use std::sync::atomic::{AtomicU64, Ordering};
use symbi_algebra::OrderedNumeric;
use symbi_carrier::Scalar;
use symbi_grid::Field;
use symbi_ir::ScalarRef;
use symbi_sim::state::FieldStore;
use symbi_xpu::MemoryStorage;

static CFL_DIAGNOSTIC_CALLS: AtomicU64 = AtomicU64::new(0);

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
    gravity_limited_dt(
        hydro_dt,
        cfl,
        body_peak_acceleration(sim),
        min_physical_width,
    )
}

/// the summed peak accelerations of the softened immersed bodies, zero without bodies
pub fn body_peak_acceleration<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
) -> f64
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    sim.immersed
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
pub(super) fn gas_plane_suffix<const D: usize>(
    geom: &symbi_sim::state::PartitionGeometry<D>,
    dof: usize,
) -> &'static str {
    assert!(
        !(geom.coords == symbi_geometry::Geometry::Cylindrical && D == 2 && dof == 2)
            || geom.plane_declared,
        "a cylindrical 2D grid of two velocity components declares no plane: its kernels evolve (v_r, v_z) on the (r, z) plane          or (v_r, v_phi) on the (r, phi) disk. declare it at construction with `.cyl_plane(CylPlane::Rz)` or `.cyl_plane(CylPlane::RPhi)`;          a grid built before this rule evolved the (r, phi) disk"
    );
    plane_suffix(geom.coords, dof, &geom.axes)
}

/// the baked wave-speed map `cfl_wave_speed` launches on `sim` for the regime `prefix`: the
/// chart segment follows the plane the grid declares and the velocity layout it stores
pub fn wave_speed_kernel_name<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    prefix: &str,
    eos: symbi_discretize::EosArm,
) -> String
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    let geom = &sim.geom;
    format!(
        "{prefix}_wave_speed_map{}{}{}_{D}d",
        eos.suffix(),
        gas_plane_suffix(geom, DOF),
        spacetime_slug(geom.spacetime)
    )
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
