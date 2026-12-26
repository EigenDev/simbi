// =============================================================================
// azimuthal_law_tests.rs
//
// azimuthal law tests checks for viscous.
//
// usage:
//   cargo test -p symbi-hydro --lib azimuthal_law_tests::
// =============================================================================

use super::*;

#[test]
fn a_kinematic_law_is_the_dynamic_law_with_one_more_density_power() {
    let (nu_0, r_0, a, rho_0, b) = (0.01, 2.0, 0.5, 4.0, 1.0);
    let k = DynamicViscosityLaw::kinematic(nu_0, r_0, a, rho_0, b);
    for (r, rho) in [(1.0_f64, 1.0_f64), (3.0, 0.25), (0.5, 8.0)] {
        let mu = dynamic_viscosity(k.scale, k.radius, k.radius_power, k.density, k.density_power, r, rho);
        let want = rho * nu_0 * (r / r_0).powf(a) * (rho / rho_0).powf(b);
        assert!((mu - want).abs() <= 1e-14 * want, "({r}, {rho}): {mu} against {want}");
    }
}

#[test]
fn zero_powers_give_the_bare_scale_exactly() {
    for (r, rho) in [(1.0_f64, 1.0_f64), (3.7, 0.2)] {
        assert_eq!(dynamic_viscosity(0.125, 2.0, 0.0, 3.0, 0.0, r, rho), 0.125);
    }
}
