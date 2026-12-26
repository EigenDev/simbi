// =============================================================================
// rmhd_fan_field.rs
//
// verify the magnetic field selected by the moving RMHD fan using induction
// transport through two faces in the same wave sector.
//
// usage:
//   cargo test -p symbi-hydro --test rmhd_fan_field
// =============================================================================

use symbi_algebra::{FaceNormal, Normalized};
use symbi_hydro::{
    Density, IdealGas, MhdPrim, Pressure, Prim, Rmhd, Tensor,
    riemann::{hlld_rmhd_face, hlld_rmhd_states},
    spatial_metric::SpatialMetric,
};

#[test]
fn sampled_field_is_the_negative_speed_slope_of_induction() {
    let gas = IdealGas { gamma: 4.0 / 3.0 };
    let normal = Normalized::axis(0);
    let metric = SpatialMetric::flat();
    for (bn, by, speed, pressure, success) in [
        (0.4, 0.2, 0.05, 1.0, true),
        (0.1, 1.0, 0.86, 0.001, false),
    ] {
        let side = |sign: f64| {
            MhdPrim::new(
                Prim::adiabatic(
                    Density(1.0),
                    Tensor::new([-sign * speed, 0.0, 0.0]),
                    Pressure(pressure),
                ),
                Tensor::new([bn, sign * by, 0.1]),
            )
        };
        let (left, right) = (side(1.0), side(-1.0));
        let fan = hlld_rmhd_states(&Rmhd, &gas, &left, &right, &normal, &metric);
        assert_eq!(fan.success, if success { 1.0 } else { 0.0 });
        let sample = |w| hlld_rmhd_face(&Rmhd, &gas, &left, &right, &normal, w, &metric);
        let h = 1.0 / 128.0;
        let mut waves = vec![-1.0, fan.lam[0]];
        if success {
            waves.extend([fan.alf[0], fan.lstar, fan.alf[1]]);
        }
        waves.extend([fan.lam[1], 1.0]);
        for sector in waves.windows(2) {
            let center = 0.5 * (sector[0] + sector[1]);
            assert!(sector[0] < center - h && center + h < sector[1]);
            let low = sample(center - h);
            let high = sample(center + h);
            let resolved = sample(center);
            for tt in 1..3 {
                let a = low.flux.mag()[tt];
                let b = high.flux.mag()[tt];
                let expected = 2.0 * h * resolved.field[tt];
                // the two moving-face fluxes include products, sums and the HLL
                // quotient. allow roundoff at unit scale for the normalized data.
                let bound = 32.0 * f64::EPSILON * (1.0 + a.abs() + b.abs());
                assert!((a - b - expected).abs() <= bound, "sector {sector:?}, component {tt}");
            }
        }
    }
}
