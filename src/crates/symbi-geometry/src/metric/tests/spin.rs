// =============================================================================
// spin.rs
//
// check spin against independent coordinate identities and limiting cases.
//
// usage:
//   cargo test -p symbi-geometry --lib metric::tests::spin
// =============================================================================

use super::super::{
    KerrKSCartesian, KerrKSCylindrical, Metric, SchwarzschildKSCartesian,
    SchwarzschildKSCylindrical,
};
use symbi_algebra::Tensor;
use symbi_carrier::Scalar;

#[test]
fn kerr_ks_cylindrical_reduces_to_schwarzschild_at_zero_spin() {
    let kerr = KerrKSCylindrical {
        mass: 1.0_f64,
        spin: 0.0,
    };
    let schw = SchwarzschildKSCylindrical { mass: 1.0_f64 };
    for &(rr, phi, z) in &[(3.0_f64, 0.7, 1.5), (0.9, -1.2, -0.4), (10.0, 2.0, 0.0)] {
        let p = Tensor::new([rr, phi, z]);
        let a = <KerrKSCylindrical<f64> as Metric<f64, 3>>::lapse(&kerr, p);
        let b = <SchwarzschildKSCylindrical<f64> as Metric<f64, 3>>::lapse(&schw, p);
        assert!(
            (a - b).abs() < 1e-14,
            "lapse mismatch at ({rr},{phi},{z}): {a} vs {b}"
        );
        let ga = <KerrKSCylindrical<f64> as Metric<f64, 3>>::spatial_metric(&kerr, p);
        let gb = <SchwarzschildKSCylindrical<f64> as Metric<f64, 3>>::spatial_metric(&schw, p);
        for ii in 0..3 {
            for jj in 0..3 {
                assert!(
                    (ga[(ii, jj)] - gb[(ii, jj)]).abs() < 1e-12,
                    "gamma mismatch"
                );
            }
        }
        let sa = <KerrKSCylindrical<f64> as Metric<f64, 3>>::shift(&kerr, p);
        let sb = <SchwarzschildKSCylindrical<f64> as Metric<f64, 3>>::shift(&schw, p);
        for ii in 0..3 {
            assert!(
                (sa[ii] - sb[ii]).abs() < 1e-13,
                "shift mismatch on axis {ii}"
            );
        }
    }
}

#[test]
fn kerr_ks_cylindrical_inverse_determinant_and_lapse_identity() {
    let kerr = KerrKSCylindrical {
        mass: 1.0_f64,
        spin: 0.9,
    };
    for &(rr, phi, z) in &[(2.5_f64, 0.3, 0.8), (1.1, -2.0, -1.7), (6.0, 1.0, 0.2)] {
        let p = Tensor::new([rr, phi, z]);
        let g = <KerrKSCylindrical<f64> as Metric<f64, 3>>::spatial_metric(&kerr, p);
        let gi = <KerrKSCylindrical<f64> as Metric<f64, 3>>::spatial_metric_inv(&kerr, p);
        for ii in 0..3 {
            for jj in 0..3 {
                let mut acc = 0.0;
                for kk in 0..3 {
                    acc += g[(ii, kk)] * gi[(kk, jj)];
                }
                let want = if ii == jj { 1.0 } else { 0.0 };
                assert!(
                    (acc - want).abs() < 1e-12,
                    "gamma*gamma^-1 != I at ({ii},{jj}): {acc}"
                );
            }
        }
        // the null l preserves det g: alpha sqrt(gamma) = sqrt(det g0) = R exactly.
        let alpha = <KerrKSCylindrical<f64> as Metric<f64, 3>>::lapse(&kerr, p);
        let sg = <KerrKSCylindrical<f64> as Metric<f64, 3>>::sqrt_det_gamma(&kerr, p);
        assert!(
            (alpha * sg - rr).abs() < 1e-12,
            "alpha sqrt(gamma) != R: {} vs {rr}",
            alpha * sg
        );
    }
}

#[test]
fn kerr_ks_cylindrical_matches_the_cartesian_chart_through_the_jacobian() {
    // the cross-chart reference: gamma_cyl = J^T gamma_cart J with the coordinate
    // jacobian of (x, y, z) = (R cos phi, R sin phi, z) — the two charts describe
    // the same spacetime, so any formula drift between them breaks this exactly.
    let (mm, aa) = (1.0_f64, 0.8_f64);
    let cyl = KerrKSCylindrical { mass: mm, spin: aa };
    let cart = KerrKSCartesian { mass: mm, spin: aa };
    for &(rr, phi, z) in &[(2.0_f64, 0.6, 1.0), (4.5, -1.1, -0.3), (1.3, 3.0, 2.2)] {
        let (cp, sp) = (phi.cos(), phi.sin());
        let jac = [[cp, -rr * sp, 0.0], [sp, rr * cp, 0.0], [0.0, 0.0, 1.0]];
        let pc = Tensor::new([rr * cp, rr * sp, z]);
        let gc = <KerrKSCartesian<f64> as Metric<f64, 3>>::spatial_metric(&cart, pc);
        let gy = <KerrKSCylindrical<f64> as Metric<f64, 3>>::spatial_metric(
            &cyl,
            Tensor::new([rr, phi, z]),
        );
        for ii in 0..3 {
            for jj in 0..3 {
                let mut want = 0.0;
                for kk in 0..3 {
                    for ll in 0..3 {
                        want += jac[kk][ii] * gc[(kk, ll)] * jac[ll][jj];
                    }
                }
                assert!(
                    (gy[(ii, jj)] - want).abs() < 1e-11,
                    "chart mismatch at ({ii},{jj}) for (R,phi,z)=({rr},{phi},{z}): {} vs {want}",
                    gy[(ii, jj)]
                );
            }
        }
        // the lapse is a scalar: identical across charts at the same physical point.
        let ac = <KerrKSCartesian<f64> as Metric<f64, 3>>::lapse(&cart, pc);
        let ay = <KerrKSCylindrical<f64> as Metric<f64, 3>>::lapse(&cyl, Tensor::new([rr, phi, z]));
        assert!(
            (ac - ay).abs() < 1e-13,
            "lapse differs across charts: {ac} vs {ay}"
        );
    }
}

#[test]
fn kerr_ks_cartesian_reduces_to_schwarzschild_at_zero_spin() {
    let kerr = KerrKSCartesian {
        mass: 1.0_f64,
        spin: 0.0,
    };
    let schw = SchwarzschildKSCartesian { mass: 1.0_f64 };
    for &(x, y, z) in &[(3.0_f64, -2.0, 1.5), (0.7, 0.2, -0.4), (10.0, 0.0, 0.0)] {
        let p = Tensor::new([x, y, z]);
        let a = <KerrKSCartesian<f64> as Metric<f64, 3>>::lapse(&kerr, p);
        let b = <SchwarzschildKSCartesian<f64> as Metric<f64, 3>>::lapse(&schw, p);
        assert!(
            (a - b).abs() < 1e-14,
            "lapse mismatch at ({x},{y},{z}): {a} vs {b}"
        );
        let ga = <KerrKSCartesian<f64> as Metric<f64, 3>>::spatial_metric(&kerr, p);
        let gb = <SchwarzschildKSCartesian<f64> as Metric<f64, 3>>::spatial_metric(&schw, p);
        for ii in 0..3 {
            for jj in 0..3 {
                assert!(
                    (ga[(ii, jj)] - gb[(ii, jj)]).abs() < 1e-14,
                    "gamma mismatch"
                );
            }
        }
        let sa = <KerrKSCartesian<f64> as Metric<f64, 3>>::shift(&kerr, p);
        let sb = <SchwarzschildKSCartesian<f64> as Metric<f64, 3>>::shift(&schw, p);
        for ii in 0..3 {
            assert!((sa[ii] - sb[ii]).abs() < 1e-14, "shift mismatch");
        }
    }
}

#[test]
fn kerr_ks_cartesian_inverse_and_determinant_are_exact() {
    let kerr = KerrKSCartesian {
        mass: 1.0_f64,
        spin: 0.9,
    };
    for &(x, y, z) in &[
        (3.0_f64, -2.0, 1.5),
        (1.2, 0.9, 0.3),
        (5.0, 5.0, -4.0),
        (2.0, 0.0, 0.0),
    ] {
        let p = Tensor::new([x, y, z]);
        let g = <KerrKSCartesian<f64> as Metric<f64, 3>>::spatial_metric(&kerr, p);
        let gi = <KerrKSCartesian<f64> as Metric<f64, 3>>::spatial_metric_inv(&kerr, p);
        // gamma . gamma^{-1} = I (sherman-morrison exactness).
        for ii in 0..3 {
            for jj in 0..3 {
                let mut s = 0.0;
                for kk in 0..3 {
                    s += g[(ii, kk)] * gi[(kk, jj)];
                }
                let want = if ii == jj { 1.0 } else { 0.0 };
                assert!(
                    (s - want).abs() < 1e-13,
                    "g.g^-1 != I at ({x},{y},{z}) [{ii}{jj}]: {s}"
                );
            }
        }
        // det(gamma) equals the closed form (1 + 2H |l|^2) via the numeric 3x3 determinant.
        let det = g[(0, 0)] * (g[(1, 1)] * g[(2, 2)] - g[(1, 2)] * g[(2, 1)])
            - g[(0, 1)] * (g[(1, 0)] * g[(2, 2)] - g[(1, 2)] * g[(2, 0)])
            + g[(0, 2)] * (g[(1, 0)] * g[(2, 1)] - g[(1, 1)] * g[(2, 0)]);
        let sq = <KerrKSCartesian<f64> as Metric<f64, 3>>::sqrt_det_gamma(&kerr, p);
        assert!(
            (det - sq * sq).abs() < 1e-12,
            "det mismatch at ({x},{y},{z}): {det} vs {}",
            sq * sq
        );
    }
}

#[test]
fn kerr_ks_cartesian_null_vector_is_unit_off_the_clamp() {
    // |l| = 1 wherever the kerr-schild quartic holds: sqrt_det_gamma^2 - 1 = 2H exactly there,
    // so alpha^2 (1 + 2H) = 1. probe well outside the clamp radius.
    let kerr = KerrKSCartesian {
        mass: 1.0_f64,
        spin: 0.7,
    };
    for &(x, y, z) in &[(4.0_f64, 1.0, 2.0), (2.5, -3.0, 0.5), (0.9, 0.9, 0.9)] {
        let p = Tensor::new([x, y, z]);
        let a2 = <KerrKSCartesian<f64> as Metric<f64, 3>>::lapse_sq(&kerr, p);
        let sq = <KerrKSCartesian<f64> as Metric<f64, 3>>::sqrt_det_gamma(&kerr, p);
        assert!(
            (a2 * sq * sq - 1.0).abs() < 1e-13,
            "alpha^2 det != 1 at ({x},{y},{z})"
        );
    }
}

#[test]
fn kerr_ks_cartesian_equatorial_slice_matches_the_3d_plane() {
    // the D = 2 instance is the z = 0 slice: gamma's (x, y) block and the in-plane shift
    // must equal the 3d values at z = 0 (l_z = 0 there exactly).
    let kerr = KerrKSCartesian {
        mass: 1.0_f64,
        spin: 0.6,
    };
    for &(x, y) in &[(3.0_f64, -2.0), (1.5, 0.4), (6.0, 6.0)] {
        let p2 = Tensor::new([x, y]);
        let p3 = Tensor::new([x, y, 0.0]);
        let g2 = <KerrKSCartesian<f64> as Metric<f64, 2>>::spatial_metric(&kerr, p2);
        let g3 = <KerrKSCartesian<f64> as Metric<f64, 3>>::spatial_metric(&kerr, p3);
        for ii in 0..2 {
            for jj in 0..2 {
                assert!(
                    (g2[(ii, jj)] - g3[(ii, jj)]).abs() < 1e-14,
                    "slice mismatch"
                );
            }
        }
        assert!(
            (g3[(0, 2)]).abs() < 1e-15 && (g3[(1, 2)]).abs() < 1e-15,
            "equatorial cross terms must vanish (l_z = 0 at z = 0)"
        );
    }
}
