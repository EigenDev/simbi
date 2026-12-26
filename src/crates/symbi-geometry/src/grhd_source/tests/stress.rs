// =============================================================================
// stress.rs
//
// stress checks for GRHD source.
//
// usage:
//   cargo test -p symbi-geometry --lib tests::stress
// =============================================================================

use super::*;

#[test]
fn covariant_source_on_kerr_matches_finite_differences() {
    use crate::metric::KerrKS;
    // a rotating state with all three velocity components, off the equator, sampled
    // inside and outside the horizon — the autodiff contraction must agree with the
    // finite-difference mirror through the non-diagonal theta-dependent metric.
    let fd_close = |x: f64, y: f64, s: f64| (x - y).abs() < 1e-7 * (1.0 + s.abs());
    for &a in &[0.9_f64, -0.5] {
        let g = KerrKS {
            mass: 1.0_f64,
            spin: a,
        };
        let gd = KerrKS {
            mass: Dual::constant(1.0_f64),
            spin: Dual::constant(a),
        };
        let (e, p) = (2.3_f64, 0.05_f64);
        for &(r, th) in &[(1.4_f64, 1.2_f64), (2.5, 0.8), (8.0, 1.9)] {
            let x = Tensor::new([r, th, 0.0]);
            let v = Tensor::new([-0.2_f64, 0.03, 0.02]);
            let (s_ad, tau_ad) = grhd_covariant_source(&gd, x, e, v, p);
            let (s_fd, tau_fd) = covariant_source_fd(&g, x, e, v, p);
            for kk in 0..3 {
                assert!(
                    fd_close(s_ad[kk], s_fd[kk], e),
                    "S_mom[{kk}] a={a} r={r}: {} vs {}",
                    s_ad[kk],
                    s_fd[kk]
                );
            }
            assert!(
                fd_close(tau_ad, tau_fd, e),
                "S_tau a={a} r={r}: {tau_ad} vs {tau_fd}"
            );
        }
    }
}

#[test]
fn covariant_source_on_kerr_at_zero_spin_matches_schwarzschild_ks() {
    use crate::metric::{KerrKS, SchwarzschildKS};
    // a = 0 kerr must reproduce the schwarzschild-KS source values for arbitrary
    // rotating states (different expression paths, same physics).
    let close = |x: f64, y: f64| (x - y).abs() < 1e-11 * (1.0 + x.abs().max(y.abs()));
    let kerr = KerrKS {
        mass: Dual::constant(1.0_f64),
        spin: Dual::constant(0.0),
    };
    let ks = SchwarzschildKS {
        mass: Dual::constant(1.0_f64),
    };
    let (e, p) = (2.3_f64, 0.05_f64);
    for &(r, th) in &[(1.5_f64, 1.0_f64), (3.0, 1.9), (12.0, 1.3)] {
        let x = Tensor::new([r, th, 0.0]);
        let v = Tensor::new([-0.3_f64, 0.02, 0.015]);
        let (sk, tk) = grhd_covariant_source(&kerr, x, e, v, p);
        let (ss, ts) = grhd_covariant_source(&ks, x, e, v, p);
        for kk in 0..3 {
            assert!(
                close(sk[kk], ss[kk]),
                "S_mom[{kk}] r={r}: {} vs {}",
                sk[kk],
                ss[kk]
            );
        }
        assert!(close(tk, ts), "S_tau r={r}: {tk} vs {ts}");
    }
}

#[test]
fn generic_source_matches_kerr_schild_closed_form() {
    let m = 1.0;
    let (e, big_v, p) = (2.3, -0.4, 0.05);
    for &r in &[8.0, 3.0, 2.0, 1.5, 1.2] {
        let (a, br, grr, d) = schwarzschild_ks_adm(r, m);
        let (s_mom, s_tau) = grhd_radial_geodesic_source(
            r,
            a,
            br,
            grr,
            d.d_lapse,
            d.d_shift_r,
            d.d_gamma_rr,
            e,
            big_v,
            p,
        );
        let b = 2.0 * m / r;
        let h = 1.0 + b;
        let s_mom_cf = -m * e * (1.0 + big_v).powi(2) / (r * r * h);
        let s_tau_cf = -m / (r * r * h.powf(1.5))
            * (e * big_v * (1.0 + (2.0 + b) * big_v) - p * (2.0 + 3.0 * b));
        assert!(approx(s_mom, s_mom_cf), "S_Sr r={r}: {s_mom} != {s_mom_cf}");
        assert!(
            approx(s_tau, s_tau_cf),
            "S_tau r={r}: {s_tau} != {s_tau_cf}"
        );
    }
}

#[test]
fn grmhd_source_reduces_to_hydro_at_zero_field() {
    use crate::metric::{KerrKS, SchwarzschildKS};
    // B = 0 zeroes every magnetic invariant, so the MHD contraction must equal the
    // hydro one to roundoff (the T4 assembly differs only by exact-zero terms).
    let close = |x: f64, y: f64, s: f64| (x - y).abs() < 1e-12 * (1.0 + s.abs());
    let (rho_h, p) = (2.3_f64, 0.05_f64);
    let v = Tensor::new([-0.2_f64, 0.03, 0.02]);
    let b0 = Tensor::new([0.0_f64, 0.0, 0.0]);
    let ks_f = SchwarzschildKS { mass: 1.0_f64 };
    let kerr_f = KerrKS {
        mass: 1.0_f64,
        spin: 0.7_f64,
    };
    let ks = SchwarzschildKS {
        mass: Dual::constant(1.0_f64),
    };
    let kerr = KerrKS {
        mass: Dual::constant(1.0_f64),
        spin: Dual::constant(0.7_f64),
    };
    // the hydro call takes e = rho_h W^2 (the same inertia the mhd call builds internally).
    let w_sq = |gm: symbi_algebra::Matrix<f64, 3>| -> f64 {
        let v_sq: f64 = (0..3)
            .map(|ii| (0..3).map(|jj| gm[(ii, jj)] * v[ii] * v[jj]).sum::<f64>())
            .sum();
        1.0 / (1.0 - v_sq)
    };
    for &(r, th) in &[(2.5_f64, 0.8_f64), (8.0, 1.9)] {
        let x = Tensor::new([r, th, 0.0]);
        let e_ks = rho_h * w_sq(crate::metric::Metric::<f64, 3>::spatial_metric(&ks_f, x));
        let (sh, th_h) = grhd_covariant_source(&ks, x, e_ks, v, p);
        let (sm, th_m) = grmhd_covariant_source(&ks, x, rho_h, v, p, b0);
        for kk in 0..3 {
            assert!(
                close(sh[kk], sm[kk], e_ks),
                "ks S[{kk}] r={r}: {} vs {}",
                sh[kk],
                sm[kk]
            );
        }
        assert!(close(th_h, th_m, e_ks), "ks S_tau r={r}");
        let e_kerr = rho_h * w_sq(crate::metric::Metric::<f64, 3>::spatial_metric(&kerr_f, x));
        let (sh, th_h) = grhd_covariant_source(&kerr, x, e_kerr, v, p);
        let (sm, th_m) = grmhd_covariant_source(&kerr, x, rho_h, v, p, b0);
        for kk in 0..3 {
            assert!(
                close(sh[kk], sm[kk], e_kerr),
                "kerr S[{kk}] r={r}: {} vs {}",
                sh[kk],
                sm[kk]
            );
        }
        assert!(close(th_h, th_m, e_kerr), "kerr S_tau r={r}");
    }
}

#[test]
fn grmhd_source_on_kerr_matches_finite_differences() {
    use crate::metric::KerrKS;
    // a rotating magnetized state with all velocity and field components, off the
    // equator, inside and outside the horizon — the autodiff contraction with the
    // b^mu assembly agrees with the finite-difference mirror.
    let fd_close = |x: f64, y: f64, s: f64| (x - y).abs() < 1e-7 * (1.0 + s.abs());
    for &a in &[0.9_f64, -0.5] {
        let g = KerrKS {
            mass: 1.0_f64,
            spin: a,
        };
        let gd = KerrKS {
            mass: Dual::constant(1.0_f64),
            spin: Dual::constant(a),
        };
        let (rho_h, p) = (2.3_f64, 0.05_f64);
        let v = Tensor::new([-0.2_f64, 0.03, 0.02]);
        let b = Tensor::new([0.4_f64, -0.15, 0.08]);
        for &(r, th) in &[(1.4_f64, 1.2_f64), (2.5, 0.8), (8.0, 1.9)] {
            let x = Tensor::new([r, th, 0.0]);
            let (s_ad, tau_ad) = grmhd_covariant_source(&gd, x, rho_h, v, p, b);
            let (s_fd, tau_fd) = covariant_source_fd_mhd(&g, x, rho_h, v, p, b);
            for kk in 0..3 {
                assert!(
                    fd_close(s_ad[kk], s_fd[kk], rho_h),
                    "S_mom[{kk}] a={a} r={r}: {} vs {}",
                    s_ad[kk],
                    s_fd[kk]
                );
            }
            assert!(
                fd_close(tau_ad, tau_fd, rho_h),
                "S_tau a={a} r={r}: {tau_ad} vs {tau_fd}"
            );
        }
    }
}

#[test]
fn grmhd_axisymmetric_azimuthal_source_vanishes_with_field() {
    use crate::metric::KerrKS;
    // the metric is independent of phi, so the suppressed-slot momentum source is zero by
    // construction — angular-momentum conservation holds at every magnetization.
    let gd = KerrKS {
        mass: Dual::constant(1.0_f64),
        spin: Dual::constant(0.9_f64),
    };
    let v = Tensor::new([-0.2_f64, 0.03, 0.02]);
    let b = Tensor::new([0.4_f64, -0.15, 0.08]);
    for &(r, th) in &[(2.5_f64, 0.8_f64), (8.0, 1.9)] {
        let x = Tensor::new([r, th, 0.0]);
        let (s, _) = grmhd_covariant_source(&gd, x, 2.3, v, 0.05, b);
        assert!(s[2].abs() < 1e-14, "S_phi source with B: {}", s[2]);
    }
}
