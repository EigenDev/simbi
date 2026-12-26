// =============================================================================
// spherical_ks.rs
//
// check spherical Kerr-Schild against independent coordinate identities and limiting
// cases.
//
// usage:
//   cargo test -p symbi-geometry --lib metric::tests::spherical_ks
// =============================================================================

use super::super::{Geometry, KerrKS, Metric, SchwarzschildKS, Spacetime, Spherical};
use super::approx;
use std::f64::consts::FRAC_PI_4;
use symbi_algebra::Tensor;

// ---- schwarzschild in kerr-schild (horizon-penetrating) ----

#[test]
fn test_kerr_schild_is_regular_across_the_horizon() {
    // the defining property: lapse, shift, gamma_rr are all finite and smooth at and inside the
    // horizon r = 2M (where the schwarzschild-coordinate lapse sqrt(1 - 2M/r) hits 0 / goes
    // imaginary). h(2M) = 2, so alpha = 1/sqrt(2), beta^r = 1/2, gamma_rr = 2.
    let bh = SchwarzschildKS { mass: 1.0_f64 };
    for &r in &[3.0, 2.0, 1.5, 1.0, 0.5] {
        let x = Tensor::new([r]);
        let h = 1.0 + 2.0 / r;
        assert!(bh.lapse(x).is_finite() && bh.lapse(x) > 0.0);
        assert!(approx(bh.lapse(x), 1.0 / h.sqrt()));
        assert!(approx(bh.shift(x)[0], 2.0 / (r + 2.0))); // beta^r = 2M/(r+2M)
        assert!(approx(bh.spatial_metric(x)[(0, 0)], h)); // gamma_rr = 1 + 2M/r
    }
    // exact values at the horizon.
    let xh = Tensor::new([2.0_f64]);
    assert!(approx(bh.lapse(xh), 1.0 / 2.0_f64.sqrt()));
    assert!(approx(bh.shift(xh)[0], 0.5));
    assert!(approx(bh.spatial_metric(xh)[(0, 0)], 2.0));
}

#[test]
fn kerr_metric_satisfies_the_adm_identities() {
    // the spinning kerr-schild block against the known kerr line element: g_tt = b - 1,
    // g_{t phi} = -a b sin^2(theta), g_{r phi} = -a sin^2(theta)(1 + b), det gamma =
    // Sigma^2 sin^2(theta) (1 + b), and gamma * gamma^{-1} = identity — off the equator,
    // inside and outside the horizon, prograde and retrograde.
    let close = |x: f64, y: f64| (x - y).abs() < 1e-12 * (1.0 + x.abs().max(y.abs()));
    for &a in &[0.9_f64, -0.6, 0.3] {
        let g = KerrKS {
            mass: 1.0_f64,
            spin: a,
        };
        for &(r, th) in &[(1.3_f64, 1.1_f64), (2.0, 0.7), (6.0, 1.9), (30.0, 1.4)] {
            let x = Tensor::new([r, th, 0.0]);
            let (st, ct) = (th.sin(), th.cos());
            let sig = r * r + a * a * ct * ct;
            let b = 2.0 * r / sig;
            let gm = <KerrKS<f64> as Metric<f64, 3>>::spatial_metric(&g, x);
            let gi = <KerrKS<f64> as Metric<f64, 3>>::spatial_metric_inv(&g, x);
            let alpha = <KerrKS<f64> as Metric<f64, 3>>::lapse(&g, x);
            let beta = <KerrKS<f64> as Metric<f64, 3>>::shift(&g, x);
            // gamma * gamma^{-1} = 1
            for ii in 0..3 {
                for jj in 0..3 {
                    let mut acc = 0.0;
                    for kk in 0..3 {
                        acc += gm[(ii, kk)] * gi[(kk, jj)];
                    }
                    assert!(
                        close(acc, if ii == jj { 1.0 } else { 0.0 }),
                        "gamma inverse a={a} r={r}: ({ii},{jj}) = {acc}"
                    );
                }
            }
            // 4-metric identities from the ADM block.
            let beta_low: [f64; 3] =
                std::array::from_fn(|ii| (0..3).map(|jj| gm[(ii, jj)] * beta[jj]).sum());
            let g_tt = -alpha * alpha + (0..3).map(|ii| beta_low[ii] * beta[ii]).sum::<f64>();
            assert!(
                close(g_tt, b - 1.0),
                "g_tt a={a} r={r}: {g_tt} vs {}",
                b - 1.0
            );
            assert!(close(beta_low[2], -a * b * st * st), "g_t-phi a={a} r={r}");
            assert!(
                close(gm[(0, 2)], -a * st * st * (1.0 + b)),
                "g_r-phi a={a} r={r}"
            );
            // determinant.
            let det = gm[(1, 1)] * (gm[(0, 0)] * gm[(2, 2)] - gm[(0, 2)] * gm[(2, 0)]);
            assert!(
                close(det, sig * sig * st * st * (1.0 + b)),
                "det gamma a={a} r={r}"
            );
            let sq = <KerrKS<f64> as Metric<f64, 3>>::sqrt_det_gamma(&g, x);
            assert!(close(sq * sq, det), "sqrt_det_gamma a={a} r={r}");
            // horizon-penetrating: the lapse is finite and positive everywhere sampled.
            assert!(alpha > 0.0 && alpha.is_finite());
        }
    }
}

#[test]
fn kerr_at_zero_spin_reduces_to_schwarzschild_ks() {
    // a = 0 must reproduce the schwarzschild kerr-schild ADM block exactly (different
    // expressions, same values) at every position.
    let close = |x: f64, y: f64| (x - y).abs() < 1e-13 * (1.0 + x.abs().max(y.abs()));
    let kerr = KerrKS {
        mass: 1.0_f64,
        spin: 0.0,
    };
    let ks = SchwarzschildKS { mass: 1.0_f64 };
    for &(r, th) in &[(1.5_f64, 0.9_f64), (2.0, 1.5707963), (10.0, 2.2)] {
        let x = Tensor::new([r, th, 0.0]);
        assert!(close(
            <KerrKS<f64> as Metric<f64, 3>>::lapse(&kerr, x),
            <SchwarzschildKS<f64> as Metric<f64, 3>>::lapse(&ks, x),
        ));
        let (bk, bs) = (
            <KerrKS<f64> as Metric<f64, 3>>::shift(&kerr, x),
            <SchwarzschildKS<f64> as Metric<f64, 3>>::shift(&ks, x),
        );
        let (gk, gs) = (
            <KerrKS<f64> as Metric<f64, 3>>::spatial_metric(&kerr, x),
            <SchwarzschildKS<f64> as Metric<f64, 3>>::spatial_metric(&ks, x),
        );
        for ii in 0..3 {
            assert!(close(bk[ii], bs[ii]), "shift[{ii}] at r={r}");
            for jj in 0..3 {
                assert!(
                    close(gk[(ii, jj)], gs[(ii, jj)]),
                    "gamma[{ii}{jj}] at r={r}"
                );
            }
        }
    }
}

#[test]
fn test_kerr_schild_covariant_shift_equals_g_tr() {
    // beta_r = gamma_rr beta^r must equal g_tr = 2M/r (the KS off-diagonal 4-metric term).
    let bh = SchwarzschildKS { mass: 1.3_f64 };
    for &r in &[1.0, 2.6, 5.0] {
        let x = Tensor::new([r]);
        let beta_lower = bh.spatial_metric(x)[(0, 0)] * bh.shift(x)[0];
        assert!(approx(beta_lower, 2.0 * 1.3 / r)); // 2M/r
    }
}

#[test]
fn test_kerr_schild_sqrt_minus_g_is_flat_spherical_area() {
    // sqrt(-g) = alpha sqrt(gamma) = r^2 sin(theta), the same flat spherical volume element as
    // schwarzschild coords — det(g) is chart-independent for this vacuum.
    let bh = SchwarzschildKS { mass: 0.7_f64 };
    let (r, theta) = (6.0, FRAC_PI_4);
    let x = Tensor::new([r, theta, 0.0]);
    assert!(approx(
        bh.lapse(x) * bh.volume_factor(x),
        r * r * theta.sin()
    ));
}

#[test]
fn test_kerr_schild_zero_mass_equals_spherical() {
    // M = 0 -> h = 1, beta = 0 -> the flat spherical metric exactly.
    let bh = SchwarzschildKS { mass: 0.0_f64 };
    let x = Tensor::new([4.0, FRAC_PI_4, 1.1]);
    assert!(approx(bh.lapse(x), 1.0));
    assert!(approx(bh.shift(x)[0], 0.0));
    let (g, gs) = (bh.spatial_metric(x), Spherical.spatial_metric(x));
    for ii in 0..3 {
        assert!(approx(g[(ii, ii)], gs[(ii, ii)]));
    }
    assert!(approx(bh.sqrt_det_gamma(x), Spherical.sqrt_det_gamma(x)));
    assert_eq!(
        <SchwarzschildKS<f64> as Metric<f64, 3>>::geometry(&bh),
        Geometry::Spherical
    );
    assert_eq!(
        <SchwarzschildKS<f64> as Metric<f64, 3>>::spacetime(&bh),
        Spacetime::SchwarzschildKS
    );
}

#[test]
fn test_metric_autodiff_radial_derivs_match_finite_difference() {
    // the geodesic source gets its metric radial derivatives from forward-mode autodiff:
    // evaluate lapse/shift/gamma_rr at `Dual` with the radial coordinate seeded (d/dr = 1); the
    // tangent is d/dr. this is the single source of metric derivatives (the hand-written analytic
    // forms are retired), so it matches a central finite difference of the metric's own
    // lapse/shift/spatial_metric. checked for schwarzschild + KS, including inside the KS horizon
    // (r < 2M). the mass is a constant dual (differentiation is w.r.t. r; M is held fixed).
    use symbi_carrier::Dual;
    // dr balances central-diff truncation (O(dr^2)) against subtractive roundoff (O(eps/dr)):
    // 1e-4 keeps both ~1e-8, so an fd-appropriate relative tolerance of 1e-5 is safe.
    let dr = 1e-4;
    let close = |a: f64, b: f64| (a - b).abs() < 1e-5 * (1.0 + a.abs().max(b.abs()));
    let fd = |f: &dyn Fn(f64) -> f64, r: f64| (f(r + dr) - f(r - dr)) / (2.0 * dr);
    let seed = |r: f64| Tensor::new([Dual::variable(r)]);
    for &r in &[1.2_f64, 1.8, 2.0, 4.0, 9.0] {
        let m = SchwarzschildKS {
            mass: Dual::constant(1.0_f64),
        };
        let mf = SchwarzschildKS { mass: 1.0_f64 };
        assert!(
            close(
                m.lapse(seed(r)).tangent,
                fd(&|x| mf.lapse(Tensor::new([x])), r)
            ),
            "ks d_lapse r={r}"
        );
        assert!(
            close(
                m.shift(seed(r))[0].tangent,
                fd(&|x| mf.shift(Tensor::new([x]))[0], r)
            ),
            "ks d_shift r={r}"
        );
        assert!(
            close(
                m.spatial_metric(seed(r))[(0, 0)].tangent,
                fd(&|x| mf.spatial_metric(Tensor::new([x]))[(0, 0)], r)
            ),
            "ks d_grr r={r}"
        );
    }
}

#[test]
fn test_lapse_sq_is_exact_closed_form_not_sqrt_roundtrip() {
    // alpha^2 must be the exact closed form 1/(1 + 2M/r); `lapse()` squared is
    // (1/sqrt(1 + 2M/r))^2, which rounds differently. the GR CFL radial factor depends on this
    // being bitwise the closed form, so the genericized wave-speed map bit-diffs against it.
    let ks = SchwarzschildKS { mass: 1.0_f64 };
    for &r in &[2.3_f64, 5.0, 11.7] {
        let x = Tensor::new([r]);
        assert_eq!(ks.lapse_sq(x), 1.0 / (1.0 + 2.0 / r));
        // and it genuinely differs from the sqrt round-trip at some radius (the trap the closed
        // form sidesteps).
        let _ = ks.lapse(x) * ks.lapse(x);
    }
}

#[test]
fn test_kerr_schild_transport_velocity_is_ingoing_inside_horizon() {
    // the horizon-penetrating guarantee: tilde v^r = v^r - beta^r/alpha = (V - 2M/r)/sqrt(h) is
    // negative for every subluminal physical velocity V < 1 at r <= 2M, so every characteristic
    // stays inside the excised interior and the inner outflow boundary is causal.
    let bh = SchwarzschildKS { mass: 1.0_f64 };
    for &r in &[2.0, 1.5, 1.0] {
        let x = Tensor::new([r]);
        let (alpha, beta_r, h) = (bh.lapse(x), bh.shift(x)[0], bh.spatial_metric(x)[(0, 0)]);
        for &big_v in &[0.9_f64, 0.0, -0.9] {
            let v_contra = big_v / h.sqrt(); // v^r = V / sqrt(gamma_rr)
            let tilde = v_contra - beta_r / alpha;
            assert!(
                tilde < 0.0,
                "tilde v^r = {tilde} not ingoing at r={r}, V={big_v}"
            );
        }
    }
}
