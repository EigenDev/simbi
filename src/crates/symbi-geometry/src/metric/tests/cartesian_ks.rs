// =============================================================================
// cartesian_ks.rs
//
// check cartesian Kerr-Schild against independent coordinate identities and limiting
// cases.
//
// usage:
//   cargo test -p symbi-geometry --lib metric::tests::cartesian_ks
// =============================================================================

use super::super::{Geometry, Metric, SchwarzschildKS, SchwarzschildKSCartesian, Spacetime};
use super::approx;
use std::f64::consts::FRAC_PI_4;
use symbi_algebra::Tensor;

#[test]
fn cartesian_ks_satisfies_the_adm_identities() {
    // the cartesian kerr-schild block against the known ADM identities at off-axis positions,
    // inside and outside the horizon: gamma gamma^{-1} = 1, sqrt_det^2 = det, beta_i = 2H l_i
    // (the covariant shift = g_{0i}), g_tt = -alpha^2 + beta_i beta^i = 2H - 1, alpha finite > 0.
    let close = |x: f64, y: f64| (x - y).abs() < 1e-12 * (1.0 + x.abs().max(y.abs()));
    let bh = SchwarzschildKSCartesian { mass: 1.0_f64 };
    for &(px, py, pz) in &[
        (1.0_f64, 0.4, 0.7),
        (2.0, -1.5, 0.3),
        (-4.0, 3.0, 5.0),
        (0.9, 0.2, 0.1),
    ] {
        let x = Tensor::new([px, py, pz]);
        let r = (px * px + py * py + pz * pz).sqrt();
        let two_h = 2.0 / r;
        let l = [px / r, py / r, pz / r];
        let gm = <SchwarzschildKSCartesian<f64> as Metric<f64, 3>>::spatial_metric(&bh, x);
        let gi = <SchwarzschildKSCartesian<f64> as Metric<f64, 3>>::spatial_metric_inv(&bh, x);
        let alpha = <SchwarzschildKSCartesian<f64> as Metric<f64, 3>>::lapse(&bh, x);
        let beta = <SchwarzschildKSCartesian<f64> as Metric<f64, 3>>::shift(&bh, x);
        // gamma gamma^{-1} = identity.
        for ii in 0..3 {
            for jj in 0..3 {
                let acc: f64 = (0..3).map(|kk| gm[(ii, kk)] * gi[(kk, jj)]).sum();
                assert!(
                    close(acc, if ii == jj { 1.0 } else { 0.0 }),
                    "gamma inverse ({ii},{jj}) = {acc} at r={r}"
                );
            }
        }
        // beta_i = gamma_ij beta^j = 2H l_i (the covariant shift = the KS off-diagonal 4-metric).
        let beta_low: [f64; 3] =
            std::array::from_fn(|ii| (0..3).map(|jj| gm[(ii, jj)] * beta[jj]).sum());
        for ii in 0..3 {
            assert!(
                close(beta_low[ii], two_h * l[ii]),
                "beta_low[{ii}] at r={r}"
            );
        }
        // g_tt = -alpha^2 + beta_i beta^i = 2H - 1.
        let g_tt = -alpha * alpha + (0..3).map(|ii| beta_low[ii] * beta[ii]).sum::<f64>();
        assert!(
            close(g_tt, two_h - 1.0),
            "g_tt = {g_tt} vs {} at r={r}",
            two_h - 1.0
        );
        // sqrt_det^2 = det gamma (det via cofactor).
        let det = gm[(0, 0)] * (gm[(1, 1)] * gm[(2, 2)] - gm[(1, 2)] * gm[(2, 1)])
            - gm[(0, 1)] * (gm[(1, 0)] * gm[(2, 2)] - gm[(1, 2)] * gm[(2, 0)])
            + gm[(0, 2)] * (gm[(1, 0)] * gm[(2, 1)] - gm[(1, 1)] * gm[(2, 0)]);
        let sq = <SchwarzschildKSCartesian<f64> as Metric<f64, 3>>::sqrt_det_gamma(&bh, x);
        assert!(
            close(sq * sq, det),
            "sqrt_det^2 = {} vs det = {det} at r={r}",
            sq * sq
        );
        assert!(close(det, 1.0 + two_h), "det = {det} vs 1+2H at r={r}");
        assert!(alpha > 0.0 && alpha.is_finite());
    }
}

#[test]
fn cartesian_ks_radius_clamp_is_the_identity_outside_m_over_2() {
    // max(r, M/2) = r bitwise for r > M/2, so every metric quantity at a live radius equals
    // the unclamped closed form exactly. sample just above the clamp and at typical radii.
    let bh = SchwarzschildKSCartesian { mass: 1.0_f64 };
    for &(px, py) in &[(0.36_f64, 0.36), (0.51, 0.0), (1.0, 0.4), (4.0, 4.0)] {
        let x = Tensor::new([px, py]);
        let r = (px * px + py * py).sqrt();
        assert!(r > 0.5, "sample point must sit outside the clamp radius");
        let alpha = <SchwarzschildKSCartesian<f64> as Metric<f64, 2>>::lapse(&bh, x);
        assert_eq!(alpha, 1.0 / (1.0 + 2.0 / r).sqrt(), "lapse at r={r}");
        let sq = <SchwarzschildKSCartesian<f64> as Metric<f64, 2>>::sqrt_det_gamma(&bh, x);
        assert_eq!(sq, (1.0 + 2.0 / r).sqrt(), "sqrt_det_gamma at r={r}");
        let beta = <SchwarzschildKSCartesian<f64> as Metric<f64, 2>>::shift(&bh, x);
        let s = (2.0 / r) / (1.0 + 2.0 / r) / r;
        assert_eq!(beta[0], s * px, "shift_x at r={r}");
        assert_eq!(beta[1], s * py, "shift_y at r={r}");
    }
}

#[test]
fn cartesian_ks_is_bounded_and_consistent_inside_the_clamp() {
    // the radius clamp exists to bound the chart's coordinate singularity at r = 0, which the
    // grid straddles whenever the domain contains the origin. inside r = M/2 the clamp freezes
    // r and hence 2H, while the metric keeps varying: l^i = x^i / r_clamped tracks position and
    // its norm |l| = |x| / r_clamped falls below 1, so the rank-1 forms contract with the
    // measured |l|^2. with M = 1 that gives 1 + 2H |l|^2 = 1 + 16 |x|^2 on the clamp, running
    // continuously from the flat value 1 at the origin to the exterior value 5 at r = M/2.
    // the requirement is boundedness and consistency, with variation allowed: alpha in
    // [1/sqrt(5), 1],
    // every component finite through the origin, and sqrt(det gamma) equal to the determinant
    // of the matrix it describes.
    let bh = SchwarzschildKSCartesian { mass: 1.0_f64 };
    for &(px, py) in &[
        (0.0_f64, 0.0),
        (1e-300, 0.0),
        (0.1, 0.1),
        (0.3, 0.2),
        (0.5, 0.0),
    ] {
        let x = Tensor::new([px, py]);
        let alpha = <SchwarzschildKSCartesian<f64> as Metric<f64, 2>>::lapse(&bh, x);
        let sq = <SchwarzschildKSCartesian<f64> as Metric<f64, 2>>::sqrt_det_gamma(&bh, x);
        let beta = <SchwarzschildKSCartesian<f64> as Metric<f64, 2>>::shift(&bh, x);
        let gm = <SchwarzschildKSCartesian<f64> as Metric<f64, 2>>::spatial_metric(&bh, x);
        let r2 = px * px + py * py;
        assert!(
            (alpha - 1.0 / (1.0 + 16.0 * r2).sqrt()).abs() < 1e-15,
            "lapse on the clamp at ({px},{py}): {alpha}"
        );
        assert!(
            alpha >= 1.0 / 5.0_f64.sqrt() - 1e-15 && alpha <= 1.0 + 1e-15,
            "lapse out of the clamp bounds at ({px},{py}): {alpha}"
        );
        // the 2x2 determinant equals the closed form: the guard region is a consistent metric,
        // its measure agreeing with its components.
        let det = gm[(0, 0)] * gm[(1, 1)] - gm[(0, 1)] * gm[(1, 0)];
        assert!(
            (det - sq * sq).abs() < 1e-14 * det.max(1.0),
            "det {det} vs sqrt_det_gamma^2 {} at ({px},{py})",
            sq * sq
        );
        for ii in 0..2 {
            assert!(beta[ii].is_finite(), "shift finite at ({px},{py})");
            for jj in 0..2 {
                assert!(gm[(ii, jj)].is_finite(), "metric finite at ({px},{py})");
            }
        }
    }
}

#[test]
fn cartesian_ks_clamp_bounds_the_metric_gradient() {
    // the geodesic source is built from Dual derivatives of the metric. what the clamp has to
    // deliver is a bounded derivative — the unclamped chart's d(alpha)/dx grows like M/r^2 and
    // diverges at the origin. on the clamp the lapse derivative is
    // -16 x / (1 + 16 |x|^2)^{3/2} (M = 1), which is bounded by ~2.5 and vanishes at the
    // origin by symmetry. the metric keeps varying there: freezing r leaves l^i = x^i/r_g
    // tracking position, so gravity inside the clamp stays live in every component of the
    // source.
    use symbi_carrier::Dual;
    let bh = SchwarzschildKSCartesian {
        mass: Dual {
            value: 1.0_f64,
            tangent: 0.0,
        },
    };
    let lapse_dx = |px: f64, py: f64| -> f64 {
        let x = Tensor::new([
            Dual {
                value: px,
                tangent: 1.0,
            }, // d/dx seed
            Dual {
                value: py,
                tangent: 0.0,
            },
        ]);
        <SchwarzschildKSCartesian<Dual<f64>> as Metric<Dual<f64>, 2>>::lapse(&bh, x).tangent
    };
    assert_eq!(
        lapse_dx(0.0, 0.0),
        0.0,
        "the gradient vanishes at the origin by symmetry"
    );
    for &(px, py) in &[(0.2_f64, 0.1), (0.4, 0.0), (0.1, 0.3), (0.49, 0.0)] {
        let d = lapse_dx(px, py);
        let r2 = px * px + py * py;
        let want = -16.0 * px / (1.0 + 16.0 * r2).powf(1.5);
        assert!(
            (d - want).abs() < 1e-14,
            "clamp gradient at ({px},{py}): {d} vs {want}"
        );
        assert!(
            d.abs() < 3.0,
            "clamp gradient unbounded at ({px},{py}): {d}"
        );
    }
    assert!(
        lapse_dx(1.0, 0.4).abs() > 1e-3,
        "true gradient outside the clamp"
    );
}

#[test]
fn cartesian_ks_det_g_flat_identity_is_one() {
    // alpha sqrt(gamma) = 1 = the flat cartesian volume element (sqrt(-g) is chart-independent);
    // the densitization path relies on this. checked in D = 2 and D = 3.
    let bh = SchwarzschildKSCartesian { mass: 0.8_f64 };
    let x3 = Tensor::new([3.0_f64, -2.0, 1.5]);
    assert!(approx(bh.lapse(x3) * bh.volume_factor(x3), 1.0));
    let x2 = Tensor::new([3.0_f64, -2.0]);
    assert!(approx(
        <SchwarzschildKSCartesian<f64> as Metric<f64, 2>>::lapse(&bh, x2)
            * <SchwarzschildKSCartesian<f64> as Metric<f64, 2>>::volume_factor(&bh, x2),
        1.0
    ));
}

#[test]
fn cartesian_ks_reduces_to_flat_at_zero_mass() {
    // M = 0 -> H = 0 -> gamma = delta, alpha = 1, beta = 0: the flat cartesian metric exactly.
    let bh = SchwarzschildKSCartesian { mass: 0.0_f64 };
    let x = Tensor::new([2.0_f64, -3.0, 4.0]);
    assert!(approx(bh.lapse(x), 1.0));
    let g = bh.spatial_metric(x);
    for ii in 0..3 {
        assert!(approx(bh.shift(x)[ii], 0.0));
        for jj in 0..3 {
            assert!(approx(g[(ii, jj)], if ii == jj { 1.0 } else { 0.0 }));
        }
    }
    assert!(approx(bh.sqrt_det_gamma(x), 1.0));
    assert_eq!(
        <SchwarzschildKSCartesian<f64> as Metric<f64, 3>>::geometry(&bh),
        Geometry::Cartesian
    );
    assert_eq!(
        <SchwarzschildKSCartesian<f64> as Metric<f64, 3>>::spacetime(&bh),
        Spacetime::SchwarzschildKS
    );
}

#[test]
fn cartesian_ks_matches_spherical_ks_physics_via_rotation_invariants() {
    // the same physical vacuum as the spherical KS chart: the rotation-invariant scalars agree
    // at the same physical radius. the lapse alpha(r) is a scalar (chart-independent), and
    // the physical radial stretch l^i l^j gamma_ij (cartesian) equals the spherical KS gamma_rr
    // (whose radial scale factor is 1, so gamma_rr is the physical radial metric) = 1 + 2M/r.
    let close = |x: f64, y: f64| (x - y).abs() < 1e-13 * (1.0 + x.abs().max(y.abs()));
    let cart = SchwarzschildKSCartesian { mass: 1.3_f64 };
    let sph = SchwarzschildKS { mass: 1.3_f64 };
    for &(px, py, pz) in &[(1.0_f64, 2.0, 2.0), (5.0, 0.0, 0.0), (-3.0, 4.0, 12.0)] {
        let xc = Tensor::new([px, py, pz]);
        let r = (px * px + py * py + pz * pz).sqrt();
        let xs = Tensor::new([r, FRAC_PI_4, 0.0]); // any (theta, phi): the scalars are angle-free
        assert!(
            close(
                cart.lapse(xc),
                <SchwarzschildKS<f64> as Metric<f64, 3>>::lapse(&sph, xs)
            ),
            "lapse at r={r}"
        );
        let gm = cart.spatial_metric(xc);
        let l = [px / r, py / r, pz / r];
        let radial_stretch: f64 = (0..3)
            .map(|ii| (0..3).map(|jj| l[ii] * gm[(ii, jj)] * l[jj]).sum::<f64>())
            .sum();
        let gamma_rr = <SchwarzschildKS<f64> as Metric<f64, 3>>::spatial_metric(&sph, xs)[(0, 0)];
        assert!(
            close(radial_stretch, gamma_rr),
            "radial stretch {radial_stretch} vs gamma_rr {gamma_rr} at r={r}"
        );
        assert!(
            close(radial_stretch, 1.0 + 2.0 * 1.3 / r),
            "radial stretch != 1+2M/r at r={r}"
        );
    }
}

#[test]
fn cartesian_ks_autodiff_derivs_match_finite_difference() {
    // the geodesic source gets its metric derivatives from forward-mode autodiff w.r.t. the
    // cartesian coordinates (one seeded axis per Dual pass). this is the load-bearing check that
    // the covariant source works in the cartesian chart: d_k gamma_ij and d_k (lapse, shift) via
    // Dual must equal a central finite difference of the metric's own components. off-axis so all
    // three coordinate derivatives are nontrivial, and inside the horizon (r < 2M) too.
    use symbi_carrier::Dual;
    let dd = 1e-4;
    let close = |a: f64, b: f64| (a - b).abs() < 1e-5 * (1.0 + a.abs().max(b.abs()));
    for &p in &[[1.0_f64, 0.6, 0.8], [0.7, 0.2, 0.1], [-3.0, 2.0, 4.0]] {
        let mf = SchwarzschildKSCartesian { mass: 1.0_f64 };
        let md = SchwarzschildKSCartesian {
            mass: Dual::constant(1.0_f64),
        };
        for kk in 0..3 {
            // seed axis kk (d/dx_kk = 1), the others constant.
            let seed: Tensor<Dual<f64>, 3> = Tensor::new(std::array::from_fn(|ii| {
                if ii == kk {
                    Dual::variable(p[ii])
                } else {
                    Dual::constant(p[ii])
                }
            }));
            let fd = |f: &dyn Fn([f64; 3]) -> f64| {
                let mut hi = p;
                hi[kk] += dd;
                let mut lo = p;
                lo[kk] -= dd;
                (f(hi) - f(lo)) / (2.0 * dd)
            };
            assert!(
                close(md.lapse(seed).tangent, fd(&|q| mf.lapse(Tensor::new(q)))),
                "d_{kk} lapse at {p:?}"
            );
            for ii in 0..3 {
                assert!(
                    close(
                        md.shift(seed)[ii].tangent,
                        fd(&|q| mf.shift(Tensor::new(q))[ii])
                    ),
                    "d_{kk} shift[{ii}] at {p:?}"
                );
                for jj in 0..3 {
                    assert!(
                        close(
                            md.spatial_metric(seed)[(ii, jj)].tangent,
                            fd(&|q| mf.spatial_metric(Tensor::new(q))[(ii, jj)])
                        ),
                        "d_{kk} gamma[{ii}{jj}] at {p:?}"
                    );
                }
            }
        }
    }
}
