// =============================================================================
// cylindrical_ks.rs
//
// check cylindrical Kerr-Schild against independent coordinate identities and limiting
// cases.
//
// usage:
//   cargo test -p symbi-geometry --lib metric::tests::cylindrical_ks
// =============================================================================

use super::super::{
    Cylindrical, Geometry, Metric, SchwarzschildKSCartesian, SchwarzschildKSCylindrical, Spacetime,
};
use super::approx;
use symbi_algebra::Tensor;

#[test]
fn cylindrical_ks_satisfies_the_adm_identities() {
    // the cylindrical kerr-schild block (R, phi, z) against the ADM identities: gamma gamma^{-1}
    // = 1, sqrt_det^2 = det, beta_i = 2H l_i (covariant shift = g_{0i}), g_tt = 2H - 1, det =
    // R^2 (1 + 2H), alpha > 0. off the axis + off the equator, inside and outside the horizon.
    let close = |x: f64, y: f64| (x - y).abs() < 1e-12 * (1.0 + x.abs().max(y.abs()));
    let bh = SchwarzschildKSCylindrical { mass: 1.0_f64 };
    for &(big_r, phi, z) in &[
        (1.0_f64, 0.7, 0.5),
        (3.0, 2.1, -4.0),
        (0.9, 1.3, 0.2),
        (6.0, 0.0, 8.0),
    ] {
        let x = Tensor::new([big_r, phi, z]);
        let r = (big_r * big_r + z * z).sqrt();
        let two_h = 2.0 / r;
        let l = [big_r / r, 0.0, z / r]; // the KS null covector (coordinate basis)
        let gm = <SchwarzschildKSCylindrical<f64> as Metric<f64, 3>>::spatial_metric(&bh, x);
        let gi = <SchwarzschildKSCylindrical<f64> as Metric<f64, 3>>::spatial_metric_inv(&bh, x);
        let alpha = <SchwarzschildKSCylindrical<f64> as Metric<f64, 3>>::lapse(&bh, x);
        let beta = <SchwarzschildKSCylindrical<f64> as Metric<f64, 3>>::shift(&bh, x);
        // gamma gamma^{-1} = identity.
        for ii in 0..3 {
            for jj in 0..3 {
                let acc: f64 = (0..3).map(|kk| gm[(ii, kk)] * gi[(kk, jj)]).sum();
                assert!(
                    close(acc, if ii == jj { 1.0 } else { 0.0 }),
                    "gamma inverse ({ii},{jj}) = {acc} at R={big_r} z={z}"
                );
            }
        }
        // beta_i = gamma_ij beta^j = 2H l_i. note: l_i is the coordinate-basis covector, so the
        // azimuthal beta_phi = 0 (l_phi = 0) even though gamma_phi-phi = R^2.
        let beta_low: [f64; 3] =
            std::array::from_fn(|ii| (0..3).map(|jj| gm[(ii, jj)] * beta[jj]).sum());
        for ii in 0..3 {
            assert!(
                close(beta_low[ii], two_h * l[ii]),
                "beta_low[{ii}] at R={big_r} z={z}"
            );
        }
        let g_tt = -alpha * alpha + (0..3).map(|ii| beta_low[ii] * beta[ii]).sum::<f64>();
        assert!(
            close(g_tt, two_h - 1.0),
            "g_tt = {g_tt} vs {} at R={big_r} z={z}",
            two_h - 1.0
        );
        // determinant (cofactor along phi, which is decoupled): det = gamma_phi-phi * det(Rz block).
        let det_rz = gm[(0, 0)] * gm[(2, 2)] - gm[(0, 2)] * gm[(2, 0)];
        let det = gm[(1, 1)] * det_rz;
        let sq = <SchwarzschildKSCylindrical<f64> as Metric<f64, 3>>::sqrt_det_gamma(&bh, x);
        assert!(
            close(sq * sq, det),
            "sqrt_det^2 = {} vs det = {det} at R={big_r} z={z}",
            sq * sq
        );
        assert!(
            close(det, big_r * big_r * (1.0 + two_h)),
            "det = {det} vs R^2(1+2H) at R={big_r} z={z}"
        );
        assert!(alpha > 0.0 && alpha.is_finite());
    }
}

#[test]
fn cylindrical_ks_det_g_flat_is_the_cylindrical_measure() {
    // alpha sqrt(gamma) = R = the flat cylindrical volume element (sqrt(-g) chart-independent);
    // the densitization path relies on this. also checks the two-radii structure: the lapse
    // depends on the spherical radius sqrt(R^2 + z^2), combining R and z.
    let bh = SchwarzschildKSCylindrical { mass: 0.8_f64 };
    let x = Tensor::new([3.0_f64, 1.1, 4.0]); // r_sph = 5
    assert!(approx(bh.lapse(x) * bh.volume_factor(x), 3.0)); // alpha sqrt(gamma) = R = 3
    assert!(approx(
        bh.lapse(x),
        1.0 / (1.0_f64 + 2.0 * 0.8 / 5.0).sqrt()
    )); // alpha uses r_sph = 5 (built from R = 3, z = 4)
}

#[test]
fn cylindrical_ks_reduces_to_flat_at_zero_mass() {
    // M = 0 -> H = 0 -> gamma = diag(1, R^2, 1), alpha = 1, beta = 0: flat cylindrical exactly.
    let bh = SchwarzschildKSCylindrical { mass: 0.0_f64 };
    let x = Tensor::new([2.0_f64, 0.9, -3.0]);
    assert!(approx(bh.lapse(x), 1.0));
    let (g, gf) = (bh.spatial_metric(x), Cylindrical.spatial_metric(x));
    for ii in 0..3 {
        assert!(approx(bh.shift(x)[ii], 0.0));
        for jj in 0..3 {
            assert!(approx(g[(ii, jj)], gf[(ii, jj)]));
        }
    }
    assert!(approx(bh.sqrt_det_gamma(x), Cylindrical.sqrt_det_gamma(x)));
    assert_eq!(
        <SchwarzschildKSCylindrical<f64> as Metric<f64, 3>>::geometry(&bh),
        Geometry::Cylindrical
    );
    assert_eq!(
        <SchwarzschildKSCylindrical<f64> as Metric<f64, 3>>::spacetime(&bh),
        Spacetime::SchwarzschildKS
    );
}

#[test]
fn cylindrical_ks_matches_cartesian_ks_physics_via_invariants() {
    // the same physical vacuum as the cartesian KS chart: the lapse is a scalar (chart-free) and
    // the poloidal physical radial stretch l^i l^j gamma_ij (the KS null covector contracted) is
    // 1 + 2M/r in both charts, at the same spherical radius r.
    let close = |x: f64, y: f64| (x - y).abs() < 1e-13 * (1.0 + x.abs().max(y.abs()));
    let cyl = SchwarzschildKSCylindrical { mass: 1.3_f64 };
    let cart = SchwarzschildKSCartesian { mass: 1.3_f64 };
    for &(big_r, z) in &[(3.0_f64, 4.0), (5.0, 0.0), (1.0, 1.0)] {
        let r = (big_r * big_r + z * z).sqrt();
        let xc = Tensor::new([big_r, 0.6, z]); // cylindrical (phi arbitrary — invariants are phi-free)
        // a cartesian point at the same spherical radius (put it in the x-z plane: |(R,0,z)| = r).
        let xk = Tensor::new([big_r, 0.0, z]);
        assert!(
            close(
                cyl.lapse(xc),
                <SchwarzschildKSCartesian<f64> as Metric<f64, 3>>::lapse(&cart, xk)
            ),
            "lapse at r={r}"
        );
        let gm = cyl.spatial_metric(xc);
        let l = [big_r / r, 0.0, z / r];
        let stretch: f64 = (0..3)
            .map(|ii| (0..3).map(|jj| l[ii] * gm[(ii, jj)] * l[jj]).sum::<f64>())
            .sum();
        assert!(
            close(stretch, 1.0 + 2.0 * 1.3 / r),
            "poloidal radial stretch != 1+2M/r at r={r}"
        );
    }
}

#[test]
fn cylindrical_ks_autodiff_derivs_match_finite_difference() {
    // the geodesic source's metric derivatives via forward-mode autodiff w.r.t. the cylindrical
    // coordinates (R, phi, z). d_R and d_z are nontrivial; d_phi vanishes (axisymmetry — the
    // metric is independent of phi, so S_phi is conserved). off-axis + inside the horizon.
    use symbi_carrier::Dual;
    let dd = 1e-4;
    let close = |a: f64, b: f64| (a - b).abs() < 1e-5 * (1.0 + a.abs().max(b.abs()));
    for &p in &[[2.0_f64, 0.7, 1.5], [0.8, 1.2, 0.3], [4.0, 2.0, -3.0]] {
        let mf = SchwarzschildKSCylindrical { mass: 1.0_f64 };
        let md = SchwarzschildKSCylindrical {
            mass: Dual::constant(1.0_f64),
        };
        for kk in 0..3 {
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
            if kk == 1 {
                assert!(
                    md.lapse(seed).tangent.abs() < 1e-14,
                    "d_phi lapse must vanish at {p:?}"
                );
            }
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

#[test]
fn cylindrical_ks_equatorial_disk_is_diagonal_and_correct() {
    // the D = 2 (R, phi) equatorial disk: on the equator r = R, so the kerr-schild off-diagonal
    // vanishes -> gamma = diag(1 + 2M/R, R^2), alpha sqrt(gamma) = R, agreeing with the (R, z)
    // D = 3 view at z = 0. beta_R = gamma_RR beta^R = 2M/R (g_tR); beta_phi = 0.
    let close = |x: f64, y: f64| (x - y).abs() < 1e-12 * (1.0 + x.abs().max(y.abs()));
    let bh = SchwarzschildKSCylindrical { mass: 1.3_f64 };
    for &(big_r, phi) in &[(3.0_f64, 0.7), (6.0, 2.1), (2.6, 4.0)] {
        let x = Tensor::new([big_r, phi]);
        let two_h = 2.0 * 1.3 / big_r;
        let gm = <SchwarzschildKSCylindrical<f64> as Metric<f64, 2>>::spatial_metric(&bh, x);
        let gi = <SchwarzschildKSCylindrical<f64> as Metric<f64, 2>>::spatial_metric_inv(&bh, x);
        assert!(close(gm[(0, 0)], 1.0 + two_h) && close(gm[(1, 1)], big_r * big_r));
        assert!(
            gm[(0, 1)] == 0.0 && gm[(1, 0)] == 0.0,
            "the equatorial disk must be diagonal"
        );
        for ii in 0..2 {
            for jj in 0..2 {
                let acc: f64 = (0..2).map(|kk| gm[(ii, kk)] * gi[(kk, jj)]).sum();
                assert!(
                    close(acc, if ii == jj { 1.0 } else { 0.0 }),
                    "gamma inverse ({ii},{jj})"
                );
            }
        }
        let alpha = <SchwarzschildKSCylindrical<f64> as Metric<f64, 2>>::lapse(&bh, x);
        let vf = <SchwarzschildKSCylindrical<f64> as Metric<f64, 2>>::volume_factor(&bh, x);
        assert!(
            close(alpha * vf, big_r),
            "alpha sqrt(gamma) = R at R={big_r}"
        );
        let beta = <SchwarzschildKSCylindrical<f64> as Metric<f64, 2>>::shift(&bh, x);
        assert!(
            close(gm[(0, 0)] * beta[0], two_h) && beta[1] == 0.0,
            "beta_R = 2M/R, beta_phi = 0"
        );
        // agrees with the (R, z) D = 3 poloidal block at z = 0.
        let gm3 = <SchwarzschildKSCylindrical<f64> as Metric<f64, 3>>::spatial_metric(
            &bh,
            Tensor::new([big_r, phi, 0.0]),
        );
        assert!(close(gm[(0, 0)], gm3[(0, 0)]) && close(gm[(1, 1)], gm3[(1, 1)]));
    }
}
