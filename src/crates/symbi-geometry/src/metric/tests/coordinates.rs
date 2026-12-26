// =============================================================================
// coordinates.rs
//
// check coordinates against independent coordinate identities and limiting cases.
//
// usage:
//   cargo test -p symbi-geometry --lib metric::tests::coordinates
// =============================================================================

use super::super::{Cartesian, Cylindrical, Metric, Spherical};
use super::{approx, vec_approx};
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};
use symbi_algebra::{Matrix, Physical, Tensor};

// ---- cartesian ----

#[test]
fn test_cartesian_metric_3d() {
    let m = Cartesian;
    let x = Tensor::new([1.0, 2.0, 3.0]);
    assert_eq!(m.spatial_metric(x), Matrix::identity());
    assert_eq!(m.spatial_metric_inv(x), Matrix::identity());
    assert!(approx(m.sqrt_det_gamma(x), 1.0));
    assert!(approx(m.lapse(x), 1.0));
    assert_eq!(m.shift(x), Tensor::zeros());
}

#[test]
fn test_cartesian_identity_transforms() {
    let m = Cartesian;
    let x = Tensor::new([3.0, 4.0, 5.0]);
    assert_eq!(m.to_cartesian(x), x);
    assert_eq!(m.from_cartesian(x), x);
}

// ---- spherical: metric tensor ----

#[test]
fn test_spherical_metric_3d() {
    let m = Spherical;
    let r = 2.0;
    let theta = FRAC_PI_4;
    let x = Tensor::new([r, theta, 0.5]);
    let g = m.spatial_metric(x);

    assert!(approx(g[(0, 0)], 1.0));
    assert!(approx(g[(1, 1)], r * r));
    assert!(approx(g[(2, 2)], r * r * theta.sin() * theta.sin()));
    assert!(approx(g[(0, 1)], 0.0));
    assert!(approx(g[(0, 2)], 0.0));
    assert!(approx(g[(1, 2)], 0.0));
}

#[test]
fn test_spherical_metric_inv() {
    let m = Spherical;
    let r = 3.0;
    let theta = PI / 3.0;
    let x = Tensor::new([r, theta, 1.0]);
    let g = m.spatial_metric(x);
    let gi = m.spatial_metric_inv(x);

    // g * g^{-1} = I
    let product = g.matmul(&gi);
    for ii in 0..3 {
        for jj in 0..3 {
            let expected = if ii == jj { 1.0 } else { 0.0 };
            assert!(
                approx(product[(ii, jj)], expected),
                "g * g_inv [{}, {}] = {}, expected {}",
                ii,
                jj,
                product[(ii, jj)],
                expected
            );
        }
    }
}

#[test]
fn test_spherical_sqrt_det() {
    let m = Spherical;
    let r = 5.0;
    let theta = PI / 6.0;
    let x = Tensor::new([r, theta, 0.0]);
    // sqrt(det) = r^2 sin(theta)
    assert!(approx(m.sqrt_det_gamma(x), r * r * theta.sin()));
}

#[test]
fn test_spherical_scale_factors() {
    let m = Spherical;
    let r = 4.0;
    let theta = PI / 3.0;
    let x = Tensor::new([r, theta, 0.0]);
    let h = m.scale_factors(x);
    assert!(approx(h[0], 1.0));
    assert!(approx(h[1], r));
    assert!(approx(h[2], r * theta.sin()));
}

// ---- spherical: coordinate transforms ----

#[test]
fn test_spherical_to_cartesian_along_z() {
    let m = Spherical;
    // r=5, theta=0 (north pole) -> (0, 0, 5)
    let x = Tensor::new([5.0, 0.0, 0.0]);
    let c = m.to_cartesian(x);
    assert!(approx(c[0], 0.0));
    assert!(approx(c[1], 0.0));
    assert!(approx(c[2], 5.0));
}

#[test]
fn test_spherical_to_cartesian_along_x() {
    let m = Spherical;
    // r=3, theta=pi/2, phi=0 -> (3, 0, 0)
    let x = Tensor::new([3.0, FRAC_PI_2, 0.0]);
    let c = m.to_cartesian(x);
    assert!(approx(c[0], 3.0));
    assert!(approx(c[1], 0.0));
    assert!(approx(c[2], 0.0));
}

#[test]
fn test_spherical_roundtrip() {
    let m = Spherical;
    let x = Tensor::new([3.0, PI / 5.0, PI / 7.0]);
    let c = m.to_cartesian(x);
    let x2 = m.from_cartesian(c);
    assert!(vec_approx(&x, &x2));
}

#[test]
fn test_spherical_vector_roundtrip() {
    let m = Spherical;
    let x = Tensor::new([2.0, PI / 3.0, PI / 4.0]);
    let v = Tensor::new([1.0, 0.5, -0.3]);
    let v_cart = m.vector_to_cartesian(x, Physical::new(v));
    let v_back = m.vector_from_cartesian(x, v_cart);
    assert!(vec_approx(&v, v_back.raw()));
}

// ---- spherical: det = product of diagonal for diagonal metric ----

#[test]
fn test_spherical_det_equals_product_diag() {
    let m = Spherical;
    let x = Tensor::new([2.5, PI / 4.0, 1.0]);
    let g = m.spatial_metric(x);
    let det = g.det();
    let sqrt_det = m.sqrt_det_gamma(x);
    assert!(approx(det.sqrt(), sqrt_det));
}

// ---- spherical 2D ----

#[test]
fn test_spherical_2d_metric() {
    let m = Spherical;
    let r = 3.0;
    let x = Tensor::new([r, PI / 4.0]);
    let g = m.spatial_metric(x);
    assert!(approx(g[(0, 0)], 1.0));
    assert!(approx(g[(1, 1)], r * r));
}

#[test]
fn test_spherical_2d_sqrt_det() {
    let m = Spherical;
    let r = 7.0;
    let x = Tensor::new([r, 0.0]);
    assert!(approx(m.sqrt_det_gamma(x), r));
}

// ---- cylindrical: metric tensor ----

#[test]
fn test_cylindrical_metric_3d() {
    let m = Cylindrical;
    let r = 4.0;
    let x = Tensor::new([r, PI / 3.0, 2.0]);
    let g = m.spatial_metric(x);
    assert!(approx(g[(0, 0)], 1.0));
    assert!(approx(g[(1, 1)], r * r));
    assert!(approx(g[(2, 2)], 1.0));
    assert!(approx(g[(0, 1)], 0.0));
}

#[test]
fn test_cylindrical_metric_inv() {
    let m = Cylindrical;
    let r = 3.0;
    let x = Tensor::new([r, 1.0, 5.0]);
    let g = m.spatial_metric(x);
    let gi = m.spatial_metric_inv(x);
    let product = g.matmul(&gi);
    for ii in 0..3 {
        for jj in 0..3 {
            let expected = if ii == jj { 1.0 } else { 0.0 };
            assert!(approx(product[(ii, jj)], expected));
        }
    }
}

#[test]
fn test_cylindrical_sqrt_det() {
    let m = Cylindrical;
    let r = 6.0;
    let x = Tensor::new([r, 0.0, 0.0]);
    assert!(approx(m.sqrt_det_gamma(x), r));
}

#[test]
fn test_cylindrical_scale_factors() {
    let m = Cylindrical;
    let r = 5.0;
    let x = Tensor::new([r, 0.0, 0.0]);
    let h = m.scale_factors(x);
    assert!(approx(h[0], 1.0));
    assert!(approx(h[1], r));
    assert!(approx(h[2], 1.0));
}

// ---- cylindrical: coordinate transforms ----

#[test]
fn test_cylindrical_to_cartesian() {
    let m = Cylindrical;
    // r=5, phi=pi/2, z=3 -> (0, 5, 3)
    let x = Tensor::new([5.0, FRAC_PI_2, 3.0]);
    let c = m.to_cartesian(x);
    assert!(approx(c[0], 0.0));
    assert!(approx(c[1], 5.0));
    assert!(approx(c[2], 3.0));
}

#[test]
fn test_cylindrical_roundtrip() {
    let m = Cylindrical;
    let x = Tensor::new([3.0, PI / 5.0, 7.0]);
    let c = m.to_cartesian(x);
    let x2 = m.from_cartesian(c);
    assert!(vec_approx(&x, &x2));
}

#[test]
fn test_cylindrical_vector_roundtrip() {
    let m = Cylindrical;
    let x = Tensor::new([2.0, PI / 3.0, 1.0]);
    let v = Tensor::new([1.0, 0.5, -0.3]);
    let v_cart = m.vector_to_cartesian(x, Physical::new(v));
    let v_back = m.vector_from_cartesian(x, v_cart);
    assert!(vec_approx(&v, v_back.raw()));
}

// ---- cylindrical 2D (axisymmetric) ----

#[test]
fn test_cylindrical_2d_metric() {
    let m = Cylindrical;
    let x = Tensor::new([3.0, 5.0]);
    assert_eq!(m.spatial_metric(x), Matrix::identity());
    assert!(approx(m.sqrt_det_gamma(x), 1.0));
}

// ---- flat spacetime defaults ----

#[test]
fn test_flat_lapse_shift() {
    let x = Tensor::new([1.0, 2.0, 3.0]);
    assert!(approx(Cartesian.lapse(x), 1.0));
    assert!(approx(Spherical.lapse(x), 1.0));
    assert!(approx(Cylindrical.lapse(x), 1.0));
    assert_eq!(Cartesian.shift(x), Tensor::zeros());
    assert_eq!(Spherical.shift(x), Tensor::zeros());
    assert_eq!(Cylindrical.shift(x), Tensor::zeros());
}

// ---- index lowering via metric ----

#[test]
fn test_index_lowering_spherical() {
    let r = 2.0;
    let theta = PI / 3.0;
    let x = Tensor::new([r, theta, 0.0]);
    let g = Spherical.spatial_metric(x);
    let v = Tensor::new([1.0, 1.0, 1.0]); // contravariant
    let v_lower = g * v;
    // v_r = 1, v_theta = r^2, v_phi = r^2 sin^2 theta
    assert!(approx(v_lower[0], 1.0));
    assert!(approx(v_lower[1], r * r));
    assert!(approx(v_lower[2], r * r * theta.sin() * theta.sin()));
}

// ---- metric norm: |v|^2 = g_{ij} v^i v^j ----

#[test]
fn test_metric_norm_cartesian() {
    let g = Cartesian.spatial_metric(Tensor::new([0.0, 0.0, 0.0]));
    let v = Tensor::new([3.0, 4.0, 0.0]);
    assert!(approx(g.quadratic(&v), 25.0));
}

#[test]
fn test_metric_norm_spherical() {
    // for a unit radial vector, |v|^2 = 1 regardless of position
    let r = 100.0;
    let theta = PI / 7.0;
    let x = Tensor::new([r, theta, 0.0]);
    let g = Spherical.spatial_metric(x);
    let v = Tensor::new([1.0, 0.0, 0.0]); // purely radial
    assert!(approx(g.quadratic(&v), 1.0));
}

// ---- index raising / lowering ----

#[test]
fn test_lower_cartesian() {
    use symbi_algebra::{Contravariant, vec3};
    let x = Tensor::new([0.0, 0.0, 0.0]);
    let v = Contravariant::new(vec3(1.0, 2.0, 3.0));
    let w = Cartesian.lower(x, &v);
    // cartesian: lowering is identity
    assert!(approx(w[0], 1.0));
    assert!(approx(w[1], 2.0));
    assert!(approx(w[2], 3.0));
}

#[test]
fn test_lower_spherical() {
    use symbi_algebra::Contravariant;
    let r = 2.0;
    let theta = PI / 3.0;
    let x = Tensor::new([r, theta, 0.0]);
    let v = Contravariant::new(Tensor::new([1.0, 1.0, 1.0]));
    let w = Spherical.lower(x, &v);
    // v_r = 1, v_theta = r^2, v_phi = r^2 sin^2 theta
    assert!(approx(w[0], 1.0));
    assert!(approx(w[1], r * r));
    assert!(approx(w[2], r * r * theta.sin() * theta.sin()));
}

#[test]
fn test_raise_lower_roundtrip() {
    use symbi_algebra::Contravariant;
    let r = 3.0;
    let theta = PI / 5.0;
    let x = Tensor::new([r, theta, 1.0]);
    let v = Contravariant::new(Tensor::new([2.0, -1.0, 0.5]));
    let w = Spherical.lower(x, &v);
    let v2 = Spherical.raise(x, &w);
    for ii in 0..3 {
        assert!(
            approx(v[ii], v2[ii]),
            "component {}: {} != {}",
            ii,
            v[ii],
            v2[ii]
        );
    }
}

#[test]
fn test_raise_lower_contraction() {
    // v^i v_i = g_{ij} v^i v^j = |v|^2 (metric norm)
    use symbi_algebra::Contravariant;
    let r = 4.0;
    let theta = PI / 4.0;
    let x = Tensor::new([r, theta, 0.5]);
    let v = Contravariant::new(Tensor::new([1.0, 0.5, -0.3]));
    let w = Spherical.lower(x, &v);
    let norm_sq = v.contract(&w);
    let g = Spherical.spatial_metric(x);
    let norm_sq_direct = g.quadratic(v.raw());
    assert!(
        approx(norm_sq, norm_sq_direct),
        "contraction: {} != quadratic: {}",
        norm_sq,
        norm_sq_direct
    );
}
