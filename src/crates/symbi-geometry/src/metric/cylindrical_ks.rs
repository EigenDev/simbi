// =============================================================================
// cylindrical_ks.rs
//
// evaluate cylindrical Kerr-Schild geometry on each supported plane and in three
// dimensions.
//
// usage:
//   let metric = SchwarzschildKSCylindrical { mass };
// =============================================================================

use super::{Geometry, Metric, Spacetime};
use symbi_algebra::{Matrix, Tensor};
use symbi_carrier::Scalar;

// ============================================================
// schwarzschild in cylindrical kerr-schild coordinates: x = (R, phi, z)
//   the same physical vacuum as `Schwarzschild` / `SchwarzschildKS`, in the cylindrical kerr-schild
//   chart — horizon-penetrating, the natural chart for axisymmetric relativistic jets and disks
//   around a hole. r = sqrt(R^2 + z^2) is the spherical (BH) radius; the KS null covector is radial,
//   l_i = (R/r, 0, z/r) (purely poloidal for a = 0). the kerr-schild structure lives entirely
//   in the poloidal (R, z) block; the azimuth phi decouples:
//     gamma_RR   = 1 + 2H R^2/r^2,  gamma_zz = 1 + 2H z^2/r^2,  gamma_Rz = 2H R z/r^2   (2H = 2M/r)
//     gamma_phi-phi = R^2,  gamma_R-phi = gamma_z-phi = 0        (flat azimuth; the a = 0 hole)
//     alpha      = 1 / sqrt(1 + 2H),  beta^i = (2H/(1+2H)) (R/r, 0, z/r)   (beta^phi = 0)
//     sqrt(gamma) = R sqrt(1 + 2H);  alpha sqrt(gamma) = R   (the flat cylindrical volume measure)
//   non-diagonal (gamma_Rz), so it impls `Metric` alone. the two radii are the wrinkle: the spherical
//   r = sqrt(R^2 + z^2) drives H / alpha / the KS block, while the cylindrical R drives the measure.
//   the D = 3 metric serves the 2.5D axisymmetric-swirl grid (R, z gridded, phi carried but ungridded
//   -> the metric is independent of phi, so its autodiff phi-tangent vanishes and S_phi is conserved) and
//   the full 3D (R, phi, z). reduces to flat cylindrical at M = 0.
// ============================================================

/// kerr in cylindrical (ingoing) kerr-schild coordinates (R, phi, z), spin about z:
/// the rank-1 update gamma_ij = g0_ij + 2H l_i l_j on the flat cylindrical base
/// g0 = diag(1, R^2, 1), with the oblate-spheroidal radius r(R, z) solving
/// r^2 = (R^2 + z^2 - a^2)/2 + sqrt(((R^2 + z^2 - a^2)/2)^2 + a^2 z^2) and
///   2H  = 2 M r^3 / (r^4 + a^2 z^2),
///   l   = (r R/(r^2 + a^2), -a R^2/(r^2 + a^2), z/r)   (covariant coordinate basis;
/// the azimuthal slot carries the frame dragging). a = 0 reduces exactly to
/// [`SchwarzschildKSCylindrical`]. off-diagonal at spin: gamma_{R phi} and gamma_{phi z}
/// are nonzero.
#[derive(Debug, Clone, Copy)]
pub struct KerrKSCylindrical<S> {
    /// the geometric mass M (G = c = 1); the outer horizon is at r_+ = M + sqrt(M^2 - a^2).
    pub mass: S,
    /// the specific angular momentum a = J/M, |a| < M, spin about +z.
    pub spin: S,
}

impl<S: Scalar> KerrKSCylindrical<S> {
    /// (2H, covariant l, |l|^2_{g0}) at (R, phi, z); the kerr-schild radius is clamped
    /// at r >= M/2 (the same frozen-core treatment as every KS chart). |l|^2 is taken
    /// with the inverse base metric (l contracted g0^{ij} l), the quantity the rank-1
    /// determinant and sherman-morrison forms need on a non-identity base.
    #[inline]
    fn ks_quantities(&self, x: Tensor<S, 3>) -> (S, [S; 3], S) {
        let half = S::HALF;
        let (rr_cyl, z) = (x[0], x[2]);
        let a = self.spin;
        let r2_flat = rr_cyl * rr_cyl + z * z;
        let d = half * (r2_flat - a * a);
        let az = a * z;
        let r2 = d + (d * d + az * az).sqrt();
        let r = r2.sqrt().max(half * self.mass);
        let rr = r * r;
        let two_h = (S::TWO * self.mass * rr * r) / (rr * rr + az * az);
        let denom = S::ONE / (rr + a * a);
        let l = [
            r * rr_cyl * denom,
            S::ZERO - a * rr_cyl * rr_cyl * denom,
            z / r,
        ];
        // |l|^2 with g0^{-1} = diag(1, 1/R^2, 1); the azimuthal term is a^2 R^2/(r^2+a^2)^2.
        let r_safe = rr_cyl.abs();
        let ll2 = l[0] * l[0] + (l[1] / r_safe) * (l[1] / r_safe) + l[2] * l[2];
        (two_h, l, ll2)
    }
}

// the cylindrical kerr chart needs the azimuthal slot (the frame dragging lives in
// l_phi), so only D = 3 carries the metric; D = 1/2 are fail-loud stubs that let the
// generic kernel bounds `Metric<S, D>` resolve without ever being reached at bake.
macro_rules! impl_kerr_ks_cylindrical_stub {
    ($d:literal) => {
        impl<S: Scalar> Metric<S, $d> for KerrKSCylindrical<S> {
            fn geometry(&self) -> Geometry {
                Geometry::Cylindrical
            }
            fn spacetime(&self) -> Spacetime {
                Spacetime::KerrKS
            }
            fn spacetime_scalars(&self) -> Vec<(&'static str, S)> {
                vec![("schwarzschild_mass", self.mass), ("kerr_spin", self.spin)]
            }
            fn spatial_metric(&self, _x: Tensor<S, $d>) -> Matrix<S, $d> {
                unreachable!("cylindrical kerr is 3d-only (the dragging needs the azimuth)")
            }
            fn spatial_metric_inv(&self, _x: Tensor<S, $d>) -> Matrix<S, $d> {
                unreachable!("cylindrical kerr is 3d-only (the dragging needs the azimuth)")
            }
            fn sqrt_det_gamma(&self, _x: Tensor<S, $d>) -> S {
                unreachable!("cylindrical kerr is 3d-only (the dragging needs the azimuth)")
            }
            fn volume_factor(&self, _x: Tensor<S, $d>) -> S {
                unreachable!("cylindrical kerr is 3d-only (the dragging needs the azimuth)")
            }
            fn to_cartesian(&self, x: Tensor<S, $d>) -> Tensor<S, $d> {
                x
            }
            fn from_cartesian(&self, x: Tensor<S, $d>) -> Tensor<S, $d> {
                x
            }
        }
    };
}

impl_kerr_ks_cylindrical_stub!(1);

impl_kerr_ks_cylindrical_stub!(2);

impl<S: Scalar> Metric<S, 3> for KerrKSCylindrical<S> {
    fn geometry(&self) -> Geometry {
        Geometry::Cylindrical
    }
    fn spacetime(&self) -> Spacetime {
        Spacetime::KerrKS
    }
    fn spacetime_scalars(&self) -> Vec<(&'static str, S)> {
        vec![("schwarzschild_mass", self.mass), ("kerr_spin", self.spin)]
    }
    fn lapse(&self, x: Tensor<S, 3>) -> S {
        self.lapse_sq(x).sqrt()
    }
    // alpha^2 = 1/(1 + 2H |l|^2) — the null l preserves the determinant, so the
    // det-g-flat identity alpha sqrt(gamma) = sqrt(det g0) = R holds at spin.
    fn lapse_sq(&self, x: Tensor<S, 3>) -> S {
        let (two_h, _l, ll2) = self.ks_quantities(x);
        S::ONE / (S::ONE + two_h * ll2)
    }
    // beta^i = (2H/(1 + 2H |l|^2)) g0^{ij} l_j: the contravariant shift on every axis,
    // including the frame-dragging azimuth beta^phi = coeff * l_phi / R^2.
    fn shift(&self, x: Tensor<S, 3>) -> Tensor<S, 3> {
        let (two_h, l, ll2) = self.ks_quantities(x);
        let s = two_h / (S::ONE + two_h * ll2);
        let r_safe = x[0].abs();
        Tensor::new([s * l[0], s * l[1] / (r_safe * r_safe), s * l[2]])
    }
    fn spatial_metric(&self, x: Tensor<S, 3>) -> Matrix<S, 3> {
        let (two_h, l, _ll2) = self.ks_quantities(x);
        let base = [S::ONE, x[0] * x[0], S::ONE];
        Matrix::from_fn(|ii, jj| {
            let g0 = if ii == jj { base[ii] } else { S::ZERO };
            g0 + two_h * l[ii] * l[jj]
        })
    }
    // sherman-morrison on the diagonal base: gamma^{ij} = g0^{ij} - c (g0 l)^i (g0 l)^j
    // with c = 2H/(1 + 2H |l|^2) and (g0 l)^i = g0^{ij} l_j.
    fn spatial_metric_inv(&self, x: Tensor<S, 3>) -> Matrix<S, 3> {
        let (two_h, l, ll2) = self.ks_quantities(x);
        let coef = two_h / (S::ONE + two_h * ll2);
        let r_safe = x[0].abs();
        let inv_base = [S::ONE, S::ONE / (r_safe * r_safe), S::ONE];
        let lu = [l[0], l[1] * inv_base[1], l[2]];
        Matrix::from_fn(|ii, jj| {
            let g0i = if ii == jj { inv_base[ii] } else { S::ZERO };
            g0i - coef * lu[ii] * lu[jj]
        })
    }
    // det(g0 + 2H l l^T) = det(g0) (1 + 2H |l|^2) (rank-1 lemma on the base).
    fn sqrt_det_gamma(&self, x: Tensor<S, 3>) -> S {
        let (two_h, _l, ll2) = self.ks_quantities(x);
        let r_safe = x[0].abs();
        (r_safe * r_safe * (S::ONE + two_h * ll2)).sqrt()
    }
    fn volume_factor(&self, x: Tensor<S, 3>) -> S {
        self.sqrt_det_gamma(x)
    }
    fn to_cartesian(&self, x: Tensor<S, 3>) -> Tensor<S, 3> {
        Tensor::new([x[0] * x[1].cos(), x[0] * x[1].sin(), x[2]])
    }
    fn from_cartesian(&self, x: Tensor<S, 3>) -> Tensor<S, 3> {
        Tensor::new([(x[0] * x[0] + x[1] * x[1]).sqrt(), x[1].atan2(x[0]), x[2]])
    }
}

/// schwarzschild in cylindrical kerr-schild coordinates (R, phi, z) — horizon-penetrating and
/// regular off the axis. same geometric `mass` M and `schwarzschild_mass` kernel scalar as
/// [`super::SchwarzschildKS`]; the kerr-schild structure is in the poloidal (R, z) block (non-diagonal), phi
/// decoupled (gamma_phi-phi = R^2). impls `Metric` alone. the physics needs the azimuthal DOF, so
/// D = 3 carries the metric; D = 1 / D = 2 are fail-loud stubs for the generic kernel bounds.
#[derive(Debug, Clone, Copy)]
pub struct SchwarzschildKSCylindrical<S> {
    /// the geometric mass M (units G = c = 1); the horizon is at the spherical radius r = 2M.
    pub mass: S,
}

impl<S: Scalar> SchwarzschildKSCylindrical<S> {
    /// (r, 2H) at (R, z): r = sqrt(R^2 + z^2) is the spherical (BH) radius built from cylindrical R and z,
    /// and 2H = 2M/r.
    #[inline]
    fn radius_two_h(&self, big_r: S, z: S) -> (S, S) {
        let r = (big_r * big_r + z * z).sqrt();
        (r, S::TWO * self.mass / r)
    }
}

impl<S: Scalar> Metric<S, 3> for SchwarzschildKSCylindrical<S> {
    fn geometry(&self) -> Geometry {
        Geometry::Cylindrical
    }
    fn spacetime(&self) -> Spacetime {
        Spacetime::SchwarzschildKS
    }
    fn spacetime_scalars(&self) -> Vec<(&'static str, S)> {
        vec![("schwarzschild_mass", self.mass)]
    }

    fn lapse(&self, x: Tensor<S, 3>) -> S {
        let (_r, two_h) = self.radius_two_h(x[0], x[2]);
        S::ONE / (S::ONE + two_h).sqrt()
    }
    fn lapse_sq(&self, x: Tensor<S, 3>) -> S {
        let (_r, two_h) = self.radius_two_h(x[0], x[2]);
        S::ONE / (S::ONE + two_h)
    }
    // beta^i = (2H/(1+2H)) l^i, l^i = (R/r, 0, z/r); beta^phi = 0 (a = 0, no frame dragging).
    fn shift(&self, x: Tensor<S, 3>) -> Tensor<S, 3> {
        let (r, two_h) = self.radius_two_h(x[0], x[2]);
        let s = (two_h / (S::ONE + two_h)) / r;
        Tensor::new([s * x[0], S::ZERO, s * x[2]])
    }

    // gamma_ij = flat_cyl + 2H l_i l_j: the (R, z) = (0, 2) block gets delta + (2H/r^2) l_i l_j with
    // l = (R, 0, z) (coordinate-basis covector, |l|_flat = 1); phi = 1 stays R^2, decoupled.
    fn spatial_metric(&self, x: Tensor<S, 3>) -> Matrix<S, 3> {
        let (big_r, z) = (x[0], x[2]);
        let (r, two_h) = self.radius_two_h(big_r, z);
        let coef = two_h / (r * r);
        let l = |ii: usize| match ii {
            0 => big_r,
            2 => z,
            _ => S::ZERO,
        };
        Matrix::from_fn(|ii, jj| {
            let base = match (ii, jj) {
                (1, 1) => big_r * big_r,
                (0, 0) | (2, 2) => S::ONE,
                _ => S::ZERO,
            };
            base + coef * l(ii) * l(jj)
        })
    }
    // gamma^{ij}: the (R, z) block is sherman-morrison delta - (2H/(1+2H))/r^2 l_i l_j; phi is 1/R^2.
    fn spatial_metric_inv(&self, x: Tensor<S, 3>) -> Matrix<S, 3> {
        let (big_r, z) = (x[0], x[2]);
        let (r, two_h) = self.radius_two_h(big_r, z);
        let coef = (two_h / (S::ONE + two_h)) / (r * r);
        let l = |ii: usize| match ii {
            0 => big_r,
            2 => z,
            _ => S::ZERO,
        };
        Matrix::from_fn(|ii, jj| {
            let base = match (ii, jj) {
                (1, 1) => S::ONE / (big_r * big_r),
                (0, 0) | (2, 2) => S::ONE,
                _ => S::ZERO,
            };
            base - coef * l(ii) * l(jj)
        })
    }
    fn sqrt_det_gamma(&self, x: Tensor<S, 3>) -> S {
        let (big_r, z) = (x[0], x[2]);
        let (_r, two_h) = self.radius_two_h(big_r, z);
        big_r.abs() * (S::ONE + two_h).sqrt()
    }
    // full-rank cylindrical chart (R, phi, z): the proper measure is sqrt_det_gamma.
    fn volume_factor(&self, x: Tensor<S, 3>) -> S {
        self.sqrt_det_gamma(x)
    }

    fn to_cartesian(&self, x: Tensor<S, 3>) -> Tensor<S, 3> {
        let (big_r, phi, z) = (x[0], x[1], x[2]);
        Tensor::new([big_r * phi.cos(), big_r * phi.sin(), z])
    }
    fn from_cartesian(&self, x: Tensor<S, 3>) -> Tensor<S, 3> {
        let (cx, cy, cz) = (x[0], x[1], x[2]);
        Tensor::new([(cx * cx + cy * cy).sqrt(), cy.atan2(cx), cz])
    }
}

// D = 1 / D = 2 are degenerate (the azimuthal DOF + the poloidal (R, z) block need the full D = 3);
// provided fail-loud so generic kernel bounds resolve, while every bake stays at D = 3. mirrors
// KerrKS.
impl<S: Scalar> Metric<S, 1> for SchwarzschildKSCylindrical<S> {
    fn geometry(&self) -> Geometry {
        Geometry::Cylindrical
    }
    fn spacetime(&self) -> Spacetime {
        Spacetime::SchwarzschildKS
    }
    fn spacetime_scalars(&self) -> Vec<(&'static str, S)> {
        vec![("schwarzschild_mass", self.mass)]
    }
    fn to_cartesian(&self, x: Tensor<S, 1>) -> Tensor<S, 1> {
        x
    }
    fn from_cartesian(&self, x: Tensor<S, 1>) -> Tensor<S, 1> {
        x
    }
    fn spatial_metric(&self, _x: Tensor<S, 1>) -> Matrix<S, 1> {
        unreachable!(
            "cylindrical kerr-schild needs the poloidal (R, z) block + azimuthal DOF (D = 3)"
        )
    }
    fn spatial_metric_inv(&self, _x: Tensor<S, 1>) -> Matrix<S, 1> {
        unreachable!(
            "cylindrical kerr-schild needs the poloidal (R, z) block + azimuthal DOF (D = 3)"
        )
    }
    fn sqrt_det_gamma(&self, _x: Tensor<S, 1>) -> S {
        unreachable!(
            "cylindrical kerr-schild needs the poloidal (R, z) block + azimuthal DOF (D = 3)"
        )
    }
    fn volume_factor(&self, _x: Tensor<S, 1>) -> S {
        unreachable!(
            "cylindrical kerr-schild needs the poloidal (R, z) block + azimuthal DOF (D = 3)"
        )
    }
}

// the D = 2 view is the (R, phi) equatorial disk (z = 0): the razor-thin accretion-disk chart. on
// the equator the spherical and cylindrical radii coincide (r = R), so the kerr-schild off-diagonal
// vanishes and the metric is diagonal — gamma = diag(1 + 2M/R, R^2), alpha = 1/sqrt(1 + 2M/R), shift
// beta^R = 2M/(R + 2M) (beta^phi = 0), sqrt(gamma) = R sqrt(1 + 2M/R) so alpha sqrt(gamma) = R (the
// cylindrical measure). the same physical vacuum as the (R, z) D = 3 view, restricted to z = 0.
impl<S: Scalar> Metric<S, 2> for SchwarzschildKSCylindrical<S> {
    fn geometry(&self) -> Geometry {
        Geometry::Cylindrical
    }
    fn spacetime(&self) -> Spacetime {
        Spacetime::SchwarzschildKS
    }
    fn spacetime_scalars(&self) -> Vec<(&'static str, S)> {
        vec![("schwarzschild_mass", self.mass)]
    }
    fn to_cartesian(&self, x: Tensor<S, 2>) -> Tensor<S, 2> {
        let (big_r, phi) = (x[0], x[1]);
        Tensor::new([big_r * phi.cos(), big_r * phi.sin()])
    }
    fn from_cartesian(&self, x: Tensor<S, 2>) -> Tensor<S, 2> {
        let (cx, cy) = (x[0], x[1]);
        Tensor::new([(cx * cx + cy * cy).sqrt(), cy.atan2(cx)])
    }

    fn lapse(&self, x: Tensor<S, 2>) -> S {
        let two_h = S::TWO * self.mass / x[0]; // 2M/R (r = R on the equator)
        S::ONE / (S::ONE + two_h).sqrt()
    }
    fn lapse_sq(&self, x: Tensor<S, 2>) -> S {
        let two_h = S::TWO * self.mass / x[0];
        S::ONE / (S::ONE + two_h)
    }
    fn shift(&self, x: Tensor<S, 2>) -> Tensor<S, 2> {
        let two_h = S::TWO * self.mass / x[0];
        Tensor::new([two_h / (S::ONE + two_h), S::ZERO]) // beta^R = 2M/(R + 2M), beta^phi = 0
    }
    fn spatial_metric(&self, x: Tensor<S, 2>) -> Matrix<S, 2> {
        let big_r = x[0];
        let two_h = S::TWO * self.mass / big_r;
        Matrix::diag(Tensor::new([S::ONE + two_h, big_r * big_r]))
    }
    fn spatial_metric_inv(&self, x: Tensor<S, 2>) -> Matrix<S, 2> {
        let big_r = x[0];
        let two_h = S::TWO * self.mass / big_r;
        Matrix::diag(Tensor::new([
            S::ONE / (S::ONE + two_h),
            S::ONE / (big_r * big_r),
        ]))
    }
    fn sqrt_det_gamma(&self, x: Tensor<S, 2>) -> S {
        let big_r = x[0];
        let two_h = S::TWO * self.mass / big_r;
        big_r.abs() * (S::ONE + two_h).sqrt()
    }
    fn volume_factor(&self, x: Tensor<S, 2>) -> S {
        self.sqrt_det_gamma(x)
    }
}

/// schwarzschild in cylindrical kerr-schild coordinates on the meridional (R, z) plane: the
/// axisymmetric chart a 2D grid with axes [R, z] resolves. a point [R, z] is the 3D point
/// (R, phi = 0, z) of [`SchwarzschildKSCylindrical`]: r = sqrt(R^2 + z^2), the (R, z) block of the
/// spatial metric carries the kerr-schild off-diagonal, and phi decouples (gamma_phi-phi = R^2), so
/// the (R, z) block of the inverse is the inverse of the block. the measure is the full
/// sqrt(gamma) = R sqrt(1 + 2M/r): the azimuthal scale R rides inside it and the ungridded
/// azimuth's 2 pi comes from the block geometry, as on the flat (r, z) chart. D = 3 is the full
/// chart, for the momentum-DOF-lifted state.
#[derive(Debug, Clone, Copy)]
pub struct SchwarzschildKSCylindricalRz<S> {
    /// the geometric mass M (units G = c = 1)
    pub mass: S,
}

impl<S: Scalar> SchwarzschildKSCylindricalRz<S> {
    #[inline]
    fn full(&self) -> SchwarzschildKSCylindrical<S> {
        SchwarzschildKSCylindrical { mass: self.mass }
    }
    #[inline]
    fn lift(x: Tensor<S, 2>) -> Tensor<S, 3> {
        Tensor::new([x[0], S::ZERO, x[1]])
    }
}

impl<S: Scalar> Metric<S, 2> for SchwarzschildKSCylindricalRz<S> {
    fn geometry(&self) -> Geometry {
        Geometry::Cylindrical
    }
    fn spacetime(&self) -> Spacetime {
        Spacetime::SchwarzschildKS
    }
    fn spacetime_scalars(&self) -> Vec<(&'static str, S)> {
        vec![("schwarzschild_mass", self.mass)]
    }
    fn to_cartesian(&self, x: Tensor<S, 2>) -> Tensor<S, 2> {
        x
    }
    fn from_cartesian(&self, x: Tensor<S, 2>) -> Tensor<S, 2> {
        x
    }
    fn lapse(&self, x: Tensor<S, 2>) -> S {
        <SchwarzschildKSCylindrical<S> as Metric<S, 3>>::lapse(&self.full(), Self::lift(x))
    }
    fn lapse_sq(&self, x: Tensor<S, 2>) -> S {
        <SchwarzschildKSCylindrical<S> as Metric<S, 3>>::lapse_sq(&self.full(), Self::lift(x))
    }
    fn shift(&self, x: Tensor<S, 2>) -> Tensor<S, 2> {
        let b = <SchwarzschildKSCylindrical<S> as Metric<S, 3>>::shift(&self.full(), Self::lift(x));
        Tensor::new([b[0], b[2]])
    }
    fn spatial_metric(&self, x: Tensor<S, 2>) -> Matrix<S, 2> {
        let g = <SchwarzschildKSCylindrical<S> as Metric<S, 3>>::spatial_metric(
            &self.full(),
            Self::lift(x),
        );
        let slot = [0usize, 2];
        Matrix::from_fn(|ii, jj| g[(slot[ii], slot[jj])])
    }
    fn spatial_metric_inv(&self, x: Tensor<S, 2>) -> Matrix<S, 2> {
        let g = <SchwarzschildKSCylindrical<S> as Metric<S, 3>>::spatial_metric_inv(
            &self.full(),
            Self::lift(x),
        );
        let slot = [0usize, 2];
        Matrix::from_fn(|ii, jj| g[(slot[ii], slot[jj])])
    }
    fn sqrt_det_gamma(&self, x: Tensor<S, 2>) -> S {
        <SchwarzschildKSCylindrical<S> as Metric<S, 3>>::sqrt_det_gamma(&self.full(), Self::lift(x))
    }
    fn volume_factor(&self, x: Tensor<S, 2>) -> S {
        self.sqrt_det_gamma(x)
    }
}

impl<S: Scalar> Metric<S, 3> for SchwarzschildKSCylindricalRz<S> {
    fn geometry(&self) -> Geometry {
        Geometry::Cylindrical
    }
    fn spacetime(&self) -> Spacetime {
        Spacetime::SchwarzschildKS
    }
    fn spacetime_scalars(&self) -> Vec<(&'static str, S)> {
        vec![("schwarzschild_mass", self.mass)]
    }
    fn to_cartesian(&self, x: Tensor<S, 3>) -> Tensor<S, 3> {
        <SchwarzschildKSCylindrical<S> as Metric<S, 3>>::to_cartesian(&self.full(), x)
    }
    fn from_cartesian(&self, x: Tensor<S, 3>) -> Tensor<S, 3> {
        <SchwarzschildKSCylindrical<S> as Metric<S, 3>>::from_cartesian(&self.full(), x)
    }
    fn lapse(&self, x: Tensor<S, 3>) -> S {
        <SchwarzschildKSCylindrical<S> as Metric<S, 3>>::lapse(&self.full(), x)
    }
    fn lapse_sq(&self, x: Tensor<S, 3>) -> S {
        <SchwarzschildKSCylindrical<S> as Metric<S, 3>>::lapse_sq(&self.full(), x)
    }
    fn shift(&self, x: Tensor<S, 3>) -> Tensor<S, 3> {
        <SchwarzschildKSCylindrical<S> as Metric<S, 3>>::shift(&self.full(), x)
    }
    fn spatial_metric(&self, x: Tensor<S, 3>) -> Matrix<S, 3> {
        <SchwarzschildKSCylindrical<S> as Metric<S, 3>>::spatial_metric(&self.full(), x)
    }
    fn spatial_metric_inv(&self, x: Tensor<S, 3>) -> Matrix<S, 3> {
        <SchwarzschildKSCylindrical<S> as Metric<S, 3>>::spatial_metric_inv(&self.full(), x)
    }
    fn sqrt_det_gamma(&self, x: Tensor<S, 3>) -> S {
        <SchwarzschildKSCylindrical<S> as Metric<S, 3>>::sqrt_det_gamma(&self.full(), x)
    }
    fn volume_factor(&self, x: Tensor<S, 3>) -> S {
        <SchwarzschildKSCylindrical<S> as Metric<S, 3>>::volume_factor(&self.full(), x)
    }
}

// D = 1 has no meridional plane; provided fail-loud so generic kernel bounds resolve.
impl<S: Scalar> Metric<S, 1> for SchwarzschildKSCylindricalRz<S> {
    fn geometry(&self) -> Geometry {
        Geometry::Cylindrical
    }
    fn spacetime(&self) -> Spacetime {
        Spacetime::SchwarzschildKS
    }
    fn spacetime_scalars(&self) -> Vec<(&'static str, S)> {
        vec![("schwarzschild_mass", self.mass)]
    }
    fn to_cartesian(&self, x: Tensor<S, 1>) -> Tensor<S, 1> {
        x
    }
    fn from_cartesian(&self, x: Tensor<S, 1>) -> Tensor<S, 1> {
        x
    }
    fn spatial_metric(&self, _x: Tensor<S, 1>) -> Matrix<S, 1> {
        unreachable!("the meridional (R, z) plane is two-dimensional")
    }
    fn spatial_metric_inv(&self, _x: Tensor<S, 1>) -> Matrix<S, 1> {
        unreachable!("the meridional (R, z) plane is two-dimensional")
    }
    fn sqrt_det_gamma(&self, _x: Tensor<S, 1>) -> S {
        unreachable!("the meridional (R, z) plane is two-dimensional")
    }
    fn volume_factor(&self, _x: Tensor<S, 1>) -> S {
        unreachable!("the meridional (R, z) plane is two-dimensional")
    }
}
