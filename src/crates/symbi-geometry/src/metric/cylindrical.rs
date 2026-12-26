// =============================================================================
// cylindrical.rs
//
// evaluate the flat cylindrical metric on the meridional plane, disk and full cylinder.
//
// usage:
//   let disk = CylindricalRPhi;
// =============================================================================

use super::{DiagonalMetric, Geometry, Metric};
use symbi_algebra::{Embedded, Matrix, Physical, Tensor};
use symbi_carrier::Scalar;

// ============================================================
// cylindrical metric: x = (r, phi, z)
//   \gamma_{ij} = diag(1, r^2, 1)
//   \sqrt{\gamma} = r
//
// 1D: x = (r), \gamma = diag(1), \sqrt{\gamma} = 1
// 2D: x = (r, z), \gamma = diag(1, 1), \sqrt{\gamma} = 1
//     (axisymmetric — phi integrated out)
// 3D: x = (r, phi, z), full metric
// ============================================================

/// cylindrical metric. coordinates: (r, phi, z).
#[derive(Debug, Clone, Copy)]
pub struct Cylindrical;

impl<S: Scalar> Metric<S, 1> for Cylindrical {
    fn geometry(&self) -> Geometry {
        Geometry::Cylindrical
    }
    fn spatial_metric(&self, _x: Tensor<S, 1>) -> Matrix<S, 1> {
        Matrix::identity()
    }

    fn spatial_metric_inv(&self, _x: Tensor<S, 1>) -> Matrix<S, 1> {
        Matrix::identity()
    }

    fn sqrt_det_gamma(&self, _x: Tensor<S, 1>) -> S {
        S::ONE
    }

    fn scale_factors(&self, _x: Tensor<S, 1>) -> Tensor<S, 1> {
        Tensor::new([S::ONE])
    }

    fn to_cartesian(&self, x: Tensor<S, 1>) -> Tensor<S, 1> {
        x
    }
    fn from_cartesian(&self, x: Tensor<S, 1>) -> Tensor<S, 1> {
        x
    }

    fn volume_factor(&self, x: Tensor<S, 1>) -> S {
        x[0]
    }

    /// 1D cylindrical: S_r = p/r (pressure from 1 suppressed angular direction).
    fn momentum_source(&self, x: Tensor<S, 1>, _rho: S, _vel: Tensor<S, 1>, p: S) -> Tensor<S, 1> {
        let r = x[0];
        Tensor::new([p / r])
    }

    /// 1D cylindrical inertial: no resolved angular velocity -> zero.
    fn momentum_source_inertial(
        &self,
        _x: Tensor<S, 1>,
        _mom: Tensor<S, 1>,
        _vel: Tensor<S, 1>,
    ) -> Tensor<S, 1> {
        Tensor::zeros()
    }
}

/// axisymmetric cylindrical: coordinates (r, z).
/// phi direction integrated out — metric is euclidean in (r, z) plane.
impl<S: Scalar> Metric<S, 2> for Cylindrical {
    fn geometry(&self) -> Geometry {
        Geometry::Cylindrical
    }
    fn spatial_metric(&self, _x: Tensor<S, 2>) -> Matrix<S, 2> {
        Matrix::identity()
    }

    fn spatial_metric_inv(&self, _x: Tensor<S, 2>) -> Matrix<S, 2> {
        Matrix::identity()
    }

    fn sqrt_det_gamma(&self, _x: Tensor<S, 2>) -> S {
        S::ONE
    }

    fn scale_factors(&self, _x: Tensor<S, 2>) -> Tensor<S, 2> {
        Tensor::new([S::ONE, S::ONE])
    }

    fn to_cartesian(&self, x: Tensor<S, 2>) -> Tensor<S, 2> {
        // (r, z) -> (r, z) — axisymmetric, no transform
        x
    }

    fn from_cartesian(&self, x: Tensor<S, 2>) -> Tensor<S, 2> {
        x
    }

    fn volume_factor(&self, x: Tensor<S, 2>) -> S {
        x[0]
    }

    /// 2D cylindrical (r, z): S_r = p/r from suppressed phi, S_z = 0.
    fn momentum_source(&self, x: Tensor<S, 2>, _rho: S, _vel: Tensor<S, 2>, p: S) -> Tensor<S, 2> {
        let r = x[0];
        Tensor::new([p / r, S::ZERO])
    }

    /// 2D cylindrical inertial: no resolved angular velocity -> zero.
    fn momentum_source_inertial(
        &self,
        _x: Tensor<S, 2>,
        _mom: Tensor<S, 2>,
        _vel: Tensor<S, 2>,
    ) -> Tensor<S, 2> {
        Tensor::zeros()
    }
}

impl<S: Scalar> Metric<S, 3> for Cylindrical {
    fn geometry(&self) -> Geometry {
        Geometry::Cylindrical
    }
    fn spatial_metric(&self, x: Tensor<S, 3>) -> Matrix<S, 3> {
        let r = x[0];
        Matrix::diag(Tensor::new([S::ONE, r * r, S::ONE]))
    }

    fn spatial_metric_inv(&self, x: Tensor<S, 3>) -> Matrix<S, 3> {
        let r = x[0];
        Matrix::diag(Tensor::new([S::ONE, S::ONE / (r * r), S::ONE]))
    }

    fn sqrt_det_gamma(&self, x: Tensor<S, 3>) -> S {
        x[0] // r
    }
    // full-rank cylindrical chart (r, phi, z): the proper measure is sqrt_det_gamma = r.
    fn volume_factor(&self, x: Tensor<S, 3>) -> S {
        self.sqrt_det_gamma(x)
    }

    fn scale_factors(&self, x: Tensor<S, 3>) -> Tensor<S, 3> {
        Tensor::new([S::ONE, x[0], S::ONE])
    }

    fn to_cartesian(&self, x: Tensor<S, 3>) -> Tensor<S, 3> {
        let (r, phi, z) = (x[0], x[1], x[2]);
        Tensor::new([r * phi.cos(), r * phi.sin(), z])
    }

    fn from_cartesian(&self, x: Tensor<S, 3>) -> Tensor<S, 3> {
        let (cx, cy, cz) = (x[0], x[1], x[2]);
        let r = (cx * cx + cy * cy).sqrt();
        let phi = cy.atan2(cx);
        Tensor::new([r, phi, cz])
    }

    fn vector_to_cartesian(&self, x: Tensor<S, 3>, v: Physical<S, 3>) -> Embedded<S, 3> {
        let phi = x[1];
        let cp = phi.cos();
        let sp = phi.sin();
        Embedded::new(Tensor::new([
            v[0] * cp - v[1] * sp,
            v[0] * sp + v[1] * cp,
            v[2],
        ]))
    }

    fn vector_from_cartesian(&self, x: Tensor<S, 3>, v: Embedded<S, 3>) -> Physical<S, 3> {
        let phi = x[1];
        let cp = phi.cos();
        let sp = phi.sin();
        Physical::new(Tensor::new([
            v[0] * cp + v[1] * sp,
            -v[0] * sp + v[1] * cp,
            v[2],
        ]))
    }

    /// 3D cylindrical (r, phi, z): full geometric source.
    /// S_r = (rho*V_p^2 + p) / r
    /// S_p = -rho*V_r*V_p / r
    /// S_z = 0
    fn momentum_source(&self, x: Tensor<S, 3>, rho: S, vel: Tensor<S, 3>, p: S) -> Tensor<S, 3> {
        let r = x[0];
        let vr = vel[0];
        let vp = vel[1];
        Tensor::new([(rho * vp * vp + p) / r, -rho * vr * vp / r, S::ZERO])
    }

    /// 3D cylindrical inertial: centrifugal + coriolis, no pressure. regime-agnostic via the
    /// conserved momentum density `mom`: S = -Gamma(mom, v).
    fn momentum_source_inertial(
        &self,
        x: Tensor<S, 3>,
        mom: Tensor<S, 3>,
        vel: Tensor<S, 3>,
    ) -> Tensor<S, 3> {
        let r = x[0];
        let mr = mom[0];
        let mp = mom[1];
        let vp = vel[1];
        Tensor::new([mp * vp / r, S::ZERO - mr * vp / r, S::ZERO])
    }
}

/// 2D cylindrical disk in the (r, phi) plane — the accretion-disk reduction (z razor-thin /
/// integrated out), distinct from the (r, z) axisymmetric `impl Metric<S, 2> for Cylindrical`.
/// component 1 (phi) is the resolved swirl, so the inertial source is nonzero (centrifugal +
/// coriolis), unlike the (r, z) case. mirror of `Cylindrical`'s 3D (r, phi, z) impl with z dropped.
///   gamma_{ij} = diag(1, r^2),  sqrt(gamma) = r,  h = (1, r)
#[derive(Debug, Clone, Copy)]
pub struct CylindricalRPhi;

impl<S: Scalar> Metric<S, 2> for CylindricalRPhi {
    fn geometry(&self) -> Geometry {
        Geometry::Cylindrical
    }

    fn spatial_metric(&self, x: Tensor<S, 2>) -> Matrix<S, 2> {
        let r = x[0];
        Matrix::diag(Tensor::new([S::ONE, r * r]))
    }

    fn spatial_metric_inv(&self, x: Tensor<S, 2>) -> Matrix<S, 2> {
        let r = x[0];
        Matrix::diag(Tensor::new([S::ONE, S::ONE / (r * r)]))
    }

    fn sqrt_det_gamma(&self, x: Tensor<S, 2>) -> S {
        x[0] // r
    }

    fn scale_factors(&self, x: Tensor<S, 2>) -> Tensor<S, 2> {
        Tensor::new([S::ONE, x[0]])
    }

    fn to_cartesian(&self, x: Tensor<S, 2>) -> Tensor<S, 2> {
        let (r, phi) = (x[0], x[1]);
        Tensor::new([r * phi.cos(), r * phi.sin()])
    }

    fn from_cartesian(&self, x: Tensor<S, 2>) -> Tensor<S, 2> {
        let (cx, cy) = (x[0], x[1]);
        let r = (cx * cx + cy * cy).sqrt();
        let phi = cy.atan2(cx);
        Tensor::new([r, phi])
    }

    fn vector_to_cartesian(&self, x: Tensor<S, 2>, v: Physical<S, 2>) -> Embedded<S, 2> {
        let phi = x[1];
        let cp = phi.cos();
        let sp = phi.sin();
        Embedded::new(Tensor::new([v[0] * cp - v[1] * sp, v[0] * sp + v[1] * cp]))
    }

    fn vector_from_cartesian(&self, x: Tensor<S, 2>, v: Embedded<S, 2>) -> Physical<S, 2> {
        let phi = x[1];
        let cp = phi.cos();
        let sp = phi.sin();
        Physical::new(Tensor::new([
            v[0] * cp + v[1] * sp,
            S::ZERO - v[0] * sp + v[1] * cp,
        ]))
    }

    fn volume_factor(&self, x: Tensor<S, 2>) -> S {
        x[0]
    }

    /// 2D (r, phi) disk: S_r = (rho*V_p^2 + p)/r, S_p = -rho*V_r*V_p/r.
    fn momentum_source(&self, x: Tensor<S, 2>, rho: S, vel: Tensor<S, 2>, p: S) -> Tensor<S, 2> {
        let r = x[0];
        let vr = vel[0];
        let vp = vel[1];
        Tensor::new([(rho * vp * vp + p) / r, S::ZERO - rho * vr * vp / r])
    }

    /// 2D (r, phi) disk inertial: centrifugal + coriolis, regime-agnostic via the conserved
    /// momentum density `mom`: S = -Gamma(mom, v).
    fn momentum_source_inertial(
        &self,
        x: Tensor<S, 2>,
        mom: Tensor<S, 2>,
        vel: Tensor<S, 2>,
    ) -> Tensor<S, 2> {
        let r = x[0];
        let mr = mom[0];
        let mp = mom[1];
        let vp = vel[1];
        Tensor::new([mp * vp / r, S::ZERO - mr * vp / r])
    }
}

impl<S: Scalar> DiagonalMetric<S, 2> for CylindricalRPhi {}

impl<S: Scalar> DiagonalMetric<S, 1> for Cylindrical {}

impl<S: Scalar> DiagonalMetric<S, 2> for Cylindrical {}

impl<S: Scalar> DiagonalMetric<S, 3> for Cylindrical {}
