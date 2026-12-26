// =============================================================================
// spherical.rs
//
// evaluate the flat spherical metric and transform points and vector components.
//
// usage:
//   let metric = Spherical;
// =============================================================================

use super::{DiagonalMetric, Geometry, Metric};
use symbi_algebra::{Embedded, Matrix, Physical, Tensor};
use symbi_carrier::Scalar;

// ============================================================
// spherical metric: x = (r, theta, phi)
//   \gamma_{ij} = diag(1, r^2, r^2 sin^2 theta)
//   \sqrt{\gamma} = r^2 sin theta
//
// 1D: x = (r), \gamma = diag(1), \sqrt{\gamma} = 1
//     (radial direction only, angular factors in volume element)
// 2D: x = (r, theta), \gamma = diag(1, r^2), \sqrt{\gamma} = r
// 3D: x = (r, theta, phi), full metric
// ============================================================

/// spherical metric. coordinates: (r, theta, phi).
#[derive(Debug, Clone, Copy)]
pub struct Spherical;

impl<S: Scalar> Metric<S, 1> for Spherical {
    fn geometry(&self) -> Geometry {
        Geometry::Spherical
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
        let r = x[0];
        r * r
    }

    /// 1D spherical: S_r = 2p/r (pressure from 2 suppressed angular directions).
    fn momentum_source(&self, x: Tensor<S, 1>, _rho: S, _vel: Tensor<S, 1>, p: S) -> Tensor<S, 1> {
        let r = x[0];
        let two = S::ONE + S::ONE;
        Tensor::new([two * p / r])
    }

    /// 1D spherical inertial: no resolved angular velocity -> zero.
    fn momentum_source_inertial(
        &self,
        _x: Tensor<S, 1>,
        _mom: Tensor<S, 1>,
        _vel: Tensor<S, 1>,
    ) -> Tensor<S, 1> {
        Tensor::zeros()
    }
}

impl<S: Scalar> Metric<S, 2> for Spherical {
    fn geometry(&self) -> Geometry {
        Geometry::Spherical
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
        let (r, theta) = (x[0], x[1]);
        Tensor::new([r * theta.cos(), r * theta.sin()])
    }

    fn from_cartesian(&self, x: Tensor<S, 2>) -> Tensor<S, 2> {
        let (cx, cy) = (x[0], x[1]);
        let r = (cx * cx + cy * cy).sqrt();
        let theta = cy.atan2(cx);
        Tensor::new([r, theta])
    }

    fn vector_to_cartesian(&self, x: Tensor<S, 2>, v: Physical<S, 2>) -> Embedded<S, 2> {
        let theta = x[1];
        let ct = theta.cos();
        let st = theta.sin();
        // physical (orthonormal) components: v_r in hat{r}, v_theta in hat{theta}, rotated to lab.
        Embedded::new(Tensor::new([v[0] * ct - v[1] * st, v[0] * st + v[1] * ct]))
    }

    fn vector_from_cartesian(&self, x: Tensor<S, 2>, v: Embedded<S, 2>) -> Physical<S, 2> {
        let theta = x[1];
        let ct = theta.cos();
        let st = theta.sin();
        Physical::new(Tensor::new([v[0] * ct + v[1] * st, -v[0] * st + v[1] * ct]))
    }

    fn volume_factor(&self, x: Tensor<S, 2>) -> S {
        let r = x[0];
        let theta = x[1];
        r * r * theta.sin().abs()
    }

    /// 2D spherical (r, theta): resolved theta + suppressed phi.
    /// S_r = (rho*V_t^2 + 2p) / r
    /// S_t = (p*cot(theta) - rho*V_r*V_t) / r
    fn momentum_source(&self, x: Tensor<S, 2>, rho: S, vel: Tensor<S, 2>, p: S) -> Tensor<S, 2> {
        let r = x[0];
        let theta = x[1];
        let vr = vel[0];
        let vt = vel[1];
        let two = S::ONE + S::ONE;
        let cot = theta.cos() / theta.sin();
        Tensor::new([(rho * vt * vt + two * p) / r, (p * cot - rho * vr * vt) / r])
    }

    /// 2D spherical inertial: centrifugal + coriolis, no pressure. regime-agnostic via the
    /// conserved momentum density `mom`: S = -Gamma(mom, v).
    fn momentum_source_inertial(
        &self,
        x: Tensor<S, 2>,
        mom: Tensor<S, 2>,
        vel: Tensor<S, 2>,
    ) -> Tensor<S, 2> {
        let r = x[0];
        let mr = mom[0];
        let mt = mom[1];
        let vt = vel[1];
        Tensor::new([mt * vt / r, S::ZERO - mr * vt / r])
    }
}

impl<S: Scalar> Metric<S, 3> for Spherical {
    fn geometry(&self) -> Geometry {
        Geometry::Spherical
    }
    fn spatial_metric(&self, x: Tensor<S, 3>) -> Matrix<S, 3> {
        let r = x[0];
        let st = x[1].sin();
        Matrix::diag(Tensor::new([S::ONE, r * r, r * r * st * st]))
    }

    fn spatial_metric_inv(&self, x: Tensor<S, 3>) -> Matrix<S, 3> {
        let r = x[0];
        let st = x[1].sin();
        let r2 = r * r;
        Matrix::diag(Tensor::new([S::ONE, S::ONE / r2, S::ONE / (r2 * st * st)]))
    }

    fn sqrt_det_gamma(&self, x: Tensor<S, 3>) -> S {
        let r = x[0];
        let st = x[1].sin();
        r * r * st.abs()
    }
    // full-rank spherical chart: the proper measure is sqrt_det_gamma.
    fn volume_factor(&self, x: Tensor<S, 3>) -> S {
        self.sqrt_det_gamma(x)
    }

    fn scale_factors(&self, x: Tensor<S, 3>) -> Tensor<S, 3> {
        let r = x[0];
        let st = x[1].sin();
        Tensor::new([S::ONE, r, r * st.abs()])
    }

    fn to_cartesian(&self, x: Tensor<S, 3>) -> Tensor<S, 3> {
        let (r, theta, phi) = (x[0], x[1], x[2]);
        let st = theta.sin();
        Tensor::new([r * st * phi.cos(), r * st * phi.sin(), r * theta.cos()])
    }

    fn from_cartesian(&self, x: Tensor<S, 3>) -> Tensor<S, 3> {
        let (cx, cy, cz) = (x[0], x[1], x[2]);
        let r = (cx * cx + cy * cy + cz * cz).sqrt();
        let theta = (cz / r).acos();
        let phi = cy.atan2(cx);
        Tensor::new([r, theta, phi])
    }

    fn vector_to_cartesian(&self, x: Tensor<S, 3>, v: Physical<S, 3>) -> Embedded<S, 3> {
        let (theta, phi) = (x[1], x[2]);
        let st = theta.sin();
        let ct = theta.cos();
        let sp = phi.sin();
        let cp = phi.cos();
        Embedded::new(Tensor::new([
            v[0] * st * cp + v[1] * ct * cp - v[2] * sp,
            v[0] * st * sp + v[1] * ct * sp + v[2] * cp,
            v[0] * ct - v[1] * st,
        ]))
    }

    fn vector_from_cartesian(&self, x: Tensor<S, 3>, v: Embedded<S, 3>) -> Physical<S, 3> {
        let (theta, phi) = (x[1], x[2]);
        let st = theta.sin();
        let ct = theta.cos();
        let sp = phi.sin();
        let cp = phi.cos();
        Physical::new(Tensor::new([
            v[0] * st * cp + v[1] * st * sp + v[2] * ct,
            v[0] * ct * cp + v[1] * ct * sp - v[2] * st,
            -v[0] * sp + v[1] * cp,
        ]))
    }

    /// 3D spherical (r, theta, phi): full geometric source.
    /// S_r = (rho*(V_t^2 + V_p^2) + 2p) / r
    /// S_t = ((rho*V_p^2 + p)*cot(theta) - rho*V_r*V_t) / r
    /// S_p = -rho*V_p*(V_r + V_t*cot(theta)) / r
    fn momentum_source(&self, x: Tensor<S, 3>, rho: S, vel: Tensor<S, 3>, p: S) -> Tensor<S, 3> {
        let r = x[0];
        let theta = x[1];
        let vr = vel[0];
        let vt = vel[1];
        let vp = vel[2];
        let two = S::ONE + S::ONE;
        let cot = theta.cos() / theta.sin();
        Tensor::new([
            (rho * (vt * vt + vp * vp) + two * p) / r,
            ((rho * vp * vp + p) * cot - rho * vr * vt) / r,
            -rho * vp * (vr + vt * cot) / r,
        ])
    }

    /// 3D spherical inertial: centrifugal + coriolis, no pressure. regime-agnostic via the
    /// conserved momentum density `mom`: S = -Gamma(mom, v).
    fn momentum_source_inertial(
        &self,
        x: Tensor<S, 3>,
        mom: Tensor<S, 3>,
        vel: Tensor<S, 3>,
    ) -> Tensor<S, 3> {
        let r = x[0];
        let theta = x[1];
        let mr = mom[0];
        let mt = mom[1];
        let mp = mom[2];
        let vr = vel[0];
        let vt = vel[1];
        let vp = vel[2];
        let cot = theta.cos() / theta.sin();
        Tensor::new([
            (mt * vt + mp * vp) / r,
            (mp * vp * cot - mr * vt) / r,
            S::ZERO - mp * (vr + vt * cot) / r,
        ])
    }
}

impl<S: Scalar> DiagonalMetric<S, 1> for Spherical {}

impl<S: Scalar> DiagonalMetric<S, 2> for Spherical {}

impl<S: Scalar> DiagonalMetric<S, 3> for Spherical {}
