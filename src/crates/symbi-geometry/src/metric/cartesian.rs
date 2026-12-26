// =============================================================================
// cartesian.rs
//
// evaluate the flat Cartesian metric and its coordinate maps.
//
// usage:
//   let metric = Cartesian;
// =============================================================================

use super::{DiagonalMetric, Metric};
use symbi_algebra::{Matrix, Tensor};
use symbi_carrier::Scalar;

// ============================================================
// cartesian metric: \gamma_{ij} = \delta_{ij}
// ============================================================

/// flat cartesian metric in D dimensions.
/// \gamma_{ij} = I, h_i = 1, \sqrt{\gamma} = 1.
#[derive(Debug, Clone, Copy)]
pub struct Cartesian;

impl<S: Scalar> Metric<S, 1> for Cartesian {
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
        self.sqrt_det_gamma(x)
    }
}

impl<S: Scalar> Metric<S, 2> for Cartesian {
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
        x
    }
    fn from_cartesian(&self, x: Tensor<S, 2>) -> Tensor<S, 2> {
        x
    }
    fn volume_factor(&self, x: Tensor<S, 2>) -> S {
        self.sqrt_det_gamma(x)
    }
}

impl<S: Scalar> Metric<S, 3> for Cartesian {
    fn spatial_metric(&self, _x: Tensor<S, 3>) -> Matrix<S, 3> {
        Matrix::identity()
    }

    fn spatial_metric_inv(&self, _x: Tensor<S, 3>) -> Matrix<S, 3> {
        Matrix::identity()
    }

    fn sqrt_det_gamma(&self, _x: Tensor<S, 3>) -> S {
        S::ONE
    }

    fn scale_factors(&self, _x: Tensor<S, 3>) -> Tensor<S, 3> {
        Tensor::new([S::ONE, S::ONE, S::ONE])
    }

    fn to_cartesian(&self, x: Tensor<S, 3>) -> Tensor<S, 3> {
        x
    }
    fn from_cartesian(&self, x: Tensor<S, 3>) -> Tensor<S, 3> {
        x
    }
    fn volume_factor(&self, x: Tensor<S, 3>) -> S {
        self.sqrt_det_gamma(x)
    }
}

// ============================================================
// diagonality proofs: all realized geometries are diagonal (flat + orthogonal-curvilinear),
// so they carry the `DiagonalMetric` marker and may use scale factors / orthonormal frame.
// a future non-diagonal metric (Kerr, ...) impls `Metric` but is intentionally absent here.
// ============================================================
impl<S: Scalar> DiagonalMetric<S, 1> for Cartesian {}

impl<S: Scalar> DiagonalMetric<S, 2> for Cartesian {}

impl<S: Scalar> DiagonalMetric<S, 3> for Cartesian {}
