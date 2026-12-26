// =============================================================================
// cartesian_ks.rs
//
// evaluate Cartesian Kerr-Schild geometry on the equatorial plane and in three
// dimensions.
//
// usage:
//   let metric = KerrKSCartesian { mass, spin };
// =============================================================================

use super::{Geometry, Metric, Spacetime};
use symbi_algebra::{Matrix, Tensor};
use symbi_carrier::Scalar;

// ============================================================
// schwarzschild in cartesian kerr-schild coordinates: x = (x, y, z)
//   the same physical vacuum as `Schwarzschild` / `SchwarzschildKS`, in the cartesian kerr-schild
//   chart — horizon-penetrating and pole-free (the natural chart for binary black holes and
//   octree AMR). H = M / r, r = sqrt(x^2 + y^2 + z^2), l_i = x_i / r (the unit kerr-schild covector):
//     gamma_ij   = delta_ij + 2H l_i l_j = delta_ij + 2M x_i x_j / r^3   (non-diagonal: the KS null structure)
//     alpha      = 1 / sqrt(1 + 2H)                                     (1/sqrt(2) at r = 2M; strictly positive)
//     beta^i     = (2H / (1 + 2H)) l^i = 2M x_i / (r^2 (r + 2M))        (ingoing, along the radial direction)
//     gamma^{ij} = delta_ij - (2H / (1 + 2H)) l_i l_j                   (sherman-morrison; l a unit vector)
//     sqrt(gamma) = sqrt(1 + 2H);  alpha sqrt(gamma) = 1   (the det-g-flat identity, cartesian instance)
//   non-diagonal even at zero spin, so it impls `Metric` alone and the covariant/tetrad storage applies.
//   r = |x| is rotation-generic — the formulas treat the cartesian axes symmetrically, radial and
//   angular roles alike, so
//   the D = 2 impl is the z = 0 equatorial slice (exact for equatorially-symmetric flows) and D = 3 the
//   full chart. reduces to flat cartesian at M = 0.
// ============================================================

/// schwarzschild in cartesian kerr-schild coordinates — horizon-penetrating and pole-free. same
/// geometric `mass` M and `schwarzschild_mass` kernel scalar as [`super::SchwarzschildKS`],
/// differing only in the coordinate chart: a non-diagonal `gamma_ij = delta_ij + 2M x_i x_j / r^3` and a
/// shift `beta^i` spread along all cartesian axes. impls `Metric` alone.
#[derive(Debug, Clone, Copy)]
pub struct SchwarzschildKSCartesian<S> {
    /// the geometric mass M (units G = c = 1); the horizon is at r = 2M. carrier-generic over `S`
    /// (an `f64` host value or a `cx.scalar(..)` leaf in the trace), exactly like [`super::SchwarzschildKS::mass`].
    pub mass: S,
}

impl<S: Scalar> SchwarzschildKSCartesian<S> {
    /// (r, 2H, |l|^2) at a cartesian position: r = sqrt(sum x_i^2) the euclidean/kerr-schild
    /// radius, 2H = 2M/r, and the squared norm of the null covector l^i = x^i / r. the number of
    /// gridded axes D is the slice (D = 2 -> the z = 0 equatorial plane).
    ///
    /// the radius is clamped to r >= M/2: the chart's coordinate singularity at r = 0 sits on
    /// the grid when the domain contains the origin, and the metric (h = 1 + 2M/r) and its
    /// derivatives (christoffels ~ M/r^2) diverge there. the clamp bounds every metric quantity
    /// while `max(r, M/2)` is the bit-exact identity for r > M/2 — deep inside the horizon
    /// r_+ = 2M and below any excision surface.
    ///
    /// the clamp leaves l^i = x^i / r_clamped, so |l| = |x| / r_clamped falls below 1 inside it
    /// and the kerr-schild null condition relaxes to |l| < 1 there. every closed form below
    /// therefore contracts with the measured |l|^2 — the rank-1 determinant
    /// det(delta + 2H l l^T) = 1 + 2H |l|^2 and its sherman-morrison inverse — so the clamped
    /// region stays a consistent positive-definite metric whose determinant agrees with the
    /// matrix it came from. assuming |l| = 1 there makes sqrt(det gamma) disagree with
    /// the metric by ~18% at r = 0.45 M, breaks the four-volume identity
    /// alpha sqrt(det gamma) = 1, and turns the pressure block of the connection source,
    /// (1/2) p g^{ab} d_i g_ab = p d_i ln sqrt(-g), from identically zero into a spurious force.
    /// outside the clamp |l|^2 is exactly 1 (r / r is exactly 1 in IEEE arithmetic), so every
    /// form reduces bit-for-bit to the unit-l one.
    #[inline]
    fn radius_two_h<const D: usize>(&self, x: Tensor<S, D>) -> (S, S, S) {
        let mut r2 = S::ZERO;
        for ii in 0..D {
            r2 = r2 + x[ii] * x[ii];
        }
        let r_g = S::HALF * self.mass;
        let r_true = r2.sqrt();
        let r = r_true.max(r_g);
        // |l|^2 = |x|^2 / r_clamped^2, formed from the unrooted r2 so it stays differentiable at
        // the origin: d(sqrt(r2))/dx is infinite there, and squaring that back gives a NaN tangent
        // where the true value is zero. outside the clamp |l|^2 is exactly 1 by construction, which
        // keeps every form below bit-identical to the unit-l one wherever the null condition holds.
        let ll2 = S::select(r_true.cmp_ge(r_g), S::ONE, r2 / (r * r));
        (r, S::TWO * self.mass / r, ll2)
    }
}

macro_rules! impl_schwarzschild_ks_cartesian {
    ($d:literal) => {
        impl<S: Scalar> Metric<S, $d> for SchwarzschildKSCartesian<S> {
            fn geometry(&self) -> Geometry {
                Geometry::Cartesian
            }
            fn spacetime(&self) -> Spacetime {
                Spacetime::SchwarzschildKS
            }
            fn spacetime_scalars(&self) -> Vec<(&'static str, S)> {
                vec![("schwarzschild_mass", self.mass)]
            }

            fn lapse(&self, x: Tensor<S, $d>) -> S {
                let (_r, two_h, ll2) = self.radius_two_h(x);
                S::ONE / (S::ONE + two_h * ll2).sqrt()
            }
            // alpha^2 = 1/(1 + 2H |l|^2) in exact closed form (no sqrt round-trip; the GR CFL
            // depends on it). |l| = 1 outside the radius clamp, where this is 1/(1 + 2M/r).
            fn lapse_sq(&self, x: Tensor<S, $d>) -> S {
                let (_r, two_h, ll2) = self.radius_two_h(x);
                S::ONE / (S::ONE + two_h * ll2)
            }
            // beta^i = gamma^{ij} (2H l_j) = (2H / (1 + 2H |l|^2)) l^i, l^i = x_i / r.
            fn shift(&self, x: Tensor<S, $d>) -> Tensor<S, $d> {
                let (r, two_h, ll2) = self.radius_two_h(x);
                let s = (two_h / (S::ONE + two_h * ll2)) / r;
                Tensor::new(std::array::from_fn(|ii| s * x[ii]))
            }

            // gamma_ij = delta_ij + 2H l_i l_j = delta_ij + (2H / r^2) x_i x_j.
            fn spatial_metric(&self, x: Tensor<S, $d>) -> Matrix<S, $d> {
                let (r, two_h, _ll2) = self.radius_two_h(x);
                let coef = two_h / (r * r);
                Matrix::from_fn(|ii, jj| {
                    let kron = if ii == jj { S::ONE } else { S::ZERO };
                    kron + coef * x[ii] * x[jj]
                })
            }
            // gamma^{ij} = delta_ij - (2H / (1 + 2H |l|^2)) l^i l^j (sherman-morrison on the
            // rank-1 update; the actual |l|^2, so the inverse stays the true inverse of the
            // matrix above inside the radius clamp where |l| < 1).
            fn spatial_metric_inv(&self, x: Tensor<S, $d>) -> Matrix<S, $d> {
                let (r, two_h, ll2) = self.radius_two_h(x);
                let coef = (two_h / (S::ONE + two_h * ll2)) / (r * r);
                Matrix::from_fn(|ii, jj| {
                    let kron = if ii == jj { S::ONE } else { S::ZERO };
                    kron - coef * x[ii] * x[jj]
                })
            }
            // det(delta + 2H l l^T) = 1 + 2H |l|^2 exactly (rank-1 determinant lemma).
            fn sqrt_det_gamma(&self, x: Tensor<S, $d>) -> S {
                let (_r, two_h, ll2) = self.radius_two_h(x);
                (S::ONE + two_h * ll2).sqrt()
            }
            // full-rank cartesian chart (D == physical dim): the proper measure is sqrt_det_gamma.
            fn volume_factor(&self, x: Tensor<S, $d>) -> S {
                self.sqrt_det_gamma(x)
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

impl_schwarzschild_ks_cartesian!(2);

impl_schwarzschild_ks_cartesian!(3);

/// kerr in cartesian (ingoing) kerr-schild coordinates, spin about z — horizon-penetrating and
/// pole-free, its one ring being the physical kerr ring singularity. the metric is the rank-1
/// kerr-schild update `gamma_ij = delta_ij + 2H l_i l_j` with
///   r^2 = (R^2 - a^2)/2 + sqrt(((R^2 - a^2)/2)^2 + a^2 z^2),   R^2 = x^2 + y^2 + z^2,
///   2H  = 2 M r^3 / (r^4 + a^2 z^2),
///   l   = ((r x + a y)/(r^2 + a^2), (r y - a x)/(r^2 + a^2), z/r),
/// where the kerr-schild radius r solves the oblate-spheroidal quartic and |l| = 1 wherever
/// it does. every closed form below uses the measured |l|^2 (exact rank-1 determinant and
/// sherman-morrison inverse), so the clamped region stays a consistent positive-definite
/// metric and the forms are bit-identical to the unit-l ones where the quartic holds.
/// a = 0 reduces exactly to [`SchwarzschildKSCartesian`]. impls `Metric` alone.
#[derive(Debug, Clone, Copy)]
pub struct KerrKSCartesian<S> {
    /// the geometric mass M (G = c = 1); the outer horizon is at r_+ = M + sqrt(M^2 - a^2).
    pub mass: S,
    /// the specific angular momentum a = J/M, |a| < M (units of M), spin about +z.
    pub spin: S,
}

impl<S: Scalar> KerrKSCartesian<S> {
    /// (2H, l padded to 3, |l|^2) at a cartesian position (missing axes read z = 0: the
    /// D = 2 instance is the equatorial slice, where l_z = 0 exactly). the kerr-schild
    /// radius is clamped to r >= M/2, the same frozen-core treatment as the a = 0 chart:
    /// the ring singularity (r -> 0) sits strictly inside the horizon r_+ >= M, so no cell
    /// whose state matters ever reads a clamped value.
    #[inline]
    fn ks_quantities<const D: usize>(&self, x: Tensor<S, D>) -> (S, [S; 3], S) {
        let half = S::HALF;
        let p: [S; 3] = std::array::from_fn(|ii| if ii < D { x[ii] } else { S::ZERO });
        let a = self.spin;
        let r2_flat = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
        let d = half * (r2_flat - a * a);
        let az = a * p[2];
        let r2 = d + (d * d + az * az).sqrt();
        let r = r2.sqrt().max(half * self.mass);
        let rr = r * r;
        let two_h = (S::TWO * self.mass * rr * r) / (rr * rr + az * az);
        let denom = S::ONE / (rr + a * a);
        let l = [
            (r * p[0] + a * p[1]) * denom,
            (r * p[1] - a * p[0]) * denom,
            p[2] / r,
        ];
        let ll2 = l[0] * l[0] + l[1] * l[1] + l[2] * l[2];
        (two_h, l, ll2)
    }
}

macro_rules! impl_kerr_ks_cartesian {
    ($d:literal) => {
        impl<S: Scalar> Metric<S, $d> for KerrKSCartesian<S> {
            fn geometry(&self) -> Geometry {
                Geometry::Cartesian
            }
            fn spacetime(&self) -> Spacetime {
                Spacetime::KerrKS
            }
            fn spacetime_scalars(&self) -> Vec<(&'static str, S)> {
                vec![("schwarzschild_mass", self.mass), ("kerr_spin", self.spin)]
            }

            // alpha = 1/sqrt(1 + 2H |l|^2).
            fn lapse(&self, x: Tensor<S, $d>) -> S {
                self.lapse_sq(x).sqrt()
            }
            fn lapse_sq(&self, x: Tensor<S, $d>) -> S {
                let (two_h, _l, ll2) = self.ks_quantities(x);
                S::ONE / (S::ONE + two_h * ll2)
            }
            // beta^i = gamma^{ij} (2H l_j) = (2H / (1 + 2H |l|^2)) l_i.
            fn shift(&self, x: Tensor<S, $d>) -> Tensor<S, $d> {
                let (two_h, l, ll2) = self.ks_quantities(x);
                let s = two_h / (S::ONE + two_h * ll2);
                Tensor::new(std::array::from_fn(|ii| s * l[ii]))
            }

            fn spatial_metric(&self, x: Tensor<S, $d>) -> Matrix<S, $d> {
                let (two_h, l, _ll2) = self.ks_quantities(x);
                Matrix::from_fn(|ii, jj| {
                    let kron = if ii == jj { S::ONE } else { S::ZERO };
                    kron + two_h * l[ii] * l[jj]
                })
            }
            // sherman-morrison for the rank-1 update: gamma^{ij} = delta - (2H/(1 + 2H |l|^2)) l^i l^j.
            fn spatial_metric_inv(&self, x: Tensor<S, $d>) -> Matrix<S, $d> {
                let (two_h, l, ll2) = self.ks_quantities(x);
                let coef = two_h / (S::ONE + two_h * ll2);
                Matrix::from_fn(|ii, jj| {
                    let kron = if ii == jj { S::ONE } else { S::ZERO };
                    kron - coef * l[ii] * l[jj]
                })
            }
            // det(delta + 2H l l^T) = 1 + 2H |l|^2 exactly (rank-1 determinant lemma).
            fn sqrt_det_gamma(&self, x: Tensor<S, $d>) -> S {
                let (two_h, _l, ll2) = self.ks_quantities(x);
                (S::ONE + two_h * ll2).sqrt()
            }
            fn volume_factor(&self, x: Tensor<S, $d>) -> S {
                self.sqrt_det_gamma(x)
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

impl_kerr_ks_cartesian!(2);

impl_kerr_ks_cartesian!(3);

// D = 1 is degenerate (a line carries no radial structure in cartesian GR); fail-loud so
// generic kernel bounds `Metric<S, 1>` resolve, while every bake stays at D = 2, 3.
impl<S: Scalar> Metric<S, 1> for KerrKSCartesian<S> {
    fn geometry(&self) -> Geometry {
        Geometry::Cartesian
    }
    fn spacetime(&self) -> Spacetime {
        Spacetime::KerrKS
    }
    fn spacetime_scalars(&self) -> Vec<(&'static str, S)> {
        vec![("schwarzschild_mass", self.mass), ("kerr_spin", self.spin)]
    }
    fn spatial_metric(&self, _x: Tensor<S, 1>) -> Matrix<S, 1> {
        unreachable!("cartesian kerr is 2d/3d only")
    }
    fn spatial_metric_inv(&self, _x: Tensor<S, 1>) -> Matrix<S, 1> {
        unreachable!("cartesian kerr is 2d/3d only")
    }
    fn sqrt_det_gamma(&self, _x: Tensor<S, 1>) -> S {
        unreachable!("cartesian kerr is 2d/3d only")
    }
    fn volume_factor(&self, _x: Tensor<S, 1>) -> S {
        unreachable!("cartesian kerr is 2d/3d only")
    }
    fn to_cartesian(&self, x: Tensor<S, 1>) -> Tensor<S, 1> {
        x
    }
    fn from_cartesian(&self, x: Tensor<S, 1>) -> Tensor<S, 1> {
        x
    }
}

// D = 1 is degenerate (a line carries no radial structure in cartesian GR); provided fail-loud so
// generic kernel bounds `Metric<S, 1>` resolve, while the cartesian GR bakes stay at D = 2, 3.
// mirrors the KerrKS D = 1 stub.
impl<S: Scalar> Metric<S, 1> for SchwarzschildKSCartesian<S> {
    fn geometry(&self) -> Geometry {
        Geometry::Cartesian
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
            "cartesian kerr-schild is degenerate in 1D: it needs at least the (x, y) plane (D >= 2)"
        )
    }
    fn spatial_metric_inv(&self, _x: Tensor<S, 1>) -> Matrix<S, 1> {
        unreachable!(
            "cartesian kerr-schild is degenerate in 1D: it needs at least the (x, y) plane (D >= 2)"
        )
    }
    fn sqrt_det_gamma(&self, _x: Tensor<S, 1>) -> S {
        unreachable!(
            "cartesian kerr-schild is degenerate in 1D: it needs at least the (x, y) plane (D >= 2)"
        )
    }
    fn volume_factor(&self, _x: Tensor<S, 1>) -> S {
        unreachable!(
            "cartesian kerr-schild is degenerate in 1D: it needs at least the (x, y) plane (D >= 2)"
        )
    }
}
