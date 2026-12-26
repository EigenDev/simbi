// =============================================================================
// spherical_ks.rs
//
// evaluate the spherical Kerr-Schild metric for Schwarzschild and Kerr black holes.
//
// usage:
//   let metric = KerrKS { mass, spin };
// =============================================================================

use super::{DiagonalMetric, Geometry, Metric, Spacetime};
use symbi_algebra::{Embedded, Matrix, Physical, Tensor};
use symbi_carrier::Scalar;

// ============================================================
// schwarzschild metric (standard / schwarzschild coords): x = (r, theta, phi)
//   the static spherically-symmetric vacuum. f(r) = 1 - 2M/r.
//   lapse  alpha    = sqrt(f),  shift beta = 0
//   gamma_{ij}      = diag(1/f, r^2, r^2 sin^2 theta)   (diagonal -> DiagonalMetric)
//   sqrt(gamma)     = r^2 sin(theta) / sqrt(f)
//   sqrt(-g)        = alpha sqrt(gamma) = r^2 sin(theta)   (the flat spherical area)
//
//   the spatial coordinate geometry is spherical (geometry() = Spherical); the curvature lives in
//   the radial stretch 1/f and the lapse. this coordinate gamma feeds densitization / lower-raise /
//   the christoffel gravity source; the hydro's physical-frame metric stays
//   identity in the orthonormal convention (the lapse enters the kernel via `gv_lapse_weight`).
//
//   reduced dims mirror Spherical: 1D (r) radial, 2D (r, theta). valid outside the horizon r > 2M
//   (f > 0); r <= 2M makes sqrt(f) imaginary — the coordinate singularity, physical.
//
//   the momentum source (geodesic gravity) is the connection of the full 4-metric; left at
//   the trait default (zero) here, so this impl supplies the metric geometry + lapse.
// ============================================================

// ============================================================
// schwarzschild in ingoing kerr-schild (eddington-finkelstein) coords: x = (r, theta, phi)
//   the same physical vacuum as `Schwarzschild`, in a horizon-penetrating chart. ingoing ef line
//   element (h(r) = 1 + 2M/r):
//     ds^2 = -(1 - 2M/r) dt^2 + (4M/r) dt dr + h dr^2 + r^2 dOmega^2
//   3+1 decomposition:
//     lapse  alpha  = 1/sqrt(h)                       (1/sqrt(2) at the horizon; strictly positive)
//     shift  beta^r = (2M/r)/h = 2M/(r + 2M)          (radial, ingoing; 1/2 at the horizon)
//     gamma_{ij}    = diag(h, r^2, r^2 sin^2 theta)   (diagonal -> DiagonalMetric)
//     sqrt(gamma)   = r^2 sin(theta) sqrt(h)
//     sqrt(-g)      = alpha sqrt(gamma) = r^2 sin(theta)   (flat spherical volume)
//   every factor is finite and smooth at and inside r = 2M — the whole point: the inner boundary can
//   sit below the horizon where the transport velocity tilde v^r = v^r - beta^r/alpha is negative for
//   every subluminal fluid, so the excised interior is causal. the spatial geometry is spherical
//   (geometry() = Spherical); the curvature lives in gamma_rr = h and the lapse/shift.
// ============================================================

/// schwarzschild in ingoing kerr-schild coordinates — horizon-penetrating (regular across r = 2M).
/// the kernel reads geometric mass M from `schwarzschild_mass`.
/// only in the coordinate chart: nonzero radial shift beta^r and gamma_{rr} = 1 + 2M/r. a diagonal
/// spatial metric, so the orthonormal frame + flat-SR c2p survive here, where spinning Kerr calls
/// for the covariant storage.
#[derive(Debug, Clone, Copy)]
pub struct SchwarzschildKS<S> {
    /// the geometric mass M (units G = c = 1); the horizon is at r = 2M. carrier-generic over `S`
    /// (an `f64` host value or a `cx.scalar(..)` leaf in the trace).
    pub mass: S,
}

impl<S: Scalar> SchwarzschildKS<S> {
    /// h(r) = 1 + 2M/r — the radial metric coefficient gamma_{rr} and the inverse lapse-square
    /// (alpha^2 = 1/h). strictly positive for every r > 0, so the chart stays regular at the horizon.
    #[inline]
    fn h(&self, r: S) -> S {
        S::ONE + S::TWO * self.mass / r
    }

    /// the radial shift beta^r = (2M/r)/h = 2M/(r + 2M) — ingoing, finite everywhere r > 0.
    #[inline]
    fn beta_r(&self, r: S) -> S {
        let two_m = S::TWO * self.mass;
        two_m / (r + two_m)
    }
}

impl<S: Scalar> Metric<S, 1> for SchwarzschildKS<S> {
    fn geometry(&self) -> Geometry {
        Geometry::Spherical
    }
    fn spacetime(&self) -> Spacetime {
        Spacetime::SchwarzschildKS
    }
    fn spacetime_scalars(&self) -> Vec<(&'static str, S)> {
        vec![("schwarzschild_mass", self.mass)]
    }

    fn lapse(&self, x: Tensor<S, 1>) -> S {
        S::ONE / self.h(x[0]).sqrt()
    }
    fn lapse_sq(&self, x: Tensor<S, 1>) -> S {
        S::ONE / self.h(x[0])
    } // alpha^2 = 1/(1 + 2M/r)
    fn shift(&self, x: Tensor<S, 1>) -> Tensor<S, 1> {
        Tensor::new([self.beta_r(x[0])])
    }

    fn spatial_metric(&self, x: Tensor<S, 1>) -> Matrix<S, 1> {
        Matrix::diag(Tensor::new([self.h(x[0])]))
    }
    fn spatial_metric_inv(&self, x: Tensor<S, 1>) -> Matrix<S, 1> {
        Matrix::diag(Tensor::new([S::ONE / self.h(x[0])]))
    }
    fn sqrt_det_gamma(&self, x: Tensor<S, 1>) -> S {
        self.h(x[0]).sqrt()
    }
    fn scale_factors(&self, x: Tensor<S, 1>) -> Tensor<S, 1> {
        Tensor::new([self.h(x[0]).sqrt()])
    }

    fn to_cartesian(&self, x: Tensor<S, 1>) -> Tensor<S, 1> {
        x
    }
    fn from_cartesian(&self, x: Tensor<S, 1>) -> Tensor<S, 1> {
        x
    }

    /// the proper volume element incl. the 2 suppressed angular directions: r^2 sqrt(h).
    fn volume_factor(&self, x: Tensor<S, 1>) -> S {
        let r = x[0];
        r * r * self.h(r).sqrt()
    }
}

impl<S: Scalar> Metric<S, 2> for SchwarzschildKS<S> {
    fn geometry(&self) -> Geometry {
        Geometry::Spherical
    }
    fn spacetime(&self) -> Spacetime {
        Spacetime::SchwarzschildKS
    }
    fn spacetime_scalars(&self) -> Vec<(&'static str, S)> {
        vec![("schwarzschild_mass", self.mass)]
    }

    fn lapse(&self, x: Tensor<S, 2>) -> S {
        S::ONE / self.h(x[0]).sqrt()
    }
    fn lapse_sq(&self, x: Tensor<S, 2>) -> S {
        S::ONE / self.h(x[0])
    } // alpha^2 = 1/(1 + 2M/r)
    fn shift(&self, x: Tensor<S, 2>) -> Tensor<S, 2> {
        Tensor::new([self.beta_r(x[0]), S::ZERO])
    }

    fn spatial_metric(&self, x: Tensor<S, 2>) -> Matrix<S, 2> {
        let r = x[0];
        Matrix::diag(Tensor::new([self.h(r), r * r]))
    }
    fn spatial_metric_inv(&self, x: Tensor<S, 2>) -> Matrix<S, 2> {
        let r = x[0];
        Matrix::diag(Tensor::new([S::ONE / self.h(r), S::ONE / (r * r)]))
    }
    fn sqrt_det_gamma(&self, x: Tensor<S, 2>) -> S {
        let r = x[0];
        r * self.h(r).sqrt() // sqrt(h * r^2)
    }
    fn scale_factors(&self, x: Tensor<S, 2>) -> Tensor<S, 2> {
        let r = x[0];
        Tensor::new([self.h(r).sqrt(), r])
    }

    fn to_cartesian(&self, x: Tensor<S, 2>) -> Tensor<S, 2> {
        let (r, theta) = (x[0], x[1]);
        Tensor::new([r * theta.cos(), r * theta.sin()])
    }
    fn from_cartesian(&self, x: Tensor<S, 2>) -> Tensor<S, 2> {
        let (cx, cy) = (x[0], x[1]);
        let r = (cx * cx + cy * cy).sqrt();
        Tensor::new([r, cy.atan2(cx)])
    }
    fn vector_to_cartesian(&self, x: Tensor<S, 2>, v: Physical<S, 2>) -> Embedded<S, 2> {
        let theta = x[1];
        let (ct, st) = (theta.cos(), theta.sin());
        Embedded::new(Tensor::new([v[0] * ct - v[1] * st, v[0] * st + v[1] * ct]))
    }
    fn vector_from_cartesian(&self, x: Tensor<S, 2>, v: Embedded<S, 2>) -> Physical<S, 2> {
        let theta = x[1];
        let (ct, st) = (theta.cos(), theta.sin());
        Physical::new(Tensor::new([v[0] * ct + v[1] * st, -v[0] * st + v[1] * ct]))
    }

    /// proper volume incl. the suppressed phi direction: r^2 sin(theta) sqrt(h).
    fn volume_factor(&self, x: Tensor<S, 2>) -> S {
        let r = x[0];
        r * r * x[1].sin().abs() * self.h(r).sqrt()
    }
}

impl<S: Scalar> Metric<S, 3> for SchwarzschildKS<S> {
    fn geometry(&self) -> Geometry {
        Geometry::Spherical
    }
    fn spacetime(&self) -> Spacetime {
        Spacetime::SchwarzschildKS
    }
    fn spacetime_scalars(&self) -> Vec<(&'static str, S)> {
        vec![("schwarzschild_mass", self.mass)]
    }

    fn lapse(&self, x: Tensor<S, 3>) -> S {
        S::ONE / self.h(x[0]).sqrt()
    }
    fn lapse_sq(&self, x: Tensor<S, 3>) -> S {
        S::ONE / self.h(x[0])
    } // alpha^2 = 1/(1 + 2M/r)
    fn shift(&self, x: Tensor<S, 3>) -> Tensor<S, 3> {
        Tensor::new([self.beta_r(x[0]), S::ZERO, S::ZERO])
    }

    fn spatial_metric(&self, x: Tensor<S, 3>) -> Matrix<S, 3> {
        let r = x[0];
        let st = x[1].sin();
        Matrix::diag(Tensor::new([self.h(r), r * r, r * r * st * st]))
    }
    fn spatial_metric_inv(&self, x: Tensor<S, 3>) -> Matrix<S, 3> {
        let r = x[0];
        let st = x[1].sin();
        let r2 = r * r;
        Matrix::diag(Tensor::new([
            S::ONE / self.h(r),
            S::ONE / r2,
            S::ONE / (r2 * st * st),
        ]))
    }
    fn sqrt_det_gamma(&self, x: Tensor<S, 3>) -> S {
        let r = x[0];
        r * r * x[1].sin().abs() * self.h(r).sqrt() // sqrt(h * r^2 * r^2 sin^2)
    }
    // full-rank spherical chart: the proper measure is sqrt_det_gamma.
    fn volume_factor(&self, x: Tensor<S, 3>) -> S {
        self.sqrt_det_gamma(x)
    }
    fn scale_factors(&self, x: Tensor<S, 3>) -> Tensor<S, 3> {
        let r = x[0];
        let st = x[1].sin();
        Tensor::new([self.h(r).sqrt(), r, r * st.abs()])
    }

    fn to_cartesian(&self, x: Tensor<S, 3>) -> Tensor<S, 3> {
        let (r, theta, phi) = (x[0], x[1], x[2]);
        let st = theta.sin();
        Tensor::new([r * st * phi.cos(), r * st * phi.sin(), r * theta.cos()])
    }
    fn from_cartesian(&self, x: Tensor<S, 3>) -> Tensor<S, 3> {
        let (cx, cy, cz) = (x[0], x[1], x[2]);
        let r = (cx * cx + cy * cy + cz * cz).sqrt();
        Tensor::new([r, (cz / r).acos(), cy.atan2(cx)])
    }
    fn vector_to_cartesian(&self, x: Tensor<S, 3>, v: Physical<S, 3>) -> Embedded<S, 3> {
        let (theta, phi) = (x[1], x[2]);
        let (st, ct, sp, cp) = (theta.sin(), theta.cos(), phi.sin(), phi.cos());
        Embedded::new(Tensor::new([
            v[0] * st * cp + v[1] * ct * cp - v[2] * sp,
            v[0] * st * sp + v[1] * ct * sp + v[2] * cp,
            v[0] * ct - v[1] * st,
        ]))
    }
    fn vector_from_cartesian(&self, x: Tensor<S, 3>, v: Embedded<S, 3>) -> Physical<S, 3> {
        let (theta, phi) = (x[1], x[2]);
        let (st, ct, sp, cp) = (theta.sin(), theta.cos(), phi.sin(), phi.cos());
        Physical::new(Tensor::new([
            v[0] * st * cp + v[1] * st * sp + v[2] * ct,
            v[0] * ct * cp + v[1] * ct * sp - v[2] * st,
            -v[0] * sp + v[1] * cp,
        ]))
    }
}

impl<S: Scalar> DiagonalMetric<S, 1> for SchwarzschildKS<S> {}

impl<S: Scalar> DiagonalMetric<S, 2> for SchwarzschildKS<S> {}

impl<S: Scalar> DiagonalMetric<S, 3> for SchwarzschildKS<S> {}

/// spinning Kerr in ingoing kerr-schild coordinates (horizon-penetrating, spherical (r, theta,
/// phi)). Sigma = r^2 + a^2 cos^2(theta), b = 2 M r / Sigma:
///
///   alpha      = 1 / sqrt(1 + b)
///   beta^i     = (b / (1 + b), 0, 0)                       (radial, ingoing)
///   gamma_rr   = 1 + b
///   gamma_rp   = -a sin^2(theta) (1 + b)                   (the frame-dragging off-diagonal)
///   gamma_tt   = Sigma
///   gamma_pp   = sin^2(theta) (Sigma + a^2 sin^2(theta) (1 + b))
///   sqrt(gamma) = Sigma sin(theta) sqrt(1 + b);  alpha sqrt(gamma) = Sigma sin(theta)
///
/// the analytic inverse (gamma^{theta theta} = 1/Sigma; the (r, phi) block inverts in closed
/// form): gamma^rr = (Sigma + a^2 sin^2 (1+b)) / ((1+b) Sigma), gamma^{r phi} = a / Sigma,
/// gamma^{phi phi} = 1 / (Sigma sin^2). every ADM identity is pinned by tests: g_tt = b - 1,
/// g_{t phi} = -a b sin^2, det, inverse, and the a = 0 reduction to `SchwarzschildKS`.
/// impls `Metric` alone — the compile-time bound keeps scale-factor consumers off it.
/// the physics needs the azimuthal momentum DOF, so the D = 3 impl carries the metric;
/// the D = 1 / D = 2 impls exist to satisfy generic kernel bounds and fail loud if reached.
#[derive(Clone, Copy, Debug)]
pub struct KerrKS<S> {
    /// the geometric mass M (G = c = 1).
    pub mass: S,
    /// the specific angular momentum a = J/M, |a| < M (units of M).
    pub spin: S,
}

impl<S: Scalar> KerrKS<S> {
    #[inline]
    fn sigma(&self, r: S, theta: S) -> S {
        let ct = theta.cos();
        r * r + self.spin * self.spin * ct * ct
    }

    /// b = 2 M r / Sigma — the kerr-schild scalar; gamma_rr = 1 + b, alpha^2 = 1/(1 + b).
    #[inline]
    fn b(&self, r: S, theta: S) -> S {
        S::TWO * self.mass * r / self.sigma(r, theta)
    }
}

impl<S: Scalar> Metric<S, 3> for KerrKS<S> {
    fn geometry(&self) -> Geometry {
        Geometry::Spherical
    }
    fn spacetime(&self) -> Spacetime {
        Spacetime::KerrKS
    }
    fn spacetime_scalars(&self) -> Vec<(&'static str, S)> {
        vec![("schwarzschild_mass", self.mass), ("kerr_spin", self.spin)]
    }

    fn lapse(&self, x: Tensor<S, 3>) -> S {
        S::ONE / (S::ONE + self.b(x[0], x[1])).sqrt()
    }
    fn lapse_sq(&self, x: Tensor<S, 3>) -> S {
        S::ONE / (S::ONE + self.b(x[0], x[1]))
    }
    fn shift(&self, x: Tensor<S, 3>) -> Tensor<S, 3> {
        let b = self.b(x[0], x[1]);
        Tensor::new([b / (S::ONE + b), S::ZERO, S::ZERO])
    }

    fn spatial_metric(&self, x: Tensor<S, 3>) -> Matrix<S, 3> {
        let (r, theta) = (x[0], x[1]);
        let st = theta.sin();
        let s2 = st * st;
        let sig = self.sigma(r, theta);
        let hb = S::ONE + self.b(r, theta);
        let a = self.spin;
        let g_rp = S::ZERO - a * s2 * hb;
        let g_pp = s2 * (sig + a * a * s2 * hb);
        Matrix::from_fn(|ii, jj| match (ii, jj) {
            (0, 0) => hb,
            (1, 1) => sig,
            (2, 2) => g_pp,
            (0, 2) | (2, 0) => g_rp,
            _ => S::ZERO,
        })
    }
    fn spatial_metric_inv(&self, x: Tensor<S, 3>) -> Matrix<S, 3> {
        let (r, theta) = (x[0], x[1]);
        let st = theta.sin();
        let s2 = st * st;
        let sig = self.sigma(r, theta);
        let hb = S::ONE + self.b(r, theta);
        let a = self.spin;
        let gi_rr = (sig + a * a * s2 * hb) / (hb * sig);
        let gi_rp = a / sig;
        let gi_pp = S::ONE / (sig * s2);
        Matrix::from_fn(|ii, jj| match (ii, jj) {
            (0, 0) => gi_rr,
            (1, 1) => S::ONE / sig,
            (2, 2) => gi_pp,
            (0, 2) | (2, 0) => gi_rp,
            _ => S::ZERO,
        })
    }
    fn sqrt_det_gamma(&self, x: Tensor<S, 3>) -> S {
        let (r, theta) = (x[0], x[1]);
        self.sigma(r, theta) * theta.sin().abs() * (S::ONE + self.b(r, theta)).sqrt()
    }

    fn to_cartesian(&self, x: Tensor<S, 3>) -> Tensor<S, 3> {
        let (r, theta, phi) = (x[0], x[1], x[2]);
        let st = theta.sin();
        let (cp, sp) = (phi.cos(), phi.sin());
        Tensor::new([
            (r * cp - self.spin * sp) * st,
            (r * sp + self.spin * cp) * st,
            r * theta.cos(),
        ])
    }
    fn from_cartesian(&self, x: Tensor<S, 3>) -> Tensor<S, 3> {
        let (cx, cy, cz) = (x[0], x[1], x[2]);
        let radius_sq = cx * cx + cy * cy + cz * cz;
        let spin_sq = self.spin * self.spin;
        let delta = radius_sq - spin_sq;
        let r_sq = (delta + (delta * delta + S::FOUR * spin_sq * cz * cz).sqrt()) / S::TWO;
        let r = r_sq.sqrt();
        let theta = (cz / r).acos();
        let phi = cy.atan2(cx) - self.spin.atan2(r);
        Tensor::new([r, theta, phi])
    }

    /// proper volume element: sqrt(gamma) = Sigma sin(theta) sqrt(1 + b).
    fn volume_factor(&self, x: Tensor<S, 3>) -> S {
        self.sqrt_det_gamma(x)
    }
}

impl<S: Scalar> Metric<S, 1> for KerrKS<S> {
    fn geometry(&self) -> Geometry {
        Geometry::Spherical
    }
    fn spacetime(&self) -> Spacetime {
        Spacetime::KerrKS
    }
    fn spacetime_scalars(&self) -> Vec<(&'static str, S)> {
        vec![("schwarzschild_mass", self.mass), ("kerr_spin", self.spin)]
    }
    fn to_cartesian(&self, x: Tensor<S, 1>) -> Tensor<S, 1> {
        x
    }
    fn from_cartesian(&self, x: Tensor<S, 1>) -> Tensor<S, 1> {
        x
    }
    fn spatial_metric(&self, _x: Tensor<S, 1>) -> Matrix<S, 1> {
        unreachable!(
            "kerr carries the frame-dragging gamma_r-phi: it requires the azimuthal momentum DOF (D = 3)"
        )
    }
    fn spatial_metric_inv(&self, _x: Tensor<S, 1>) -> Matrix<S, 1> {
        unreachable!(
            "kerr carries the frame-dragging gamma_r-phi: it requires the azimuthal momentum DOF (D = 3)"
        )
    }
    fn sqrt_det_gamma(&self, _x: Tensor<S, 1>) -> S {
        unreachable!(
            "kerr carries the frame-dragging gamma_r-phi: it requires the azimuthal momentum DOF (D = 3)"
        )
    }
    fn volume_factor(&self, _x: Tensor<S, 1>) -> S {
        unreachable!(
            "kerr carries the frame-dragging gamma_r-phi: it requires the azimuthal momentum DOF (D = 3)"
        )
    }
}

impl<S: Scalar> Metric<S, 2> for KerrKS<S> {
    fn geometry(&self) -> Geometry {
        Geometry::Spherical
    }
    fn spacetime(&self) -> Spacetime {
        Spacetime::KerrKS
    }
    fn spacetime_scalars(&self) -> Vec<(&'static str, S)> {
        vec![("schwarzschild_mass", self.mass), ("kerr_spin", self.spin)]
    }
    fn to_cartesian(&self, x: Tensor<S, 2>) -> Tensor<S, 2> {
        x
    }
    fn from_cartesian(&self, x: Tensor<S, 2>) -> Tensor<S, 2> {
        x
    }
    // the scalar pieces of the (r, theta) grid view — lapse, shift, and the proper volume
    // element (which includes the suppressed phi direction) — are exact; only the 2x2 spatial
    // matrix restriction is meaningless (the frame-dragging gamma_{r phi} row has no slot).
    fn lapse(&self, x: Tensor<S, 2>) -> S {
        S::ONE / (S::ONE + self.b(x[0], x[1])).sqrt()
    }
    fn lapse_sq(&self, x: Tensor<S, 2>) -> S {
        S::ONE / (S::ONE + self.b(x[0], x[1]))
    }
    fn shift(&self, x: Tensor<S, 2>) -> Tensor<S, 2> {
        let b = self.b(x[0], x[1]);
        Tensor::new([b / (S::ONE + b), S::ZERO])
    }
    fn sqrt_det_gamma(&self, x: Tensor<S, 2>) -> S {
        let (r, theta) = (x[0], x[1]);
        self.sigma(r, theta) * theta.sin().abs() * (S::ONE + self.b(r, theta)).sqrt()
    }
    fn volume_factor(&self, x: Tensor<S, 2>) -> S {
        self.sqrt_det_gamma(x)
    }
    fn spatial_metric(&self, _x: Tensor<S, 2>) -> Matrix<S, 2> {
        unreachable!(
            "kerr carries the frame-dragging gamma_r-phi: it requires the azimuthal momentum DOF (D = 3)"
        )
    }
    fn spatial_metric_inv(&self, _x: Tensor<S, 2>) -> Matrix<S, 2> {
        unreachable!(
            "kerr carries the frame-dragging gamma_r-phi: it requires the azimuthal momentum DOF (D = 3)"
        )
    }
}
