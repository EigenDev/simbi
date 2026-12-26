// =============================================================================
// metric.rs
//
// metric trait hierarchy for coordinate geometry.
// designed around the 3+1 ADM decomposition of spacetime:
//
//   ds^2 = -\alpha^2 dt^2 + \gamma_{ij}(dx^i + \beta^i dt)(dx^j + \beta^j dt)
//
// the trait is forward-compatible with full GRMHD: flat-space metrics
// (cartesian, spherical, cylindrical) are special cases where
// \alpha = 1, \beta^i = 0, and \gamma_{ij} is diagonal.
//
// usage:
//   let m = Spherical;
//   let x = vec3(r, theta, phi);
//   let g = m.spatial_metric(x);   // \gamma_{ij}
//   let dv = m.sqrt_det_gamma(x);  // \sqrt{\gamma}
//   let v_lower = g * v_upper;     // index lowering
// =============================================================================

mod cartesian;
mod cartesian_ks;
mod cylindrical;
mod cylindrical_ks;
mod spherical;
mod spherical_ks;
pub use cartesian::Cartesian;
pub use cartesian_ks::{KerrKSCartesian, SchwarzschildKSCartesian};
pub use cylindrical::{Cylindrical, CylindricalRPhi};
pub use cylindrical_ks::{
    KerrKSCylindrical, SchwarzschildKSCylindrical, SchwarzschildKSCylindricalRz,
};
pub use spherical::Spherical;
pub use spherical_ks::{KerrKS, SchwarzschildKS};

use symbi_algebra::{Contravariant, Covariant, Embedded, Matrix, Physical, Tensor};
use symbi_carrier::Scalar;

// ============================================================
// geometry enum: coordinate system identifier
// ============================================================

/// coordinate system identifier.
/// integer representation matches GPU kernel convention.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum Geometry {
    Cartesian = 0,
    Spherical = 1,
    Cylindrical = 2,
}

impl Geometry {
    /// integer representation for GPU kernel dispatch.
    pub fn as_i32(self) -> i32 {
        self as i32
    }
}

/// spacetime identifier — the background a regime evolves on. orthogonal to both the spatial
/// [`Geometry`] and the physics regime: GR is a curved spacetime, so a single
/// SR regime (Rhd / Rmhd) composes with every spacetime here, one implementation serving all of
/// them. flat `Minkowski`
/// (lapse = 1, shift = 0, gamma = identity in physical components) is the default — every realized
/// run. drives the lapse / sqrt(gamma) densitization selector in the kernel. integer
/// repr matches the GPU kernel convention (mirrors `Geometry`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(i32)]
pub enum Spacetime {
    #[default]
    Minkowski = 0,
    /// the static spherically-symmetric vacuum in ingoing kerr-schild (eddington-finkelstein)
    /// coords — horizon-penetrating: regular across r = 2M, nonzero
    /// radial shift beta^r, diagonal spatial metric gamma_{rr} = 1 + 2M/r. reuses the
    /// `schwarzschild_mass` scalar. selects the shift-advection flux + KS densitization kernel path.
    SchwarzschildKS = 2,
    /// spinning Kerr in ingoing kerr-schild coordinates — horizon-penetrating, non-diagonal
    /// spatial metric (gamma_{r phi} carries the frame dragging into the spatial slice), radial
    /// shift beta^r = 2Mr/(Sigma + 2Mr). the state is stored in contravariant valencia
    /// components (`ComponentBasis::Contravariant`): an orthonormal frame on this non-diagonal
    /// gamma is a tetrad that mixes components, which the GR HLLD fan builds at a face and the
    /// storage convention keeps out of the cell state. the mass M and spin a
    /// ride as kernel scalars (`schwarzschild_mass`, `kerr_spin`). reduces to `SchwarzschildKS`
    /// physics at a = 0 (different kernel expressions, same values).
    KerrKS = 3,
}

/// the basis a regime's vector components (velocity, magnetic field) are stored in: the
/// storage convention of the code. the flat state carries orthonormal (physical) components;
/// every curved-spacetime state carries the valencia contravariant coordinate components. an
/// orthonormal frame exists on any metric, on a non-diagonal one as a tetrad that mixes
/// components, and the code builds such a tetrad only where a face solver needs it (the GR
/// HLLD fan); the cell state stays in the coordinate basis. the recovery and face-flux kernel
/// families a spacetime's dispatch slug selects are written for its basis, and `kernel_slug`
/// pins that the slug's flat/curved split coincides with this predicate; the seeding and the
/// ghost fill's azimuthal parity read it directly.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ComponentBasis {
    /// physical components on the chart's unit vectors; across a polar axis the azimuthal
    /// unit vector flips with sin theta, so azimuthal components are odd there.
    Orthonormal,
    /// contravariant components on the coordinate basis; across a polar axis d/dphi continues
    /// unchanged, so azimuthal components are even there and only the theta component reverses.
    Contravariant,
}

impl Spacetime {
    /// integer representation for GPU kernel dispatch.
    pub fn as_i32(self) -> i32 {
        self as i32
    }

    /// the basis the state is stored in on this spacetime.
    pub fn component_basis(self) -> ComponentBasis {
        match self {
            Spacetime::Minkowski => ComponentBasis::Orthonormal,
            Spacetime::SchwarzschildKS | Spacetime::KerrKS => ComponentBasis::Contravariant,
        }
    }
}

// ============================================================
// metric trait: full 3+1 interface
// ============================================================

/// metric on a D-dimensional spatial manifold.
///
/// provides the general 3+1 ADM surface — valid for every metric, diagonal or otherwise:
/// - lapse \alpha (1 for flat spacetimes)
/// - shift \beta^i (0 for static spacetimes)
/// - spatial metric \gamma_{ij} and its inverse \gamma^{ij}
/// - the volume element \sqrt{\gamma} (= `sqrt_det_gamma` / `volume_factor`)
/// - `lower`/`raise` (variance-typed: `Contravariant` <-> `Covariant`, general tensor contraction)
///
/// the orthogonal-frame surface — scale factors `h_i` and the orthonormal-frame
/// `vector_to_cartesian` — exists for a diagonal metric, so it lives on the [`DiagonalMetric`]
/// subtrait. a non-diagonal (Kerr-class) metric impls `Metric` alone, so the compiler withholds
/// orthogonal quadrature on it until the non-diagonal forms are written — the "GRMHD-forward"
/// claim is type-enforced. (the realized
/// physics is entirely diagonal: flat + orthogonal-curvilinear.)
///
/// implementations: Cartesian, Spherical, Cylindrical (all `DiagonalMetric`),
/// and (future) Schwarzschild, Kerr, etc. (`Metric` only, until their quadrature lands).
pub trait Metric<S: Scalar, const D: usize> {
    /// coordinate system for this metric.
    fn geometry(&self) -> Geometry {
        Geometry::Cartesian
    }

    /// the spacetime background (flat vs curved). orthogonal to `geometry()`: `Minkowski` for every
    /// flat metric, a curved variant (Schwarzschild, ...) for GR. selects the lapse / sqrt(gamma)
    /// densitization path in the kernel; flat -> the densitization is a no-op.
    fn spacetime(&self) -> Spacetime {
        Spacetime::Minkowski
    }

    /// the spacetime's runtime scalar parameters as `(wire-name, value)` pairs — the kernel-dispatch
    /// scalars a curved metric needs filled (e.g. `("schwarzschild_mass", M)`). flat -> empty. the
    /// substrate resolves these by name at the godunov dispatch, exactly like the EOS feeds `gamma`.
    fn spacetime_scalars(&self) -> Vec<(&'static str, S)> {
        Vec::new()
    }

    /// lapse function \alpha. determines time dilation.
    /// flat spacetime: \alpha = 1.
    fn lapse(&self, x: Tensor<S, D>) -> S {
        let _ = x;
        S::ONE
    }

    /// the lapse squared, \alpha^2 = -1/g^{tt}. default \alpha*\alpha; override where a closed form
    /// replaces the sqrt round-trip (Schwarzschild \alpha^2 = f = 1 - 2M/r; Kerr-Schild \alpha^2 =
    /// 1/(1 + 2M/r)). the GR CFL radial coordinate-speed factor \alpha sqrt(\gamma^{rr}) equals
    /// \alpha^2 for the det-g-flat family (Schwarzschild, Kerr-Schild), and takes the exact closed
    /// form — sqrt(\alpha^2)^2 != \alpha^2 in floating point, which would break the CFL bit-diff.
    fn lapse_sq(&self, x: Tensor<S, D>) -> S {
        let a = self.lapse(x);
        a * a
    }

    /// shift vector \beta^i. determines frame dragging.
    /// static spacetime: \beta = 0.
    fn shift(&self, x: Tensor<S, D>) -> Tensor<S, D> {
        let _ = x;
        Tensor::zeros()
    }

    /// spatial metric tensor \gamma_{ij}.
    fn spatial_metric(&self, x: Tensor<S, D>) -> Matrix<S, D>;

    /// inverse spatial metric \gamma^{ij}.
    /// default: compute from spatial_metric via matrix inverse.
    /// override for analytical inverse (diagonal metrics, etc.).
    fn spatial_metric_inv(&self, x: Tensor<S, D>) -> Matrix<S, D>;

    /// \sqrt{\gamma} where \gamma = det(\gamma_{ij}).
    /// this is the volume element: dV = \sqrt{\gamma} dx^1 dx^2 ... dx^D.
    fn sqrt_det_gamma(&self, x: Tensor<S, D>) -> S;

    /// scale factors h_i where \gamma_{ii} = h_i^2, well-defined for a diagonal metric — the
    /// `where Self: DiagonalMetric` bound turns a non-diagonal call into a compile error, which is
    /// what forces the off-diagonal terms to be handled explicitly where a bare sqrt-of-diagonal
    /// would silently drop them. the default reads the diagonal directly.
    fn scale_factors(&self, x: Tensor<S, D>) -> Tensor<S, D>
    where
        Self: DiagonalMetric<S, D>,
    {
        let g = self.spatial_metric(x);
        Tensor::new(std::array::from_fn(|ii| g[(ii, ii)].sqrt()))
    }

    /// effective volume element including suppressed (unresolved) dimensions.
    ///
    /// for full-rank metrics (D = physical dimension), this equals sqrt_det_gamma.
    /// for reduced-dimension metrics, it includes the jacobian contributions from
    /// suppressed angular directions. this is what the flux divergence actually
    /// needs for face areas and cell volumes.
    ///
    /// examples:
    ///   spherical 1D: r^2  (the naive sqrt_det_gamma of the 1x1 metric would give 1)
    ///   spherical 2D: r^2 sin(theta)  (naive sqrt_det_gamma of the 2x2 metric gives r)
    ///   cylindrical 1D: r  (naive gives 1)
    ///   cylindrical 2D: r  (naive gives 1)
    ///
    /// required, with no default: the natural default `= sqrt_det_gamma` is wrong for every
    /// reduced-dimension metric — it drops the jacobian of the suppressed angular directions (a
    /// spherical-1D cell volume is r^2 dr, while the 1x1 `sqrt_det_gamma` is 1). a silent default there
    /// bakes the wrong face area / cell volume and reports success. making it explicit costs a
    /// full-rank metric the trivial `self.sqrt_det_gamma(x)` delegation, and it puts a reduced-D
    /// metric that omits the proper measure in front of the compiler.
    fn volume_factor(&self, x: Tensor<S, D>) -> S;

    /// transform from this coordinate system to cartesian.
    fn to_cartesian(&self, x: Tensor<S, D>) -> Tensor<S, D>;

    /// transform from cartesian to this coordinate system.
    fn from_cartesian(&self, x: Tensor<S, D>) -> Tensor<S, D>;

    /// the frame morphism `Ortho -> Cart`: rotate a physical (orthonormal-frame) vector into the
    /// global Cartesian frame. default: identity (cartesian: Ortho == Cart); override for
    /// non-cartesian (the rotation by the orthonormal basis directions). typed so the review's
    /// `vector_to_cartesian(lower(v))` is now a compile error — `lower` yields `Covariant`
    /// (coordinate basis), this wants `Physical` (orthonormal).
    /// the frame morphisms are typed one-way doors; a coordinate-frame value
    /// cannot enter the Euclidean-frame door without first passing through
    /// `to_physical`:
    ///
    /// ```compile_fail
    /// use symbi_algebra::{Covariant, Tensor};
    /// use symbi_carrier::Scalar;
    /// use symbi_geometry::metric::Metric;
    /// fn probe<S: Scalar, M: Metric<S, 3>>(m: &M, x: Tensor<S, 3>, w: Covariant<S, 3>) {
    ///     let _ = m.vector_to_cartesian(x, w); // expects Physical
    /// }
    /// ```
    ///
    /// and an orthonormal value cannot stand in for the coordinate
    /// contravariant components a raising/lowering door consumes:
    ///
    /// ```compile_fail
    /// use symbi_algebra::{Physical, Tensor};
    /// use symbi_carrier::Scalar;
    /// use symbi_geometry::metric::Metric;
    /// fn probe<S: Scalar, M: Metric<S, 3>>(m: &M, x: Tensor<S, 3>, v: Physical<S, 3>) {
    ///     let _ = m.lower(x, &v); // expects &Contravariant
    /// }
    /// ```
    fn vector_to_cartesian(&self, x: Tensor<S, D>, v: Physical<S, D>) -> Embedded<S, D>
    where
        Self: DiagonalMetric<S, D>,
    {
        let _ = x;
        Embedded::new(v.into_raw())
    }

    /// the frame morphism `Cart -> Ortho`: rotate a Cartesian vector into this system's physical
    /// (orthonormal) frame. default: identity (cartesian); override for non-cartesian.
    fn vector_from_cartesian(&self, x: Tensor<S, D>, v: Embedded<S, D>) -> Physical<S, D>
    where
        Self: DiagonalMetric<S, D>,
    {
        let _ = x;
        Physical::new(v.into_raw())
    }

    /// the scale-factor bridge `CoordUp -> Ortho`: `V_a = h_a v^a`. the one place where the metric
    /// enters the (otherwise flat) orthonormal frame the substrate computes in. requires
    /// [`DiagonalMetric`] (the orthonormal frame exists only for a diagonal metric; a non-diagonal
    /// metric replaces this with a tetrad).
    fn to_physical(&self, x: Tensor<S, D>, v: &Contravariant<S, D>) -> Physical<S, D>
    where
        Self: DiagonalMetric<S, D>,
    {
        let h = self.scale_factors(x);
        Physical::new(Tensor::new(std::array::from_fn(|i| h[i] * v[i])))
    }

    /// the inverse bridge `Ortho -> CoordUp`: `v^a = V_a / h_a`.
    fn from_physical(&self, x: Tensor<S, D>, v: &Physical<S, D>) -> Contravariant<S, D>
    where
        Self: DiagonalMetric<S, D>,
    {
        let h = self.scale_factors(x);
        Contravariant::new(Tensor::new(std::array::from_fn(|i| v[i] / h[i])))
    }

    /// lower an index: v_i = \gamma_{ij} v^j.
    /// maps contravariant -> covariant via the spatial metric.
    fn lower(&self, x: Tensor<S, D>, v: &Contravariant<S, D>) -> Covariant<S, D> {
        Covariant::new(self.spatial_metric(x).mul_vec(v.raw()))
    }

    /// raise an index: v^i = \gamma^{ij} v_j.
    /// maps covariant -> contravariant via the inverse spatial metric.
    fn raise(&self, x: Tensor<S, D>, w: &Covariant<S, D>) -> Contravariant<S, D> {
        Contravariant::new(self.spatial_metric_inv(x).mul_vec(w.raw()))
    }

    /// geometric momentum source terms for the euler equations in curvilinear
    /// coordinates. written for the conservation form:
    ///
    ///   d/dt(rho * V_i) + div(F) = S_i
    ///
    /// where V_i are physical (orthonormal) velocity components (V_i = h_i * v^i).
    /// for reduced dimensions, accounts for suppressed angular directions
    /// (their pressure contributions persist even when velocity is unresolved).
    ///
    /// cartesian: S = 0.
    /// non-cartesian: derived from Christoffel symbols of the diagonal metric.
    ///
    /// this is the continuous analytical formula. for discrete schemes,
    /// use `momentum_source_inertial` + discrete pressure source from face
    /// area differences to achieve exact discrete equilibrium.
    fn momentum_source(&self, x: Tensor<S, D>, rho: S, vel: Tensor<S, D>, p: S) -> Tensor<S, D> {
        let _ = (x, rho, vel, p);
        Tensor::zeros()
    }

    /// inertial (velocity-dependent) part of the geometric momentum source.
    /// carries the velocity terms alone; the pressure terms come from discrete
    /// face area differences, which is what delivers exact discrete equilibrium:
    ///
    ///   `S_pressure[i]` = p * (A^i_R - A^i_L) / V
    ///
    /// the total geometric source is:
    ///   S = S_pressure + S_inertial
    ///
    /// cartesian: S_inertial = 0.
    ///
    /// `mom` is the regime-agnostic conserved momentum density (Newtonian `rho v`,
    /// relativistic `rho h W^2 v`): the source is the bilinear `S^i = -Gamma^i_jk mom^j v^k`,
    /// so the same code serves every regime and the magnetic tension (call with `mom = b`,
    /// `vel = b` for `-Gamma(b, b)`).
    fn momentum_source_inertial(
        &self,
        x: Tensor<S, D>,
        mom: Tensor<S, D>,
        vel: Tensor<S, D>,
    ) -> Tensor<S, D> {
        let _ = (x, mom, vel);
        Tensor::zeros()
    }
}

/// a metric whose spatial tensor \gamma_{ij} is diagonal — flat-space + orthogonal-curvilinear
/// (Cartesian, Spherical, Cylindrical). scale factors `h_i` and the orthonormal-frame
/// `vector_to_cartesian` are meaningful exactly on such a metric, so [`Metric::scale_factors`] /
/// [`Metric::vector_to_cartesian`] are gated `where Self: DiagonalMetric`. a non-diagonal
/// (Kerr-class) metric impls `Metric` alone — so the compiler rejects orthogonal-frame
/// quadrature on it until the non-diagonal forms are written. a pure marker: the gated methods
/// already live on `Metric`; this trait carries the diagonality proof obligation.
///
/// the diagonality bound is compile-enforced. a `DiagonalMetric`-bounded generic takes scale factors:
/// ```
/// use symbi_geometry::{DiagonalMetric, Spherical};
/// use symbi_algebra::Tensor;
/// fn h<M: DiagonalMetric<f64, 2>>(m: &M, x: Tensor<f64, 2>) -> Tensor<f64, 2> {
///     m.scale_factors(x)
/// }
/// let _ = h(&Spherical, Tensor::new([1.0, 0.5]));
/// ```
/// a `Metric`-only generic meets a compile-time type error at the call site:
/// ```compile_fail
/// use symbi_geometry::Metric;
/// use symbi_algebra::Tensor;
/// fn h<M: Metric<f64, 2>>(m: &M, x: Tensor<f64, 2>) -> Tensor<f64, 2> {
///     m.scale_factors(x) // error: the bound `M: DiagonalMetric<f64, 2>` is not satisfied
/// }
/// ```
pub trait DiagonalMetric<S: Scalar, const D: usize>: Metric<S, D> {}

// ============================================================
// tests
// ============================================================

#[cfg(test)]
mod component_basis_tests {
    use super::*;

    #[test]
    fn the_flat_state_is_orthonormal_and_every_curved_state_contravariant() {
        assert_eq!(
            Spacetime::Minkowski.component_basis(),
            ComponentBasis::Orthonormal
        );
        assert_eq!(
            Spacetime::SchwarzschildKS.component_basis(),
            ComponentBasis::Contravariant
        );
        assert_eq!(
            Spacetime::KerrKS.component_basis(),
            ComponentBasis::Contravariant
        );
    }
}

#[cfg(test)]
mod tests;
