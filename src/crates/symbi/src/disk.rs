// =============================================================================
// disk.rs
//
// rest-mass transport on the equatorial Schwarzschild Kerr-Schild disk.
// velocities are measured in the normal observer's orthonormal frame.
// face currents use the coordinate basis, with a separate type for the
// azimuthal current that already includes the spacetime volume factor.
//
// usage:
//   let change = ring.increment(radial, azimuthal, dt);
// =============================================================================

//! rest-mass transport on the equator of a Schwarzschild hole in ingoing
//! Kerr-Schild coordinates (R, phi, z). use positive ordered radii and
//! sector angle, nonnegative mass and subluminal physical velocity.
//!
//! ```
//! use symbi::disk::{CoordinatePhi, DensitizedPhi, Ring};
//! let ring = Ring { mass: 1.0_f64, inner: 7.0, outer: 9.0, angle: 0.1 };
//! let coordinate = CoordinatePhi(0.25);
//! let dense = DensitizedPhi(2.0);
//! assert_eq!(ring.weight(coordinate).0, dense.0);
//! ```

use crate::finite_volume::{FacePair, WeightedFaces};
use symbi_algebra::{Contravariant, Physical};
use symbi_carrier::Scalar;
use symbi_geometry::{Geometry, Metric, SchwarzschildKSCylindrical, volume_weighted_centroid};
use symbi_hydro::{Density, Tensor};

#[derive(Clone, Copy)]
pub struct Equator<S> {
    pub mass: S,
    pub radius: S,
}

#[derive(Clone, Copy)]
pub struct Current<S> {
    pub radial: S,
    pub azimuthal: CoordinatePhi<S>,
}

impl<S: Scalar> Equator<S> {
    pub fn lapse(self) -> S {
        let metric = SchwarzschildKSCylindrical { mass: self.mass };
        metric.lapse(Tensor::new([self.radius, S::ZERO, S::ZERO]))
    }

    /// at z = 0 the spatial metric is diagonal with lengths 1/alpha, R, 1.
    pub fn coordinates(self, vector: Physical<S, 3>) -> Contravariant<S, 3> {
        Contravariant::from_array([self.lapse() * vector[0], vector[1] / self.radius, vector[2]])
    }

    /// spatial components of J^mu = rho u^mu. the shift converts the normal
    /// observer's velocity to transport through a fixed coordinate surface.
    ///
    /// ```compile_fail,E0308
    /// use symbi::disk::Equator;
    /// use symbi_algebra::Contravariant;
    /// use symbi_hydro::Density;
    /// fn wrong(point: Equator<f64>, v: Contravariant<f64, 3>) {
    ///     let _ = point.current(Density(1.0), v);
    /// }
    /// ```
    pub fn current(self, Density(rho): Density<S>, velocity: Physical<S, 3>) -> Current<S> {
        let metric = SchwarzschildKSCylindrical { mass: self.mass };
        let shift = metric.shift(Tensor::new([self.radius, S::ZERO, S::ZERO]));
        let density = rho / (S::ONE - velocity.norm_sq()).sqrt();
        let v = self.coordinates(velocity);
        let alpha = self.lapse();
        Current {
            radial: density * (v[0] - shift[0] / alpha),
            azimuthal: CoordinatePhi(density * v[1]),
        }
    }
}

#[derive(Clone, Copy)]
pub struct Ring<S> {
    pub mass: S,
    pub inner: S,
    pub outer: S,
    pub angle: S,
}

/// azimuthal component of the spatial four-current in the coordinate basis.
#[repr(transparent)]
#[derive(Clone, Copy, Debug)]
pub struct CoordinatePhi<S>(pub S);

/// azimuthal current including the factor alpha sqrt(det gamma).
#[repr(transparent)]
#[derive(Clone, Copy, Debug)]
pub struct DensitizedPhi<S>(pub S);

impl<S: Scalar> Ring<S> {
    pub fn midpoint(self) -> Equator<S> {
        Equator {
            mass: self.mass,
            radius: S::HALF * (self.inner + self.outer),
        }
    }

    /// radial centroid for a cell averaged with weight R dR.
    pub fn centroid(self) -> Equator<S> {
        Equator {
            mass: self.mass,
            radius: volume_weighted_centroid(Geometry::Cylindrical, 0, self.inner, self.outer),
        }
    }

    /// alpha sqrt(det gamma) = R. the radial integral of R is R_mid dR.
    ///
    /// ```compile_fail,E0308
    /// use symbi::disk::{DensitizedPhi, Ring};
    /// fn twice(ring: Ring<f64>, flux: DensitizedPhi<f64>) {
    ///     let _ = ring.weight(flux);
    /// }
    /// ```
    pub fn weight(self, flux: CoordinatePhi<S>) -> DensitizedPhi<S> {
        DensitizedPhi(self.midpoint().radius * flux.0)
    }

    /// both pairs run from low to high coordinate. the radial inputs are
    /// spatial currents at the two radii. the phi faces use midpoint quadrature.
    ///
    /// ```compile_fail,E0308
    /// use symbi::disk::{Current, Ring};
    /// fn missing(ring: Ring<f64>, face: Current<f64>) {
    ///     let _ = ring.increment([face; 2], [face.azimuthal; 2], 0.5);
    /// }
    /// ```
    pub fn increment(
        self,
        [inner, outer]: [Current<S>; 2],
        [low, high]: [DensitizedPhi<S>; 2],
        dt: S,
    ) -> S {
        let width = self.outer - self.inner;
        let volume = self.midpoint().radius * width * self.angle;
        let radii = FacePair { low: self.inner, high: self.outer };
        let current = FacePair { low: inner.radial, high: outer.radial };
        let radial = radii.weighted(current).difference() * self.angle;
        let angular = WeightedFaces::new(low.0, high.0).difference() * width;
        -dt * self.centroid().lapse() * (radial + angular) / volume
    }
}
