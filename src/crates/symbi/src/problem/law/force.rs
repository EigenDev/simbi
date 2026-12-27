// =============================================================================
// force.rs
//
// symbolic acceleration along a cartesian line. the signed coefficient
// supplies the scale. each stage supplies the gas and cell position.
//
// usage:
//   Source::acceleration("harmonic", 4.0, |flow, k| -k * flow.position())
// =============================================================================

use std::ops::{Add, Mul, Neg};

use symbi_ir::{Gv, TraceCx};

use super::{Factor, Gas};
use crate::problem::{Source, inputs};

/// local fields available to a mechanical acceleration.
#[derive(Clone, Copy)]
pub struct Motion<'t>(pub(in crate::problem) TraceCx<'t>);

impl<'t> Motion<'t> {
    /// the physical cell center along the line.
    pub fn position(self) -> Component<'t> {
        Component(inputs::position(self.0))
    }

    /// signed velocity at the input of this stage.
    pub fn velocity(self) -> Component<'t> {
        Component(inputs::velocity(self.0).0)
    }

    pub fn density(self) -> Factor<'t> {
        Gas(self.0).density()
    }

    pub fn pressure(self) -> Factor<'t> {
        Gas(self.0).pressure()
    }
}

/// a signed component of position or velocity.
#[derive(Clone, Copy)]
pub struct Component<'t>(Gv<'t>);

/// a signed acceleration term. the coefficient carries the units needed
/// for the formula to return acceleration.
#[derive(Clone, Copy)]
pub struct Acceleration<'t>(pub(in crate::problem) Gv<'t>);

impl<'t> Mul<Component<'t>> for Acceleration<'t> {
    type Output = Self;

    fn mul(self, rhs: Component<'t>) -> Self {
        Self(self.0 * rhs.0)
    }
}

impl<'t> Mul<Factor<'t>> for Acceleration<'t> {
    type Output = Self;

    fn mul(self, rhs: Factor<'t>) -> Self {
        Self(self.0 * rhs.0)
    }
}

impl Neg for Acceleration<'_> {
    type Output = Self;

    fn neg(self) -> Self {
        Self(-self.0)
    }
}

impl Add for Acceleration<'_> {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        Self(self.0 + rhs.0)
    }
}

/// a function of the local state and one bound coefficient.
pub type AccelerationLaw = for<'t> fn(Motion<'t>, Acceleration<'t>) -> Acceleration<'t>;

impl Source {
    /// trace one signed acceleration. momentum receives `rho * a` and total
    /// energy receives `rho * (a * v)` at the same stage. the coefficient
    /// must be finite. mechanical work leaves the cooling budget unchanged.
    ///
    /// ```
    /// use symbi::problem::Source;
    /// let gravity = Source::acceleration("gravity", -8.0, |_, g| g);
    /// let harmonic = Source::acceleration("harmonic", 4.0, |flow, k| -k * flow.position());
    /// let drag = Source::acceleration("drag", 0.5, |flow, k| -k * flow.velocity());
    /// ```
    ///
    /// the result must carry the acceleration scale.
    ///
    /// ```compile_fail,E0308
    /// use symbi::problem::Source;
    /// let invalid = Source::acceleration("unscaled", 1.0, |flow, _| flow.velocity());
    /// ```
    pub fn acceleration(name: &'static str, coefficient: f64, law: AccelerationLaw) -> Self {
        Self::Acceleration {
            name,
            coefficient,
            law,
        }
    }
}
