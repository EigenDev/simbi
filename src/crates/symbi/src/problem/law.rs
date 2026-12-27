// =============================================================================
// law.rs
//
// symbolic inputs for local rates. cooling receives thermodynamic
// factors. mechanical acceleration also has position and velocity.
//
// usage:
//   Source::cooling("two-body", 8.0, |gas, c| c * gas.density() * gas.pressure())
// =============================================================================

use std::ops::{Add, Mul};

use symbi_algebra::algebra::Numeric;
use symbi_ir::{Gv, TraceCx};

use super::{Source, inputs};

mod force;
pub use force::{Acceleration, AccelerationLaw, Component, Motion};

/// the gas at one stage. accessing a field records that read in the formula.
#[derive(Clone, Copy)]
pub struct Gas<'t>(pub(super) TraceCx<'t>);

impl<'t> Gas<'t> {
    pub fn density(self) -> Factor<'t> {
        Factor(inputs::density(self.0).0)
    }

    pub fn pressure(self) -> Factor<'t> {
        Factor(inputs::pressure(self.0).0)
    }
}

/// a nonnegative factor built from the thermodynamic state.
#[derive(Clone, Copy)]
pub struct Factor<'t>(Gv<'t>);

impl Factor<'_> {
    pub fn sqrt(self) -> Self {
        Self(self.0.sqrt())
    }
}

impl Mul for Factor<'_> {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self {
        Self(self.0 * rhs.0)
    }
}

/// the law's own scalar parameter, bound when the problem is realized.
#[derive(Clone, Copy)]
pub struct Coefficient<'t>(pub(super) TraceCx<'t>);

/// radiated energy per volume per time. the coefficient supplies the units
/// appropriate to the product of gas factors.
#[derive(Clone, Copy)]
pub struct Power<'t>(pub(super) Gv<'t>);

impl<'t> Mul<Factor<'t>> for Coefficient<'t> {
    type Output = Power<'t>;

    fn mul(self, rhs: Factor<'t>) -> Power<'t> {
        Power(inputs::coefficient(self.0) * rhs.0)
    }
}

impl<'t> Mul<Factor<'t>> for Power<'t> {
    type Output = Self;

    fn mul(self, rhs: Factor<'t>) -> Self {
        Self(self.0 * rhs.0)
    }
}

impl Add for Power<'_> {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        Self(self.0 + rhs.0)
    }
}

/// a named function or a noncapturing closure over one stage of gas.
pub type Formula = for<'t> fn(Gas<'t>, Coefficient<'t>) -> Power<'t>;

impl Source {
    /// state the nonnegative power radiated per unit volume. realization checks
    /// the finite nonnegative coefficient and traces the formula once. the
    /// step and the thermal depletion condition share the resulting program.
    ///
    /// ```
    /// use symbi::problem::Source;
    /// let loss = Source::cooling("two-body", 8.0, |gas, c| c * gas.density() * gas.pressure());
    /// ```
    ///
    /// the energy equation supplies the minus sign.
    ///
    /// ```compile_fail,E0600
    /// use symbi::problem::Source;
    /// let loss = Source::cooling("wrong sign", 8.0, |gas, c| -(c * gas.pressure()));
    /// ```
    ///
    /// a gas factor needs its coefficient to form a power.
    ///
    /// ```compile_fail,E0308
    /// use symbi::problem::Source;
    /// let loss = Source::cooling("unscaled", 8.0, |gas, _| gas.pressure() * gas.pressure());
    /// ```
    pub fn cooling(name: &'static str, coefficient: f64, power: Formula) -> Self {
        Self::Cooling {
            name,
            coefficient,
            power,
        }
    }
}
