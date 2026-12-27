// =============================================================================
// finite_volume.rs
//
// outward transport through opposite faces of a control volume. both
// samples follow the positive coordinate direction.
//
// usage:
//   let density_rate = -FacePair { low: 3.0, high: 5.0 }.divergence(0.5);
// =============================================================================

use symbi_carrier::Scalar;

/// two face samples in increasing coordinate order. adjacent cells
/// share the high sample of one cell as the low sample of the next.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FacePair<S> {
    pub low: S,
    pub high: S,
}

impl<S: Scalar> FacePair<S> {
    /// signed difference in increasing coordinate order.
    pub fn difference(self) -> S {
        self.high - self.low
    }

    /// directional divergence of a flux per unit coordinate area.
    pub fn divergence(self, width: S) -> S {
        self.difference() / width
    }

    /// apply one geometric factor per face, in operand order.
    /// sum the directional outflows before dividing by the cell volume.
    ///
    /// ```
    /// use symbi_discretize::finite_volume::FacePair;
    /// let flux = FacePair { low: 2.0, high: 3.0 };
    /// let area = FacePair { low: 4.0, high: 6.0 };
    /// assert_eq!(flux.weighted(area).difference(), 10.0);
    /// ```
    ///
    /// ```compile_fail,E0599
    /// use symbi_discretize::finite_volume::FacePair;
    /// let flux = FacePair { low: 2.0, high: 3.0 };
    /// let area = FacePair { low: 4.0, high: 6.0 };
    /// let _ = flux.weighted(area).weighted(area);
    /// ```
    pub fn weighted(self, factors: Self) -> WeightedFaces<S> {
        let high = self.high * factors.high;
        let low = self.low * factors.low;
        WeightedFaces::new(low, high)
    }
}

/// faces carrying their geometric weight. a Riemann solver may
/// supply the weight directly, as in the densitized GR hydro flux.
///
/// ```compile_fail,E0308
/// use symbi_discretize::finite_volume::{FacePair, WeightedFaces};
/// let area = FacePair { low: 4.0, high: 6.0 };
/// let dense = WeightedFaces::new(8.0, 18.0);
/// let _ = area.weighted(dense);
/// ```
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WeightedFaces<S>(FacePair<S>);

impl<S: Scalar> WeightedFaces<S> {
    /// read low and high samples that already include their measure.
    pub fn new(low: S, high: S) -> Self {
        Self(FacePair { low, high })
    }

    /// outward transfer in the supplied measure.
    pub fn difference(self) -> S {
        self.0.difference()
    }
}

#[cfg(test)]
mod tests {
    use super::FacePair;

    #[test]
    fn an_internal_face_transfers_one_amount_between_unequal_cells() {
        let left = FacePair {
            low: 0.0_f32,
            high: -3.0,
        };
        let right = FacePair {
            low: left.high,
            high: 0.0,
        };
        assert_eq!(left.divergence(0.25), -12.0);
        assert_eq!(right.divergence(0.5), 6.0);
        let area = FacePair {
            low: 1.0,
            high: 5.0,
        };
        let next = FacePair {
            low: area.high,
            high: 7.0,
        };
        assert_eq!(left.weighted(area).difference(), -15.0);
        assert_eq!(right.weighted(next).difference(), 15.0);
    }
}
