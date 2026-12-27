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
    /// net outflow for samples that already carry the face measure.
    pub fn difference(self) -> S {
        self.high - self.low
    }

    /// directional divergence of a flux per unit coordinate area.
    pub fn divergence(self, width: S) -> S {
        self.difference() / width
    }

    /// net outflow from a face average paired with its measure.
    /// sum over directions before dividing by the cell volume.
    ///
    /// ```
    /// use symbi_discretize::finite_volume::FacePair;
    /// let flux = FacePair { low: 2.0, high: 3.0 };
    /// let area = FacePair { low: 4.0, high: 6.0 };
    /// assert_eq!(flux.product_difference(area), 10.0);
    /// ```
    pub fn product_difference(self, other: Self) -> S {
        self.high * other.high - self.low * other.low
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
        assert_eq!(left.product_difference(area), -15.0);
        assert_eq!(right.product_difference(next), 15.0);
    }
}
