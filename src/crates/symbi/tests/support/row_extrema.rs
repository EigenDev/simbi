// =============================================================================
// row_extrema.rs
//
// the least and the greatest of one quantity over the radial rows of a run,
// each kept with the radius of its row, and the judgment of both against a
// floor and a ceiling. the floor is held by the least value and the ceiling
// by the greatest, so one row outside either bound fails with its radius.
// - `take` records one row; the value is finite
// - `outside` returns the text of every bound a row left, or the absence of rows
//
// usage:
//  #[path = "support/row_extrema.rs"]
//  mod row_extrema;
//  let mut amplitude = RowExtrema::default();
//  amplitude.take(value, radius);
//  if let Some(text) = amplitude.outside(0.996, 1.0 + 1.0e-6, "amplitude of v_z") { ... }
// =============================================================================

/// the least and the greatest value over the rows taken, with the radius of each
#[derive(Clone, Copy, Debug)]
pub struct RowExtrema {
    pub least: f64,
    pub least_radius: f64,
    pub most: f64,
    pub most_radius: f64,
    pub rows: usize,
}

impl Default for RowExtrema {
    fn default() -> Self {
        Self { least: f64::INFINITY, least_radius: f64::NAN, most: f64::NEG_INFINITY, most_radius: f64::NAN, rows: 0 }
    }
}

impl RowExtrema {
    /// records the value of the row at `radius`
    #[track_caller]
    pub fn take(&mut self, value: f64, radius: f64) {
        assert!(value.is_finite(), "the row at r = {radius} gives {value}");
        if value < self.least {
            (self.least, self.least_radius) = (value, radius);
        }
        if value > self.most {
            (self.most, self.most_radius) = (value, radius);
        }
        self.rows += 1;
    }

    /// the bounds left: the least value against `floor` and the greatest against `ceiling`,
    /// each named with its radius; a judgment over zero rows is itself a failure
    pub fn outside(&self, floor: f64, ceiling: f64, name: &str) -> Option<String> {
        if self.rows == 0 {
            return Some(format!("{name}: no row was read"));
        }
        let mut left = Vec::new();
        if !(self.least > floor) {
            left.push(format!("{name} {} at r = {} lies at or below {floor}", self.least, self.least_radius));
        }
        if !(self.most < ceiling) {
            left.push(format!("{name} {} at r = {} lies at or above {ceiling}", self.most, self.most_radius));
        }
        (!left.is_empty()).then(|| left.join("; "))
    }
}
