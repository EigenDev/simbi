// =============================================================================
// events.rs
//
// integrate the slope changes of the ratio-two PPM ghost average on a
// straight parent chord. one evaluation covers each affine interval.
//
// usage:
//   let delta = midpoint_shift(stencil, parity);
// =============================================================================

use std::ops::{Add, Mul, Sub};

#[derive(Clone, Copy)]
pub(super) struct Line {
    value: f64,
    slope: f64,
}

impl Line {
    pub(super) fn between(start: f64, end: f64) -> Self {
        Self {
            value: start,
            slope: end - start,
        }
    }
}

impl Add for Line {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self {
            value: self.value + rhs.value,
            slope: self.slope + rhs.slope,
        }
    }
}

impl Sub for Line {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self {
            value: self.value - rhs.value,
            slope: self.slope - rhs.slope,
        }
    }
}

impl Mul<f64> for Line {
    type Output = Self;
    fn mul(self, rhs: f64) -> Self {
        Self {
            value: self.value * rhs,
            slope: self.slope * rhs,
        }
    }
}

struct Interval {
    start: f64,
    end: f64,
}

impl Interval {
    /// choose the sign just to the right of start. recomputing the same
    /// root at the next interval selects the outgoing branch at a tie.
    fn positive(&mut self, line: Line) -> bool {
        if line.slope == 0.0 {
            return line.value > 0.0;
        }
        let crossing = -line.value / line.slope;
        if crossing > self.start {
            self.end = self.end.min(crossing);
            line.slope < 0.0
        } else {
            line.slope > 0.0
        }
    }

    fn clamp(&mut self, raw: Line, a: Line, b: Line) -> Line {
        let (low, high) = if self.positive(b - a) { (a, b) } else { (b, a) };
        if self.positive(low - raw) {
            low
        } else if self.positive(raw - high) {
            high
        } else {
            raw
        }
    }

    /// for a half cell the integrated parabola is the mean plus or
    /// minus a quarter of its limited interface jump. flatten extrema,
    /// then cap either interface departure at twice the other.
    fn half(&mut self, [a, b, c, d, e]: [Line; 5], parity: usize) -> Line {
        let left = self.clamp(((b + c) * 7.0 - (a + d)) * (1.0 / 12.0), b, c);
        let right = self.clamp(((c + d) * 7.0 - (b + e)) * (1.0 / 12.0), c, d);
        let l = c - left;
        let r = right - c;
        let rising = self.positive(l);
        if rising != self.positive(r) {
            return c;
        }
        let jump = if self.positive(l - r * 2.0) == rising {
            r * 3.0
        } else if self.positive(r - l * 2.0) == rising {
            l * 3.0
        } else {
            l + r
        };
        c + jump * if parity == 0 { -0.25 } else { 0.25 }
    }
}

fn integrate(mut sample: impl FnMut(&mut Interval) -> Line) -> f64 {
    let mut span = Interval {
        start: 0.0,
        end: 1.0,
    };
    let mut slope = sample(&mut span).slope;
    let mut shift = 0.0;
    while span.end < 1.0 {
        let t = span.end;
        span = Interval { start: t, end: 1.0 };
        let next = sample(&mut span).slope;
        // the exact integral minus Simpson's rule for a unit hinge,
        // divided by the last RK3 flux weight of 2/3.
        let r = t.min(1.0 - t);
        shift += (next - slope) * r * (3.0 * r - 1.0) * 0.25;
        slope = next;
    }
    shift
}

fn trace(span: &mut Interval, stencil: &[[Line; 5]; 5], [x, y]: [usize; 2]) -> Line {
    let rows = std::array::from_fn(|jj| span.half(stencil[jj], x));
    span.half(rows, y)
}

pub(super) fn midpoint_shift(stencil: &[[Line; 5]; 5], parity: [usize; 2]) -> f64 {
    integrate(|span| trace(span, stencil, parity))
}

pub(super) fn sample(stencil: &[[Line; 5]; 5], parity: [usize; 2], t: f64) -> f64 {
    let line = trace(&mut Interval { start: t, end: 1.0 }, stencil, parity);
    line.value + t * line.slope
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn affine_transfer_needs_one_interval_and_zero_shift() {
        let mut visits = 0;
        let data = std::array::from_fn(|ii| Line::between(ii as f64, ii as f64 + 0.5));
        let shift = integrate(|span| {
            visits += 1;
            span.half(data, 0)
        });
        assert_eq!(visits, 1);
        assert_eq!(shift, 0.0);
    }

    #[test]
    fn two_mirrored_halves_resolve_the_same_overshoot_switch() {
        // with right departure 1/4 and left departure growing by 1/2,
        // the high child's slope drops by 1/8 at t = 1/4 or t = 1/2.
        // the hinge weights at these positions have opposite signs.
        for (far, shift) in [(-3.5, 1.0 / 512.0), (-5.0, -1.0 / 128.0)] {
            for sign in [-1.0, 1.0] {
                let row = [(far, far + 6.), (-1., -1.), (0., 0.), (1., 1.), (5., 5.)]
                    .map(|(a, b)| Line::between(sign * a, sign * b));
                for side in 0..2 {
                    let expected = sign * if side == 0 { -shift } else { shift };
                    let along_x = [row; 5];
                    let along_y = row.map(|v| [v; 5]);
                    assert_eq!(midpoint_shift(&along_x, [side, 0]), expected);
                    assert_eq!(midpoint_shift(&along_y, [1, side]), expected);
                    let mut mirrored = row;
                    mirrored.reverse();
                    assert_eq!(midpoint_shift(&[mirrored; 5], [1 - side, 0]), expected);
                }
            }
        }
    }

    #[test]
    fn resolves_a_triangle_between_two_adjacent_quadrature_samples() {
        let width = 1.0 / 1024.0;
        let shift = integrate(|span| {
            let mut value = Line::between(0., 0.);
            for (jj, weight) in [1., -2., 1.].into_iter().enumerate() {
                let knot = 0.25 + (jj + 1) as f64 * width;
                let hinge = Line::between(-knot, 1. - knot);
                if span.positive(hinge) {
                    value = value + hinge * weight;
                }
            }
            value
        });
        assert_eq!(shift, 1.5 * width * width);
    }
    #[test]
    fn four_children_cancel_the_parent_chord_defect() {
        // the four child averages recover the affine central parent.
        let mut active = 0;
        for kk in 0..16 {
            let stencil = std::array::from_fn(|jj| {
                std::array::from_fn(|ii| {
                    let a = (ii * 7 + jj * 11 + kk * ii * jj + kk) % 23;
                    let b = (ii * 17 + jj * 13 + ii * jj + kk * jj) % 29;
                    Line::between(a as f64 / 32.0, b as f64 / 32.0)
                })
            });
            let shifts =
                [[0, 0], [0, 1], [1, 0], [1, 1]].map(|parity| midpoint_shift(&stencil, parity));
            active += shifts.iter().filter(|s| s.abs() > 1e-5).count();
            assert!(
                shifts.iter().sum::<f64>().abs() < 64.0 * f64::EPSILON,
                "{shifts:?}"
            );
        }
        assert!(active > 0);
    }
}
