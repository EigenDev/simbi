// =============================================================================
// temporal.rs
//
// scalar operators for the coupled RK3 time panels. native evaluation and
// SYMBI tracing use the same branch order and moment conventions. time,
// switch locations and quadrature use f64 for either field width.
//
// usage:
//   let [integral, moment] = prefix(samples, width, fraction, start, first);
// =============================================================================
use super::THETA;
use symbi_carrier::Scalar;

pub(super) fn mean<S: Scalar>(left: S, right: S) -> S {
    S::HALF * (left + right)
}

pub(super) fn response<S: Scalar>(plus: S, minus: S) -> S {
    S::HALF * (plus - minus)
}

pub(super) fn increment<S: Scalar>(scale: S, incoming: S, outgoing: S) -> S {
    scale * (incoming - outgoing)
}

// a tie keeps the left donor. the switch correction uses that donor's
// tangent even when the two characteristic speeds agree.
pub(super) fn donor<S: Scalar>(left: S, right: S, upper: S) -> S {
    let lower_pick = S::select(left.cmp_gt(right), S::ONE, S::ZERO);
    let upper_pick = S::select(left.cmp_lt(right), S::ONE, S::ZERO);
    S::select(upper.cmp_gt(S::ZERO), upper_pick, lower_pick)
}

pub(super) fn envelope<S: Scalar>([left, right]: [[S; 2]; 2]) -> [S; 2] {
    [left[0].min(right[0]), left[1].max(right[1])]
}

pub(super) fn two_sided<S: Scalar>(low: S, high: S) -> S {
    S::select(low.cmp_lt(S::ZERO) & high.cmp_gt(S::ZERO), S::ONE, S::ZERO)
}

pub(super) fn slope_jump<S: Scalar>(side: S, previous: S, next: S) -> S {
    let sign = S::select(side.cmp_gt(S::ZERO), S::ZERO - S::HALF, S::HALF);
    sign * (previous - next)
}

pub(super) fn physical<S: Scalar>(rho: S, pressure: S, vx: S, vy: S, vz: S) -> S {
    let valid = rho.cmp_gt(S::ZERO)
        & pressure.cmp_gt(S::ZERO)
        & (vx * vx + vy * vy + vz * vz).cmp_lt(S::ONE);
    S::select(valid, S::ONE, S::ZERO)
}

fn coefficients<S: Scalar>([left, mid, right]: [S; 3]) -> [S; 3] {
    let square = S::TWO * ((right - mid) - (mid - left));
    [left, (right - left) - square, square]
}

pub(super) fn quadratic<S: Scalar>(samples: [S; 3], time: S) -> S {
    let [base, linear, square] = coefficients(samples);
    base + time * (linear + time * square)
}

pub(super) fn interpolate<S: Scalar>(samples: [S; 3], time: S) -> S {
    let [left, mid, right] = samples;
    let value = quadratic(samples, time);
    let interior = S::select(time.cmp_eq(S::HALF), mid, value);
    let upper = S::select(time.cmp_eq(S::ONE), right, interior);
    S::select(time.cmp_eq(S::ZERO), left, upper)
}

// zero denotes an unused slot. both carriers evaluate every operand of
// select, so inactive denominators are one. the panel owns the open interval.
pub(super) fn crossings<S: Scalar>(samples: [S; 3]) -> [S; 2] {
    let [base, linear, square] = coefficients(samples);
    let discriminant = linear * linear - S::FOUR * base * square;
    let affine = square.cmp_eq(S::ZERO);
    let crosses = !affine & discriminant.cmp_gt(S::ZERO);
    let radical = S::select(crosses, discriminant, S::ZERO).sqrt();
    let signed = S::select(linear.cmp_lt(S::ZERO), -radical, radical);
    let numerator = -S::HALF * (linear + signed);
    let slope = S::select(affine & !linear.cmp_eq(S::ZERO), linear, S::ONE);
    let single = S::select(affine & !linear.cmp_eq(S::ZERO), -base / slope, S::ZERO);
    let first = numerator / S::select(crosses, square, S::ONE);
    let second = base / S::select(crosses, numerator, S::ONE);
    [
        S::select(crosses, first, single),
        S::select(crosses, second, S::ZERO),
    ]
}

// the PLM limiter changes sector at a zero jump or where a limited
// one-sided slope equals the centered slope.
pub(super) fn boundaries<S: Scalar>(left: S, right: S) -> [S; 4] {
    let ratio = S::from_f64(2. * THETA - 1.);
    [left, right, ratio * left - right, ratio * right - left]
}

pub(super) fn sector<S: Scalar>(left: S, right: S) -> S {
    let theta = S::from_f64(THETA);
    let center = (left + right).abs() * S::HALF;
    let upper = theta * right.abs();
    let donor = S::select(center.cmp_le(upper), S::TWO, S::THREE);
    let limited = S::select(
        (theta * left.abs()).cmp_le(center.min(upper)),
        S::ONE,
        donor,
    );
    S::select((left * right).cmp_le(S::ZERO), S::ZERO, limited)
}

pub(super) fn slopes<S: Scalar>(lo: S, mid: S, hi: S) -> [S; 4] {
    let theta = S::from_f64(THETA);
    [
        S::ZERO,
        theta * (mid - lo),
        response(hi, lo),
        theta * (hi - mid),
    ]
}

pub(super) fn times<S: Scalar>(left: S, right: S) -> [S; 3] {
    let mid = mean(left, right);
    let offset = (right - left) * S::HALF * S::from_f64(0.6f64.sqrt());
    [mid - offset, mid, mid + offset]
}

// the interior Gauss samples preserve the integral and first moment.
pub(super) fn endpoints<S: Scalar>(left: S, mid: S, right: S) -> [S; 2] {
    let gauss = S::from_f64(0.6f64.sqrt());
    let center = mid + ((left - mid) + (right - mid)) / (S::TWO * gauss * gauss);
    let radius = (right - left) / (S::TWO * gauss);
    [center - radius, center + radius]
}

pub(super) fn prefix<S: Scalar>(samples: [S; 3], width: S, z: S, start: S, first: S) -> [S; 2] {
    let [base, linear, square] = coefficients(samples);
    let integral = start + width * (base + z * (linear / S::TWO + z * square / S::THREE));
    let moment = first
        + width
            * (start
                + width
                    * (base / S::TWO
                        + z * (linear / S::from_f64(6.) + z * square / S::from_f64(12.))));
    [integral, moment]
}

pub(super) fn projection<S: Scalar>(total: S, moment: S) -> [S; 2] {
    let scaled = S::from_f64(6.) * moment;
    [scaled - S::TWO * total, S::THREE * total - scaled]
}

pub(super) fn midpoint<S: Scalar>(base: S, first: S, second: S, correction: S) -> S {
    S::HALF * (base + first + correction) + S::from_f64(0.25) * second
}

pub(super) fn defect<S: Scalar>(moment: S, time: S, first: S, second: S) -> S {
    moment - time * time * (first * S::HALF + time * second / S::THREE)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sectors_use_upstream_priority_at_both_plm_boundaries() {
        for sign in [-1., 1.] {
            for (left, right, expected) in [
                (-1., 1., 0.),
                (0., 1., 0.),
                (1., 0., 0.),
                (1., 3., 1.),
                (1., 2., 1.),
                (1., 1., 2.),
                (2., 1., 2.),
                (3., 1., 3.),
            ] {
                assert_eq!(sector(sign * left, sign * right), expected);
            }
        }
        assert_eq!(boundaries(1., 2.), [1., 2., 0., 3.]);
        assert_eq!(slopes(1., 2., 4.), [0., 1.5, 1.5, 3.]);
    }

    #[test]
    fn fan_bounds_and_switches_keep_left_priority_at_ties() {
        let waves = [[-0.3_f64, 0.1], [-0.4, 0.2]];
        assert_eq!(envelope(waves), [-0.4, 0.2]);
        for ii in 0..2 {
            assert_eq!(donor(waves[0][ii], waves[1][ii], ii as f64), 1.);
            assert_eq!(donor(waves[1][ii], waves[0][ii], ii as f64), 0.);
            assert_eq!(donor(waves[0][ii], waves[0][ii], ii as f64), 0.);
        }
        assert_eq!(two_sided(-0.4, 0.2), 1.);
        assert_eq!(two_sided(-0.4, 0.), 0.);
        assert_eq!(two_sided(0., 0.2), 0.);
        assert_eq!(slope_jump(0., 2., 5.), -1.5);
        assert_eq!(slope_jump(1., 2., 5.), 1.5);
    }

    #[test]
    fn exact_node_samples_survive_cancellation() {
        let samples = [1e20_f64, -0., 0.125];
        assert_ne!(quadratic(samples, 1.), samples[2]);
        for (time, expected) in [0., 0.5, 1.].into_iter().zip(samples) {
            assert_eq!(interpolate(samples, time).to_bits(), expected.to_bits());
        }
    }

    #[test]
    fn a_linear_switch_has_one_root_and_a_tangent_has_none() {
        assert_eq!(crossings([1., 0., -1.]), [0.5, 0.]);
        assert_eq!(crossings([1., 1., 1.]), [0., 0.]);
        assert_eq!(crossings([1., 0., 1.]), [0., 0.]);
        assert_eq!(crossings([2., 1., 2.]), [0., 0.]);
        assert_eq!(crossings([3., -1., 3.]), [0.75, 0.25]);
        assert_eq!(crossings([-3., 1., -3.]), [0.75, 0.25]);
    }
}
