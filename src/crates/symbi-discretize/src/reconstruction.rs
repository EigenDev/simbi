// =============================================================================
// reconstruction.rs
//
// reconstruct both sides of a face from ordered cell averages. the stencil
// runs from low to high coordinate with the face between the middle cells.
//
// usage:
//   let (left, right) = plm([0.0, 1.0, 4.0, 5.0], 2.0);
// =============================================================================

use symbi_carrier::Scalar;

fn minmod3<S: Scalar>(x: S, y: S, z: S) -> S {
    let mn = x.min(y).min(z);
    let mx = x.max(y).max(z);
    let all_pos = mn.cmp_gt(S::ZERO);
    let all_neg = mx.cmp_lt(S::ZERO);
    S::select(all_pos, mn, S::select(all_neg, mx, S::ZERO))
}

/// harmonic slope for same-sign jumps. the guarded sum keeps the
/// discarded branch finite when both branches are evaluated.
pub(crate) fn van_leer<S: Scalar>(dl: S, dr: S) -> S {
    let prod = dl * dr;
    let pos = prod.cmp_gt(S::ZERO);
    let denom = S::select(pos, dl + dr, S::ONE);
    let two = S::ONE + S::ONE;
    S::select(pos, two * prod / denom, S::ZERO)
}

/// one-sided jumps and their monotonized central slope.
fn jumps<S: Scalar>([left, center, right]: [S; 3], theta: S) -> (S, S, S) {
    let a = center - left;
    let b = right - center;
    let mc = minmod3(a * theta, S::HALF * (a + b), b * theta);
    (a, b, mc)
}

/// the CT trace evaluates the selector before the harmonic slope.
pub(crate) fn limited_slope<S: Scalar>(q: [S; 3], theta: S) -> S {
    let (a, b, mc) = jumps(q, theta);
    S::select(theta.cmp_lt(S::ZERO), van_leer(a, b), mc)
}

/// the direct HLL transverse stencil always uses the end-to-end
/// difference and minmod, including for negative theta.
pub(crate) fn hll_slope<S: Scalar>([left, center, right]: [S; 3], theta: S) -> S {
    minmod3(
        (center - left) * theta,
        S::HALF * (right - left),
        (right - center) * theta,
    )
}

/// piecewise linear states at the common face. zero theta selects
/// constant states, positive theta generalized minmod, negative van Leer.
///
/// ```
/// use symbi_discretize::reconstruction::plm;
/// assert_eq!(plm([0., 1., 4., 5.], 2.), (2., 3.));
/// ```
pub fn plm<S: Scalar>([a, b, c, d]: [S; 4], theta: S) -> (S, S) {
    // gas kernels trace the harmonic slope before the selector.
    let slope = |q| {
        let (dl, dr, mc) = jumps(q, theta);
        let harmonic = van_leer(dl, dr);
        S::select(theta.cmp_lt(S::ZERO), harmonic, mc)
    };
    let left = b + S::HALF * slope([a, b, c]);
    let right = c - S::HALF * slope([b, c, d]);
    (left, right)
}

/// extremum-preserving piecewise parabolic states at the common face.
/// the low cell contributes its right interface and the high cell its left.
pub fn ppm<S: Scalar>([a, b, c, d, e, f]: [S; 6]) -> (S, S) {
    let (_, left) = ppm_cell_interfaces_ep(a, b, c, d, e);
    let (right, _) = ppm_cell_interfaces_ep(b, c, d, e, f);
    (left, right)
}

/// monotonized ppm interface pair `(a_l, a_r)` for the cell holding `vc` (colella &
/// woodward 1984): 4th-order interface values from the 5-cell stencil, clamped to the
/// neighbor range (the raw stencil overshoots at discontinuities), flattened at a local
/// extremum, with the sequential left-then-right overshoot correction. the right
/// correction reads the corrected left value; diff/curv read the pre-correction
/// interfaces. coarse-fine transfer flattens a local extremum.
pub(crate) fn ppm_cell_interfaces<S: Scalar>(vm2: S, vm1: S, vc: S, vp1: S, vp2: S) -> (S, S) {
    let two = S::ONE + S::ONE;
    // half belongs to the prolongation's sub-cell average; constructing it here holds the
    // traced node order of the prolongation kernel fixed (hash-consed ids are assigned at
    // first construction).
    let _half = S::ONE / two;
    let three = S::THREE;
    let six = S::from_f64(6.0);
    let seven = S::from_f64(7.0);
    let twelve_inv = S::ONE / S::from_f64(12.0);

    let u_l = (seven * (vm1 + vc) - (vm2 + vp1)) * twelve_inv;
    let u_r = (seven * (vc + vp1) - (vm1 + vp2)) * twelve_inv;

    // clamp interface values to the neighbor range before monotonizing. the
    // 4th-order stencil overshoots at discontinuities.
    let u_l = u_l.max(vm1.min(vc)).min(vm1.max(vc));
    let u_r = u_r.max(vc.min(vp1)).min(vc.max(vp1));

    // monotonicity: flatten at a local extremum, else correct overshoots.
    let extremum = ((u_r - vc) * (vc - u_l)).cmp_le(S::ZERO);
    let diff = u_r - u_l;
    let curv = six * (vc - (u_l + u_r) / two);
    let a_l = S::select(
        (diff * curv).cmp_gt(diff * diff),
        three * vc - two * u_r,
        u_l,
    );
    let a_r = S::select(
        (diff * curv).cmp_lt(S::ZERO - diff * diff),
        three * vc - two * a_l,
        u_r,
    );
    let a_l = S::select(extremum, vc, a_l);
    let a_r = S::select(extremum, vc, a_r);
    (a_l, a_r)
}

/// extremum-preserving ppm interface pair (colella & sekora 2008): identical to
/// `ppm_cell_interfaces` away from extrema (4th-order interfaces, neighbor-range clamp,
/// sequential overshoot correction), but the cell holding a smooth extremum keeps a
/// limited parabola instead of flattening to a constant. flattening every smooth
/// extremum caps the scheme's L1 convergence at second order. the crest cell injects
/// an O(h^2) error stream each step. and in sustained turbulence, where velocity
/// extrema fill the box, it is a first-order dissipation mechanism. the extremum
/// parabola is rescaled by the limited second derivative: same-signed over the
/// {left, centered, right, interface-implied} candidates -> scale by
/// `min(|d2_faces|, 1.25 min(|d2_l|, |d2_c|, |d2_r|)) / |d2_faces|` (in [0, 1]);
/// mixed signs (a genuine discontinuity or odd-even noise) -> zero, which reproduces the
/// flatten, so shocked cells behave exactly as the cw84 form.
pub(crate) fn ppm_cell_interfaces_ep<S: Scalar>(vm2: S, vm1: S, vc: S, vp1: S, vp2: S) -> (S, S) {
    let two = S::ONE + S::ONE;
    let half = S::ONE / two;
    let three = S::THREE;
    let six = S::from_f64(6.0);
    let seven = S::from_f64(7.0);
    let twelve_inv = S::ONE / S::from_f64(12.0);
    let mag = |x: S| x.max(S::ZERO - x);
    let c_ep = S::from_f64(1.25);

    let u_l = (seven * (vm1 + vc) - (vm2 + vp1)) * twelve_inv;
    let u_r = (seven * (vc + vp1) - (vm1 + vp2)) * twelve_inv;

    // an interface value outside its neighbor-average range is legitimate on smooth
    // data whenever the profile's extremum sits near the interface. the point value
    // there exceeds both adjacent averages by O(h^2), so the plain neighbor-range
    // clamp is itself a second-order error source. instead rebuild the out-of-range
    // value from `u = (a_j + a_{j+1})/2 - d2/6` with the second derivative limited
    // over the same-signed {interface-implied, left, right} candidates; mixed signs
    // (a genuine jump) zero the curvature and leave the neighbor mean.
    let iface = |am1: S, a0: S, ap1: S, ap2: S, u_raw: S| -> S {
        let out = ((u_raw - a0) * (ap1 - u_raw)).cmp_lt(S::ZERO);
        let d2 = three * (a0 - two * u_raw + ap1);
        let d2_l = am1 - two * a0 + ap1;
        let d2_r = a0 - two * ap1 + ap2;
        let lim_mag = mag(d2).min(c_ep * mag(d2_l).min(mag(d2_r)));
        let signed = S::select(d2.cmp_lt(S::ZERO), S::ZERO - lim_mag, lim_mag);
        let lo = d2.min(d2_l).min(d2_r);
        let hi = d2.max(d2_l).max(d2_r);
        let lim = S::select(
            lo.cmp_gt(S::ZERO),
            signed,
            S::select(hi.cmp_lt(S::ZERO), signed, S::ZERO),
        );
        let corrected = (a0 + ap1) * half - lim / six;
        S::select(out, corrected, u_raw)
    };
    let u_l = iface(vm2, vm1, vc, vp1, u_l);
    let u_r = iface(vm1, vc, vp1, vp2, u_r);

    // the two-clause extremum test: face-implied ((u_r - a)(a - u_l) <= 0) or
    // cell-average ((a_{j+1} - a)(a - a_{j-1}) <= 0). the second clause catches the
    // cell whose extremum sits at an interface, where the face-implied product is
    // merely zero-adjacent and the cw84 overshoot arm would inject an O(h^2) face.
    let ext_faces = ((u_r - vc) * (vc - u_l)).cmp_le(S::ZERO);
    let ext_cells = ((vp1 - vc) * (vc - vm1)).cmp_le(S::ZERO);
    let one_if = |m: S::Mask| S::select(m, S::ONE, S::ZERO);
    let extremum = (one_if(ext_faces) + one_if(ext_cells)).cmp_gt(S::ZERO);

    // the non-extremum arm: the cw84 sequential overshoot correction.
    let diff = u_r - u_l;
    let curv = six * (vc - (u_l + u_r) / two);
    let a_l = S::select(
        (diff * curv).cmp_gt(diff * diff),
        three * vc - two * u_r,
        u_l,
    );
    let a_r = S::select(
        (diff * curv).cmp_lt(S::ZERO - diff * diff),
        three * vc - two * a_l,
        u_r,
    );

    // the extremum arm: limited-second-derivative rescale of the face-implied parabola.
    // the h^2 factors cancel in the ratio, so every d2 is an undivided difference.
    let d2 = six * (u_l + u_r - two * vc);
    let d2_c = vm1 - two * vc + vp1;
    let d2_l = vm2 - two * vm1 + vc;
    let d2_r = vc - two * vp1 + vp2;
    let d2_min = d2.min(d2_c).min(d2_l).min(d2_r);
    let d2_max = d2.max(d2_c).max(d2_l).max(d2_r);
    let mag = |x: S| x.max(S::ZERO - x);
    let c_ep = S::from_f64(1.25);
    let d2_lim_mag = mag(d2).min(c_ep * mag(d2_l).min(mag(d2_c)).min(mag(d2_r)));
    // |d2_lim| <= |d2| by construction, so the ratio lies in [0, 1]. a vanishing d2
    // satisfies neither strict-sign test (d2_min <= 0 <= d2_max) and takes the zero
    // arm; the denominator guard only keeps the unselected arm finite.
    let denom = S::select(mag(d2).cmp_gt(S::ZERO), mag(d2), S::ONE);
    let ratio = d2_lim_mag / denom;
    let scale = S::select(
        d2_min.cmp_gt(S::ZERO),
        ratio,
        S::select(d2_max.cmp_lt(S::ZERO), ratio, S::ZERO),
    );
    let e_l = vc + (u_l - vc) * scale;
    let e_r = vc + (u_r - vc) * scale;

    (S::select(extremum, e_l, a_l), S::select(extremum, e_r, a_r))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_face_has_two_independently_limited_states() {
        let q = [0., 1., 4., 5.];
        assert_eq!(plm(q, 0.), (1., 4.));
        assert_eq!(plm(q, 1.), (1.5, 3.5));
        assert_eq!(plm(q, 2.), (2., 3.));
        assert_eq!(plm(q, -1.), (1.75, 3.25));
        assert_eq!(plm([5., 4., 1., 0.], -1.), (3.25, 1.75));
        assert_eq!(plm([0., 1., 0., 1.], -1.), (1., 0.));
    }

    #[test]
    fn transverse_hll_retains_its_limiter_and_rounding() {
        assert_eq!(hll_slope([0., 1., 4.], -1.), 0.);
        assert_eq!(limited_slope([0., 1., 4.], -1.), 1.5);
        let q = [-0.3_f64, 0.1, 0.6];
        let value = |slope: f64| (q[1] + 0.5 * slope).to_bits();
        assert_eq!(value(limited_slope(q, 2.)), 0x3fd4_cccc_cccc_cccd);
        assert_eq!(value(hll_slope(q, 2.)), 0x3fd4_cccc_cccc_cccc);
    }

    #[test]
    fn evolution_resolves_a_smooth_minimum_and_transfer_flattens_it() {
        // averages of 12 x^2 over unit cells centered on integers.
        assert_eq!(ppm([49., 13., 1., 13., 49., 109.]), (3., 3.));
        assert_eq!(ppm_cell_interfaces(49., 13., 1., 13., 49.), (1., 1.));
        assert_eq!(ppm([1_f32, 1., 1., 4., 4., 4.]), (1., 4.));
    }
}
