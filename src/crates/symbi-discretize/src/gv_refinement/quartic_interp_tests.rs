// =============================================================================
// quartic_interp_tests.rs
//
// quartic interp tests checks for graph value refinement.
//
// usage:
//   cargo test -p symbi-discretize --lib quartic_interp_tests::
// =============================================================================

use super::quartic_interp;

// exact cell average of sin(tau x) over a width-h cell centered at x
fn avg(x: f64, h: f64) -> f64 {
    let tau = std::f64::consts::TAU;
    (tau * x).sin() * (tau * h / 2.0).sin() / (tau * h / 2.0)
}

/// smooth data: away from the sine's inflection cells — where the undivided
/// second differences change sign and the hybrid deliberately takes the
/// monotonized O(h^3) fallback (a per-parent switch, so sibling children
/// stay conservative) — the half-cell child averages converge at the
/// degree-4 fit's O(h^5), halving h cuts the error ~32x. the fallback set
/// must stay confined to the sign-change cells: a detector that widened
/// would silently drag the whole transfer to third order.
#[test]
fn children_are_fifth_order_on_smooth_averages_away_from_inflections() {
    let sweep = |h: f64| -> (f64, usize) {
        let n = (1.0 / h) as usize;
        let mut worst = 0.0_f64;
        let mut fallback_cells = 0usize;
        for kk in 0..n {
            let xc = (kk as f64 + 0.5) * h;
            let v: Vec<f64> = (-2..=2).map(|o| avg(xc + o as f64 * h, h)).collect();
            let d2 = [
                v[0] - 2.0 * v[1] + v[2],
                v[1] - 2.0 * v[2] + v[3],
                v[2] - 2.0 * v[3] + v[4],
            ];
            let d2_lo = d2.iter().cloned().fold(f64::INFINITY, f64::min);
            let d2_hi = d2.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            if !(d2_lo > 0.0 || d2_hi < 0.0) {
                fallback_cells += 1;
                continue;
            }
            for (lo, hi) in [(0.0, 0.5), (0.5, 1.0)] {
                let got: f64 = quartic_interp(v[0], v[1], v[2], v[3], v[4], lo, hi, 2.0);
                let xa = xc - h / 2.0 + lo * h;
                let xb = xc - h / 2.0 + hi * h;
                let exact = avg((xa + xb) / 2.0, xb - xa);
                worst = worst.max((got - exact).abs());
            }
        }
        (worst, fallback_cells)
    };
    let (e1, f1) = sweep(1.0 / 32.0);
    let (e2, f2) = sweep(1.0 / 64.0);
    // the sine has two inflections; each sign change straddles at most two cells.
    assert!(
        f1 <= 4 && f2 <= 4,
        "the fallback detector fired on {f1}/{f2} cells; it must stay confined to \
         the sign-change neighborhood of the two inflections"
    );
    let ratio = e1 / e2;
    assert!(
        ratio > 24.0,
        "quartic children are not ~5th order away from inflections: \
         err(1/32)={e1:.3e}, err(1/64)={e2:.3e}, ratio={ratio:.2} (expect ~32)"
    );
}

/// conservation: the two half-cell children average back to the parent to
/// roundoff, on data arbitrary enough that nothing cancels by symmetry.
#[test]
fn children_conserve_the_parent_average() {
    let v: [f64; 5] = [0.3, 1.7, 0.9, -0.4, 2.2];
    let lo: f64 = quartic_interp(v[0], v[1], v[2], v[3], v[4], 0.0, 0.5, 2.0);
    let hi: f64 = quartic_interp(v[0], v[1], v[2], v[3], v[4], 0.5, 1.0, 2.0);
    let resid = (0.5 * (lo + hi) - v[2]).abs();
    assert!(
        resid < 1e-14,
        "children do not conserve the parent: resid {resid:e}"
    );
}

/// a jump inside the stencil mixes the second-difference signs: the value
/// must equal the monotonized parabolic fallback exactly (the raw quartic
/// rings by ~13% here, so the fallback is what the kernel emits).
#[test]
fn falls_back_to_the_monotonized_parabola_at_a_jump() {
    let v: [f64; 5] = [1.0, 1.0, 1.0, 0.1, 0.1];
    for (lo, hi) in [(0.0, 0.5), (0.5, 1.0)] {
        let got: f64 = quartic_interp(v[0], v[1], v[2], v[3], v[4], lo, hi, 2.0);
        let ppm: f64 = super::ppm_interp(v[0], v[1], v[2], v[3], v[4], lo, hi, 2.0);
        assert_eq!(
            got.to_bits(),
            ppm.to_bits(),
            "jump stencil did not take the monotonized fallback"
        );
    }
}
