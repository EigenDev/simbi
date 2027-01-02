// =============================================================================
// mechanical_column.rs
//
// construct a stationary column on the unit interval from density and potential.
// usage:
//   let column = mechanical_column(n, density, phi, |rho| rho.powf(gamma));
// =============================================================================

/// integrate dp = -rho dphi from the outer cell inward. at each shared
/// face the two piecewise constant density segments meet at one pressure
/// (Kaeppeli & Mishra, A&A 587, A94, 2016).
pub(super) fn mechanical_column(
    cells: usize,
    density: impl Fn(f64) -> f64,
    phi: impl Fn(f64) -> f64,
    outer_pressure: impl FnOnce(f64) -> f64,
) -> Vec<(f64, f64)> {
    assert!(cells > 0);
    let width = 1.0 / cells as f64;
    let center = |ii: usize| (ii as f64 + 0.5) * width;
    let mut column: Vec<_> = (0..cells).map(|ii| (density(center(ii)), 0.)).collect();
    let last = cells - 1;
    column[last].1 = outer_pressure(column[last].0);
    for ii in (0..last).rev() {
        let face = phi((ii + 1) as f64 * width);
        column[ii].1 = column[ii + 1].1
            + column[ii + 1].0 * (phi(center(ii + 1)) - face)
            + column[ii].0 * (face - phi(center(ii)));
    }
    assert!(
        column.iter().all(|&(rho, pressure)| {
            rho.is_finite() && pressure.is_finite() && rho > 0. && pressure > 0.
        }),
        "the mechanical column must be physically admissible"
    );
    column
}
