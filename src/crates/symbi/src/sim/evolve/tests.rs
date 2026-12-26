// =============================================================================
// tests.rs
//
// evolve checks.
//
// usage:
//   cargo test -p symbi --lib tests::
// =============================================================================

#[test]
fn nan_locator_pinpoints_the_poisoned_cell() {
    use crate::prelude::*;
    let sim = SimCpu::<Newtonian, 1, Cartesian, IdealGas<f64>>::build(
        Newtonian,
        IdealGas { gamma: 1.4 },
        Cartesian,
    )
    .cells([8])
    .bounds([0.0], [1.0])
    .finish()
    .unwrap();
    sim.seed_cells(|_| Prim::adiabatic(Density(1.0), Tensor::new([0.0]), Pressure(1.0)));
    // a clean conserved field has no non-finite cell.
    assert_eq!(super::report_first_nonfinite_cell(&sim), None);
    // poison one interior cell's conserved density; the locator returns exactly it.
    let bad = sim.geom.interior.iter().nth(3).expect("8 interior cells");
    sim.fields.cons.den.view_mut().set(bad, f64::NAN);
    assert_eq!(super::report_first_nonfinite_cell(&sim), Some(bad));
}
