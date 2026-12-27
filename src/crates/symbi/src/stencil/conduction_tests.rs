// =============================================================================
// conduction_tests.rs
//
// directional heat flux, mixed derivatives and admissible step inputs.
//
// usage:
//   cargo test -p symbi --lib stencil::conduction_tests
// =============================================================================

use super::*;

#[test]
fn a_tangential_gradient_transfers_heat_between_equal_temperature_cells() {
    let column = [1.0, 2.25, 3.5];
    let grad = face_gradient([0.5, 0.25], column, column);
    assert_eq!(grad, [0.0, 5.0]);
    let q = Conduction::new(6.0, 1.0, [3.0, 4.0]).unwrap().flux(grad);
    assert_eq!(q, [-12.0, -21.0]);
    assert_eq!(
        q,
        Conduction::new(6.0, 1.0, [-6.0, -8.0]).unwrap().flux(grad)
    );
    assert_eq!(q[0] * grad[0] + q[1] * grad[1], -105.0);
    let transfer = 1.5 * q[0];
    let rates = [-transfer / 2.0, transfer / 3.0];
    assert_eq!(rates, [9.0, -6.0]);
    assert_eq!(2.0 * rates[0] + 3.0 * rates[1], 0.0);
}

#[test]
fn direction_is_independent_of_strength_even_at_extreme_scales() {
    let gradient = [1.0, 1.0];
    for strength in [f64::from_bits(1), 1.0, f64::MAX] {
        let heat = Conduction::new(2.0, 0.0, [strength; 2]).unwrap();
        let q = heat.flux(gradient);
        assert!(q.iter().all(|x: &f64| (x + 2.0).abs() < 1e-15));
        assert_eq!(heat.flux([1.0, -1.0]), [0.0; 2]);
    }
}

#[test]
fn isotropic_transport_is_the_sum_of_two_scalar_rates() {
    let rows = [[4.0, 2.0, 6.0], [3.0, 1.0, 8.0], [7.0, 5.0, 9.0]];
    let heat = Conduction::new(2.0, 2.0, [3.0, 4.0]).unwrap();
    let rate = transport_2d([0.5, 0.25], |g| heat.flux(g));
    let x = diffusion(2.0, 0.5)(rows[1]);
    let y = diffusion(2.0, 0.25)(rows.map(|row| row[1]));
    assert_ne!(x, y);
    assert_eq!(rate(rows), x + y);
    let mut changed = rows;
    changed[0][2] += 3.0;
    assert_eq!(rate(changed), rate(rows));
}

#[test]
fn the_mixed_derivative_changes_sign_under_one_reflection() {
    // T = x y has zero pure second derivatives and unit mixed derivative.
    let rows = [[0.125, 0.0, -0.125], [0.0; 3], [-0.125, 0.0, 0.125]];
    for sign in [-1.0_f64, 1.0] {
        let heat = Conduction::new(6.0, 1.0, [3.0, sign * 4.0]).unwrap();
        let rate = transport_2d([0.5, 0.25], |g| heat.flux(g));
        assert!((rate(rows) - sign * 4.8).abs() < 1e-14);
        assert_eq!(rate([[3.0; 3]; 3]), 0.0);
    }
}

#[test]
fn both_axes_and_the_larger_conductivity_set_the_limit() {
    let initial = [1.0, -1.0, -1.0, 1.0];
    let mut plane = PeriodicPlane::new([2, 2], &initial).unwrap();
    let spacing = [0.25, 0.125];
    let limit = 1.0 / 960.0;
    for [a, b] in [[6.0, 1.0], [1.0, 6.0], [6.0, 6.0]] {
        let heat = Conduction::new(a, b, [1.0, 0.0]).unwrap();
        assert_eq!(heat.timestep_limit(spacing).unwrap(), limit);
        assert_eq!(
            plane.conduct(heat, spacing, limit.next_up()),
            Err(StencilError::ConductionLimit)
        );
        assert_eq!(plane.values(), initial);
    }
    let isotropic = Conduction::new(6.0, 6.0, [1.0, 0.0]).unwrap();
    plane.conduct(isotropic, spacing, limit).unwrap();
    assert_eq!(plane.values(), initial);
    let insulated = Conduction::new(0.0, 0.0, [1.0, 0.0]).unwrap();
    assert_eq!(insulated.timestep_limit(spacing).unwrap(), f64::INFINITY);
    plane.conduct(insulated, spacing, f64::MAX).unwrap();
    assert_eq!(plane.values(), initial);
}

#[test]
fn invalid_inputs_are_refused_before_advancing() {
    use StencilError::*;
    for shape in [[1, 6], [6, 1], [2, 4], [usize::MAX, 2]] {
        assert!(matches!(
            PeriodicPlane::new(shape, &[0.0; 6]),
            Err(PlaneShape)
        ));
    }
    let initial = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let mut plane = PeriodicPlane::new([3, 2], &initial).unwrap();
    let heat = Conduction::new(6.0, 1.0, [3.0, 4.0]).unwrap();
    assert!(matches!(
        Conduction::new(1.0, 1.0, [0.0, -0.0]),
        Err(FieldDirection)
    ));
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(plane.conduct(heat, [1.0; 2], bad), Err(Timestep));
        assert_eq!(plane.step(|_| panic!(), bad), Err(Timestep));
        for pair in [[bad, 1.0], [1.0, bad]] {
            assert_eq!(plane.conduct(heat, pair, 0.001), Err(Spacing));
            if !bad.is_finite() {
                assert!(matches!(
                    Conduction::new(6.0, 1.0, pair),
                    Err(FieldDirection)
                ));
            }
            if bad != 0.0 {
                assert!(matches!(
                    Conduction::new(pair[0], pair[1], [1.0, 0.0]),
                    Err(Conductivity)
                ));
            }
        }
    }
    assert_eq!(plane.values(), initial);
}

#[test]
fn a_field_along_x_transports_each_row_as_an_independent_periodic_line() {
    let initial = [1.0, 0.0, 0.0, 0.0, 0.0, 2.0, 4.0, 1.0, 0.0, 3.0];
    let mut checked = PeriodicPlane::new([5, 2], &initial).unwrap();
    let mut custom = PeriodicPlane::new([5, 2], &initial).unwrap();
    let mut rows = initial
        .chunks_exact(5)
        .map(|row| PeriodicLine::new(row).unwrap())
        .collect::<Vec<_>>();
    let heat = Conduction::new(2.0, 0.0, [5.0, 0.0]).unwrap();
    let spacing = [0.5, 0.25];
    let rate = transport_2d(spacing, |[gx, _]| [-2.0 * gx, 0.0]);
    let dt = 1.0 / 128.0;
    for _ in 0..4 {
        checked.conduct(heat, spacing, dt).unwrap();
        custom.step(&rate, dt).unwrap();
        for (line, row) in rows.iter_mut().zip(checked.values().chunks_exact(5)) {
            line.diffuse(2.0, spacing[0], dt, Schedule::Staged).unwrap();
            assert_eq!(row, line.values());
        }
        assert_eq!(checked.values(), custom.values());
    }
    assert!(checked.values()[4] > 0.0);
}
