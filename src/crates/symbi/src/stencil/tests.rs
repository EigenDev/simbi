// =============================================================================
// tests.rs
//
// signed transfer, periodic storage, and domain checks for line stencils.
//
// usage:
//   cargo test -p symbi --lib stencil::
// =============================================================================

use super::*;

#[test]
fn one_face_gives_equal_and_opposite_changes() {
    let rate = diffusion(0.5_f32, 0.25);
    assert_eq!(rate([3.0, 3.0, 1.0]), -16.0);
    assert_eq!(rate([3.0, 1.0, 1.0]), 16.0);
}

#[test]
fn alternating_schedules_transport_an_oriented_pulse_to_the_right() {
    let rate = flux_difference(1.0, |left, _| left);
    let mut line = PeriodicLine::new(&[0.0, 0.0, 0.0, 0.0, 1.0]).unwrap();
    line.step(&rate, 0.5, Schedule::Fused).unwrap();
    assert_eq!(line.values(), [0.25, 0.125, 0.0, 0.0, 0.625]);
    line.step(&rate, 0.5, Schedule::Staged).unwrap();
    assert_eq!(
        line.values(),
        [20.0, 14.0, 4.0, 1.0, 25.0].map(|x| x / 64.0)
    );
}

#[test]
fn a_two_cell_period_wraps_both_directions_to_the_same_neighbor() {
    for schedule in [Schedule::Staged, Schedule::Fused] {
        let mut line = PeriodicLine::new(&[1.0, 0.0]).unwrap();
        line.diffuse(1.0, 1.0, 0.25, schedule).unwrap();
        assert_eq!(line.values(), [0.75, 0.25]);
    }
}

#[test]
fn invalid_inputs_are_refused_before_either_buffer_advances() {
    use LineError::*;
    for values in [&[][..], &[1.0]] {
        assert!(matches!(PeriodicLine::new(values), Err(TooShort)));
    }
    let initial = [2.0, 1.0, 0.0];
    let mut line = PeriodicLine::new(&initial).unwrap();
    for schedule in [Schedule::Staged, Schedule::Fused] {
        for bad in [f64::NAN, f64::NEG_INFINITY, f64::INFINITY, -1.0, 0.0] {
            assert_eq!(line.diffuse(0.0, bad, 0.25, schedule), Err(Spacing));
            assert_eq!(line.diffuse(0.0, 1.0, bad, schedule), Err(Timestep));
            assert_eq!(line.step(|_| panic!(), bad, schedule), Err(Timestep));
            if bad != 0.0 {
                assert_eq!(line.diffuse(bad, 1.0, 0.25, schedule), Err(Diffusivity));
            }
        }
        assert_eq!(line.diffuse(1.0, 0.5, 0.25, schedule), Err(DiffusionLimit));
        assert_eq!(line.values(), initial);
    }
}
