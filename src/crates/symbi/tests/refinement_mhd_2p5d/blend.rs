// =============================================================================
// blend.rs
//
// combine a forward Euler candidate with the step entry in the source-free
// Cartesian RMHD reference. the face fields follow the stage EMF history.
//
// usage:
//   blend::finish(store);
// =============================================================================

use super::Store;

/// the final SSP-RK3 weight on the step entry is one third. on each
/// half-line the difference stays finite. across zero the two weighted
/// values have opposite signs and their sum stays finite.
fn last_stage(entry: f64, euler: f64) -> f64 {
    if entry.is_sign_negative() == euler.is_sign_negative() {
        euler + (entry - euler) * (1.0 / 3.0)
    } else {
        entry * (1.0 / 3.0) + euler * (2.0 / 3.0)
    }
}

pub(super) fn finish(store: &Store) {
    let magnetic = store.fields.mhd.as_ref().unwrap();
    let mut entry = store.workspace.u_n.exchange_fields();
    let mut candidate = store.fields.cons.exchange_fields();
    assert_eq!((entry.len(), candidate.len()), (5, 5));
    entry.push(&magnetic.bcell_n[2]);
    candidate.push(&magnetic.bcell[2]);
    for (old, field) in entry.into_iter().zip(candidate) {
        for cell in store.geom.interior.iter() {
            let value = last_stage(*old.at(cell), *field.at(cell));
            assert!(value.is_finite());
            field.set(cell, value);
        }
    }
}

#[test]
fn final_blend_preserves_fixed_points_and_weights_the_euler_candidate_twice() {
    for value in [0.0, f64::from_bits(1), 0.1, 3.5, 36.0, f64::MAX] {
        for sign in [-1.0, 1.0] {
            let input = sign * value;
            assert_eq!(last_stage(input, input), input);
        }
    }
    assert_eq!(last_stage(1.0, 4.0), 3.0);
    assert_eq!(last_stage(-4.0, -1.0), -2.0);
    assert_eq!(last_stage(-2.0, 1.0), 0.0);
    assert!(last_stage(-f64::MAX, f64::MAX).is_finite());
}
