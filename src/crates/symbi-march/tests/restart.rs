// =============================================================================
// restart.rs
//
// compare accepted clocks and checkpoint numbers across a restart between
// logarithmic output boundaries.
//
// usage:
//  cargo test -p symbi-march --test restart
// =============================================================================

use symbi_march::checkpoint::CheckpointCadence;
use symbi_march::{MarchEnd, advance_clock};

#[test]
fn a_late_checkpoint_preserves_the_next_log_boundary_and_the_root_step_cap() {
    let end = MarchEnd {
        time: 2000.0,
        max_steps: 3,
    };
    let schedule =
        |time, index| CheckpointCadence::new(time, end.time, index, f64::INFINITY, 1.0, 1.0);
    let mut original = schedule(1.0, 0);
    let (saved, step) = advance_clock(1.0, 0, 124.0);
    assert!(100.0 < saved && saved < 1000.0);
    assert!(original.due(saved));
    let index = original.index;
    assert_eq!(index, 1);
    original.advance(saved);

    for cursor in [original, schedule(saved, index)] {
        assert!(!cursor.due(saved));
        let (time, iteration) = advance_clock(saved, step, 874.0);
        assert!(!cursor.due(time));
        assert_eq!(end.remaining(time, iteration), Some(1001.0));
        let (time, iteration) = advance_clock(time, iteration, 1.0);
        assert_eq!(time, 1000.0);
        assert!(cursor.due(time));
        assert_eq!(cursor.index, 2);
        assert_eq!(end.remaining(time, iteration), None);
    }
}
