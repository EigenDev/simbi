// =============================================================================
// tests.rs
//
// conservation ledger checks.
//
// usage:
//   cargo test -p symbi-sim --lib tests::
// =============================================================================

use super::*;

#[test]
fn concurrent_runs_keep_their_own_receipt_selection() {
    request(false);
    std::thread::spawn(|| {
        request(true);
        assert_eq!(requested_status(), Ok(()));
    })
    .join()
    .unwrap();
    assert_eq!(requested_status(), Err(DISABLED.to_owned()));
}

fn rates(mass: f64) -> [[Transport; 2]; 3] {
    let mut r = [[Transport::default(); 2]; 3];
    r[0][1] = Transport { mass, angular_momentum: 2.0 * mass, energy: 3.0 * mass, mass_in: 4.0 * mass };
    r
}

#[test]
fn a_retried_step_leaves_the_accepted_totals_and_enters_the_attempted() {
    let scope = open_scope();
    record_stage(&rates(1.0), 0.5);
    record_extremes(Extreme { value: 2.0, cell: [1, 2, 0] }, Extreme { value: -1.0, cell: [3, 4, 0] });
    step_discard();
    record_stage(&rates(1.0), 0.25);
    record_viscous(&ViscousReceipt { torque_in: 1.0, work_in: 2.0, energy_change: 2.0, kinetic_change: 0.5, angular_momentum_change: 1.0 });
    step_commit();
    let accepted = scope.accepted();
    drop(scope);
    let (attempted, _) = ledger_report();
    assert_eq!(accepted.outflow[0][1], Transport { mass: 0.25, angular_momentum: 0.5, energy: 0.75, mass_in: 1.0 });
    assert_eq!(attempted.outflow[0][1].mass, 0.75);
    assert_eq!(accepted.stages, 1);
    assert_eq!(attempted.stages, 2);
    assert_eq!(accepted.lowest_specific_internal, Extreme::default(), "a discarded stage's extreme reached the accepted totals");
    assert_eq!(attempted.lowest_specific_internal.cell, [3, 4, 0]);
    assert_eq!(accepted.viscous_heating, 1.5);
    assert_eq!(accepted.viscous_work_in, 2.0);
}

#[test]
fn the_totals_survive_their_flat_form_and_a_restart_continues_them() {
    let scope = open_scope();
    record_stage(&rates(0.125), 1.0);
    record_extremes(Extreme { value: 0.5, cell: [7, 8, 0] }, Extreme { value: f64::NAN, cell: [9, 1, 0] });
    record_viscous(&ViscousReceipt { torque_in: -1.0, work_in: 0.25, energy_change: 0.25, kinetic_change: -0.5, angular_momentum_change: -1.0 });
    step_commit();
    let first = scope.accepted();
    drop(scope);
    assert!(scope_was_opened() && !scope_is_open(), "a closed scope leaves its run's totals readable");
    // the bit patterns: the totals hold a NaN extreme, which compares unequal to itself
    let bits = |l: &ConservationLedger| to_values(l).iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&ledger_report().1), bits(&first), "the totals after the scope closed");
    let values = to_values(&first);
    assert_eq!(values.len(), VALUES);
    let back = from_values(&values);
    assert_eq!(back.outflow, first.outflow);
    assert_eq!(back.lowest_density, first.lowest_density);
    assert!(back.lowest_specific_internal.value.is_nan() && back.lowest_specific_internal.cell == [9, 1, 0]);
    set_restart_seed(back);
    let resumed = open_scope_from(take_restart_seed().expect("the seed"));
    assert!(take_restart_seed().is_none(), "the seed is taken once");
    record_stage(&rates(0.125), 1.0);
    step_commit();
    assert_eq!(resumed.accepted().outflow[0][1].mass, 0.25);
    assert_eq!(resumed.accepted().stages, 2);
    drop(resumed);
}

// two participants' parts, handed over as words and merged, close as the stage one participant
// holding both parts closes: the same totals, minima and corrected cells, bit for bit
#[test]
fn two_participants_parts_merge_into_the_stage_one_participant_books() {
    fn wall(seed: f64) -> WallSums {
        let sum = |values: &[f64]| {
            let mut s = ExactSum::new();
            values.iter().for_each(|v| s.add(*v));
            s
        };
        WallSums {
            mass: sum(&[seed, 1e-17 * seed, -0.3]),
            mass_in: sum(&[0.25 * seed]),
            energy: sum(&[1e16, seed, -1e16]),
            angular_momentum: sum(&[seed / 3.0]),
            potential: sum(&[-seed / 7.0]),
        }
    }
    // the first part owns the low radial wall and a share of the high polar one; the second
    // the high radial wall and the rest of the polar one
    let book = |part: usize| {
        if part == 0 {
            book_stage_walls(StageWalls::Sums(vec![(0, 0, wall(1.1)), (1, 1, wall(0.4))]), 0.125);
            book_stage_extremes(Extreme { value: 0.5, cell: [3, 2, 0] }, Extreme { value: 0.25, cell: [1, 1, 0] });
            book_stage_correction(&[[4, 2, 0]]);
        } else {
            book_stage_walls(StageWalls::Sums(vec![(0, 1, wall(2.3)), (1, 1, wall(0.9))]), 0.125);
            book_stage_extremes(Extreme { value: 0.5, cell: [9, 1, 0] }, Extreme { value: 0.75, cell: [8, 5, 0] });
            book_stage_correction(&[[11, 6, 0], [-1, 6, 0]]);
        }
    };
    let (together, together_cells) = std::thread::spawn(move || {
        let _scope = open_scope();
        book(0);
        book(1);
        close_stage();
        step_commit();
        (to_values(&ledger_report().1), corrections_report())
    })
    .join()
    .unwrap();
    let (merged, merged_cells) = std::thread::spawn(move || {
        let _scope = open_scope();
        book(0);
        let first = take_stage_part();
        assert!(!stage_is_open(), "the part was taken");
        book(1);
        let second = take_stage_part();
        assert_eq!((stage_part_corrected(&first.fixed), stage_part_corrected(&second.fixed)), (1, 2));
        let cells: Vec<u64> = first.cells.iter().chain(&second.cells).copied().collect();
        put_merged_stage(&[&first.fixed, &second.fixed], &cells).unwrap();
        close_stage();
        step_commit();
        (to_values(&ledger_report().1), corrections_report())
    })
    .join()
    .unwrap();
    // the compact form each participant leaves with the one that books merges to the same stage
    let (compact, compact_cells, lengths) = std::thread::spawn(move || {
        let _scope = open_scope();
        book(0);
        let first = take_stage_part().compact();
        book(1);
        let second = take_stage_part().compact();
        // the stage's own sums write the same words
        book(0);
        assert_eq!(take_stage_compact(), (first.clone(), 3));
        book(1);
        assert_eq!(take_stage_compact(), (second.clone(), 6));
        // a participant whose tiles touch no wall and corrected nothing leaves its head and minima
        book_stage_walls(StageWalls::Sums(vec![]), 0.125);
        book_stage_extremes(Extreme { value: 0.9, cell: [5, 5, 0] }, Extreme { value: 0.8, cell: [5, 5, 0] });
        book_stage_correction(&[]);
        let inner = take_stage_part().compact();
        let lengths = (first.len(), second.len(), inner.len());
        put_merged_compact_stage(&[first, second, inner]).unwrap();
        close_stage();
        step_commit();
        (to_values(&ledger_report().1), corrections_report(), lengths)
    })
    .join()
    .unwrap();
    assert_eq!(compact.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), together.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    assert_eq!(compact_cells, together_cells);
    assert_eq!(lengths.2, 13, "a part without walls or corrected cells is its head and its minima");
    assert!(lengths.0 < 120 && lengths.1 < 120, "two walls of five sums and the cells took {lengths:?} words against {STAGE_PART_WORDS}");
    assert!(StagePart::from_compact(&[0, 0, 0, 0]).is_err() && StagePart::from_compact(&[0, 0, 0, 2, 0, 1, 2, 3]).is_err());
    assert!(together[0] != 0.0 && together[4] != 0.0, "the walls booked nothing");
    assert_eq!(merged.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), together.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    assert_eq!(merged_cells, together_cells);
    assert_eq!(merged_cells.len(), 3);
    // the equal minima kept the cell lowest along the last axis
    assert_eq!(ledger_values_density_cell(&merged), [9.0, 1.0]);
    // a part of rounded rates, a part cut short and parts of different weights are refused
    std::thread::spawn(|| {
        let _scope = open_scope();
        book_stage_walls(StageWalls::Rounded([[Transport::default(); 2]; 3]), 0.125);
        let rounded = take_stage_part();
        assert!(put_merged_stage(&[&rounded.fixed], &[]).unwrap_err().contains("rounded"));
        assert!(put_merged_stage(&[&rounded.fixed[..40]], &[]).is_err());
        book_stage_walls(StageWalls::Sums(vec![]), 0.125);
        let one = take_stage_part();
        book_stage_walls(StageWalls::Sums(vec![]), 0.25);
        let other = take_stage_part();
        assert!(put_merged_stage(&[&one.fixed, &other.fixed], &[]).unwrap_err().contains("weight"));
        assert!(put_merged_stage(&[&vec![u64::MAX; STAGE_PART_WORDS]], &[]).unwrap_err().contains("missing"));
    })
    .join()
    .unwrap();
}

/// the cell of the lowest density in a ledger's flat form, its first two indices
fn ledger_values_density_cell(values: &[f64]) -> [f64; 2] {
    [values[24 + 6], values[24 + 7]]
}

// the participant that books a stage folds the parts one at a time into a merge of its own
// and publishes it after the last part validates: a last part cut short inside a sum, one
// stating more cells than it carries, or one of another weight leaves this thread's stage
// empty, so the stage closes as nothing and the step commits no receipt. the same parts with
// a sound last one book the stage
#[test]
fn a_malformed_last_part_leaves_no_part_of_the_merge_visible() {
    fn parts() -> Vec<Vec<u64>> {
        let sum = |value: f64| {
            let mut s = ExactSum::new();
            s.add(value);
            s
        };
        let wall = |seed: f64| WallSums { mass: sum(seed), mass_in: sum(0.5 * seed), energy: sum(-seed), angular_momentum: sum(seed / 3.0), potential: sum(seed / 7.0) };
        (0..3)
            .map(|part| {
                book_stage_walls(StageWalls::Sums(vec![(0, part % 2, wall(1.0 + part as f64))]), 0.125);
                book_stage_extremes(Extreme { value: 0.5 - 0.1 * part as f64, cell: [part as isize, 0, 0] }, Extreme { value: 0.25, cell: [part as isize, 1, 0] });
                book_stage_correction(&[[part as isize, 2, 0]]);
                take_stage_part().compact()
            })
            .collect()
    }
    let attempt = |spoil: fn(&mut Vec<u64>)| {
        std::thread::spawn(move || {
            let _scope = open_scope();
            let mut parts = parts();
            spoil(&mut parts[2]);
            assert!(!stage_is_open(), "the parts were taken");
            let mut merge = StageMerge::new();
            let folded = parts.iter().try_for_each(|part| merge.fold_compact(part));
            // the first two parts are in the merge, and in the merge alone
            assert!(merge.decoded_words() > 12 + 5 * ExactSum::WORDS && !stage_is_open());
            let outcome = folded.map(|()| merge.publish());
            let visible = stage_is_open();
            close_stage();
            step_commit();
            (outcome, visible, ledger_report().1, corrections_report())
        })
        .join()
        .unwrap()
    };
    let (outcome, visible, ledger, cells) = attempt(|_| {});
    assert!(outcome.is_ok() && visible);
    assert_eq!((ledger.stages, ledger.lowest_density.cell, cells.len()), (1, [2, 0, 0], 3));
    assert!(ledger.outflow[0][0].mass != 0.0 && ledger.outflow[0][1].mass != 0.0);
    let spoiled: [(fn(&mut Vec<u64>), &str); 4] = [
        (|part| part.truncate(part.len() - 5), "of wall 0"),
        (|part| part.truncate(20), "of wall 0"),
        (|part| part[3] = 2, "cells"),
        (|part| part[1] = 0.25f64.to_bits(), "weight"),
    ];
    for (spoil, reason) in spoiled {
        let (outcome, visible, ledger, cells) = attempt(spoil);
        let detail = outcome.expect_err("a malformed last part merged");
        assert!(detail.contains("part 2") && detail.contains(reason), "{detail}");
        assert!(!visible, "a merge that failed on its last part reached the open stage ({reason})");
        assert_eq!(to_values(&ledger).iter().map(|v| v.to_bits()).collect::<Vec<_>>(), to_values(&ConservationLedger::default()).iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "{reason}");
        assert!(cells.is_empty(), "{reason}");
    }
}

// a restart hands on the coverage its file records; totals without a record cover the run
// exactly when every stage of every step the file took was counted, and a file without totals
// starts the coverage where it stands
#[test]
fn a_restart_continues_recorded_coverage_and_counts_unrecorded_totals() {
    for coverage in [Coverage::From(0), Coverage::From(137), Coverage::Counted(300), Coverage::Unknown] {
        assert_eq!(Coverage::parse(&coverage.text()), Ok(coverage));
        assert_eq!(Coverage::of_restart(Some(8), Some(coverage), true, 500, Some(2)), coverage, "a verified record is handed on");
    }
    assert!(Coverage::parse("from the start").is_err() && Coverage::parse("").is_err());
    assert_eq!(Coverage::of_restart(Some(600), None, false, 300, Some(2)), Coverage::Counted(300));
    assert_eq!(Coverage::of_restart(Some(200), None, false, 300, Some(2)), Coverage::Unknown, "100 of 300 steps were booked");
    assert_eq!(Coverage::of_restart(Some(602), None, false, 300, Some(2)), Coverage::Unknown);
    assert_eq!(Coverage::of_restart(Some(600), None, false, 300, None), Coverage::Unknown, "a file naming no integrator counts against no step");
    assert_eq!(Coverage::of_restart(None, None, false, 200, Some(2)), Coverage::From(200));
    assert_eq!(Coverage::of_restart(None, None, false, 0, Some(2)), Coverage::From(0));
}

// a record without the mark stands exactly when the stage count is that of the steps since
// the iteration it names: 200 stages at iteration 300 under an explicit 0 cover unknown steps
#[test]
fn an_unverified_record_stands_only_with_the_stage_count_of_its_steps() {
    let of = |stages, recorded| Coverage::of_restart(Some(stages), Some(recorded), false, 300, Some(2));
    assert_eq!(of(200, Coverage::From(0)), Coverage::Unknown);
    assert_eq!(of(600, Coverage::From(0)), Coverage::From(0));
    assert_eq!(of(200, Coverage::From(200)), Coverage::From(200), "a run resumed at 200 that booked every step since");
    assert_eq!(of(200, Coverage::From(250)), Coverage::Unknown);
    assert_eq!(of(0, Coverage::From(301)), Coverage::Unknown, "a record naming an iteration the file has not reached");
    assert_eq!(of(600, Coverage::Counted(100)), Coverage::Counted(100));
    assert_eq!(of(598, Coverage::Counted(100)), Coverage::Unknown);
    assert_eq!(of(200, Coverage::Unknown), Coverage::Unknown);
    assert_eq!(Coverage::of_restart(Some(200), Some(Coverage::From(0)), true, 300, Some(2)), Coverage::From(0), "the mark vouches for the record");
    assert_eq!(Coverage::of_restart(Some(200), Some(Coverage::From(200)), false, 300, None), Coverage::Unknown);
}

// a run that declared its receipts booked carries totals before its scope opens: none booked
// on a fresh run, the seed on a restart; a run that declared none carries its reason
#[test]
fn a_declared_run_carries_its_decision_before_the_scope_opens() {
    std::thread::spawn(|| {
        assert!(!decided() && carried().is_none());
        declare(Ok(()));
        assert!(decided() && absent().is_none());
        assert_eq!(to_values(&carried().expect("a booked run carries totals")), to_values(&ConservationLedger::default()));
        let mut seed = ConservationLedger::default();
        seed.stages = 14;
        set_restart_seed(seed);
        assert_eq!(carried().expect("the seed").stages, 14);
        declare(Err("two parts".into()));
        assert_eq!(absent().as_deref(), Some("two parts"));
        let _scope = open_scope_from(take_restart_seed().expect("the seed"));
        assert!(absent().is_none() && decided(), "an opened scope is the booked decision");
    })
    .join()
    .unwrap();
}

#[test]
fn a_second_run_on_a_thread_starts_from_no_corrections_and_a_restart_from_its_seed() {
    {
        let _scope = open_scope_from(ConservationLedger::default());
        record_correction(&[[3, 4, 0]]);
        step_commit();
    }
    assert_eq!(corrections_report(), vec![([3, 4, 0], 1)]);
    {
        let _scope = open_scope_from(ConservationLedger::default());
        assert!(corrections_report().is_empty(), "a fresh run began with the earlier run's corrections: {:?}", corrections_report());
    }
    set_corrections_seed(vec![([7, 8, 0], 2)]);
    let _scope = open_scope_from(ConservationLedger::default());
    assert_eq!(corrections_report(), vec![([7, 8, 0], 2)], "a restart's seeded counts");
}

#[test]
fn a_retried_step_leaves_the_corrections_and_the_accepted_step_books_them() {
    let scope = open_scope();
    record_correction(&[[3, 4, 0], [5, 6, 0]]);
    step_discard();
    assert!(corrections_report().is_empty(), "a discarded step's corrections reached the accepted map");
    record_correction(&[[3, 4, 0]]);
    step_commit();
    record_correction(&[[3, 4, 0], [7, 1, 0], [8, 1, 0]]);
    step_commit();
    let accepted = scope.accepted();
    drop(scope);
    assert_eq!((accepted.corrected_cell_stages, accepted.max_corrected_in_stage), (4, 3));
    assert_eq!(corrections_report(), vec![([3, 4, 0], 2), ([7, 1, 0], 1), ([8, 1, 0], 1)]);
    let (attempted, _) = ledger_report();
    assert_eq!(attempted.corrected_cell_stages, 6, "the attempted totals hold the discarded correction");
    // the flat form carries the counts, and a ledger written before them reads as zero
    let back = from_values(&to_values(&accepted));
    assert_eq!((back.corrected_cell_stages, back.max_corrected_in_stage), (4, 3));
    let older = from_values(&to_values(&accepted)[..VALUES - 2]);
    assert_eq!((older.corrected_cell_stages, older.stages), (0, accepted.stages));
}

#[test]
fn the_window_holds_the_accepted_minima_since_it_was_last_taken() {
    let scope = open_scope();
    record_extremes(Extreme { value: 1.0, cell: [1, 0, 0] }, Extreme { value: 0.5, cell: [2, 0, 0] });
    step_commit();
    assert_eq!(take_window().1.value, 0.5);
    record_extremes(Extreme { value: 3.0, cell: [3, 0, 0] }, Extreme { value: 0.75, cell: [4, 0, 0] });
    step_discard();
    assert_eq!(take_window(), (Extreme::default(), Extreme::default()), "a discarded stage reached the window");
    record_extremes(Extreme { value: 3.0, cell: [3, 0, 0] }, Extreme { value: 0.75, cell: [4, 0, 0] });
    step_commit();
    let (density, specific) = take_window();
    assert_eq!((density.value, specific.value, specific.cell), (3.0, 0.75, [4, 0, 0]));
    assert_eq!(scope.accepted().lowest_specific_internal.value, 0.5, "the cumulative minimum");
}

#[test]
fn checkpoint_receipts_preserve_minima_and_require_exact_integer_slots() {
    let mut values = to_values(&ConservationLedger::default());
    values[30] = -2.0;
    for length in [VALUES, VALUES - 2] {
        let restored = try_from_values(&values[..length]).unwrap();
        assert_eq!(restored.lowest_density.cell[0], -2);
        assert_eq!(restored.lowest_specific_internal.value, f64::INFINITY);
    }
    assert!(try_from_values(&values[..VALUES - 1]).is_err());
    for ii in [30, 31, 32, 34, 35, 36, 37, 38, 39, 40] {
        let mut damaged = values.clone();
        for invalid in [f64::NAN, f64::INFINITY, 0.5, u64::MAX as f64] {
            damaged[ii] = invalid;
            assert!(try_from_values(&damaged).is_err(), "slot {ii} = {invalid}");
        }
    }
}
