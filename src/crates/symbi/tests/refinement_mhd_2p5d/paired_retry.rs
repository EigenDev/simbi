// =============================================================================
// paired_retry.rs
//
// root-interval transaction for two synchronized Cartesian RMHD levels.
// keep the entry across both fine steps and discard the fan cache on retry.
//
// usage:
//   cargo test -p symbi --test refinement_mhd_2p5d paired_retry
// =============================================================================

use super::*;
use std::sync::atomic::Ordering::Relaxed;
use symbi_sim::driver::retry_timestep;

// both levels replace their RK anchors at the halfway point.
fn interval_fields(s: &Store) -> Vec<&ScalarField> {
    let mut fields = state_fields(s);
    let m = s.fields.mhd.as_ref().unwrap();
    fields.extend(s.workspace.u_n.exchange_fields());
    fields.extend(s.workspace.u_stage.exchange_fields());
    fields.extend(m.bcell_n.b.iter());
    fields.extend(m.bcell_stage.b.iter());
    fields.extend(m.bface_n.b.iter());
    fields.extend(m.bface_stage.b.iter());
    fields
}

struct Entry {
    values: Values,
    clock: u64,
    captured: bool,
    from_step: bool,
}

impl Entry {
    fn save(s: &Store) -> Self {
        assert!(!s.workspace.fofc_marked.load(Relaxed));
        Self {
            values: read(&interval_fields(s)),
            clock: s.state_clock.load(Relaxed),
            captured: s.has_stage_input(),
            from_step: s.workspace.stage_input_is_un.load(Relaxed),
        }
    }
    fn restore(&self, s: &Store) {
        write(&interval_fields(s), &self.values);
        s.state_clock.store(self.clock, Relaxed);
        s.stage_input_captured.store(self.captured, Relaxed);
        s.workspace.stage_input_is_un.store(self.from_step, Relaxed);
        s.workspace.fofc_marked.store(false, Relaxed);
        #[cfg(debug_assertions)]
        s.workspace.stage_writes.lock().unwrap().take();
    }
}

#[derive(Default, Debug)]
struct History {
    rejected: Vec<(Attempt, Marked)>,
    accepted: Option<Attempt>,
}

fn run(fan: Fan, hier: &mut Rel, mut h: f64, retries: usize, mut fault: Fault) -> History {
    let clocks = hier.snapshot_retry_sidecars();
    let entry: Vec<_> = hier
        .levels
        .iter()
        .map(|grid| Entry::save(&grid.state))
        .collect();
    let mut history = History::default();
    loop {
        let mut attempt = Attempt {
            fan,
            fault: std::mem::take(&mut fault),
            ..Default::default()
        };
        match interval(hier, h, &mut attempt) {
            Ok(()) => {
                history.accepted = Some(attempt);
                return history;
            }
            Err(mark) => {
                history.rejected.push((attempt, mark));
                hier.restore_retry_sidecars(&clocks);
                for (saved, grid) in entry.iter().zip(&hier.levels) {
                    saved.restore(&grid.state);
                }
                if history.rejected.len() > retries {
                    return history;
                }
                h = retry_timestep(h, hier.levels[0].state.time).unwrap();
            }
        }
    }
}

fn bits(hier: &Rel) -> Vec<u64> {
    let mut bits = Vec::new();
    for grid in &hier.levels {
        let s = &grid.state;
        bits.extend([
            s.iteration,
            s.time.to_bits(),
            s.dt.to_bits(),
            s.state_clock.load(Relaxed),
            s.has_stage_input() as u64,
            s.workspace.stage_input_is_un.load(Relaxed) as u64,
            s.workspace.fofc_marked.load(Relaxed) as u64,
        ]);
        for field in read(&interval_fields(s)) {
            bits.extend(field.into_iter().map(f64::to_bits));
        }
    }
    bits
}

fn same(a: &[u64], b: &[u64]) {
    assert_eq!(a.len(), b.len());
    for (ii, (left, right)) in a.iter().zip(b).enumerate() {
        assert_eq!(left, right, "entry bit mismatch at {ii}");
    }
}

#[test]
fn late_failure_rolls_back_both_levels_even_on_exhaustion() {
    for (ll, cell) in [(0, [30, 16]), (1, [16, 32])] {
        let mut hier = strip(1e-4, 26);
        let entry = bits(&hier);
        let before = totals(&hier);
        let fault = Fault {
            candidate: None,
            corrected: Some((ll, cell)),
        };
        for budget in 0..=1 {
            let history = run(Fan::Right, &mut hier, H, budget, fault);
            assert_eq!(history.rejected.len(), 1);
            let (failed, mark) = &history.rejected[0];
            assert_eq!(failed.rows, 6);
            assert_eq!(failed.corrected, [(5, [32, 0])]);
            assert_eq!(
                *mark,
                Marked {
                    level: ll,
                    stage: 2,
                    cells: 1
                }
            );
            if budget == 0 {
                assert!(history.accepted.is_none());
                same(&entry, &bits(&hier));
            } else {
                assert!(history.accepted.unwrap().corrected.is_empty());
            }
        }
        let mut clean = strip(1e-4, 26);
        interval(&mut clean, H / 2., &mut Attempt::default()).unwrap();
        same(&bits(&clean), &bits(&hier));
        check(&hier, before, H / 2., 1);
        for grid in [&mut clean, &mut hier] {
            interval(grid, H / 2., &mut Attempt::default()).unwrap();
        }
        same(&bits(&clean), &bits(&hier));
        check(&hier, before, H, 2);
    }
}

#[test]
fn exhausted_retry_preserves_a_live_magnetic_history() {
    let mut hier = smooth(Fan::Right, None, &[]);
    let entry = bits(&hier);
    let edge = |s: &Store| *s.fields.mhd.as_ref().unwrap().efield_n[0].at([8, 16]);
    let saved = edge(&hier.levels[0].state);
    assert!(saved.abs() > 1e-4);
    let history = run(
        Fan::Right,
        &mut hier,
        1. / 512.,
        0,
        Fault {
            candidate: Some((0, [7, 16])),
            corrected: Some((1, [16, 32])),
        },
    );
    assert_eq!(history.rejected.len(), 1);
    assert_eq!(history.rejected[0].0.corrected, [(5, [1, 0])]);
    assert_eq!(
        history.rejected[0].1,
        Marked {
            level: 1,
            stage: 2,
            cells: 1
        }
    );
    assert!(history.accepted.is_none());
    assert_eq!(edge(&hier.levels[0].state).to_bits(), saved.to_bits());
    same(&entry, &bits(&hier));
}

#[test]
fn a_clean_pair_matches_the_uncorrected_reference_bitwise() {
    let mut clean = smooth_seed();
    let mut recorded = smooth_seed();
    let h = 1. / 512.;
    let (_, fans) = paired_stages(&mut clean, h, verify_shared_fluxes);
    fans.check();
    let history = run(Fan::Right, &mut recorded, h, 1, Fault::default());
    assert!(history.rejected.is_empty());
    let accepted = history.accepted.unwrap();
    assert_eq!(accepted.supplied, 6);
    assert!(accepted.corrected.is_empty());
    same(&bits(&clean), &bits(&recorded));
}

#[test]
fn halving_at_nonzero_time_publishes_the_parent_endpoint() {
    retry_clock(Fan::Right);
}

#[test]
fn two_sided_hlle_restores_both_levels_on_retry() {
    retry_clock(Fan::TwoSided);
}

fn retry_clock(fan: Fan) {
    let first = 0.001;
    let last = 0.00005;
    let end = first + last;
    assert_ne!(first + last / 2. + last / 2., end);
    let mut clean = seed(fan, 1.5);
    let mut retried = seed(fan, 1.5);
    let before = totals(&clean);
    for hier in [&mut clean, &mut retried] {
        interval(
            hier,
            first,
            &mut Attempt {
                fan,
                ..Default::default()
            },
        )
        .unwrap();
    }
    interval(
        &mut clean,
        last,
        &mut Attempt {
            fan,
            ..Default::default()
        },
    )
    .unwrap();
    let history = run(
        fan,
        &mut retried,
        2. * last,
        1,
        Fault {
            candidate: Some((1, [16, 32])),
            corrected: Some((0, [7, 16])),
        },
    );
    assert_eq!(history.rejected.len(), 1);
    assert_eq!(history.rejected[0].0.corrected, [(5, [0, 1])]);
    assert_eq!(
        history.rejected[0].1,
        Marked {
            level: 0,
            stage: 2,
            cells: 1
        }
    );
    assert!(history.accepted.unwrap().corrected.is_empty());
    same(&bits(&clean), &bits(&retried));
    check(&retried, before, end, 2);
    for (ll, grid) in retried.levels.iter().enumerate() {
        assert_eq!(grid.state.dt, last / (1 << ll) as f64);
    }
}
