// =============================================================================
// receipts.rs
//
// translate corrections into conservation receipts.
//
// usage:
//   cargo check -p symbi-sim
// =============================================================================

use crate::conservation_ledger::BOOK;
use crate::conservation_ledger::CORRECTIONS;
use crate::conservation_ledger::CORRECTIONS_SEEDED;
use crate::conservation_ledger::STAGE;
use super::{
    ConservationLedger, Extreme, OpenStage, Transport, ViscousReceipt, require_open,
    stage_is_open, with_book,
};

/// the cells one stage's first-order flux correction corrected, each by its whole-grid index
pub fn record_correction(cells: &[[isize; 3]]) {
    let count = cells.len() as u64;
    with_book(|b| {
        require_open(b, "record_correction");
        for target in [&mut b.attempted, &mut b.pending] {
            target.corrected_cell_stages += count;
            target.max_corrected_in_stage = target.max_corrected_in_stage.max(count);
        }
    });
    CORRECTIONS.with(|c| {
        let mut c = c.borrow_mut();
        for cell in cells {
            *c.pending.entry(*cell).or_insert(0) += 1;
        }
    });
}

/// the accepted correction count per cell, sorted by cell
pub fn corrections_report() -> Vec<([isize; 3], u64)> {
    CORRECTIONS.with(|c| {
        let mut v: Vec<_> = c.borrow().accepted.iter().map(|(k, n)| (*k, *n)).collect();
        v.sort();
        v
    })
}

/// the accepted per-cell correction counts a restarted run continues, set before its scope opens
pub fn set_corrections_seed(counts: Vec<([isize; 3], u64)>) {
    CORRECTIONS.with(|c| {
        let mut c = c.borrow_mut();
        c.pending.clear();
        c.accepted = counts.into_iter().collect();
    });
    CORRECTIONS_SEEDED.with(|flag| flag.set(true));
}

/// book the lowest density and specific internal energy one stage's output holds
pub fn record_extremes(density: Extreme, specific_internal: Extreme) {
    with_book(|b| {
        require_open(b, "record_extremes");
        for target in [&mut b.attempted, &mut b.pending] {
            target.lowest_density.lower(&density);
            target.lowest_specific_internal.lower(&specific_internal);
        }
    });
}

/// book one application of the viscous operator
pub fn record_viscous(receipt: &ViscousReceipt) {
    with_book(|b| {
        require_open(b, "record_viscous");
        for target in [&mut b.attempted, &mut b.pending] {
            target.viscous_torque_in += receipt.torque_in;
            target.viscous_work_in += receipt.work_in;
            target.viscous_heating += receipt.energy_change - receipt.kinetic_change;
            target.viscous_energy_change += receipt.energy_change;
            target.viscous_angular_momentum_change += receipt.angular_momentum_change;
            target.viscous_steps += 1;
        }
    });
}

/// the accepted step: its pending receipts join the accepted totals
pub fn step_commit() {
    assert!(!stage_is_open(), "conservation ledger: a step commits with a stage's parts booked and never closed");
    with_book(|b| {
        require_open(b, "commit");
        let pending = b.pending;
        b.accepted.fold(&pending);
        b.window.0.lower(&pending.lowest_density);
        b.window.1.lower(&pending.lowest_specific_internal);
        b.pending = ConservationLedger::default();
    });
    CORRECTIONS.with(|c| {
        let mut c = c.borrow_mut();
        let pending = std::mem::take(&mut c.pending);
        for (cell, n) in pending {
            *c.accepted.entry(cell).or_insert(0) += n;
        }
    });
}

/// the retried step: its pending receipts describe a discarded state and leave the totals alone
pub fn step_discard() {
    with_book(|b| {
        require_open(b, "discard");
        b.pending = ConservationLedger::default();
    });
    STAGE.with(|s| *s.borrow_mut() = OpenStage::default());
    CORRECTIONS.with(|c| c.borrow_mut().pending.clear());
}

/// this thread's (attempted, accepted) totals, queryable during a run and after its scope closes.
/// the accepted totals describe the solution. the attempted totals add the parts the tiles that
/// finished a rejected stage booked, a partial diagnostic whose stage count follows the partition
pub fn ledger_report() -> (ConservationLedger, ConservationLedger) {
    BOOK.with(|cell| {
        let b = cell.get();
        (b.attempted, b.accepted)
    })
}

/// the totals of a run executed on another thread, handed to this one
pub fn ledger_adopt(attempted: ConservationLedger, accepted: ConservationLedger) {
    with_book(|b| {
        assert!(!b.open, "conservation ledger adopted inside an open scope");
        b.attempted = attempted;
        b.accepted = accepted;
    });
}

/// the totals as a flat list of numbers, for checkpoint metadata: the outflow by axis, side and
/// quantity, the viscous terms, the extremes with their cells, and the counts
pub fn to_values(l: &ConservationLedger) -> Vec<f64> {
    let mut out = Vec::new();
    for t in l.outflow.iter().flatten() {
        out.extend([t.mass, t.angular_momentum, t.energy, t.mass_in]);
    }
    out.extend([l.viscous_torque_in, l.viscous_work_in, l.viscous_heating, l.viscous_energy_change, l.viscous_angular_momentum_change]);
    for e in [l.lowest_density, l.lowest_specific_internal] {
        out.push(e.value);
        out.extend(e.cell.map(|c| c as f64));
    }
    out.extend([l.stages as f64, l.viscous_steps as f64, l.corrected_cell_stages as f64, l.max_corrected_in_stage as f64]);
    out
}

/// the inverse of [`to_values`]
pub fn from_values(v: &[f64]) -> ConservationLedger {
    // a ledger written before the correction counts holds the 39 values that precede them
    assert!(v.len() == VALUES || v.len() == VALUES - 2, "a conservation ledger holds {VALUES} values; {} given", v.len());
    let mut l = ConservationLedger::default();
    for (k, t) in l.outflow.iter_mut().flatten().enumerate() {
        *t = Transport { mass: v[4 * k], angular_momentum: v[4 * k + 1], energy: v[4 * k + 2], mass_in: v[4 * k + 3] };
    }
    let rest = &v[24..];
    l.viscous_torque_in = rest[0];
    l.viscous_work_in = rest[1];
    l.viscous_heating = rest[2];
    l.viscous_energy_change = rest[3];
    l.viscous_angular_momentum_change = rest[4];
    let extreme = |at: usize| Extreme { value: rest[at], cell: [rest[at + 1] as isize, rest[at + 2] as isize, rest[at + 3] as isize] };
    l.lowest_density = extreme(5);
    l.lowest_specific_internal = extreme(9);
    l.stages = rest[13] as u64;
    l.viscous_steps = rest[14] as u64;
    if v.len() == VALUES {
        l.corrected_cell_stages = rest[15] as u64;
        l.max_corrected_in_stage = rest[16] as u64;
    }
    l
}

/// the length of [`to_values`]
pub const VALUES: usize = 24 + 5 + 8 + 4;
