// =============================================================================
// counts.rs
//
// track the block counts exchanged by peers.
//
// usage:
//   cargo check -p symbi-fabric
// =============================================================================

use super::{Duration, Epoch, WorkerId};

/// the checkpoint block path. a worker sends blocks to the coordinator under a byte
/// credit; the coordinator stages one block at a time and returns the credit once the
/// block is written.
#[derive(Debug)]
pub(super) struct Blocks {
    /// bytes this worker may have in flight toward the coordinator
    pub(super) credit: u32,
    pub(super) outstanding: u32,
    pub(super) next_seq: u32,
    /// the coordinator's staged block: sender, sequence, payload
    pub(super) staged: Option<(WorkerId, u32)>,
    pub(super) staged_payload: Vec<u8>,
    /// the coordinator's credit granted to each worker, for validating incoming blocks
    pub(super) granted: Vec<u32>,
}

/// the pause after a waiting pass that advanced nothing.
pub(super) const POLL_PAUSE: Duration = Duration::from_micros(50);

/// the most rounds of driving the link and taking its frames one `service` call runs
pub(super) const SERVICE_ROUNDS: usize = 64;

/// the send counts of every phase of a table, each distinct `[peer][axis]` row held once:
/// `class_of[byte]` names the row of phase `byte`. two phases share a row exactly when every
/// count of theirs agrees, so the lookup returns what a dense `[byte][peer][axis]` table holds
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PhaseCounts {
    pub(super) classes: Vec<Vec<Vec<u32>>>,
    pub(super) class_of: Vec<u32>,
}

impl PhaseCounts {
    /// the rows and each phase's row; every index names a row
    pub fn new(classes: Vec<Vec<Vec<u32>>>, class_of: Vec<u32>) -> Self {
        assert!(class_of.iter().all(|&c| (c as usize) < classes.len()), "a phase names a row the table lacks");
        Self { classes, class_of }
    }

    /// the rows of a dense `[byte][peer][axis]` table, each distinct row held once
    pub fn from_dense(dense: Vec<Vec<Vec<u32>>>) -> Self {
        let mut builder = PhaseCountsBuilder::default();
        for row in dense {
            builder.push(row);
        }
        builder.finish()
    }

    /// the counts of phase `byte`, `[peer][axis]`
    pub fn get(&self, byte: usize) -> Option<&Vec<Vec<u32>>> {
        self.class_of.get(byte).map(|&c| &self.classes[c as usize])
    }

    /// the phases the table covers
    pub fn len(&self) -> usize {
        self.class_of.len()
    }

    pub fn is_empty(&self) -> bool {
        self.class_of.is_empty()
    }

    /// the distinct rows held
    pub fn classes(&self) -> usize {
        self.classes.len()
    }
}

/// a phase table's counts built phase by phase: each row joins the row it equals in every count,
/// or opens a new one
#[derive(Debug, Default)]
pub struct PhaseCountsBuilder {
    classes: Vec<Vec<Vec<u32>>>,
    index: std::collections::HashMap<Vec<Vec<u32>>, u32>,
    class_of: Vec<u32>,
}

impl PhaseCountsBuilder {
    /// the counts of the next phase, `[peer][axis]`
    pub fn push(&mut self, row: Vec<Vec<u32>>) {
        let class = self.class_for(row);
        self.class_of.push(class);
    }

    /// the row `row` equals in every count, opened when none does
    pub fn class_for(&mut self, row: Vec<Vec<u32>>) -> u32 {
        match self.index.get(&row) {
            Some(&c) => c,
            None => {
                let c = u32::try_from(self.classes.len()).expect("fewer distinct rows than phases");
                self.index.insert(row.clone(), c);
                self.classes.push(row);
                c
            }
        }
    }

    /// the next phase carries row `class`, one `class_for` returned
    pub fn push_class(&mut self, class: u32) {
        assert!((class as usize) < self.classes.len(), "a phase names a row the table lacks");
        self.class_of.push(class);
    }

    pub fn finish(self) -> PhaseCounts {
        PhaseCounts::new(self.classes, self.class_of)
    }
}

/// the kinds of exchange an iterative point carries, in the low two bits of an epoch's `op`; its
/// high six bits number the exchange within the pass
pub const PASS_KINDS: u8 = 4;

pub(super) fn none_epoch() -> Epoch {
    Epoch::at(0, 0, Epoch::NO_POINT, Epoch::NO_AXIS)
}
