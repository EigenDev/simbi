// =============================================================================
// receipts.rs
//
// combine conservation receipts and track collective payload sizes.
//
// usage:
//   use super::receipts::reduce_stage_receipts;
// =============================================================================

use super::WorkerError;
use super::reductions::assembly_cost;
use std::time::Duration;
use symbi_fabric::{Fabric, Link};

/// how the workers bring a stage's conservation receipts together
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReceiptMerge {
    /// every worker leaves its part with the coordinator on the stage's retry vote, in a payload
    /// whose size follows the walls and corrected cells of its own tiles; the coordinator alone
    /// merges, rounds and books, and holds the run's totals
    #[default]
    Reduce,
    /// every worker receives every part and books the merged stage: the comparison reference,
    /// whose payload per worker grows with the number of workers
    Gather,
}

impl ReceiptMerge {
    /// the merge `SYMBI_RECEIPT_MERGE` names (`reduce` or `gather`); the reduction when unset
    pub fn from_env() -> Result<Self, String> {
        match std::env::var("SYMBI_RECEIPT_MERGE").as_deref() {
            Err(_) | Ok("reduce") => Ok(Self::Reduce),
            Ok("gather") => Ok(Self::Gather),
            Ok(other) => Err(format!(
                "SYMBI_RECEIPT_MERGE='{other}' names neither reduce nor gather"
            )),
        }
    }
}

/// the traffic of the conservation receipts on one worker over a march, in 8-byte words
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ReceiptTraffic {
    /// collective operations that carried receipts
    pub rounds: u64,
    /// those among them issued for the receipts alone; the rest carried a vote the stage takes anyway
    pub added_rounds: u64,
    /// the words of collective payload and flags this worker contributed to those operations:
    /// the stage votes with their parts and the viscous receipt's sums. the transport's frame
    /// headers come on top
    pub words_sent: u64,
    /// the words of collective results this worker received in them, frame headers apart
    pub words_received: u64,
    /// the most words of receipt payload this worker held at once in the form that travels: its
    /// own part and, on a worker that merges, every part it received
    pub peak_payload_words: u64,
    /// the most words of sums, minima and cells this worker held decoded at once while merging
    /// parts: the stage or receipt being merged and the one sum being read into it. calculated
    /// from the lengths of those contents, apart from spare capacity and allocator overhead
    pub peak_decoded_words: u64,
    /// the most words this worker sent in the operations of one stage or one viscous receipt
    pub largest_payload: u64,
    /// the corrected-cell words among the words sent
    pub cell_words_sent: u64,
}

thread_local! {
    // the merge and the traffic tally of the march running on this thread
    pub(super) static RECEIPTS: std::cell::Cell<(ReceiptMerge, ReceiptTraffic)> = const { std::cell::Cell::new((ReceiptMerge::Reduce, ReceiptTraffic { rounds: 0, added_rounds: 0, words_sent: 0, words_received: 0, peak_payload_words: 0, peak_decoded_words: 0, largest_payload: 0, cell_words_sent: 0 })) };
}

pub(super) fn receipt_merge() -> ReceiptMerge {
    RECEIPTS.with(|r| r.get().0)
}

/// add one exchange of receipts to this thread's tally: `rounds` operations of which `added`
/// exist for the receipts alone, the words sent and received, the payload words and the decoded
/// words held at once, and the corrected-cell words among those sent
pub(super) fn tally_receipts(
    rounds: u64,
    added: u64,
    sent: u64,
    received: u64,
    held: u64,
    decoded: u64,
    cells: u64,
) {
    RECEIPTS.with(|r| {
        let (merge, mut t) = r.get();
        t.rounds += rounds;
        t.added_rounds += added;
        t.words_sent += sent;
        t.words_received += received;
        t.peak_payload_words = t.peak_payload_words.max(held);
        t.peak_decoded_words = t.peak_decoded_words.max(decoded);
        t.largest_payload = t.largest_payload.max(sent);
        t.cell_words_sent += cells;
        r.set((merge, t));
    });
}

/// the stage's conservation receipts across the workers, on every worker: each worker supplies
/// the part its tiles booked at its own window, every worker receives every part, and each makes
/// the exact merge its open stage, so every worker closes the stage on the whole grid's receipts.
/// the corrected cells follow in a second assembly when any part holds some, each worker's at the
/// offset the parts before it state. the comparison reference of `reduce_stage_receipts`
pub fn combine_stage_receipts<L: Link>(
    fabric: &mut Fabric<L>,
    workers: usize,
    deadline: Duration,
) -> Result<(), WorkerError> {
    use crate::conservation_ledger::{STAGE_PART_WORDS, stage_part_corrected, take_stage_part};
    let part = take_stage_part();
    let me = fabric.me().0 as usize;
    let base = (me * STAGE_PART_WORDS) as u64;
    let entries: Vec<(u64, u64)> = part
        .fixed
        .iter()
        .enumerate()
        .map(|(i, w)| (base + i as u64, *w))
        .collect();
    let len = (workers * STAGE_PART_WORDS) as u64;
    let (mut rounds, mut sent) = assembly_cost(fabric, len, entries.len() as u64, deadline)?;
    let assembled = fabric.assemble_windowed(len, &entries, deadline)?;
    let parts: Vec<&[u64]> = assembled.chunks_exact(STAGE_PART_WORDS).collect();
    let counts: Vec<usize> = parts
        .iter()
        .map(|fixed| stage_part_corrected(fixed))
        .collect();
    let total: usize = counts.iter().sum();
    let cells = if total > 0 {
        let base = 3 * counts[..me].iter().sum::<usize>() as u64;
        let entries: Vec<(u64, u64)> = part
            .cells
            .iter()
            .enumerate()
            .map(|(i, w)| (base + i as u64, *w))
            .collect();
        let cost = assembly_cost(fabric, 3 * total as u64, entries.len() as u64, deadline)?;
        rounds += cost.0;
        sent += cost.1;
        fabric.assemble_windowed(3 * total as u64, &entries, deadline)?
    } else {
        Vec::new()
    };
    let received = len + cells.len() as u64;
    // the parts fold one at a time into a merge of the stage, published once all have validated
    let mut merge = crate::conservation_ledger::StageMerge::new();
    let (mut at, mut decoded) = (0, 0);
    for (fixed, count) in parts.iter().zip(&counts) {
        merge
            .fold_fixed(fixed, &cells[at..at + 3 * count])
            .map_err(WorkerError::Numerics)?;
        at += 3 * count;
        decoded = decoded.max(merge.decoded_words() + symbi_algebra::ExactSum::WORDS);
    }
    let own = (part.fixed.len() + part.cells.len()) as u64;
    tally_receipts(
        rounds,
        rounds,
        sent,
        received,
        received + own,
        decoded as u64,
        part.cells.len() as u64,
    );
    merge.publish();
    Ok(())
}

/// the stage's retry vote with this worker's part of the stage's conservation receipts left
/// with the coordinator: the part travels in its compact form, the walls its tiles touch and
/// the cells they corrected in this stage, and the result is the one word of the vote. the
/// coordinator makes the exact merge of every part its open stage; every other worker's stage
/// is left empty and closes as nothing. a part longer than a frame takes further operations,
/// issued by every worker alike
pub fn reduce_stage_receipts<L: Link>(
    fabric: &mut Fabric<L>,
    retry: bool,
    deadline: Duration,
) -> Result<bool, WorkerError> {
    use crate::conservation_ledger::{StageMerge, take_stage_compact};
    let (payload, cells) = take_stage_compact();
    let (flags, rounds) = fabric.deposit(u64::from(retry), &payload, deadline)?;
    let rounds = u64::from(rounds);
    let (sent, cells) = (rounds + payload.len() as u64, cells as u64);
    if fabric.is_coordinator() {
        // the parts fold one at a time, a sum at a time, into a merge of the stage that becomes
        // the open stage once the last part has validated
        let parts = fabric.take_deposits();
        let held: u64 = parts.iter().map(|part| part.len() as u64).sum();
        let mut merge = StageMerge::new();
        let mut decoded = 0;
        for part in &parts {
            merge.fold_compact(part).map_err(WorkerError::Numerics)?;
            decoded = decoded.max(merge.decoded_words() + symbi_algebra::ExactSum::WORDS);
        }
        tally_receipts(
            rounds,
            rounds - 1,
            sent,
            rounds + held - payload.len() as u64,
            held,
            decoded as u64,
            cells,
        );
        merge.publish();
    } else {
        tally_receipts(
            rounds,
            rounds - 1,
            sent,
            rounds,
            payload.len() as u64,
            0,
            cells,
        );
    }
    Ok(flags & 1 != 0)
}
