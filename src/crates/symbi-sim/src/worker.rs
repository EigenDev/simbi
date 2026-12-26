// =============================================================================
// worker.rs
//
// the evolution loop of one worker over the tiles it holds. the step is the
// decomposed step of `evolve_scheduled` with its four cross-tile operations
// carried by the fabric: the timestep is the fabric minimum of every worker's
// owned-tile candidate; a stage's troubled cells are marked on every owned
// tile, the fabric any over every worker's count decides whether the flags
// cross the cuts, and a tile whose cut ghosts received a set flag corrects
// with a clean interior, so a face two tiles share takes one flux; a stage's
// rejection is the fabric any over every worker's outcome and is decided
// before that stage's halos move; and every exchange runs the compiled plan
// across workers under grants. each worker issues one collective per
// decision whatever number of tiles it holds. the tile operations themselves
// are the same kernel calls in the same order, so the owned tiles of a worker
// match the single-process reference bitwise.
//
// the loop evolves single-level hydro and ideal MHD with their dye, immersed
// bodies and mesh motion, and the relativistic gas with its excision and
// horizon ledger. a local fatal error tells every peer through
// the abort relay before the loop returns it.
//
// usage:
//  let report = evolve_worker(&tiles, &mut stores, &kernels, &devices, &exchange,
//      &LocalCopy, &mut fabric, &cfg, |iter, t, owned, fabric| Ok(ControlFlow::Continue(())))?;
// =============================================================================

use crate::atlas::{AuditAt, ExchangePoint, TileId};
use crate::decomp::{HaloTransport, plan_fields};
use crate::driver::{
    advance_clock, advance_state_clock, downstream_injection_weight, needs_step_snapshot,
    AgreedTimestep, InvalidCandidate, TimestepFailure, agree_timestep, stage_schedule,
};
use crate::plan_exchange::{AuditCost, AuditError, HeldFields, PlanExchange, StagingFault, TileFields};
use crate::stage::{
    StageArgs, StageOutcome, fold_stage_after_curl_through_mark, fold_stage_curl, fold_stage_from_correction, fold_stage_through_emf,
    fold_stage_through_mark, raise_troubled_cell,
};
use crate::state::{FieldStore, Timestepping};
use crate::substrate_seam::{KernelSet, RegimeKind, RetryExclusion};
use std::ops::ControlFlow;
use std::time::{Duration, Instant};
use symbi_fabric::{Fabric, FabricError, Link, OpKind, WorkerId};
use symbi_grid::Field;
use symbi_algebra::OrderedNumeric;
use symbi_carrier::Scalar;
use symbi_xpu::{MemorySpace, with_device};

/// a scalar a worker's tiles hold their fields in: the kernels compute in it and the exchange
/// carries it
pub trait WorkerScalar: Scalar + OrderedNumeric + crate::plan_exchange::WireScalar {}

impl<S: Scalar + OrderedNumeric + crate::plan_exchange::WireScalar> WorkerScalar for S {}

/// outcomes a test harness forces at a named step, outside the numerical path.
#[derive(Debug, Clone, Default)]
pub struct Injection {
    /// report a rejection from this worker at each (step, stage) on that step's first attempt
    pub reject_at: Vec<(u64, usize)>,
    /// some worker reports a forced rejection: every worker captures a restorable step entry,
    /// since the rejection is agreed collectively
    pub rejection_armed: bool,
    /// take at most this timestep (as f64 bits) at this step: how a clean run follows the
    /// accepted timestep sequence of a run that rejected and halved
    pub cap_dt_at: Option<(u64, u64)>,
    /// report a NaN timestep candidate from this worker's first tile at this step, leaving
    /// its other tiles' candidates valid
    pub invalid_cfl_at: Option<u64>,
    /// raise the troubled-cell flag on a global cell at (step, stage) on the first attempt,
    /// on whichever worker holds it; the first `D` entries index the cell. the cell's state
    /// stays physical, so the correction it triggers is the conservative first-order redo.
    pub trouble_at: Option<(u64, usize, [isize; 3])>,
    /// hold this worker between its retry-guard decision and the guard's collective: the
    /// worker holding the rejecting evidence arriving last there
    pub hold_before_guard: Option<Duration>,
    /// end this worker's process at its retry-guard decision without a word to its peers: a
    /// peer lost while the guard's collective waits for it
    pub vanish_before_guard: bool,
    /// hold this worker ahead of the halo exchange of (step, stage) on the step's first attempt:
    /// its strips and its grants reach its peers late, and the peers' stage waits on them
    pub hold_before_exchange: Option<(u64, usize, Duration)>,
    /// report when this worker entered and completed the halo exchange of (step, stage) on the
    /// step's first attempt, on the host's clock: every worker of a session with a held exchange
    /// reports it, so the order of the held worker's entry and its peers' completion is on record
    pub time_exchange_at: Option<(u64, usize)>,
}

#[derive(Debug, Clone)]
pub struct WorkerConfig {
    /// the regime the kernels implement, from `RegimeKind::of::<f64, D, R>()`
    pub regime: RegimeKind,
    pub timestepping: Timestepping,
    pub start_time: f64,
    pub t_final: f64,
    /// the root iteration the march stops at, a resumed run's checkpointed iterations included;
    /// zero is unbounded
    pub max_steps: u64,
    pub deadline: Duration,
    pub injection: Injection,
    /// audit the shared interface faces after every exchange point, where the default audits
    /// them after the prime exchange alone
    pub audit_every_point: bool,
}

#[derive(Debug, Clone, Default)]
pub struct WorkerReport {
    /// the root steps this march accepted
    pub steps: u64,
    pub rejections: u64,
    /// the rejected stages this worker itself asked to retry, by a tile of its own or by a
    /// forced rejection; `rejections` counts every agreed one
    pub rejections_raised: u64,
    /// the physical time of the stores: the march's entry clock until a step is accepted
    pub time: f64,
    /// the accepted timestep of every step, in order
    pub dt_sequence: Vec<f64>,
    /// wall time by activity; the buckets are disjoint and sum to the march's wall time
    /// less the step callback
    pub timing: WorkerTiming,
    /// stages in which some worker was troubled and the flags crossed the cuts
    pub troubled_exchanges: u64,
    /// the tracers that crossed to another tile over the session, every worker counting all
    pub tracer_migrations: crate::worker_tracers::Migrations,
    /// corrections this worker ran on a tile with a clean interior, because a neighbor's
    /// troubled cell reached that tile's cut ghosts
    pub neighbor_corrections: u64,
    /// the troubled and frozen cells of this worker's accepted steps
    pub troubled_cells: u64,
    pub frozen_cells: u64,
    /// interface audits run, and what they cost this worker in total
    pub audits: u64,
    pub audit_cost: AuditCost,
    /// the fine level's troubled exchanges on a refined run
    pub fine_troubled_exchanges: u64,
    /// `neighbor_corrections` on the fine level
    pub fine_neighbor_corrections: u64,
    /// the most grants held at once from each peer over the session
    pub grant_high_water: Vec<usize>,
    /// the cause when every worker agreed to halt the march at a step entry it cannot advance (an
    /// invalid timestep candidate on some worker, the retry guard, a retry timestep the clock
    /// cannot represent): the stores hold that step entry, the last accepted state
    pub halt: Option<String>,
    /// whether the halt ended a root step through the step transaction, its entry restored; false
    /// for a timestep no worker could take, whose state is accepted but cannot advance
    pub halt_from_step: bool,
    /// what moving the conservation receipts between the workers cost this worker
    pub receipts: ReceiptTraffic,
    /// this worker's halo-exchange costs by part of the march and axis, under
    /// `SIMBI_EXCHANGE_PROFILE=1`
    pub exchange_profile: Option<crate::plan_exchange::ExchangeProfile>,
    /// the halo exchanges a test fault held this worker ahead of
    pub exchange_holds: u64,
    /// how this worker ran the tile-local operators of its stages, and why
    pub tile_plan: Option<crate::tile_schedule::TilePlan>,
    /// stages whose face fluxes this worker computed one tile to a pool thread
    pub flux_stages_together: u64,
    /// stages whose conserved updates this worker made one tile to a pool thread
    pub update_stages_together: u64,
    /// stages whose primitives this worker recovered one tile to a pool thread
    pub recovery_stages_together: u64,
    /// when this worker entered and completed the halo exchange a test fault times, in
    /// microseconds of the host's clock since the unix epoch; a held worker enters after its hold
    pub timed_exchange: Option<(u128, u128)>,
}

impl WorkerReport {
    /// the report of a march entering at `time` with no step accepted: a march that halts before
    /// its first step reports the clock its stores hold
    pub fn entering(time: f64) -> Self {
        Self { time, ..Self::default() }
    }

    /// one accepted step of length `dt`: the launch's step count and physical time advance as
    /// every driver's clock does. the report holds the one clock of a worker march: its loop
    /// reads the step entry from here and its callback is handed the values this leaves
    pub fn accept(&mut self, dt: f64) {
        (self.time, self.steps) = advance_clock(self.time, self.steps, dt);
        self.dt_sequence.push(dt);
    }
}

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
            Ok(other) => Err(format!("SYMBI_RECEIPT_MERGE='{other}' names neither reduce nor gather")),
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
    static RECEIPTS: std::cell::Cell<(ReceiptMerge, ReceiptTraffic)> = const { std::cell::Cell::new((ReceiptMerge::Reduce, ReceiptTraffic { rounds: 0, added_rounds: 0, words_sent: 0, words_received: 0, peak_payload_words: 0, peak_decoded_words: 0, largest_payload: 0, cell_words_sent: 0 })) };
}

fn receipt_merge() -> ReceiptMerge {
    RECEIPTS.with(|r| r.get().0)
}

/// add one exchange of receipts to this thread's tally: `rounds` operations of which `added`
/// exist for the receipts alone, the words sent and received, the payload words and the decoded
/// words held at once, and the corrected-cell words among those sent
fn tally_receipts(rounds: u64, added: u64, sent: u64, received: u64, held: u64, decoded: u64, cells: u64) {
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

/// where a worker's wall time went. `collectives` and `exchange` include the time spent
/// waiting for slower peers, so a load imbalance shows up there.
#[derive(Debug, Clone, Copy, Default)]
pub struct WorkerTiming {
    /// kernels on owned tiles: recovery, ghost fill, timestep candidates, stages, restores
    pub compute: Duration,
    /// the timestep minimum and the rejection votes
    pub collectives: Duration,
    /// halo exchange: pack, grants, transfer, scatter, from the point every kernel before it has
    /// completed on the device
    pub exchange: Duration,
    /// the caller's hooks: the primed-state hook and the step callback, where checkpoints and
    /// progress reports run
    pub callback: Duration,
    /// the whole march, from the prime to the last step's callback; compute, collectives,
    /// exchange and callback divide it
    pub march: Duration,
}

#[derive(Debug)]
pub enum WorkerError {
    Fabric(FabricError),
    Numerics(String),
    Refused(String),
    Checkpoint(String),
    /// two tiles hold different values for a shared interface face
    Interface(crate::plan_exchange::InterfaceMismatch),
}

impl std::fmt::Display for WorkerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WorkerError::Fabric(e) => write!(f, "fabric: {e}"),
            WorkerError::Numerics(d) => write!(f, "numerics: {d}"),
            WorkerError::Refused(d) => write!(f, "refused: {d}"),
            WorkerError::Checkpoint(d) => write!(f, "checkpoint: {d}"),
            WorkerError::Interface(m) => write!(f, "interface: {m}"),
        }
    }
}

impl std::error::Error for WorkerError {}

impl From<FabricError> for WorkerError {
    fn from(e: FabricError) -> Self {
        WorkerError::Fabric(e)
    }
}

/// the whole run's horizon partial from every worker's: each worker supplies its own partial's
/// words at its own window, every worker receives every partial, and the merge is exact, so every
/// worker holds the integer the whole grid's sum holds whatever the partition
pub fn combine_horizon_partials<L: Link>(
    fabric: &mut Fabric<L>,
    workers: usize,
    local: &crate::driver::HorizonPartial,
    deadline: Duration,
) -> Result<crate::driver::HorizonPartial, WorkerError> {
    use crate::driver::HorizonPartial;
    let words = HorizonPartial::WORDS;
    let base = fabric.me().0 as u64 * words as u64;
    let entries: Vec<(u64, u64)> = local.to_words().into_iter().enumerate().map(|(i, w)| (base + i as u64, w)).collect();
    let assembled = fabric.assemble_windowed((workers * words) as u64, &entries, deadline).map_err(|e| fail(fabric, e.into()))?;
    let mut total = HorizonPartial::default();
    for w in 0..workers {
        let block = &assembled[w * words..(w + 1) * words];
        let partial = HorizonPartial::from_words(block).map_err(|e| {
            fail(fabric, WorkerError::Numerics(format!("worker {w}'s horizon partial is missing or malformed: {e}")))
        })?;
        total.merge(&partial);
    }
    Ok(total)
}

/// the whole run's census partials from every worker's: each worker supplies, at its own window,
/// one tag per registration and then the payload of each due one, every worker receives every
/// block, and the merge by each census's op is exact, so every worker holds the whole grid's
/// sample whatever the partition. every worker reaches the same due registrations from the same
/// clock and schedule; a block whose tags differ from this worker's is refused
pub fn combine_census_partials<L: Link>(
    fabric: &mut Fabric<L>,
    workers: usize,
    registrations: &[crate::census::RegisteredCensus],
    local: &[crate::census::CensusPartial],
    deadline: Duration,
) -> Result<Vec<crate::census::CensusPartial>, WorkerError> {
    use crate::census::CensusPartial;
    let slots: Vec<usize> = registrations.iter().map(|r| r.evaluator.spec().n_segments() * r.evaluator.spec().n_values()).collect();
    let tags: Vec<u64> = local.iter().map(CensusPartial::tag).collect();
    let mut block = tags.clone();
    local.iter().for_each(|p| block.extend(p.payload_words()));
    let words = block.len();
    let base = fabric.me().0 as u64 * words as u64;
    let entries: Vec<(u64, u64)> = block.into_iter().enumerate().map(|(i, w)| (base + i as u64, w)).collect();
    let assembled = fabric.assemble_windowed((workers * words) as u64, &entries, deadline).map_err(|e| fail(fabric, e.into()))?;
    let ops: Vec<_> = registrations.iter().map(|r| r.evaluator.spec().op()).collect();
    let mut total = vec![CensusPartial::None; local.len()];
    for w in 0..workers {
        let block = &assembled[w * words..(w + 1) * words];
        if block[..tags.len()] != tags[..] {
            return Err(fail(fabric, WorkerError::Numerics(format!("worker {w} sampled another set of censuses: tags {:?} against {tags:?}", &block[..tags.len()]))));
        }
        let mut at = tags.len();
        for (ii, (&tag, &n)) in tags.iter().zip(&slots).enumerate() {
            let len = CensusPartial::payload_len(tag, n);
            let partial = CensusPartial::from_payload(tag, n, &block[at..at + len])
                .map_err(|e| fail(fabric, WorkerError::Numerics(format!("worker {w}'s census partial {ii} is missing or malformed: {e}"))))?;
            total[ii].merge(&partial, ops[ii]);
            at += len;
        }
    }
    Ok(total)
}

/// the level's exact sum from every worker's share: each worker supplies its accumulator's words at
/// its own window, every worker receives every share and merges them exactly
pub fn combine_exact_sum<L: Link>(
    fabric: &mut Fabric<L>,
    workers: usize,
    local: &symbi_algebra::ExactSum,
    deadline: Duration,
) -> Result<symbi_algebra::ExactSum, WorkerError> {
    use symbi_algebra::ExactSum;
    let words = ExactSum::WORDS;
    let base = fabric.me().0 as u64 * words as u64;
    let entries: Vec<(u64, u64)> = local.to_words().into_iter().enumerate().map(|(i, w)| (base + i as u64, w)).collect();
    let assembled = fabric.assemble_windowed((workers * words) as u64, &entries, deadline).map_err(|e| fail(fabric, e.into()))?;
    let mut total = ExactSum::new();
    for w in 0..workers {
        let share = ExactSum::from_words(&assembled[w * words..(w + 1) * words])
            .map_err(|e| fail(fabric, WorkerError::Numerics(format!("worker {w}'s slip sum is missing or malformed: {e}"))))?;
        total.merge(&share);
    }
    Ok(total)
}

/// the operations an assembly of `len` words takes and the words `entries` of them put on the
/// link: one operation per window of the session's frame bound, each carrying the window's
/// length and an (index, word) pair per entry
fn assembly_cost<L: Link>(fabric: &mut Fabric<L>, len: u64, entries: u64, deadline: Duration) -> Result<(u64, u64), WorkerError> {
    let limit = fabric.agreed_max_payload(deadline)?;
    let windows = symbi_fabric::assemble_windows(len, limit).map_err(WorkerError::Numerics)?.len() as u64;
    Ok((windows, windows + 2 * entries))
}

/// the whole run's exact sums from every worker's, one for one, on every worker: each worker
/// supplies its sums' words at its own window, every worker receives every share and merges them
/// exactly. the comparison reference of `reduce_exact_sums`
pub fn combine_exact_sums<L: Link>(
    fabric: &mut Fabric<L>,
    workers: usize,
    local: &[symbi_algebra::ExactSum],
    deadline: Duration,
) -> Result<Vec<symbi_algebra::ExactSum>, WorkerError> {
    use symbi_algebra::ExactSum;
    let words = local.len() * ExactSum::WORDS;
    let base = fabric.me().0 as u64 * words as u64;
    let entries: Vec<(u64, u64)> = local.iter().flat_map(ExactSum::to_words).enumerate().map(|(i, w)| (base + i as u64, w)).collect();
    let len = (workers * words) as u64;
    let (rounds, sent) = assembly_cost(fabric, len, entries.len() as u64, deadline)?;
    let assembled = fabric.assemble_windowed(len, &entries, deadline)?;
    tally_receipts(rounds, rounds, sent, len, len + words as u64, ((local.len() + 1) * ExactSum::WORDS) as u64, 0);
    let mut total = vec![ExactSum::new(); local.len()];
    for w in 0..workers {
        for (ii, sum) in total.iter_mut().enumerate() {
            let at = w * words + ii * ExactSum::WORDS;
            let share = ExactSum::from_words(&assembled[at..at + ExactSum::WORDS])
                .map_err(|e| WorkerError::Numerics(format!("worker {w}'s receipt sum {ii} is missing or malformed: {e}")))?;
            sum.merge(&share);
        }
    }
    Ok(total)
}

/// the whole run's exact sums from every worker's, one for one, on the coordinator alone: each
/// worker leaves its sums with the coordinator in their compact form, a payload that follows its
/// own sums whatever the number of workers, and receives one word; the coordinator merges them
/// exactly. `None` on every other worker
pub fn reduce_exact_sums<L: Link>(
    fabric: &mut Fabric<L>,
    local: &[symbi_algebra::ExactSum],
    deadline: Duration,
) -> Result<Option<Vec<symbi_algebra::ExactSum>>, WorkerError> {
    use symbi_algebra::ExactSum;
    let mut payload = Vec::new();
    local.iter().for_each(|sum| sum.to_compact_words(&mut payload));
    let (_, rounds) = fabric.deposit(0, &payload, deadline)?;
    let rounds = u64::from(rounds);
    let sent = rounds + payload.len() as u64;
    if !fabric.is_coordinator() {
        tally_receipts(rounds, rounds, sent, rounds, payload.len() as u64, 0, 0);
        return Ok(None);
    }
    let shares = fabric.take_deposits();
    let held: u64 = shares.iter().map(|share| share.len() as u64).sum();
    tally_receipts(rounds, rounds, sent, rounds + held - payload.len() as u64, held, ((local.len() + 1) * ExactSum::WORDS) as u64, 0);
    let mut total = vec![ExactSum::new(); local.len()];
    for (w, share) in shares.iter().enumerate() {
        let mut at = 0;
        for (ii, sum) in total.iter_mut().enumerate() {
            let (part, used) = ExactSum::from_compact_words(&share[at..])
                .map_err(|e| WorkerError::Numerics(format!("worker {w}'s receipt sum {ii} is missing or malformed: {e}")))?;
            sum.merge(&part);
            at += used;
        }
        if at != share.len() {
            return Err(WorkerError::Numerics(format!("worker {w} left {} words beyond its {} receipt sums", share.len() - at, local.len())));
        }
    }
    Ok(Some(total))
}

/// the stage's conservation receipts across the workers, on every worker: each worker supplies
/// the part its tiles booked at its own window, every worker receives every part, and each makes
/// the exact merge its open stage, so every worker closes the stage on the whole grid's receipts.
/// the corrected cells follow in a second assembly when any part holds some, each worker's at the
/// offset the parts before it state. the comparison reference of `reduce_stage_receipts`
pub fn combine_stage_receipts<L: Link>(fabric: &mut Fabric<L>, workers: usize, deadline: Duration) -> Result<(), WorkerError> {
    use crate::conservation_ledger::{STAGE_PART_WORDS, stage_part_corrected, take_stage_part};
    let part = take_stage_part();
    let me = fabric.me().0 as usize;
    let base = (me * STAGE_PART_WORDS) as u64;
    let entries: Vec<(u64, u64)> = part.fixed.iter().enumerate().map(|(i, w)| (base + i as u64, *w)).collect();
    let len = (workers * STAGE_PART_WORDS) as u64;
    let (mut rounds, mut sent) = assembly_cost(fabric, len, entries.len() as u64, deadline)?;
    let assembled = fabric.assemble_windowed(len, &entries, deadline)?;
    let parts: Vec<&[u64]> = assembled.chunks_exact(STAGE_PART_WORDS).collect();
    let counts: Vec<usize> = parts.iter().map(|fixed| stage_part_corrected(fixed)).collect();
    let total: usize = counts.iter().sum();
    let cells = if total > 0 {
        let base = 3 * counts[..me].iter().sum::<usize>() as u64;
        let entries: Vec<(u64, u64)> = part.cells.iter().enumerate().map(|(i, w)| (base + i as u64, *w)).collect();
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
        merge.fold_fixed(fixed, &cells[at..at + 3 * count]).map_err(WorkerError::Numerics)?;
        at += 3 * count;
        decoded = decoded.max(merge.decoded_words() + symbi_algebra::ExactSum::WORDS);
    }
    let own = (part.fixed.len() + part.cells.len()) as u64;
    tally_receipts(rounds, rounds, sent, received, received + own, decoded as u64, part.cells.len() as u64);
    merge.publish();
    Ok(())
}

/// the stage's retry vote with this worker's part of the stage's conservation receipts left
/// with the coordinator: the part travels in its compact form, the walls its tiles touch and
/// the cells they corrected in this stage, and the result is the one word of the vote. the
/// coordinator makes the exact merge of every part its open stage; every other worker's stage
/// is left empty and closes as nothing. a part longer than a frame takes further operations,
/// issued by every worker alike
pub fn reduce_stage_receipts<L: Link>(fabric: &mut Fabric<L>, retry: bool, deadline: Duration) -> Result<bool, WorkerError> {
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
        tally_receipts(rounds, rounds - 1, sent, rounds + held - payload.len() as u64, held, decoded as u64, cells);
        merge.publish();
    } else {
        tally_receipts(rounds, rounds - 1, sent, rounds, payload.len() as u64, 0, cells);
    }
    Ok(flags & 1 != 0)
}

/// one exchange `op` of pass `round` at the iterative `point`: every axis phase of the plans,
/// each waited to completion; the exchange's kind is `op`'s low bits
#[allow(clippy::too_many_arguments)]
pub fn exchange_pass<const D: usize, M, Sc, T, L>(
    parts: &[PlanPart<'_, D, M, Sc>],
    transport: &T,
    fabric: &mut Fabric<L>,
    point: ExchangePoint,
    round: u32,
    op: u8,
    step: u64,
    attempt: u16,
    deadline: Duration,
    spent: &mut Duration,
) -> Result<(), FabricError>
where
    M: MemorySpace,
    Sc: WorkerScalar,
    T: HaloTransport<Sc>,
    L: Link,
{
    let clock = Instant::now();
    let first = parts.first().expect("at least one plan");
    let mut run = || -> Result<(), FabricError> {
        for axis in 0..D {
            let epoch = first.plan.pass_epoch(point, round, op, step, attempt, axis);
            let mut sends = Vec::new();
            let mut receives = Vec::new();
            for part in parts {
                let dst = part.dst_fields.unwrap_or(part.fields);
                let (s, r) = part.plan.stage_axis_into(part.fields, dst, part.devices, transport, fabric, epoch, part.fault)?;
                sends.extend(s);
                receives.extend(r);
            }
            fabric.open(symbi_fabric::PhaseSpec { epoch, sends: &sends, receives: &receives })?;
            fabric.wait(deadline)?;
            for part in parts {
                part.plan.unpack_axis_at(part.dst_fields.unwrap_or(part.fields), fabric, axis, point)?;
            }
            fabric.close()?;
        }
        Ok(())
    };
    let result = run();
    *spent += clock.elapsed();
    result
}

/// the cuts of a slip level spread over launched workers: the faces each cut shares and the halos
/// cross between the workers at the exchanges of the current slip point, numbered by pass and by
/// their order in the pass, and every sum merges the workers' exact shares. `ids` names this
/// worker's tiles of the level in the order the solve lists their stores. a failure is kept, every
/// later operation skipped, and the driver reports it after the step
pub struct WorkerSlipCuts<'a, const D: usize, T, L: Link> {
    pub state: &'a PlanExchange<'a, D>,
    pub shared: &'a PlanExchange<'a, D>,
    pub cells: &'a PlanExchange<'a, D>,
    pub ids: &'a [TileId],
    pub devices: &'a [i32],
    pub transport: &'a T,
    pub fabric: std::cell::RefCell<&'a mut Fabric<L>>,
    pub workers: usize,
    pub half: u8,
    pub step: u64,
    pub attempt: u16,
    pub deadline: Duration,
    point: std::cell::Cell<ExchangePoint>,
    round: std::cell::Cell<u32>,
    seq: std::cell::Cell<u8>,
    failure: std::cell::RefCell<Option<WorkerError>>,
    spent: std::cell::Cell<Duration>,
}

impl<'a, const D: usize, T: HaloTransport, L: Link> WorkerSlipCuts<'a, D, T, L> {
    /// the exchanges an iterative pass may hold: the sequence number fills `op`'s high six bits
    pub const PASS_CAPACITY: u8 = 64;

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        state: &'a PlanExchange<'a, D>,
        shared: &'a PlanExchange<'a, D>,
        cells: &'a PlanExchange<'a, D>,
        ids: &'a [TileId],
        devices: &'a [i32],
        transport: &'a T,
        fabric: &'a mut Fabric<L>,
        half: u8,
        step: u64,
        attempt: u16,
        deadline: Duration,
    ) -> Self {
        let workers = state.placement().workers as usize;
        Self {
            state,
            shared,
            cells,
            ids,
            devices,
            transport,
            fabric: std::cell::RefCell::new(fabric),
            workers,
            half,
            step,
            attempt,
            deadline,
            point: std::cell::Cell::new(ExchangePoint::SlipSolve { half }),
            round: std::cell::Cell::new(0),
            seq: std::cell::Cell::new(0),
            failure: std::cell::RefCell::new(None),
            spent: std::cell::Cell::new(Duration::ZERO),
        }
    }

    /// the time the exchanges took, or the first failure
    pub fn finish(self) -> Result<Duration, WorkerError> {
        match self.failure.into_inner() {
            Some(e) => Err(e),
            None => Ok(self.spent.get()),
        }
    }

    fn failed(&self) -> bool {
        self.failure.borrow().is_some()
    }

    fn keep(&self, e: WorkerError) {
        self.failure.borrow_mut().get_or_insert(e);
    }

    /// field lists of this worker's tiles, each filled by `of`
    fn lists<'s, M: MemorySpace, const DOF: usize>(
        &self,
        plan: &'s PlanExchange<'_, D>,
        stores: &[&'s FieldStore<D, DOF, M, f64>],
        of: impl Fn(usize, &'s FieldStore<D, DOF, M, f64>) -> Vec<&'s Field<f64, D, M>>,
    ) -> HeldFields<'s, f64, D, M> {
        let mut lists = HeldFields::new(plan.held_tiles());
        for (k, (id, store)) in self.ids.iter().zip(stores).enumerate() {
            lists.set(*id, of(k, store));
        }
        lists
    }

    fn exchange<M: MemorySpace>(&self, plan: &PlanExchange<'_, D>, fields: &dyn TileFields<f64, D, M>, kind: u8) {
        if self.failed() {
            return;
        }
        let seq = self.seq.get();
        if seq >= Self::PASS_CAPACITY {
            self.keep(WorkerError::Numerics(format!("pass {} of {:?} holds more than {} exchanges", self.round.get(), self.point.get(), Self::PASS_CAPACITY)));
            return;
        }
        self.seq.set(seq + 1);
        let op = seq * symbi_fabric::PASS_KINDS + kind;
        let part = PlanPart { plan, fields, devices: self.devices, fault: None, dst_fields: None };
        let mut spent = self.spent.get();
        let mut fabric = self.fabric.borrow_mut();
        let result = exchange_pass(&[part], self.transport, &mut **fabric, self.point.get(), self.round.get(), op, self.step, self.attempt, self.deadline, &mut spent);
        self.spent.set(spent);
        if let Err(e) = result {
            let error = fail(&mut **fabric, e.into());
            drop(fabric);
            self.keep(error);
        }
    }
}

impl<const D: usize, const DOF: usize, M: MemorySpace, T: HaloTransport, L: Link> crate::substrate_seam::SlipCuts<D, DOF, M> for WorkerSlipCuts<'_, D, T, L> {
    fn faces(&self, stores: &[&FieldStore<D, DOF, M, f64>]) {
        let faces = self.lists(self.shared, stores, |_, s| s.fields.mhd.as_ref().expect("MHD fields").bface.b.iter().collect());
        self.exchange(self.shared, &faces, crate::atlas::SLIP_SHARED_FACES);
        let state = self.lists(self.state, stores, |_, s| plan_fields(s));
        self.exchange(self.state, &state, crate::atlas::SLIP_STATE);
    }

    fn cells(&self, stores: &[&FieldStore<D, DOF, M, f64>], fields: &[&Field<f64, D, M>]) {
        let cells = self.lists(self.cells, stores, |k, _| vec![fields[k]]);
        self.exchange(self.cells, &cells, crate::atlas::SLIP_CELLS);
    }

    fn sum(&self, local: symbi_algebra::ExactSum) -> symbi_algebra::ExactSum {
        if self.failed() {
            return local;
        }
        let mut fabric = self.fabric.borrow_mut();
        match combine_exact_sum(&mut **fabric, self.workers, &local, self.deadline) {
            Ok(total) => total,
            Err(e) => {
                drop(fabric);
                self.keep(e);
                local
            }
        }
    }

    fn enter(&self, part: crate::substrate_seam::SlipPart) {
        self.point.set(match part {
            crate::substrate_seam::SlipPart::Solve => ExchangePoint::SlipSolve { half: self.half },
            crate::substrate_seam::SlipPart::Commit => ExchangePoint::SlipCommit { half: self.half },
        });
        self.round.set(0);
        self.seq.set(0);
    }

    fn pass(&self, round: u32) {
        self.round.set(round);
        self.seq.set(0);
    }
}

/// the launched worker's scope: 1D to 3D grids in host memory, a curved spacetime only where
/// `curved` admits it (the relativistic gas and magnetized gas), a horizon body where the kernel
/// set books its diagnostic shell, and tracers on the cartesian chart of a flat spacetime alone. the charts and settings a launch admits are decided
/// at the launch's front door.
pub fn refuse<const D: usize, const DOF: usize, M: MemorySpace, K: KernelSet<D, DOF, M, f64>>(
    stores: &[&FieldStore<D, DOF, M, f64>],
    _kernels: &[&K],
    curved: bool,
) -> Result<(), WorkerError> {
    let refused = |reason: &str| {
        WorkerError::Refused(format!("{reason} is outside the distributed first release"))
    };
    if !matches!(D, 1..=3) {
        return Err(refused(&format!("a {D}-dimensional grid")));
    }
    for store in stores {
        if M::IS_DEVICE_ACCESSIBLE
            && let Some(reason) = device_scope_refusal(store)
        {
            return Err(refused(reason));
        }
        let flat = store.geom.spacetime == symbi_geometry::Spacetime::Minkowski;
        let reason = if !flat && !curved {
            Some(format!("the {:?} spacetime", store.geom.spacetime))
        } else if let Some((_, radius)) = crate::driver::horizon_request(store)
            && _kernels.iter().any(|k| k.horizon_accretion(store, radius).is_none())
        {
            Some("a horizon body on a kernel set without the diagnostic-shell kernels".to_string())
        } else if (store.tracers.is_some() || store.continuous_tracers.is_some()) && !flat {
            Some(format!("a tracer population on the {:?} spacetime", store.geom.spacetime))
        } else if store.continuous_tracers.is_some() && store.geom.coords != symbi_geometry::Geometry::Cartesian {
            Some("an Ito tracer population on a curvilinear chart".to_string())
        } else if store.tracers.is_some() && store.geom.coords != symbi_geometry::Geometry::Cartesian {
            Some("a tracer population on a curvilinear chart".to_string())
        } else {
            None
        };
        if let Some(reason) = reason {
            return Err(refused(&reason));
        }
    }
    Ok(())
}

/// the feature of `store` a launched worker on device memory refuses, if any. on device memory the
/// worker drains before every host read of its fields at the exchange, audit, body, checkpoint
/// and restart sites; tracers, a horizon body's shell ledger and the magnetic-slip solve read or
/// write fields on the host outside those sites
pub fn device_scope_refusal<const D: usize, const DOF: usize, M: symbi_xpu::MemoryStorage>(
    store: &FieldStore<D, DOF, M, f64>,
) -> Option<&'static str> {
    if store.tracers.is_some() || store.continuous_tracers.is_some() {
        Some("a tracer population on device memory")
    } else if crate::driver::horizon_request(store).is_some() {
        Some("a horizon body on device memory")
    } else if store.fields.mhd.as_ref().is_some_and(|mhd| mhd.magnetic_slip.is_some() || mhd.slip_quadrature.is_some()) {
        Some("a magnetic-slip body on device memory")
    } else {
        None
    }
}

/// the fields of every held tile in schema order, a list for each tile `exchange` leaves to
/// this worker and for no other: its size follows the worker's own tiles
pub fn field_lists<'a, const D: usize, const DOF: usize, M: MemorySpace, Sc: WorkerScalar>(
    exchange: &'a PlanExchange<'_, D>,
    tiles: &[TileId],
    stores: &[&'a FieldStore<D, DOF, M, Sc>],
) -> HeldFields<'a, Sc, D, M> {
    let mut lists = HeldFields::new(exchange.held_tiles());
    for (tile, store) in tiles.iter().zip(stores) {
        lists.set(*tile, plan_fields(store));
    }
    lists
}

/// one exchange point: every axis phase in plan order, each waited to completion.
#[allow(clippy::too_many_arguments)]
pub fn exchange_point<const D: usize, const DOF: usize, M, Sc, T, L>(
    exchange: &PlanExchange<'_, D>,
    tiles: &[TileId],
    stores: &[&FieldStore<D, DOF, M, Sc>],
    devices: &[i32],
    transport: &T,
    fabric: &mut Fabric<L>,
    point: ExchangePoint,
    step: u64,
    attempt: u16,
    deadline: Duration,
    spent: &mut Duration,
) -> Result<(), FabricError>
where
    M: MemorySpace,
    Sc: WorkerScalar,
    T: HaloTransport<Sc>,
    L: Link,
{
    let fields = field_lists(exchange, tiles, stores);
    exchange_point_fields(exchange, &fields, devices, transport, fabric, point, step, attempt, deadline, spent)?;
    // a tile whose every state transfer moved at this point holds its neighbors' primitives as
    // they stand; a point that moves the flag band alone leaves the halo as current as it was
    for (tile, store) in tiles.iter().zip(stores) {
        if exchange.refreshes_state_halo(*tile, point) {
            store.mark_primitive_halo_current();
        }
    }
    Ok(())
}

/// the one refresh of a fixed isothermal closure's halo on the tiles a worker holds, after their
/// interiors hold it (from the initial state or from a checkpoint) and before its first reader:
/// every cut ghost takes its neighbor's stored cell through `exchange` at the closure point, a
/// periodic face of the grid among them where the axis is cut, every cell beyond another face of
/// the grid is continued by `closure_image`, and each kernel set takes the result. the closure
/// is fixed in time, so the march carries it no further
#[allow(clippy::too_many_arguments)]
pub fn refresh_closure_halo<const D: usize, const DOF: usize, M, Sc, K, T, L>(
    exchange: &PlanExchange<'_, D>,
    tiles: &[TileId],
    stores: &[&FieldStore<D, DOF, M, Sc>],
    kernels: &[&K],
    devices: &[i32],
    transport: &T,
    fabric: &mut Fabric<L>,
    deadline: Duration,
) -> Result<(), FabricError>
where
    M: MemorySpace,
    Sc: WorkerScalar,
    K: KernelSet<D, DOF, M, Sc>,
    T: HaloTransport<Sc>,
    L: Link,
{
    let mut fields = HeldFields::new(exchange.held_tiles());
    for (tile, store) in tiles.iter().zip(stores) {
        let cs2 = store.fields.cs2.as_ref().expect("a run under a closure field stores it on every tile");
        fields.set(*tile, vec![cs2]);
    }
    let mut spent = Duration::ZERO;
    exchange_point_fields(exchange, &fields, devices, transport, fabric, ExchangePoint::Closure, 0, 0, deadline, &mut spent)?;
    crate::decomp::drain_devices::<M>(devices);
    for (store, kernels) in stores.iter().zip(kernels) {
        store.continue_isothermal_cs2_beyond_grid();
        kernels.adopt_closure(store);
    }
    Ok(())
}

/// one forward-euler stage of length `dt` over the held tiles, before the prime of a run that
/// declares a stationary target: the seeded target's halos cross the cuts at the
/// equilibrium-prime point, every tile marks its troubled cells, the workers agree whether any
/// did and carry the flags across the cuts, and every tile corrects; the workers agree whether
/// any tile's redo rejected the stage, an error on every worker. the stage clocks stand at their
/// entry afterwards. the caller saves and restores the state.
#[allow(clippy::too_many_arguments)]
pub fn probe_equilibrium<const D: usize, const DOF: usize, M, K, T, L>(
    exchange: &PlanExchange<'_, D>,
    tiles: &[TileId],
    stores: &[&FieldStore<D, DOF, M, f64>],
    kernels: &[&K],
    devices: &[i32],
    transport: &T,
    fabric: &mut Fabric<L>,
    deadline: Duration,
    dt_of: &mut dyn FnMut(&mut Fabric<L>) -> Result<f64, WorkerError>,
) -> Result<f64, WorkerError>
where
    M: MemorySpace,
    K: KernelSet<D, DOF, M, f64>,
    T: HaloTransport,
    L: Link,
{
    let dev = |k: usize| devices[tiles[k].0 as usize];
    let mut spent = Duration::ZERO;
    for k in 0..stores.len() {
        with_device(dev(k), || {
            kernels[k].c2p(stores[k]);
            kernels[k].ghost_fill(stores[k]);
        });
    }
    exchange_point(exchange, tiles, stores, devices, transport, fabric, ExchangePoint::EquilibriumPrime, 0, 0, deadline, &mut spent)?;
    flip_polar_bands(exchange, tiles, stores, kernels, devices);
    for k in 0..stores.len() {
        with_device(dev(k), || kernels[k].ghost_fill(stores[k]));
    }
    // the caller anchors the primed target before the fluxes are evaluated
    let dt = dt_of(fabric)?;
    let args = crate::stage::StageArgs {
        dt,
        a0: 0.0,
        ac: 1.0,
        stage: 0,
        n_stages: 1,
        injection_weight: 1.0,
        allow_elision: false,
        exit_fraction: 1.0,
    };
    let mut troubled = 0u64;
    for k in 0..stores.len() {
        troubled += with_device(dev(k), || fold_stage_through_mark(stores[k], kernels[k], args, &mut |_| {}));
    }
    let any_troubled = fabric.collective(OpKind::Any, u64::from(troubled > 0), deadline)?;
    let mut cut_trouble = vec![false; stores.len()];
    if any_troubled != 0 {
        exchange_point(exchange, tiles, stores, devices, transport, fabric, ExchangePoint::EquilibriumTroubled, 0, 0, deadline, &mut spent)?;
        for k in 0..stores.len() {
            cut_trouble[k] = with_device(dev(k), || {
                exchange.trouble_regions(tiles[k]).iter().any(|region| kernels[k].fofc_flags_in(stores[k], region) > 0)
            });
        }
    }
    let mut rejected = false;
    for k in 0..stores.len() {
        // the probe is a diagnostic stage: each kernel's freeze count stands where the probe
        // found it, so the march's level-wide count starts equal on every tile of every worker
        let streak = kernels[k].freeze_streak();
        let outcome = with_device(dev(k), || fold_stage_from_correction(stores[k], kernels[k], args, cut_trouble[k], &mut |_| {}));
        kernels[k].set_freeze_streak(streak);
        rejected |= outcome != StageOutcome::Accepted;
        stores[k].reset_state_clock();
    }
    if fabric.collective(OpKind::Any, u64::from(rejected), deadline)? != 0 {
        return Err(WorkerError::Numerics("the stationary target's probe stage was rejected by the admissibility redo".into()));
    }
    Ok(dt)
}

/// one plan's share of a phase several plans open together: the plan, the fields of the
/// tiles it moves (in its schema order, indexed by its tile ids) and the device per tile
pub struct PlanPart<'a, const D: usize, M: MemorySpace, Sc = f64> {
    pub plan: &'a PlanExchange<'a, D>,
    pub fields: &'a dyn TileFields<Sc, D, M>,
    pub devices: &'a [i32],
    /// a fault injected into this worker's sends of the part, for the exactly-once gates
    pub fault: Option<StagingFault>,
    /// the fields the part writes, where they differ from the fields it reads
    pub dst_fields: Option<&'a dyn TileFields<Sc, D, M>>,
}

/// one exchange point over several plans: every axis phase opens once with the union of
/// the plans' sends and receives (the plans hold disjoint fabric id ranges), so two levels,
/// or the root state and its conserved seed, move in one phase of the table
#[allow(clippy::too_many_arguments)]
pub fn exchange_point_plans<const D: usize, M, Sc, T, L>(
    parts: &[PlanPart<'_, D, M, Sc>],
    transport: &T,
    fabric: &mut Fabric<L>,
    point: ExchangePoint,
    step: u64,
    attempt: u16,
    deadline: Duration,
    spent: &mut Duration,
) -> Result<(), FabricError>
where
    M: MemorySpace,
    Sc: WorkerScalar,
    T: HaloTransport<Sc>,
    L: Link,
{
    // the kernels before the exchange complete on the clock of the compute that launched them
    let drain = || {
        for part in parts {
            crate::decomp::drain_devices::<M>(part.devices);
        }
    };
    drain();
    let clock = Instant::now();
    let first = parts.first().expect("at least one plan");
    let mut run = || -> Result<(), FabricError> {
        for axis in 0..D {
            // the strips are gathered and scattered by host code, after every kernel that wrote
            // them; a scatter is complete before the next kernel launches
            drain();
            let epoch = first.plan.epoch(point, step, attempt, axis);
            let mut sends = Vec::new();
            let mut receives = Vec::new();
            for part in parts {
                let dst = part.dst_fields.unwrap_or(part.fields);
                let (s, r) = part.plan.stage_axis_into(part.fields, dst, part.devices, transport, fabric, epoch, part.fault)?;
                sends.extend(s);
                receives.extend(r);
            }
            fabric.open(symbi_fabric::PhaseSpec { epoch, sends: &sends, receives: &receives })?;
            fabric.wait(deadline)?;
            for part in parts {
                part.plan.unpack_axis_at(part.dst_fields.unwrap_or(part.fields), fabric, axis, point)?;
            }
            fabric.close()?;
        }
        Ok(())
    };
    let result = run();
    *spent += clock.elapsed();
    result
}

/// `exchange_point` over a prepared field list (`fields[tile][field]` in the plan's schema
/// order), for a plan over any field set (the conserved seed, a fine level's primitives)
#[allow(clippy::too_many_arguments)]
pub fn exchange_point_fields<const D: usize, M, Sc, T, L>(
    exchange: &PlanExchange<'_, D>,
    fields: &dyn TileFields<Sc, D, M>,
    devices: &[i32],
    transport: &T,
    fabric: &mut Fabric<L>,
    point: ExchangePoint,
    step: u64,
    attempt: u16,
    deadline: Duration,
    spent: &mut Duration,
) -> Result<(), FabricError>
where
    M: MemorySpace,
    Sc: WorkerScalar,
    T: HaloTransport<Sc>,
    L: Link,
{
    // the kernels before the exchange complete on the clock of the compute that launched them
    crate::decomp::drain_devices::<M>(devices);
    let clock = Instant::now();
    let mut run = || -> Result<(), FabricError> {
        for axis in 0..D {
            // the strips are gathered and scattered by host code, after every kernel that wrote
            // them; a scatter is complete before the next kernel launches
            crate::decomp::drain_devices::<M>(devices);
            let epoch = exchange.epoch(point, step, attempt, axis);
            let staged = Instant::now();
            exchange.open_axis(fields, devices, transport, fabric, epoch)?;
            let opened = Instant::now();
            fabric.wait(deadline)?;
            let landed = Instant::now();
            exchange.finish_axis_at(fields, fabric, axis, point)?;
            crate::plan_exchange::profile_phase(point, step, axis, opened - staged, landed - opened, landed.elapsed());
        }
        Ok(())
    };
    let result = run();
    *spent += clock.elapsed();
    result
}

/// the post-step context of a worker: each tile's work on its device, a count combined over
/// the tiles it holds, and a halo refresh through the post-step exchange point, the polar
/// bands signed and the physical ghosts refilled at the cut corners. a fabric failure during
/// the refresh is kept for the caller, which ends the session
struct WorkerStep<'a, 'p, const D: usize, K, T, L: Link> {
    exchange: &'a PlanExchange<'p, D>,
    tiles: &'a [TileId],
    devices: &'a [i32],
    transport: &'a T,
    fabric: &'a mut Fabric<L>,
    kernels: &'a [&'a K],
    step: u64,
    attempt: u16,
    deadline: Duration,
    spent: &'a mut Duration,
    failure: Option<WorkerError>,
    /// the stage whose excision this context refreshes, the stage count for the post-step
    excise_at: u8,
    /// the excision sweep count every worker agreed at the session's start
    excise_passes: usize,
}

impl<'a, 'p, const D: usize, const DOF: usize, M, K, T, L> crate::stage::StepContext<D, DOF, M>
    for WorkerStep<'a, 'p, D, K, T, L>
where
    M: MemorySpace,
    K: KernelSet<D, DOF, M, f64>,
    T: HaloTransport,
    L: Link,
{
    fn on_tile(&self, k: usize, f: &mut dyn FnMut()) {
        with_device(self.devices[self.tiles[k].0 as usize], || f())
    }
    /// the excision sweep count, the only count the recipe combines: fixed by the run's radius
    /// and agreed by every worker at the session's start
    fn combine_max(&mut self, local: usize) -> usize {
        debug_assert!(local <= self.excise_passes, "a tile sweeps more often than the agreed count");
        self.excise_passes
    }
    fn refresh_halos(&mut self, stores: &[&FieldStore<D, DOF, M, f64>], at: crate::stage::RefreshAt) {
        use crate::stage::RefreshAt;
        if self.failure.is_some() {
            return;
        }
        // one sweep per excision, agreed at the session's start: each refresh has its own point
        let point = match at {
            RefreshAt::Phase => ExchangePoint::PostStep,
            RefreshAt::ExciseSweep(0) => ExchangePoint::ExciseSweep(self.excise_at),
            RefreshAt::ExciseSweep(pass) => unreachable!("excision sweep {pass} beyond the agreed single sweep"),
            RefreshAt::ExciseRebuild => ExchangePoint::ExciseRebuild(self.excise_at),
        };
        let moved = exchange_point(
            self.exchange,
            self.tiles,
            stores,
            self.devices,
            self.transport,
            self.fabric,
            point,
            self.step,
            self.attempt,
            self.deadline,
            self.spent,
        );
        if let Err(e) = moved {
            self.failure = Some(e.into());
            return;
        }
        flip_polar_bands(self.exchange, self.tiles, stores, self.kernels, self.devices);
        for (k, store) in stores.iter().enumerate() {
            with_device(self.devices[self.tiles[k].0 as usize], || self.kernels[k].ghost_fill(store));
        }
    }
    /// every worker's sums merged exactly where this worker books the receipt: on the
    /// coordinator under the reduction, on every worker under the gathered reference
    fn combine_sums(&mut self, local: Vec<symbi_algebra::ExactSum>) -> Option<Vec<symbi_algebra::ExactSum>> {
        if self.failure.is_some() {
            return None;
        }
        let workers = self.exchange.placement().workers as usize;
        let whole = match receipt_merge() {
            ReceiptMerge::Reduce => reduce_exact_sums(self.fabric, &local, self.deadline),
            ReceiptMerge::Gather => combine_exact_sums(self.fabric, workers, &local, self.deadline).map(Some),
        };
        match whole {
            Ok(whole) => whole,
            Err(e) => {
                self.failure = Some(e);
                None
            }
        }
    }
}

/// the words one body's delta travels in: the wire form of its exact force, normal force,
/// torque, accreted mass, accreted energy and exported slip heat
pub const fn body_delta_words(d: usize) -> usize {
    (2 * d + 6) * symbi_algebra::ExactSum::WORDS
}

pub fn encode_body_delta<const D: usize>(delta: &symbi_ib::ExactBodyDelta<D>, out: &mut Vec<u64>) {
    out.extend(delta.to_words());
}

pub fn decode_body_delta<const D: usize>(idx: usize, words: &[u64]) -> Result<symbi_ib::ExactBodyDelta<D>, String> {
    symbi_ib::ExactBodyDelta::from_words(idx, words)
}

/// negate the odd components of every polar ghost band this worker holds, after an antipodal
/// exchange filled it with rotated interior copies and before the physical refill reads the
/// band's edge. a plan without a seam has no band.
pub fn flip_polar_bands<const D: usize, const DOF: usize, M, Sc, K>(
    exchange: &PlanExchange<'_, D>,
    tiles: &[TileId],
    stores: &[&FieldStore<D, DOF, M, Sc>],
    kernels: &[&K],
    devices: &[i32],
) where
    M: MemorySpace,
    Sc: WorkerScalar,
    K: KernelSet<D, DOF, M, Sc>,
{
    let plan = exchange.plan();
    let Some(seam) = plan.seam.as_ref() else {
        return;
    };
    for &(tile, side) in &plan.polar_bands {
        if let Some(k) = tiles.iter().position(|&t| t == tile) {
            with_device(devices[tile.0 as usize], || {
                kernels[k].flip_polar_band(stores[k], seam.mirror, side, plan.reach)
            });
        }
    }
}

/// audit the shared interface faces after the exchange `at`, booking the cost. a plan with
/// no face field along a cut has nothing to audit and opens no phase.
#[allow(clippy::too_many_arguments)]
pub fn audit_point<const D: usize, const DOF: usize, M, Sc, L>(
    exchange: &PlanExchange<'_, D>,
    tiles: &[TileId],
    stores: &[&FieldStore<D, DOF, M, Sc>],
    devices: &[i32],
    fabric: &mut Fabric<L>,
    at: AuditAt,
    step: u64,
    attempt: u16,
    deadline: Duration,
    report: &mut WorkerReport,
) -> Result<(), WorkerError>
where
    M: MemorySpace,
    Sc: WorkerScalar,
    L: Link,
{
    if !exchange.has_audits() {
        return Ok(());
    }
    // the audit reads the interface faces on the host, after every kernel that wrote them
    crate::decomp::drain_devices::<M>(devices);
    let fields = field_lists(exchange, tiles, stores);
    let cost = exchange
        .audit(&fields, fabric, at, step, attempt, deadline)
        .map_err(|e| match e {
            AuditError::Fabric(e) => WorkerError::Fabric(e),
            AuditError::Mismatch(m) => WorkerError::Interface(m),
        })?;
    report.audits += 1;
    report.audit_cost.faces += cost.faces;
    report.audit_cost.wire_bytes += cost.wire_bytes;
    report.audit_cost.elapsed += cost.elapsed;
    Ok(())
}

/// a local fatal error: every peer is told before it is returned.
pub fn fail<L: Link>(fabric: &mut Fabric<L>, err: WorkerError) -> WorkerError {
    // the step in progress ends here: its guard acts are discarded, so the run scope closes
    // resolved and the error reaches the caller instead of the ledger's unresolved-step halt.
    if crate::guard_ledger::scope_is_open() {
        crate::guard_ledger::step_discard();
    }
    if crate::conservation_ledger::scope_is_open() {
        crate::conservation_ledger::step_discard();
    }
    match &err {
        WorkerError::Fabric(FabricError::PeerAborted { .. } | FabricError::Disconnected { .. }) => {
        }
        other => fabric.abort(&other.to_string()),
    }
    err
}

/// the part of a worker's tile schedule that stands for the whole run: the plan chosen from the
/// worker's tiles, its pool, the operators its kernel sets hand over and what those operators
/// declare they consume, with the operators themselves and the flux's declared inputs. what a
/// stage adds is what each tile holds as the stage opens
struct TileRun<const D: usize, const DOF: usize, M: MemorySpace, Sc: WorkerScalar> {
    plan: crate::tile_schedule::TilePlan,
    fluxes: Vec<crate::substrate_seam::FluxApart<D, DOF, M, Sc>>,
    updates: Vec<crate::substrate_seam::UpdateApart<D, DOF, M, Sc>>,
    recoveries: Vec<crate::substrate_seam::RecoveryApart<D, DOF, M, Sc>>,
    /// the inputs each tile's flux declares, checked against the stage order when the run
    /// settled; a stage checks them against what the tile holds
    flux_inputs: Vec<Vec<crate::stage_readiness::StageInput>>,
}

impl<const D: usize, const DOF: usize, M: MemorySpace, Sc: WorkerScalar> TileRun<D, DOF, M, Sc> {
    fn settle<K: KernelSet<D, DOF, M, Sc>>(stores: &[&FieldStore<D, DOF, M, Sc>], kernels: &[&K], n_stages: usize) -> Self {
        use crate::stage::{PhaseKind, STAGE_PIPELINE};
        use crate::stage_readiness::{Declined, StoreFacts, ready_at_its_place, ready_at_stage_open};
        use crate::tile_schedule::{Facts, held_in_tile_order, plan, request};
        let facts = Facts { tiles: stores.len(), pool_threads: symbi_exec::policy::pool_of_caller().0, host: M::IS_HOST_RESIDENT && !M::IS_DEVICE_ACCESSIBLE };
        let none = |plan| Self { plan, fluxes: Vec::new(), updates: Vec::new(), recoveries: Vec::new(), flux_inputs: Vec::new() };
        if let Some(reason) = held_in_tile_order(request(), &facts) {
            return none(crate::tile_schedule::TilePlan::tile_order(facts, reason));
        }
        let fluxes: Option<Vec<_>> = kernels.iter().map(|kernel| kernel.flux_apart()).collect();
        let updates: Option<Vec<_>> = kernels.iter().map(|kernel| kernel.godunov_apart()).collect();
        let recoveries: Option<Vec<_>> = kernels.iter().map(|kernel| kernel.c2p_apart()).collect();
        let gates = |k: usize| crate::stage_readiness::gates_of(stores[k], kernels[k]);
        // the flux against the stage order alone, a tile's own facts taken as met: the stages
        // check those as they open
        let met = StoreFacts { interior_recovered: true, halo_current: true };
        let flux_inputs: Result<Vec<_>, Declined> = (0..stores.len())
            .map(|k| {
                let inputs = kernels[k].flux_inputs(stores[k]).ok_or(Declined::Undeclared)?;
                ready_at_stage_open(STAGE_PIPELINE, gates(k), PhaseKind::Flux, &inputs, met)?;
                Ok(inputs)
            })
            .collect();
        // the update at its place at every stage of the scheme
        let update_ready = (0..stores.len()).try_for_each(|k| {
            let inputs = kernels[k].godunov_inputs(stores[k]).ok_or(Declined::Undeclared)?;
            (0..n_stages).try_for_each(|stage| ready_at_its_place(STAGE_PIPELINE, gates(k), PhaseKind::Godunov, &inputs, stage))
        });
        // the recovery at its place, its hook ahead of it, at every stage
        let recovery_ready = (0..stores.len()).try_for_each(|k| {
            let inputs = kernels[k].c2p_inputs(stores[k]).ok_or(Declined::Undeclared)?;
            (0..n_stages).try_for_each(|stage| ready_at_its_place(STAGE_PIPELINE, gates(k), PhaseKind::C2p, &inputs, stage))
        });
        let chosen = plan(
            request(),
            facts,
            [fluxes.is_some(), updates.is_some(), recoveries.is_some()],
            [
                flux_inputs.as_ref().map(|_| ()).map_err(Declined::reason),
                update_ready.map_err(|declined| declined.reason()),
                recovery_ready.map_err(|declined| declined.reason()),
            ],
        );
        Self {
            plan: chosen,
            fluxes: fluxes.filter(|_| chosen.flux).unwrap_or_default(),
            updates: updates.filter(|_| chosen.update).unwrap_or_default(),
            recoveries: recoveries.filter(|_| chosen.recovery).unwrap_or_default(),
            flux_inputs: flux_inputs.ok().filter(|_| chosen.flux).unwrap_or_default(),
        }
    }
}

/// one stage of a worker's tiles: each tile folds on its device under the run's stage hook, the
/// axis rings are assembled across the workers, the troubled flags cross the cuts at the stage's
/// troubled exchange point, and every agreement is one vote of this worker over the fabric
struct WorkerStage<'a, 'p, 'h, const D: usize, const DOF: usize, M, Sc, K, T, L>
where
    M: MemorySpace,
    Sc: WorkerScalar,
    K: KernelSet<D, DOF, M, Sc>,
    T: HaloTransport<Sc>,
    L: Link,
{
    stores: &'a [&'a FieldStore<D, DOF, M, Sc>],
    kernels: &'a [&'a K],
    tiles: &'a [TileId],
    devices: &'a [i32],
    exchange: &'a PlanExchange<'p, D>,
    transport: &'a T,
    fabric: &'a mut Fabric<L>,
    timing: &'a mut WorkerTiming,
    stage_hook: &'a mut crate::decomp::TileStageHook<'h, D, DOF, M, Sc>,
    args: StageArgs,
    axis_rings: bool,
    n_cells: [usize; D],
    ring_len: u64,
    deadline: Duration,
    iter: u64,
    attempt: u16,
    /// the global cell a test fault raises troubled at this stage
    injected: Option<[isize; D]>,
    /// a test fault rejects this stage
    forced: bool,
    /// the run's tile schedule, settled at the first stage that asks
    run: &'a mut Option<TileRun<D, DOF, M, Sc>>,
    /// whether this stage's face fluxes were computed that way
    fluxed_together: bool,
    /// whether this stage's conserved updates were made one tile to a pool thread
    updated_together: bool,
    /// tile by tile, the operator of this stage made with the tiles together that the tile's
    /// stage resumes from: taken by the span that folds the tile through its mark
    made_apart: Vec<Option<crate::stage::MadeApart>>,
    /// whether this stage's primitives were recovered one tile to a pool thread
    recovered_together: bool,
}

impl<const D: usize, const DOF: usize, M, Sc, K, T, L> WorkerStage<'_, '_, '_, D, DOF, M, Sc, K, T, L>
where
    M: MemorySpace,
    Sc: WorkerScalar,
    K: KernelSet<D, DOF, M, Sc>,
    T: HaloTransport<Sc>,
    L: Link,
{
    fn dev(&self, k: usize) -> i32 {
        self.devices[self.tiles[k].0 as usize]
    }
}

impl<const D: usize, const DOF: usize, M, Sc, K, T, L> crate::collective_stage::StageCollective for WorkerStage<'_, '_, '_, D, DOF, M, Sc, K, T, L>
where
    M: MemorySpace,
    Sc: WorkerScalar,
    K: KernelSet<D, DOF, M, Sc>,
    T: HaloTransport<Sc>,
    L: Link,
{
    type Error = WorkerError;

    fn tiles(&self) -> usize {
        self.stores.len()
    }

    // the stage's tile-local operators under the run's schedule. a run in tile order asks
    // nothing more of a stage; a run with its tiles together asks each tile whether it holds
    // what its flux consumes as this stage opens. operators run with the tiles together leave
    // the marks, the exchanges, the agreements and the receipts on this thread in tile order
    fn ahead_of_marks(&mut self) -> Result<(), WorkerError> {
        let (stores, kernels, n_stages) = (self.stores, self.kernels, self.args.n_stages);
        let run = self.run.get_or_insert_with(|| TileRun::settle(stores, kernels, n_stages));
        if !run.plan.flux {
            return Ok(());
        }
        let holds = run.flux_inputs.iter().zip(stores).all(|(inputs, store)| crate::stage_readiness::holds_at_stage_open(inputs, store.stage_open_facts()).is_ok());
        if !holds {
            return Ok(());
        }
        use crate::stage::MadeApart;
        let fluxed = crate::stage::fold_fluxes_ahead(stores, &run.fluxes);
        self.fluxed_together = true;
        if !run.plan.update {
            assert!(!run.plan.recovery, "a recovery made with the tiles together follows an update made with them");
            self.made_apart = fluxed.into_iter().map(|flux| Some(MadeApart::Flux(flux))).collect();
            return Ok(());
        }
        // each tile in order through every phase before its update, the updates together, and
        // the marks then fold each tile from the phase after its update
        let due = fluxed
            .into_iter()
            .enumerate()
            .map(|(k, flux)| {
                let (store, kernel, args, hook) = (stores[k], kernels[k], self.args, &mut *self.stage_hook);
                crate::stage::fold_stage_before_update(store, kernel, args, Some(flux), &mut |hp| hook(k, store, hp, args))
            })
            .collect();
        let updated = crate::stage::fold_updates_ahead(stores, &run.updates, self.args, due);
        self.updated_together = true;
        if !run.plan.recovery {
            self.made_apart = updated.into_iter().map(|after| Some(MadeApart::Update(after))).collect();
            return Ok(());
        }
        // each tile in order from the phase after its update through its sources, its stage
        // hook and its extrema, the recoveries together, and the marks then read each tile's
        // recovery status in tile order
        let due = updated
            .into_iter()
            .enumerate()
            .map(|(k, after)| {
                let (store, kernel, args, hook) = (stores[k], kernels[k], self.args, &mut *self.stage_hook);
                crate::stage::fold_stage_before_recovery(store, kernel, args, after, &mut |hp| hook(k, store, hp, args))
            })
            .collect();
        let recovered = crate::stage::fold_recoveries_ahead(stores, &run.recoveries, due);
        self.recovered_together = true;
        self.made_apart = recovered.into_iter().map(|done| Some(MadeApart::Recovery(done))).collect();
        Ok(())
    }

    fn mark(&mut self, k: usize) -> Result<u64, WorkerError> {
        let (store, kernel, args, dev, hook) = (self.stores[k], self.kernels[k], self.args, self.dev(k), &mut *self.stage_hook);
        // a tile with an operator made with the tiles together resumes past it
        let made = self.made_apart.get_mut(k).and_then(Option::take);
        Ok(with_device(dev, || match made {
            Some(made) => crate::stage::fold_stage_through_mark_from(store, kernel, args, made, &mut |hp| hook(k, store, hp, args)),
            None => fold_stage_through_mark(store, kernel, args, &mut |hp| hook(k, store, hp, args)),
        }))
    }

    fn axis_rings(&self) -> bool {
        self.axis_rings
    }

    fn mark_through_emf(&mut self, k: usize) -> Result<(), WorkerError> {
        let (store, kernel, args, dev, hook) = (self.stores[k], self.kernels[k], self.args, self.dev(k), &mut *self.stage_hook);
        with_device(dev, || fold_stage_through_emf(store, kernel, args, &mut |hp| hook(k, store, hp, args)));
        Ok(())
    }

    // every worker supplies the ring copies its tiles own to one assembled vector and reconciles
    // the rings it holds from it
    fn reconcile_rings(&mut self) -> Result<crate::axis_ring::RingsReconciled, WorkerError> {
        let entries: Vec<(u64, u64)> =
            self.stores.iter().flat_map(|s| crate::axis_ring::ring_entries(s, self.n_cells)).collect();
        let clock = Instant::now();
        let deadline = self.deadline;
        let assembled = self
            .fabric
            .assemble_windowed(self.ring_len, &entries, deadline)
            .map_err(|e| fail(self.fabric, e.into()))?;
        self.timing.collectives += clock.elapsed();
        Ok(crate::axis_ring::reconcile_from_assembly(self.stores, self.n_cells, &assembled, symbi_fabric::ABSENT))
    }

    fn curl(&mut self, k: usize, reconciled: &crate::axis_ring::RingsReconciled) -> Result<(), WorkerError> {
        let (store, kernel, args, dev, hook) = (self.stores[k], self.kernels[k], self.args, self.dev(k), &mut *self.stage_hook);
        with_device(dev, || fold_stage_curl(store, kernel, args, reconciled, &mut |hp| hook(k, store, hp, args)));
        Ok(())
    }

    fn derive_pole_faces(&mut self, cells: bool) -> Result<(), WorkerError> {
        derive_pole_faces(self.tiles, self.stores, self.kernels, self.devices, self.fabric, (self.n_cells, self.ring_len), self.deadline, self.timing, cells)
    }

    fn mark_after_curl(&mut self, k: usize) -> Result<u64, WorkerError> {
        let (store, kernel, args, dev, hook) = (self.stores[k], self.kernels[k], self.args, self.dev(k), &mut *self.stage_hook);
        Ok(with_device(dev, || fold_stage_after_curl_through_mark(store, kernel, args, &mut |hp| hook(k, store, hp, args))))
    }

    fn injected_trouble(&mut self, k: usize) -> u64 {
        self.injected
            .and_then(|cell| self.exchange.local_cell(self.tiles[k], cell))
            .map_or(0, |local| raise_troubled_cell(self.stores[k], local))
    }

    fn any(&mut self, local: bool) -> Result<bool, WorkerError> {
        let clock = Instant::now();
        let deadline = self.deadline;
        let any = self.fabric.collective(OpKind::Any, u64::from(local), deadline).map_err(|e| fail(self.fabric, e.into()))?;
        self.timing.collectives += clock.elapsed();
        Ok(any != 0)
    }

    // a face on a cut takes the first-order flux when either cell sharing it is troubled: every
    // flag ghost on a cut is rewritten here, so none survives from an earlier stage or attempt
    fn exchange_trouble(&mut self) -> Result<Vec<bool>, WorkerError> {
        let deadline = self.deadline;
        exchange_point(
            self.exchange,
            self.tiles,
            self.stores,
            self.devices,
            self.transport,
            self.fabric,
            ExchangePoint::Troubled(self.args.stage as u8),
            self.iter,
            self.attempt,
            deadline,
            &mut self.timing.exchange,
        )
        .map_err(|e| fail(self.fabric, e.into()))?;
        Ok((0..self.stores.len())
            .map(|k| {
                with_device(self.dev(k), || {
                    self.exchange.trouble_regions(self.tiles[k]).iter().any(|region| self.kernels[k].fofc_flags_in(self.stores[k], region) > 0)
                })
            })
            .collect())
    }

    fn correct(&mut self, k: usize, cut_trouble: bool) -> Result<bool, WorkerError> {
        let (store, kernel, args, dev, hook) = (self.stores[k], self.kernels[k], self.args, self.dev(k), &mut *self.stage_hook);
        let outcome = with_device(dev, || fold_stage_from_correction(store, kernel, args, cut_trouble, &mut |hp| hook(k, store, hp, args)));
        Ok(outcome == StageOutcome::RetryStep)
    }

    fn freeze_streak(&self, k: usize) -> u32 {
        self.kernels[k].freeze_streak()
    }

    fn set_freeze_streak(&mut self, k: usize, streak: u32) {
        self.kernels[k].set_freeze_streak(streak);
    }

    fn forced_rejection(&mut self) -> bool {
        self.forced
    }

    // under the reduction the retry vote carries this worker's part of the stage's receipts to
    // the coordinator; the gathered reference votes alone and merges afterwards
    fn agree_retry(&mut self, local: bool) -> Result<bool, WorkerError> {
        if receipt_merge() != ReceiptMerge::Reduce || !crate::conservation_ledger::scope_is_open() {
            return self.any(local);
        }
        let clock = Instant::now();
        let agreed = reduce_stage_receipts(self.fabric, local, self.deadline);
        self.timing.collectives += clock.elapsed();
        agreed.map_err(|e| fail(self.fabric, e))
    }

    fn merge_receipts(&mut self) -> Result<(), WorkerError> {
        if receipt_merge() != ReceiptMerge::Gather {
            return Ok(());
        }
        let clock = Instant::now();
        let workers = self.exchange.placement().workers as usize;
        let merged = combine_stage_receipts(self.fabric, workers, self.deadline);
        self.timing.collectives += clock.elapsed();
        merged.map_err(|e| fail(self.fabric, e))
    }
}

/// the stage tail of a worker's tiles: the excision through `WorkerStep` at the session-agreed
/// sweep count, the halos at the stage's exchange point (and the audit of every shared face when
/// asked), the tracers' layouts from the plan, and the tracers crossing to other workers' tiles
/// through the fabric
struct WorkerTileTail<'a, 's, 'p, const D: usize, const DOF: usize, M, K, T, L>
where
    M: MemorySpace,
    K: KernelSet<D, DOF, M, f64>,
    T: HaloTransport,
    L: Link,
{
    stores: &'a mut [&'s mut FieldStore<D, DOF, M, f64>],
    kernels: &'a [&'a K],
    tiles: &'a [TileId],
    devices: &'a [i32],
    exchange: &'a PlanExchange<'p, D>,
    transport: &'a T,
    fabric: &'a mut Fabric<L>,
    timing: &'a mut WorkerTiming,
    report: &'a mut WorkerReport,
    ledgers: &'a mut Vec<std::collections::BTreeMap<crate::mass_transport::ContainerId, f64>>,
    layouts: &'a [crate::tracers::TransportLayout<D>],
    discrete: bool,
    continuous: bool,
    audit: bool,
    /// a test fault holds this worker ahead of this stage's halo exchange
    hold: Option<Duration>,
    /// a test fault times this stage's halo exchange
    timed: bool,
    excise_passes: usize,
    deadline: Duration,
    iter: u64,
    attempt: u16,
    stage: u8,
}

impl<const D: usize, const DOF: usize, M, K, T, L> crate::stage_tail::FlatStageTail<D, DOF, M>
    for WorkerTileTail<'_, '_, '_, D, DOF, M, K, T, L>
where
    M: MemorySpace,
    K: KernelSet<D, DOF, M, f64>,
    T: HaloTransport,
    L: Link,
{
    type Error = WorkerError;

    // the sweep and the rebuild refreshed at their own points, before the stage's halos move
    fn excise(&mut self) -> Result<(), WorkerError> {
        if self.excise_passes == 0 {
            return Ok(());
        }
        let sh: Vec<&FieldStore<D, DOF, M, f64>> = self.stores.iter().map(|s| &**s).collect();
        let mut step = WorkerStep {
            exchange: self.exchange,
            tiles: self.tiles,
            devices: self.devices,
            transport: self.transport,
            fabric: &mut *self.fabric,
            kernels: self.kernels,
            step: self.iter,
            attempt: self.attempt,
            deadline: self.deadline,
            spent: &mut self.timing.exchange,
            failure: None,
            excise_at: self.stage,
            excise_passes: self.excise_passes,
        };
        let folded = crate::stage::fold_stage_excision(&sh, self.kernels, &mut step);
        if let Some(e) = step.failure.take() {
            return Err(fail(self.fabric, e.into()));
        }
        folded.map_err(|e| fail(self.fabric, WorkerError::Numerics(e.to_string())))
    }

    fn refresh_halos(&mut self) -> Result<(), WorkerError> {
        let sh: Vec<&FieldStore<D, DOF, M, f64>> = self.stores.iter().map(|s| &**s).collect();
        let (tiles, devices, kernels) = (self.tiles, self.devices, self.kernels);
        if let Some(hold) = self.hold {
            std::thread::sleep(hold);
            self.report.exchange_holds += 1;
        }
        let host_clock = || std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_micros());
        let entered = host_clock();
        exchange_point(
            self.exchange,
            tiles,
            &sh,
            devices,
            self.transport,
            self.fabric,
            ExchangePoint::Stage(self.stage),
            self.iter,
            self.attempt,
            self.deadline,
            &mut self.timing.exchange,
        )
        .map_err(|e| fail(self.fabric, e.into()))?;
        if self.timed {
            self.report.timed_exchange = Some((entered, host_clock()));
        }
        flip_polar_bands(self.exchange, tiles, &sh, kernels, devices);
        for k in 0..sh.len() {
            with_device(devices[tiles[k].0 as usize], || kernels[k].ghost_fill(sh[k]));
        }
        if self.audit {
            audit_point(self.exchange, tiles, &sh, devices, self.fabric, AuditAt::Stage(self.stage), self.iter, self.attempt, self.deadline, self.report)
                .map_err(|e| fail(self.fabric, e))?;
        }
        Ok(())
    }

    fn tracers(&self) -> (bool, bool) {
        (self.discrete, self.continuous)
    }

    fn tiles(&self) -> usize {
        self.stores.len()
    }

    fn tile(&mut self, k: usize) -> (&mut FieldStore<D, DOF, M, f64>, &mut std::collections::BTreeMap<crate::mass_transport::ContainerId, f64>) {
        (&mut *self.stores[k], &mut self.ledgers[k])
    }

    fn layout(&self, k: usize) -> crate::tracers::TransportLayout<D> {
        self.layouts[k]
    }

    fn migrate(&mut self) -> Result<(), WorkerError> {
        let moves = crate::worker_tracers::migrate_discrete(self.stores, self.tiles, self.exchange.plan(), self.fabric, self.deadline)
            .map_err(|e| fail(self.fabric, e.into()))?;
        self.report.tracer_migrations.add(moves);
        Ok(())
    }

    fn blend(&mut self, ac: f64, stage: usize) {
        crate::worker_tracers::blend_discrete(self.stores, ac, stage);
    }

    fn failure(&mut self, detail: String) -> WorkerError {
        fail(self.fabric, WorkerError::Numerics(detail))
    }
}

/// the body step of a worker's tiles: the Alfven stiffness and the deltas assembled from every
/// tile of every worker, the halos at the post-body exchange point
struct WorkerBodies<'a, 's, 'p, const D: usize, const DOF: usize, M, K, T, L>
where
    M: MemorySpace,
    K: KernelSet<D, DOF, M, f64>,
    T: HaloTransport,
    L: Link,
{
    stores: &'a mut [&'s mut FieldStore<D, DOF, M, f64>],
    kernels: &'a [&'a K],
    tiles: &'a [TileId],
    devices: &'a [i32],
    tile_devices: &'a [i32],
    exchange: &'a PlanExchange<'p, D>,
    transport: &'a T,
    fabric: &'a mut Fabric<L>,
    spent: &'a mut Duration,
    layouts: &'a [crate::tracers::TransportLayout<D>],
    deadline: Duration,
    iter: u64,
    attempt: u16,
}

impl<'s, const D: usize, const DOF: usize, M, K, T, L> crate::accepted_tail::FlatBodies<'s, D, DOF, M>
    for WorkerBodies<'_, 's, '_, D, DOF, M, K, T, L>
where
    M: MemorySpace,
    K: KernelSet<D, DOF, M, f64>,
    T: HaloTransport,
    L: Link,
{
    type Error = WorkerError;
    type Kernels = K;

    fn held(&mut self) -> crate::accepted_tail::HeldTiles<'_, 's, D, DOF, M, K> {
        crate::accepted_tail::HeldTiles { stores: &mut *self.stores, kernels: self.kernels, devices: self.tile_devices }
    }

    fn drain(&mut self) {
        crate::decomp::drain_devices::<M>(self.devices);
    }

    // every tile's value at its tile id, so the maximum is over every tile of every worker
    fn max(&mut self, per_tile: &[f64]) -> Result<f64, WorkerError> {
        let n_tiles = self.devices.len();
        let local: Vec<(u64, u64)> = per_tile.iter().enumerate().map(|(k, v)| (self.tiles[k].0 as u64, v.to_bits())).collect();
        let assembled = self.fabric.assemble_windowed(n_tiles as u64, &local, self.deadline).map_err(|e| fail(self.fabric, e.into()))?;
        let mut max = 0.0_f64;
        for (tile, bits) in assembled.iter().enumerate() {
            if *bits == symbi_fabric::ABSENT {
                return Err(fail(self.fabric, WorkerError::Numerics(format!("no worker supplied tile {tile}'s Alfven stiffness"))));
            }
            max = max.max(f64::from_bits(*bits));
        }
        Ok(max)
    }

    fn refresh_halos(&mut self) -> Result<(), WorkerError> {
        let sh: Vec<&FieldStore<D, DOF, M, f64>> = self.stores.iter().map(|s| &**s).collect();
        exchange_point(
            self.exchange,
            self.tiles,
            &sh,
            self.devices,
            self.transport,
            self.fabric,
            ExchangePoint::PostBody,
            self.iter,
            self.attempt,
            self.deadline,
            self.spent,
        )
        .map_err(|e| fail(self.fabric, e.into()))?;
        flip_polar_bands(self.exchange, self.tiles, &sh, self.kernels, self.devices);
        for k in 0..sh.len() {
            with_device(self.tile_devices[k], || self.kernels[k].ghost_fill(sh[k]));
        }
        Ok(())
    }

    fn layout(&self, k: usize) -> crate::tracers::TransportLayout<D> {
        self.layouts[k]
    }

    // every tile's partials at its tile id, in flat tile order
    fn gather_deltas(&mut self) -> Result<Vec<Vec<symbi_ib::ExactBodyDelta<D>>>, WorkerError> {
        let n_tiles = self.devices.len();
        let n_bodies = self.stores.iter().find_map(|s| s.immersed.as_ref().map(|im| im.bodies.len())).unwrap_or(0);
        let words = body_delta_words(D);
        let per_tile = n_bodies * words;
        let mut entries: Vec<(u64, u64)> = Vec::with_capacity(self.stores.len() * per_tile);
        for (k, s) in self.stores.iter().enumerate() {
            let Some(im) = s.immersed.as_ref() else {
                continue;
            };
            let mut encoded = Vec::with_capacity(per_tile);
            for delta in im.diagnostics.exact_totals() {
                encode_body_delta(&delta, &mut encoded);
            }
            let base = self.tiles[k].0 as u64 * per_tile as u64;
            entries.extend(encoded.into_iter().enumerate().map(|(i, bits)| (base + i as u64, bits)));
        }
        let assembled =
            self.fabric.assemble_windowed((n_tiles * per_tile) as u64, &entries, self.deadline).map_err(|e| fail(self.fabric, e.into()))?;
        let mut tile_deltas = Vec::with_capacity(n_tiles);
        for tile in 0..n_tiles {
            let block = &assembled[tile * per_tile..(tile + 1) * per_tile];
            if block.contains(&symbi_fabric::ABSENT) {
                return Err(fail(
                    self.fabric,
                    WorkerError::Numerics(format!(
                        "tile {tile}'s body feedback is missing from the assembled vector (or holds the absent bits)"
                    )),
                ));
            }
            let deltas = (0..n_bodies)
                .map(|b| decode_body_delta::<D>(b, &block[b * words..(b + 1) * words]))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| fail(self.fabric, WorkerError::Numerics(format!("tile {tile}'s body feedback is malformed: {e}"))))?;
            tile_deltas.push(deltas);
        }
        Ok(tile_deltas)
    }

    fn failure(&mut self, detail: String) -> WorkerError {
        fail(self.fabric, WorkerError::Numerics(detail))
    }
}

/// the continuous-tracer step of a worker's tiles: the coefficients cross at their exchange point,
/// the leavers and the injection through the fabric
struct WorkerContinuous<'a, 's, 'p, 'c, const D: usize, const DOF: usize, M, T, L>
where
    M: MemorySpace,
    T: HaloTransport,
    L: Link,
{
    stores: &'a mut [&'s mut FieldStore<D, DOF, M, f64>],
    tiles: &'a [TileId],
    devices: &'a [i32],
    exchange: &'a PlanExchange<'p, D>,
    transport: &'a T,
    fabric: &'a mut Fabric<L>,
    timing: &'a mut WorkerTiming,
    report: &'a mut WorkerReport,
    context: &'a ContinuousTracerContext<'c, D>,
    ledgers: &'a [std::collections::BTreeMap<crate::mass_transport::ContainerId, f64>],
    deadline: Duration,
    iter: u64,
    attempt: u16,
}

impl<'s, const D: usize, const DOF: usize, M, T, L> crate::accepted_tail::FlatContinuous<'s, D, DOF, M>
    for WorkerContinuous<'_, 's, '_, '_, D, DOF, M, T, L>
where
    M: MemorySpace,
    T: HaloTransport,
    L: Link,
{
    type Error = WorkerError;

    fn stores(&mut self) -> &mut [&'s mut FieldStore<D, DOF, M, f64>] {
        &mut *self.stores
    }

    fn domain(&self) -> ([(f64, f64); D], crate::state::Boundaries<D>) {
        (self.context.bounds, self.context.boundaries)
    }

    fn exchange_coefficients(&mut self) -> Result<(), WorkerError> {
        let mut fields = HeldFields::new(self.context.coefficients.held_tiles());
        for (k, store) in self.stores.iter().enumerate() {
            let c = store.ito_coefficients.as_ref().expect("ito coefficients were materialized");
            fields.set(self.tiles[k], c.drift.iter().chain(c.variance.iter()).chain(c.third.iter()).collect());
        }
        exchange_point_fields(
            self.context.coefficients,
            &fields,
            self.devices,
            self.transport,
            self.fabric,
            ExchangePoint::TracerCoefficients,
            self.iter,
            self.attempt,
            self.deadline,
            &mut self.timing.exchange,
        )
        .map_err(|e| fail(self.fabric, e.into()))
    }

    fn migrate(&mut self) -> Result<(), WorkerError> {
        let moves = crate::worker_tracers::migrate_continuous(self.stores, self.tiles, self.exchange.plan(), self.context.bounds, self.fabric, self.deadline)
            .map_err(|e| fail(self.fabric, WorkerError::Numerics(format!("continuous tracer migration: {e}"))))?;
        self.report.tracer_migrations.add(moves);
        Ok(())
    }

    fn spawn(&mut self, dt: f64) -> Result<(), WorkerError> {
        crate::worker_tracers::spawn_continuous_injection(self.stores, self.tiles, self.exchange.plan(), self.ledgers, dt, self.fabric, self.deadline)
            .map_err(|e| fail(self.fabric, WorkerError::Numerics(format!("continuous tracer injection: {e}"))))
    }

    fn failure(&mut self, detail: String) -> WorkerError {
        fail(self.fabric, WorkerError::Numerics(detail))
    }
}

/// the attempts of one root step on a worker: every held tile captures its retry snapshot, the
/// stages advance with the troubled marks, the freeze streak and the rejection agreed across the
/// workers, and a rejection restores every held tile and refreshes the halos at the rollback
/// exchange point
struct WorkerRootAttempt<'a, 's, 'p, 'h, const D: usize, const DOF: usize, M, K, T, L>
where
    M: MemorySpace,
    K: KernelSet<D, DOF, M, f64>,
    T: HaloTransport,
    L: Link,
{
    tiles: &'a [TileId],
    stores: &'a mut [&'s mut FieldStore<D, DOF, M, f64>],
    kernels: &'a [&'a K],
    devices: &'a [i32],
    exchange: &'a PlanExchange<'p, D>,
    transport: &'a T,
    fabric: &'a mut Fabric<L>,
    cfg: &'a WorkerConfig,
    stage_hook: &'a mut crate::decomp::TileStageHook<'h, D, DOF, M>,
    timing: &'a mut WorkerTiming,
    report: &'a mut WorkerReport,
    schedule: &'a [crate::driver::StageSpec],
    stages: &'a [(f64, f64)],
    multistage: bool,
    has_axis_rings: bool,
    has_tracers: bool,
    has_continuous: bool,
    n_cells: [usize; D],
    ring_len: u64,
    excise_passes: usize,
    tracer_layouts: &'a [crate::tracers::TransportLayout<D>],
    motion_n: Vec<symbi_geometry::MotionState<f64>>,
    a_n: Vec<f64>,
    iter: u64,
    /// the attempt's ordinal within the root step, the exchange points' and injections' label
    attempt: u16,
    restorable: bool,
    /// each tile's tracer injections of the last attempt, spawned once the step is accepted
    injection_ledgers: Vec<std::collections::BTreeMap<crate::mass_transport::ContainerId, f64>>,
    /// each held tile's tracers at the step entry: the stages migrate records across the cuts and
    /// the workers, and every worker restoring its own tiles' entry populations returns each record
    /// to the tile that held it
    tracer_entry: Option<Vec<crate::tracers::TileTracerSnapshot<D>>>,
    /// the slip run's plans beyond the state, on a run carrying a magnetic-slip body
    slip: Option<&'a SlipPlans<'a, D>>,
    /// the run's tile schedule, settled once and kept across the steps
    tile_run: &'a mut Option<TileRun<D, DOF, M, f64>>,
}

impl<const D: usize, const DOF: usize, M, K, T, L> WorkerRootAttempt<'_, '_, '_, '_, D, DOF, M, K, T, L>
where
    M: MemorySpace,
    K: KernelSet<D, DOF, M, f64>,
    T: HaloTransport,
    L: Link,
    symbi_geometry::Cartesian: symbi_geometry::Metric<f64, D>,
{
    /// the stages of the root step across the workers. returns whether the step stands
    fn stages(&mut self, dt: f64) -> Result<bool, WorkerError> {
        let (tiles, kernels, devices, exchange, transport, cfg) =
            (self.tiles, self.kernels, self.devices, self.exchange, self.transport, self.cfg);
        let (schedule, stages, tracer_layouts) = (self.schedule, self.stages, self.tracer_layouts);
        let (has_axis_rings, has_tracers, has_continuous) = (self.has_axis_rings, self.has_tracers, self.has_continuous);
        let (n_cells, ring_len, excise_passes, iter, attempt) = (self.n_cells, self.ring_len, self.excise_passes, self.iter, self.attempt);
        let a_n = &self.a_n;
        let stores = &mut *self.stores;
        let fabric = &mut *self.fabric;
        let stage_hook = &mut *self.stage_hook;
        let timing = &mut *self.timing;
        let report = &mut *self.report;
        let tile_run = &mut *self.tile_run;
        let deadline = cfg.deadline;
        let n = stores.len();
        macro_rules! shared {
            () => {{
                let sh: Vec<&FieldStore<D, DOF, M, f64>> = stores.iter().map(|s| &**s).collect();
                sh
            }};
        }
        self.injection_ledgers = vec![std::collections::BTreeMap::new(); n];
        let injection_ledgers = &mut self.injection_ledgers;
        let mut rejected = false;
        for stage in schedule {
            for (k, s) in stores.iter_mut().enumerate() {
                let t_entry = s.time + stage.entry * dt;
                let law_value = s.motion_law.as_ref().map(|law| (law.a_at(t_entry), law.adot_at(t_entry)));
                crate::driver::set_stage_motion(&mut s.motion, law_value, dt, a_n[k], stage.entry);
            }
            let sh = shared!();
            // the stage under the run's hook
            let (retry, settled) = root_stage(
                *stage,
                dt,
                stages,
                &sh,
                kernels,
                tiles,
                devices,
                exchange,
                transport,
                &mut *fabric,
                &mut *timing,
                &mut *report,
                &mut *stage_hook,
                cfg,
                (has_axis_rings, n_cells, ring_len),
                iter,
                attempt,
                &mut *tile_run,
            )?;
            // a stage whose tiles share an axis ring folds in two spans around the ring's
            // reconciliation and chooses no schedule of its own
            let ring_plan = || {
                let facts = crate::tile_schedule::Facts {
                    tiles: kernels.len(),
                    pool_threads: symbi_exec::policy::pool_of_caller().0,
                    host: M::IS_HOST_RESIDENT && !M::IS_DEVICE_ACCESSIBLE,
                };
                crate::tile_schedule::TilePlan::tile_order(facts, "the tiles share an axis ring, reconciled between the stage's edge EMF and its curl")
            };
            report.tile_plan.get_or_insert(settled.unwrap_or_else(ring_plan));
            if retry {
                rejected = true;
                break;
            }
            drop(sh);
            let mut tail = WorkerTileTail {
                stores: &mut *stores,
                kernels,
                tiles,
                devices,
                exchange,
                transport,
                fabric: &mut *fabric,
                timing: &mut *timing,
                report: &mut *report,
                ledgers: &mut *injection_ledgers,
                layouts: tracer_layouts,
                discrete: has_tracers,
                continuous: has_continuous,
                audit: cfg.audit_every_point,
                hold: cfg.injection.hold_before_exchange.and_then(|(at, held, hold)| (attempt == 0 && at == iter && held == stage.index).then_some(hold)),
                timed: attempt == 0 && cfg.injection.time_exchange_at == Some((iter, stage.index)),
                excise_passes,
                deadline,
                iter,
                attempt,
                stage: stage.index as u8,
            };
            crate::stage_tail::flat_stage_tail(&mut tail, stage)?;
        }
        if rejected {
            report.rejections += 1;
        }
        Ok(!rejected)
    }


    /// every held tile's primitives recovered, then the slip level's halos across the cuts at
    /// `point`, the polar bands and the physical fill, as the single grid rebuilds after a split
    /// operator
    fn slip_rebuild(&mut self, point: ExchangePoint) -> Result<(), WorkerError> {
        let (tiles, devices, kernels) = (self.tiles, self.devices, self.kernels);
        let dev = |k: usize| devices[tiles[k].0 as usize];
        let sh: Vec<&FieldStore<D, DOF, M, f64>> = self.stores.iter().map(|s| &**s).collect();
        for k in 0..sh.len() {
            with_device(dev(k), || kernels[k].c2p(sh[k]));
        }
        exchange_point(self.exchange, tiles, &sh, devices, self.transport, self.fabric, point, self.iter, self.attempt, self.cfg.deadline, &mut self.timing.exchange)
            .map_err(|e| fail(self.fabric, e.into()))?;
        flip_polar_bands(self.exchange, tiles, &sh, kernels, devices);
        for k in 0..sh.len() {
            with_device(dev(k), || kernels[k].ghost_fill(sh[k]));
        }
        Ok(())
    }

    /// the material drain D(dt) of half `half` on every held tile at the whole run's Alfven
    /// stiffness (a maximum over every worker's tiles), then the rebuild
    fn slip_drain(&mut self, dt: f64, half: u8) -> Result<(), WorkerError> {
        let n_tiles = self.devices.len();
        let local: Vec<(u64, u64)> =
            self.stores.iter().zip(self.tiles).map(|(s, t)| (t.0 as u64, crate::state::local_c_a2_max(&**s).to_bits())).collect();
        let assembled = self.fabric.assemble_windowed(n_tiles as u64, &local, self.cfg.deadline).map_err(|e| fail(self.fabric, e.into()))?;
        let mut c_a2 = 0.0_f64;
        for (tile, bits) in assembled.iter().enumerate() {
            if *bits == symbi_fabric::ABSENT {
                return Err(fail(self.fabric, WorkerError::Numerics(format!("no worker supplied tile {tile}'s Alfven stiffness"))));
            }
            c_a2 = c_a2.max(f64::from_bits(*bits));
        }
        let (tiles, devices, kernels) = (self.tiles, self.devices, self.kernels);
        for (k, store) in self.stores.iter().enumerate() {
            if let Some(im) = store.immersed.as_ref() {
                im.set_c_a2_override(c_a2);
            }
            with_device(devices[tiles[k].0 as usize], || kernels[k].penalize(&**store, dt));
        }
        self.slip_rebuild(ExchangePoint::SlipDrain { half })
    }

    /// the magnetic-slip midpoint M(dt) of half `half` over every worker's tiles in lockstep,
    /// its heat booked once (by the owner of the first tile), then the rebuild. returns whether it
    /// converged
    fn slip_midpoint(&mut self, dt: f64, half: u8) -> Result<bool, WorkerError> {
        let plans = self.slip.expect("a slip run carries its plans");
        let books = self.exchange.placement().owner_of(TileId(0)) == self.fabric.me();
        let converged = {
            let sh: Vec<&FieldStore<D, DOF, M, f64>> = self.stores.iter().map(|s| &**s).collect();
            let cuts = WorkerSlipCuts::new(
                self.exchange,
                plans.shared,
                plans.cells,
                self.tiles,
                self.devices,
                self.transport,
                &mut *self.fabric,
                half,
                self.iter,
                self.attempt,
                self.cfg.deadline,
            );
            let converged = self.kernels[0].magnetic_slip_step_tiles(&sh, sh[0], dt, &cuts, books);
            self.timing.exchange += cuts.finish()?;
            converged
        };
        if converged {
            self.slip_rebuild(ExchangePoint::SlipRebuild { half })?;
        }
        Ok(converged)
    }

    /// the palindromic coupled step of a slip-enabled draining body across the workers,
    /// D(dt/2) M(dt/2) H(dt) M(dt/2) D(dt/2), as the single grid composes it: H is the stages
    /// alone from a snapshot taken after the opening half. returns whether the step stands (a
    /// nonconverged solve, decided from the global sums on every worker alike, or a rejected
    /// stage rejects it)
    fn slip_palindrome(&mut self, dt: f64) -> Result<bool, WorkerError> {
        let half = 0.5 * dt;
        self.slip_drain(half, 0)?;
        if !self.slip_midpoint(half, 0)? {
            self.report.rejections += 1;
            return Ok(false);
        }
        if self.multistage {
            let (tiles, devices, kernels) = (self.tiles, self.devices, self.kernels);
            for (k, store) in self.stores.iter().enumerate() {
                with_device(devices[tiles[k].0 as usize], || kernels[k].snapshot(&**store));
            }
        }
        if !self.stages(dt)? {
            return Ok(false);
        }
        if !self.slip_midpoint(half, 1)? {
            self.report.rejections += 1;
            return Ok(false);
        }
        self.slip_drain(half, 1)?;
        Ok(true)
    }
}

impl<const D: usize, const DOF: usize, M, K, T, L> crate::step_transaction::RootAttempt
    for WorkerRootAttempt<'_, '_, '_, '_, D, DOF, M, K, T, L>
where
    M: MemorySpace,
    K: KernelSet<D, DOF, M, f64>,
    T: HaloTransport,
    L: Link,
    symbi_geometry::Cartesian: symbi_geometry::Metric<f64, D>,
{
    type Error = WorkerError;

    fn rejectable(&mut self) -> bool {
        self.kernels.iter().any(|k| k.fofc_active())
            || self.cfg.injection.rejection_armed
            || !self.cfg.injection.reject_at.is_empty()
            || self.slip.is_some()
    }

    fn capture(&mut self, dt: f64, restorable: bool) -> Result<(), WorkerError> {
        self.restorable = restorable;
        if restorable && (self.has_tracers || self.has_continuous) && self.tracer_entry.is_none() {
            let entry = self.stores.iter().map(|s| crate::tracers::TileTracerSnapshot::of(&**s)).collect::<Result<Vec<_>, _>>();
            self.tracer_entry = Some(entry.map_err(|e| fail(self.fabric, WorkerError::Numerics(format!("tracer retry snapshot: {e}"))))?);
        }
        capture_fields(self.tiles, &*self.stores, self.kernels, self.devices, restorable, self.multistage);
        for s in self.stores.iter_mut() {
            s.dt = dt;
            if self.has_tracers {
                crate::tracers::snapshot_transport_state(&mut **s);
            }
            if self.has_continuous {
                let geometry = s.geom.block_geometry(symbi_geometry::Cartesian);
                crate::tracers::begin_ito_transport_store(&mut **s, &geometry)
                    .map_err(|e| fail(self.fabric, WorkerError::Numerics(format!("ito transport initialization: {e}"))))?;
            }
        }
        Ok(())
    }

    fn run(&mut self, dt: f64) -> Result<bool, WorkerError> {
        if self.slip.is_some() {
            return self.slip_palindrome(dt);
        }
        self.stages(dt)
    }

    fn evidence(&mut self, rejections: u32) -> Vec<String> {
        rejection_evidence(self.fabric.me(), self.tiles, &*self.stores, rejections)
    }

    fn restore(&mut self) -> Result<(), WorkerError> {
        assert!(self.restorable, "a root step restored from an incomplete capture");
        // the mesh motion and the tracer populations of the step entry
        for (k, s) in self.stores.iter_mut().enumerate() {
            s.motion = self.motion_n[k];
            if let Some(entry) = self.tracer_entry.as_ref() {
                if let Err(e) = entry[k].restore(&mut **s) {
                    return Err(fail(self.fabric, WorkerError::Numerics(format!("tracer retry restore: {e}"))));
                }
            }
        }
        let sh: Vec<&FieldStore<D, DOF, M, f64>> = self.stores.iter().map(|s| &**s).collect();
        // the fields and the state clocks of the step entry, which the kernel sets hold
        restore_fields(self.tiles, &sh, self.kernels, self.devices).map_err(|e| fail(self.fabric, e))?;
        // immersed bodies move, accrete and book their history at the accepted tail alone: inside
        // an attempt they change by the feedback deltas it accumulated, which this reset discards
        for store in &sh {
            if let Some(im) = store.immersed.as_ref() {
                im.diagnostics.reset();
            }
        }
        // the halos of the restored state, ahead of the replay
        refresh_fields(
            self.exchange,
            self.tiles,
            &sh,
            self.kernels,
            self.devices,
            self.transport,
            self.fabric,
            ExchangePoint::Rollback,
            AuditAt::Rollback,
            self.iter,
            self.attempt,
            self.cfg,
            self.timing,
            self.report,
        )?;
        self.attempt += 1;
        Ok(())
    }

    fn severe_streak(&mut self) -> u32 {
        self.stores[0].severe_streak
    }

    fn set_severe_streak(&mut self, streak: u32) {
        for store in self.stores.iter_mut() {
            store.severe_streak = streak;
        }
    }
}

/// end the run on a retry-guard failure: the guard's decision follows from the agreed timestep and
/// the agreed rejections, so every worker reaches it at the same point, and a collective there lets
/// each worker report its own evidence before any peer's abort ends its session
///
/// every worker enters the collective, whether or not it holds rejecting cells; it returns at the
/// deadline or on a lost peer, and the failure stands either way
/// the root timestep of a worker's step: a step every worker takes, or a halt every worker
/// takes at this step entry, with the invalid candidate when this worker holds it
pub enum AgreedStep {
    Step(AgreedTimestep),
    Halt(Option<InvalidCandidate>),
}

/// the timestep every worker of the session agrees on. each worker judges its own raw candidates
/// first, since a minimum over f64 prefers the finite operand; one vote over the workers then
/// halts the march on every worker at this step entry when any holds an invalid candidate, and
/// otherwise the valid minimum is reduced across the workers as `agree_timestep` reduces it
pub fn agree_worker_timestep<L: Link>(
    candidates: Vec<f64>,
    max_dt: f64,
    remaining: f64,
    fabric: &mut Fabric<L>,
    deadline: Duration,
    collectives: &mut Duration,
) -> Result<AgreedStep, WorkerError> {
    let bad = match candidates.iter().position(|v| !v.is_finite() || *v <= 0.0) {
        Some(index) => Some(InvalidCandidate { index, value: candidates[index] }),
        None if candidates.is_empty() => Some(InvalidCandidate { index: 0, value: f64::INFINITY }),
        None => None,
    };
    let clock = Instant::now();
    let any = fabric.collective(OpKind::Any, u64::from(bad.is_some()), deadline);
    *collectives += clock.elapsed();
    if any? != 0 {
        return Ok(AgreedStep::Halt(bad));
    }
    let agreed = agree_timestep(candidates, max_dt, remaining, |local| {
        let clock = Instant::now();
        let global = fabric.collective(OpKind::Min, local.to_bits(), deadline);
        *collectives += clock.elapsed();
        global.map(f64::from_bits)
    });
    match agreed {
        Ok(agreed) => Ok(AgreedStep::Step(agreed)),
        Err(TimestepFailure::Invalid(bad)) => Ok(AgreedStep::Halt(Some(bad))),
        Err(TimestepFailure::Collective(e)) => Err(e.into()),
    }
}

/// the snapshots a root attempt takes of every held tile's fields at its capture, each on the
/// tile's device: the retry snapshot when a rejection can roll the step back, and the stage
/// snapshot when the scheme's later stages read the step entry
fn capture_fields<const D: usize, const DOF: usize, M, Sc, K>(
    tiles: &[TileId],
    stores: &[&mut FieldStore<D, DOF, M, Sc>],
    kernels: &[&K],
    devices: &[i32],
    restorable: bool,
    multistage: bool,
) where
    M: MemorySpace,
    Sc: WorkerScalar,
    K: KernelSet<D, DOF, M, Sc>,
{
    for k in 0..stores.len() {
        let (store, kernel, dev) = (&*stores[k], kernels[k], devices[tiles[k].0 as usize]);
        if restorable {
            with_device(dev, || kernel.snapshot_retry(store));
        }
        if multistage {
            with_device(dev, || kernel.snapshot(store));
        }
    }
}

/// the evidence this worker's tiles hold of an agreed rejection. every worker books the
/// rejection with its own tiles' evidence, so every worker reaches the retry guard's decision at
/// the same attempt
fn rejection_evidence<const D: usize, const DOF: usize, M, Sc>(me: WorkerId, tiles: &[TileId], stores: &[&mut FieldStore<D, DOF, M, Sc>], rejections: u32) -> Vec<String>
where
    M: MemorySpace,
    Sc: WorkerScalar,
{
    let mut evidence = Vec::new();
    for (k, store) in stores.iter().enumerate() {
        let site = format!("worker {}, tile {}, level 0", me.0, tiles[k].0);
        evidence.extend(crate::retry_guard::take_evidence(&**store, &site, rejections));
    }
    evidence
}

/// every held tile's fields returned to the step entry on the tile's device, and with them the
/// state clock the tile's ghost refills read. a replay starts from the step entry alone: a
/// kernel set holding a partial rollback snapshot ends the restore with the error that ends the
/// session on every worker
fn restore_fields<const D: usize, const DOF: usize, M, Sc, K>(tiles: &[TileId], stores: &[&FieldStore<D, DOF, M, Sc>], kernels: &[&K], devices: &[i32]) -> Result<(), WorkerError>
where
    M: MemorySpace,
    Sc: WorkerScalar,
    K: KernelSet<D, DOF, M, Sc>,
{
    for k in 0..stores.len() {
        let (store, kernel) = (stores[k], kernels[k]);
        if !kernel.field_rollback_is_complete(store) {
            return Err(WorkerError::Numerics(
                "a step was rejected on a kernel set without a complete rollback snapshot; the replay cannot start from the step entry".into(),
            ));
        }
        with_device(devices[tiles[k].0 as usize], || kernel.restore_step(store));
        store.reset_state_clock();
    }
    Ok(())
}

/// the cut halos of every held tile at `point`, the polar bands signed, the physical ghosts at
/// the cut corners, and the audit of every shared face `at` where the run audits every point
#[allow(clippy::too_many_arguments)]
fn refresh_fields<const D: usize, const DOF: usize, M, Sc, K, T, L>(
    exchange: &PlanExchange<'_, D>,
    tiles: &[TileId],
    stores: &[&FieldStore<D, DOF, M, Sc>],
    kernels: &[&K],
    devices: &[i32],
    transport: &T,
    fabric: &mut Fabric<L>,
    point: ExchangePoint,
    at: AuditAt,
    iter: u64,
    attempt: u16,
    cfg: &WorkerConfig,
    timing: &mut WorkerTiming,
    report: &mut WorkerReport,
) -> Result<(), WorkerError>
where
    M: MemorySpace,
    Sc: WorkerScalar,
    K: KernelSet<D, DOF, M, Sc>,
    T: HaloTransport<Sc>,
    L: Link,
{
    exchange_point(exchange, tiles, stores, devices, transport, fabric, point, iter, attempt, cfg.deadline, &mut timing.exchange).map_err(|e| fail(fabric, e.into()))?;
    flip_polar_bands(exchange, tiles, stores, kernels, devices);
    for k in 0..stores.len() {
        with_device(devices[tiles[k].0 as usize], || kernels[k].ghost_fill(stores[k]));
    }
    if cfg.audit_every_point {
        audit_point(exchange, tiles, stores, devices, fabric, at, iter, attempt, cfg.deadline, report).map_err(|e| fail(fabric, e))?;
    }
    Ok(())
}

/// one stage of a root attempt on this worker's tiles: the stage's coefficients, the faults a
/// test injects into the first attempt, and the collective stage under `stage_hook`, with the
/// stage's counters folded into the report. `rings` holds whether any worker has an edge on a
/// coordinate axis, the cells of the whole grid and the ring vector's length. returns whether
/// the stage rejected the step and the tile schedule the stage ran under, where it settled one
#[allow(clippy::too_many_arguments)]
fn root_stage<const D: usize, const DOF: usize, M, Sc, K, T, L>(
    stage: crate::driver::StageSpec,
    dt: f64,
    stages: &[(f64, f64)],
    stores: &[&FieldStore<D, DOF, M, Sc>],
    kernels: &[&K],
    tiles: &[TileId],
    devices: &[i32],
    exchange: &PlanExchange<'_, D>,
    transport: &T,
    fabric: &mut Fabric<L>,
    timing: &mut WorkerTiming,
    report: &mut WorkerReport,
    stage_hook: &mut crate::decomp::TileStageHook<'_, D, DOF, M, Sc>,
    cfg: &WorkerConfig,
    rings: (bool, [usize; D], u64),
    iter: u64,
    attempt: u16,
    tile_run: &mut Option<TileRun<D, DOF, M, Sc>>,
) -> Result<(bool, Option<crate::tile_schedule::TilePlan>), WorkerError>
where
    M: MemorySpace,
    Sc: WorkerScalar,
    K: KernelSet<D, DOF, M, Sc>,
    T: HaloTransport<Sc>,
    L: Link,
{
    let args = StageArgs {
        dt,
        a0: stage.a0,
        ac: stage.ac,
        stage: stage.index,
        n_stages: stages.len(),
        injection_weight: downstream_injection_weight(stages, stage.index),
        allow_elision: false,
        exit_fraction: crate::driver::stage_exit_fraction(stages, stage.index),
    };
    let injected = cfg
        .injection
        .trouble_at
        .filter(|&(at_step, at_stage, _)| attempt == 0 && (at_step, at_stage) == (iter, stage.index))
        .map(|(_, _, cell)| std::array::from_fn(|ax| cell[ax]));
    // the stage runs in two spans around the correction, every agreement one vote of this worker
    // for all of its tiles, so workers holding different numbers of tiles issue the same
    // collective sequence
    let mut level_stage = WorkerStage {
        stores,
        kernels,
        tiles,
        devices,
        exchange,
        transport,
        fabric,
        timing,
        stage_hook,
        args,
        axis_rings: rings.0,
        n_cells: rings.1,
        ring_len: rings.2,
        deadline: cfg.deadline,
        iter,
        attempt,
        injected,
        forced: attempt == 0 && cfg.injection.reject_at.contains(&(iter, stage.index)),
        run: tile_run,
        fluxed_together: false,
        updated_together: false,
        made_apart: Vec::new(),
        recovered_together: false,
    };
    let agreed = crate::collective_stage::collective_stage(&mut level_stage)?;
    let settled = level_stage.run.as_ref().map(|run| run.plan);
    report.flux_stages_together += u64::from(level_stage.fluxed_together);
    report.update_stages_together += u64::from(level_stage.updated_together);
    report.recovery_stages_together += u64::from(level_stage.recovered_together);
    report.troubled_exchanges += u64::from(agreed.exchanged);
    report.neighbor_corrections += agreed.neighbor_corrections;
    report.rejections_raised += u64::from(agreed.raised);
    Ok((agreed.retry, settled))
}

/// whether any worker holds an edge on a coordinate axis, agreed once so every worker issues the
/// same collective sequence, beside the cell counts of the whole grid of the plan's tiles and the
/// length of its ring vector
fn agree_axis_rings<const D: usize, const DOF: usize, M, Sc, L>(
    stores: &[&FieldStore<D, DOF, M, Sc>],
    exchange: &PlanExchange<'_, D>,
    fabric: &mut Fabric<L>,
    deadline: Duration,
) -> Result<(bool, [usize; D], u64), WorkerError>
where
    M: MemorySpace,
    Sc: WorkerScalar,
    L: Link,
{
    let n_cells: [usize; D] = std::array::from_fn(|ax| exchange.plan().tiles.iter().map(|t| (t.offset[ax] + t.interior[ax].size() as isize) as usize).max().unwrap_or(0));
    let local_rings = stores.iter().any(|s| !crate::axis_ring::axis_rings(*s).is_empty());
    let has_axis_rings = fabric.collective(OpKind::Any, u64::from(local_rings), deadline).map_err(|e| fail(fabric, e.into()))? != 0;
    let ring_len = stores.first().map_or(0, |s| crate::axis_ring::ring_vector_len(n_cells, s.geom.coords));
    Ok((has_axis_rings, n_cells, ring_len))
}

/// the zero-area faces on the spherical poles of a worker's tiles, where its kernel sets derive
/// them: every worker supplies the azimuthal faces its tiles own of the rings beside the poles
/// to one assembled vector, and each tile derives the pole faces of the rings it holds from the
/// whole ring. `cells` repeats the face-to-cell conversion of each tile holding part of a ring.
/// every worker of a run whose grid holds an axis ring issues the assembly, so the workers'
/// collective sequences agree
#[allow(clippy::too_many_arguments)]
fn derive_pole_faces<const D: usize, const DOF: usize, M, Sc, K, L>(
    tiles: &[TileId],
    stores: &[&FieldStore<D, DOF, M, Sc>],
    kernels: &[&K],
    devices: &[i32],
    fabric: &mut Fabric<L>,
    (n_cells, ring_len): ([usize; D], u64),
    deadline: Duration,
    timing: &mut WorkerTiming,
    cells: bool,
) -> Result<(), WorkerError>
where
    M: MemorySpace,
    Sc: WorkerScalar,
    K: KernelSet<D, DOF, M, Sc>,
    L: Link,
{
    if !(0..stores.len()).any(|kk| kernels[kk].derives_pole_faces(stores[kk])) {
        return Ok(());
    }
    let entries: Vec<(u64, u64)> = stores.iter().flat_map(|s| crate::axis_ring::pole_ring_entries(s, n_cells)).collect();
    let clock = Instant::now();
    let assembled = fabric.assemble_windowed(ring_len, &entries, deadline).map_err(|e| fail(fabric, e.into()))?;
    timing.collectives += clock.elapsed();
    crate::axis_ring::derive_pole_faces_from_assembly(stores, n_cells, &assembled, symbi_fabric::ABSENT);
    if cells {
        for kk in (0..stores.len()).filter(|&kk| !crate::axis_ring::holds_whole_pole_rings(stores[kk])) {
            with_device(devices[tiles[kk].0 as usize], || kernels[kk].cell_field_from_faces(stores[kk]));
        }
    }
    Ok(())
}

/// the entry state of a march on every held tile: the pole faces derived across the workers,
/// the primitives recovered where the store holds
/// none from a checkpoint, the physical ghosts, the cut halos at the prime point, the polar bands
/// signed, the physical ghosts again at the cut corners, the audit of every shared face as the
/// workers seeded it, then the check of the recovery on the initial state
#[allow(clippy::too_many_arguments)]
fn prime_fields<const D: usize, const DOF: usize, M, Sc, K, T, L>(
    exchange: &PlanExchange<'_, D>,
    tiles: &[TileId],
    stores: &[&FieldStore<D, DOF, M, Sc>],
    kernels: &[&K],
    devices: &[i32],
    transport: &T,
    fabric: &mut Fabric<L>,
    rings: (bool, [usize; D], u64),
    deadline: Duration,
    timing: &mut WorkerTiming,
    report: &mut WorkerReport,
) -> Result<(), WorkerError>
where
    M: MemorySpace,
    Sc: WorkerScalar,
    K: KernelSet<D, DOF, M, Sc>,
    T: HaloTransport<Sc>,
    L: Link,
{
    let dev = |kk: usize| devices[tiles[kk].0 as usize];
    if rings.0 {
        derive_pole_faces(tiles, stores, kernels, devices, fabric, (rings.1, rings.2), deadline, timing, false)?;
    }
    for kk in 0..stores.len() {
        with_device(dev(kk), || {
            if !stores[kk].primitives_loaded {
                kernels[kk].c2p(stores[kk]);
            }
            kernels[kk].ghost_fill(stores[kk]);
        });
    }
    exchange_point(exchange, tiles, stores, devices, transport, fabric, ExchangePoint::Prime, 0, 0, deadline, &mut timing.exchange).map_err(|e| fail(fabric, e.into()))?;
    flip_polar_bands(exchange, tiles, stores, kernels, devices);
    for kk in 0..stores.len() {
        with_device(dev(kk), || kernels[kk].ghost_fill(stores[kk]));
    }
    audit_point(exchange, tiles, stores, devices, fabric, AuditAt::Prime, 0, 0, deadline, report).map_err(|e| fail(fabric, e))?;
    crate::decomp::drain_devices::<M>(devices);
    for (kk, store) in stores.iter().enumerate() {
        let err = crate::hydro_ops::scan_c2p_errors(store);
        if err.is_err() {
            return Err(fail(fabric, WorkerError::Numerics(format!("c2p failed on initial conditions (tile {:?}): {err}", tiles[kk]))));
        }
    }
    Ok(())
}

/// the timestep the step at `iter` enters with, or the cause of the halt every worker takes
/// there: each held tile's candidate, the first tile's replaced by the injected invalid one of
/// its step, the minimum agreed across the workers under the stores' ceiling and the time left
/// to `cfg.t_final`, then the injected cap of the step
#[allow(clippy::too_many_arguments)]
fn agree_entry_timestep<const D: usize, const DOF: usize, M, Sc, K, L>(
    tiles: &[TileId],
    stores: &[&FieldStore<D, DOF, M, Sc>],
    kernels: &[&K],
    devices: &[i32],
    fabric: &mut Fabric<L>,
    cfg: &WorkerConfig,
    time: f64,
    remaining: f64,
    iter: u64,
    collectives: &mut Duration,
) -> Result<Result<f64, String>, WorkerError>
where
    M: MemorySpace,
    Sc: WorkerScalar,
    K: KernelSet<D, DOF, M, Sc>,
    L: Link,
{
    let candidates: Vec<f64> = (0..stores.len())
        .map(|kk| {
            let candidate = with_device(devices[tiles[kk].0 as usize], || kernels[kk].cfl(stores[kk]));
            if kk == 0 && cfg.injection.invalid_cfl_at == Some(iter) { f64::NAN } else { candidate }
        })
        .collect();
    let agreed = agree_worker_timestep(candidates, stores[0].max_dt, remaining, fabric, cfg.deadline, collectives).map_err(|e| fail(fabric, e))?;
    Ok(entry_timestep(agreed, iter, time, &cfg.injection, |index| format!("tile {:?}", tiles[index])))
}

/// the report of a finished march: its timing, with compute as the remainder of the march
/// outside the fabric and the step callback, the grant high water toward every worker, and the
/// troubled and frozen cells of the accepted steps
fn close_report<const D: usize, L: Link>(
    report: &mut WorkerReport,
    mut timing: WorkerTiming,
    march_start: Instant,
    in_callback: Duration,
    exchange: &PlanExchange<'_, D>,
    fabric: &Fabric<L>,
    guard_scope: &crate::guard_ledger::GuardScope,
) {
    timing.march = march_start.elapsed();
    timing.callback = in_callback;
    timing.compute = timing.march.saturating_sub(timing.collectives + timing.exchange + in_callback);
    report.timing = timing;
    report.grant_high_water = (0..exchange.placement().workers).map(|pp| fabric.grants().high_water(WorkerId(pp))).collect();
    let accepted = guard_scope.accepted();
    report.troubled_cells = accepted.troubled_cells.total;
    report.frozen_cells = accepted.frozen_cells.total;
}

/// the timestep a worker's root step enters its attempt with, or the cause of the halt every
/// worker takes at this step entry. an agreed timestep passes under the injected cap of its
/// step; an invalid candidate is named with its value and the place `site` gives its index
/// on the worker holding it, and as a peer's on every other worker
pub fn entry_timestep(agreed: AgreedStep, iter: u64, time: f64, injection: &Injection, site: impl FnOnce(usize) -> String) -> Result<f64, String> {
    match agreed {
        AgreedStep::Step(agreed) => Ok(match injection.cap_dt_at {
            Some((at, bits)) if at == iter => agreed.dt.min(f64::from_bits(bits)),
            _ => agreed.dt,
        }),
        AgreedStep::Halt(Some(bad)) => Err(format!("invalid CFL candidate {:e} on {} at iter {iter} (time {time:.4e})", bad.value, site(bad.index))),
        AgreedStep::Halt(None) => Err(format!("an invalid CFL candidate on another worker at iter {iter} (time {time:.4e})")),
    }
}

/// the timestep a worker's march enters its step with, or `None` once the report holds the
/// cause of the halt every worker takes at that entry
fn entered_timestep(entered: Result<f64, String>, report: &mut WorkerReport) -> Option<f64> {
    match entered {
        Ok(dt) => Some(dt),
        Err(cause) => {
            report.halt = Some(cause);
            None
        }
    }
}

/// the timestep of the root step a worker's march accepted, or `None` once the report holds
/// the cause of the halt every worker reaches and marks it as a halt of the step itself
fn accepted_timestep<L: Link>(
    step: crate::step_transaction::RootStep,
    fabric: &mut Fabric<L>,
    cfg: &WorkerConfig,
    deadline: Duration,
    report: &mut WorkerReport,
) -> Result<Option<f64>, WorkerError> {
    match step {
        crate::step_transaction::RootStep::Accepted { dt } => Ok(Some(dt)),
        crate::step_transaction::RootStep::Halted(halt) => {
            report.halt = Some(halted_step_cause(fabric, halt, &cfg.injection, deadline)?);
            report.halt_from_step = true;
            Ok(None)
        }
    }
}

/// the close of an accepted step in a worker's march: the report takes the step, then the
/// run's observer sees the stores at the new clock and step count, its wall time kept apart
/// from the march's compute. a `Break` ends the march after this step; the observer's error
/// ends the session on every worker
fn publish_accepted_step<const D: usize, const DOF: usize, M, Sc, L, F>(
    report: &mut WorkerReport,
    dt: f64,
    stores: &[&FieldStore<D, DOF, M, Sc>],
    fabric: &mut Fabric<L>,
    on_step: &mut F,
    in_callback: &mut Duration,
) -> Result<ControlFlow<()>, WorkerError>
where
    M: MemorySpace,
    Sc: WorkerScalar,
    L: Link,
    F: FnMut(u64, f64, &[&FieldStore<D, DOF, M, Sc>], &mut Fabric<L>) -> Result<ControlFlow<()>, WorkerError>,
{
    report.accept(dt);
    let clock = Instant::now();
    let flow = on_step(report.steps, report.time, stores, fabric);
    *in_callback += clock.elapsed();
    flow.map_err(|e| fail(fabric, e))
}

/// the cause a halted root step leaves in the report of every worker's march. a step the retry
/// guard ended waits for every worker to reach the guard's decision, a session with a worker
/// gone ending through the abort path; a step whose timestep can no longer advance the clock
/// and a step that panicked name their own cause
pub fn halted_step_cause<L: Link>(
    fabric: &mut Fabric<L>,
    halt: crate::step_transaction::StepHalt,
    injection: &Injection,
    deadline: Duration,
) -> Result<String, WorkerError> {
    use crate::step_transaction::StepHalt;
    match halt {
        StepHalt::Guard(failure) => guard_failure(fabric, failure, injection, deadline),
        StepHalt::Timestep { detail, .. } | StepHalt::Unrecoverable { detail } => Ok(detail),
    }
}

pub fn guard_failure<L: Link>(
    fabric: &mut Fabric<L>,
    failure: crate::retry_guard::RetryGuardFailure,
    injection: &Injection,
    deadline: Duration,
) -> Result<String, WorkerError> {
    if let Some(hold) = injection.hold_before_guard {
        std::thread::sleep(hold);
    }
    if injection.vanish_before_guard {
        std::process::exit(3);
    }
    // every live worker reaches the guard's decision at the same attempt; with a worker gone the
    // session ends through the abort path, carrying the guard's reason
    match fabric.collective(OpKind::Any, 1, deadline) {
        Ok(_) => Ok(failure.detail),
        Err(_) => Err(fail(fabric, WorkerError::Numerics(failure.detail))),
    }
}

/// the retry guard state every worker of the session holds: the same consecutive severely reduced
/// root steps, the same thresholds and the same retry exclusion, on every store of every worker.
/// each word is reduced to its
/// minimum over the workers as its two 32-bit halves sent as the exact integers one above them
/// (the minimum reduces over positive finite numbers); a worker whose own words differ from the
/// minimum, or whose stores disagree among themselves, votes, and one vote refuses the session
pub fn agree_retry_guard<const D: usize, const DOF: usize, M: MemorySpace, Sc: WorkerScalar, L: Link>(
    stores: &[&FieldStore<D, DOF, M, Sc>],
    fabric: &mut Fabric<L>,
    deadline: Duration,
) -> Result<(), WorkerError> {
    let words = |s: &FieldStore<D, DOF, M, Sc>| -> [u64; 6] {
        let [kind, radius] = s.retry_exclusion.words();
        [
            u64::from(s.severe_streak),
            u64::from(s.retry_guard.max_rejections),
            s.retry_guard.severe_ratio.to_bits(),
            u64::from(s.retry_guard.sustained_steps),
            kind,
            radius,
        ]
    };
    let mine = words(stores[0]);
    let locally_agreed = stores.iter().all(|s| words(s) == mine);
    let mut agreed = [0u64; 6];
    for (w, word) in agreed.iter_mut().enumerate() {
        let mut halves = [0u64; 2];
        for (i, half) in halves.iter_mut().enumerate() {
            let own = ((mine[w] >> (32 * i)) & 0xffff_ffff) as f64 + 1.0;
            *half = (f64::from_bits(fabric.collective(OpKind::Min, own.to_bits(), deadline)?) - 1.0) as u64;
        }
        *word = halves[0] | halves[1] << 32;
    }
    let differs = !locally_agreed || mine != agreed;
    if fabric.collective(OpKind::Any, u64::from(differs), deadline)? != 0 {
        let show = |w: [u64; 6]| {
            let exclusion = RetryExclusion::from_words([w[4], w[5]])
                .map_or_else(|| format!("unrecognized ({}, {})", w[4], w[5]), |e| e.to_string());
            format!(
                "streak {} max_rejections {} severe_ratio {} sustained_steps {} retry exclusion {exclusion}",
                w[0],
                w[1],
                f64::from_bits(w[2]),
                w[3]
            )
        };
        return Err(WorkerError::Numerics(format!(
            "the retry guard or retry exclusion differs across the workers (this worker's stores agree: \
             {locally_agreed}; here {}, the minimum over the workers {}); the session does not start",
            show(mine),
            show(agreed)
        )));
    }
    Ok(())
}

/// evolve this worker's tiles from `cfg.start_time` until `cfg.t_final` or
/// `cfg.max_steps`. `tiles`, `stores`, `kernels` are parallel over the held
/// tiles; `devices` is indexed by tile id over the whole plan. `on_step` runs
/// after every accepted step with the held stores and the fabric, so a
/// checkpoint runs there; it may stop the run, and its error reaches every
/// peer through the abort relay. the session stays open on return, so the
/// caller writes its final checkpoint and then finishes the fabric.
#[allow(clippy::too_many_arguments)]
pub fn evolve_worker<const D: usize, const DOF: usize, M, K, T, L, F>(
    tiles: &[TileId],
    stores: &mut [&mut FieldStore<D, DOF, M, f64>],
    kernels: &[&K],
    devices: &[i32],
    exchange: &PlanExchange<'_, D>,
    transport: &T,
    fabric: &mut Fabric<L>,
    cfg: &WorkerConfig,
    on_step: F,
) -> Result<WorkerReport, WorkerError>
where
    M: MemorySpace,
    K: KernelSet<D, DOF, M, f64>,
    T: HaloTransport,
    L: Link,
    symbi_geometry::Cartesian: symbi_geometry::Metric<f64, D>,
    F: FnMut(
        u64,
        f64,
        &[&FieldStore<D, DOF, M, f64>],
        &mut Fabric<L>,
    ) -> Result<ControlFlow<()>, WorkerError>,
{
    evolve_worker_traced(tiles, stores, kernels, devices, exchange, transport, fabric, cfg, None, None, &mut |_, _, _, _| {}, on_step)
}

/// what a continuous-tracer population needs beyond the state plan: the plan that carries its
/// coefficients across the cuts, and the whole domain's faces and boundary conditions the
/// tracers meet
pub struct ContinuousTracerContext<'a, const D: usize> {
    pub coefficients: &'a PlanExchange<'a, D>,
    pub bounds: [(f64, f64); D],
    pub boundaries: crate::state::Boundaries<D>,
}

/// the plans a magnetic-slip run's lockstep solve moves beyond the state: the faces each cut
/// shares, carried from their owner, and one cell field
pub struct SlipPlans<'a, const D: usize> {
    pub shared: &'a PlanExchange<'a, D>,
    pub cells: &'a PlanExchange<'a, D>,
}

/// `evolve_worker` with the context a continuous-tracer population rides
#[allow(clippy::too_many_arguments)]
pub fn evolve_worker_traced<const D: usize, const DOF: usize, M, K, T, L, F>(
    tiles: &[TileId],
    stores: &mut [&mut FieldStore<D, DOF, M, f64>],
    kernels: &[&K],
    devices: &[i32],
    exchange: &PlanExchange<'_, D>,
    transport: &T,
    fabric: &mut Fabric<L>,
    cfg: &WorkerConfig,
    continuous: Option<&ContinuousTracerContext<'_, D>>,
    slip: Option<&SlipPlans<'_, D>>,
    stage_hook: &mut crate::decomp::TileStageHook<'_, D, DOF, M>,
    on_step: F,
) -> Result<WorkerReport, WorkerError>
where
    M: MemorySpace,
    K: KernelSet<D, DOF, M, f64>,
    T: HaloTransport,
    L: Link,
    symbi_geometry::Cartesian: symbi_geometry::Metric<f64, D>,
    F: FnMut(
        u64,
        f64,
        &[&FieldStore<D, DOF, M, f64>],
        &mut Fabric<L>,
    ) -> Result<ControlFlow<()>, WorkerError>,
{
    evolve_worker_published(
        tiles, stores, kernels, devices, exchange, transport, fabric, cfg, continuous, slip, stage_hook, &mut |_, _| Ok(()), on_step,
    )
}

/// the primed state a worker hands its caller once, after the prime exchange and audit and the
/// initial-condition check and before the first step: every held tile's primitives and halos
/// as the march starts from them
pub type PrimedHook<'h, const D: usize, const DOF: usize, M, L> =
    dyn FnMut(&[&FieldStore<D, DOF, M, f64>], &mut Fabric<L>) -> Result<(), WorkerError> + 'h;

/// `evolve_worker_traced` that hands the primed state to `on_primed` before the first step, where
/// a run publishes its initial checkpoint with every halo filled as the march reads it
#[allow(clippy::too_many_arguments)]
pub fn evolve_worker_published<const D: usize, const DOF: usize, M, K, T, L, F>(
    tiles: &[TileId],
    stores: &mut [&mut FieldStore<D, DOF, M, f64>],
    kernels: &[&K],
    devices: &[i32],
    exchange: &PlanExchange<'_, D>,
    transport: &T,
    fabric: &mut Fabric<L>,
    cfg: &WorkerConfig,
    continuous: Option<&ContinuousTracerContext<'_, D>>,
    slip: Option<&SlipPlans<'_, D>>,
    stage_hook: &mut crate::decomp::TileStageHook<'_, D, DOF, M>,
    on_primed: &mut PrimedHook<'_, D, DOF, M, L>,
    mut on_step: F,
) -> Result<WorkerReport, WorkerError>
where
    M: MemorySpace,
    K: KernelSet<D, DOF, M, f64>,
    T: HaloTransport,
    L: Link,
    symbi_geometry::Cartesian: symbi_geometry::Metric<f64, D>,
    F: FnMut(
        u64,
        f64,
        &[&FieldStore<D, DOF, M, f64>],
        &mut Fabric<L>,
    ) -> Result<ControlFlow<()>, WorkerError>,
{
    let n = stores.len();
    assert_eq!(n, tiles.len(), "tiles/stores length mismatch");
    assert_eq!(n, kernels.len(), "stores/kernels length mismatch");
    let n_tiles = devices.len();
    macro_rules! shared {
        () => {{
            let sh: Vec<&FieldStore<D, DOF, M, f64>> = stores.iter().map(|s| &**s).collect();
            sh
        }};
    }
    {
        let sh = shared!();
        // the relativistic gas and the relativistic magnetized gas carry a curved spacetime
        let curved = matches!(cfg.regime, crate::substrate_seam::RegimeKind::Rhd | crate::substrate_seam::RegimeKind::Rmhd);
        refuse(&sh, kernels, curved).map_err(|e| fail(fabric, e))?;
        // a rejection replays the step from its entry, which needs the whole entry field state kept;
        // the bodies' attempt deltas are discarded by the replay itself
        if !cfg.injection.reject_at.is_empty() {
            for (store, kernel) in sh.iter().zip(kernels) {
                if !kernel.field_rollback_is_complete(store) {
                    return Err(fail(
                        fabric,
                        WorkerError::Refused(
                            "a forced rejection on a kernel set without a complete rollback \
                             snapshot is outside the distributed first release"
                                .into(),
                        ),
                    ));
                }
            }
        }
    }
    let deadline = cfg.deadline;
    let mut timing = WorkerTiming::default();
    let march_start = Instant::now();
    let mut in_callback = Duration::ZERO;
    let stages = cfg.timestepping.stages();
    if exchange.table().stages() as usize != stages.len() || exchange.table().substeps() != 0 {
        return Err(fail(
            fabric,
            WorkerError::Refused(format!(
                "the session's phase table holds {} root stages and {} fine substeps; this worker \
                 runs {} stages on a flat grid",
                exchange.table().stages(),
                exchange.table().substeps(),
                stages.len()
            )),
        ));
    }
    // the axis rings of the whole grid, agreed once across the workers
    let (has_axis_rings, n_cells, ring_len) = {
        let sh = shared!();
        agree_axis_rings(&sh, exchange, fabric, deadline)?
    };
    let multistage = needs_step_snapshot(stages);
    let schedule = stage_schedule(stages);
    // the discrete tracer population: every tile of a traced run carries one, its transport laid
    // over the whole grid from the tile's place in the plan
    let has_tracers = stores.iter().any(|s| s.tracers.is_some());
    let has_continuous = stores.iter().any(|s| s.continuous_tracers.is_some());
    // whether each population's transport runs is the configuration's: every tile of a traced
    // run carries a set, empty or not. the workers agree on it once, so each issues the same
    // collectives and exchange points whatever particles it holds, and a disagreement ends the
    // session by name
    for (local, what) in [(has_tracers, "a discrete tracer population"), (has_continuous, "an Ito tracer population")] {
        let any_enabled = fabric
            .collective(OpKind::Any, u64::from(local), deadline)
            .map_err(|e| fail(fabric, e.into()))?
            != 0;
        let any_disabled = fabric
            .collective(OpKind::Any, u64::from(!local), deadline)
            .map_err(|e| fail(fabric, e.into()))?
            != 0;
        // both reductions reach every worker, so a split ends every session at this point
        if any_enabled && any_disabled {
            return Err(fail(fabric, WorkerError::Refused(format!("the workers disagree on carrying {what}"))));
        }
    }
    if has_continuous && continuous.is_none() {
        return Err(fail(
            fabric,
            WorkerError::Refused("an Ito tracer population without its coefficient plan is outside the distributed first release".into()),
        ));
    }
    let tracer_layouts: Vec<crate::tracers::TransportLayout<D>> = tiles
        .iter()
        .map(|tile| {
            let layout = exchange.plan().tiles.iter().find(|l| l.tile == *tile).expect("the plan lays out every tile");
            crate::tracers::TransportLayout {
                global_cells: n_cells,
                tile_offset: std::array::from_fn(|ax| layout.offset[ax] as usize),
                wraps: exchange.plan().wraps,
                level: 0,
            }
        })
        .collect();
    let mut injection_ledgers: Vec<std::collections::BTreeMap<crate::mass_transport::ContainerId, f64>>;

    let mut report = WorkerReport::entering(cfg.start_time);
    if std::env::var("SIMBI_EXCHANGE_PROFILE").is_ok_and(|v| v == "1") {
        crate::plan_exchange::profile_start(D);
    }

    // prime: the primitives, the halos and the physical ghosts of the entry state, audited and
    // checked. a resumed tile keeps the primitives its checkpoint stored
    {
        let sh = shared!();
        prime_fields(exchange, tiles, &sh, kernels, devices, transport, fabric, (has_axis_rings, n_cells, ring_len), deadline, &mut timing, &mut report)?;
    }
    // the conservation receipts' run scope, continuing the totals a restart checkpoint carried and
    // opened ahead of the primed-state hook, whose checkpoint says what the run books. every
    // worker's tiles book their part of each stage and the worker leaves it with the coordinator
    // on the stage's retry vote; the coordinator merges the parts exactly, closes the stage on
    // the whole grid's receipts and holds the run's totals, which it writes. one vote decides for
    // all: tiles anywhere whose wall sums round separately leave the run booking none, which it
    // declares. a caller's open scope takes the receipts as they are
    let merge = ReceiptMerge::from_env().map_err(|e| fail(fabric, WorkerError::Refused(e)))?;
    RECEIPTS.with(|r| r.set((merge, ReceiptTraffic::default())));
    let conservation_scope = {
        let separate = {
            let sh = shared!();
            !sh.iter().zip(kernels).all(|(store, kernel)| kernel.merges_receipts(store))
        };
        let any_separate = fabric.collective(OpKind::Any, u64::from(separate), cfg.deadline).map_err(|e| fail(fabric, e.into()))? != 0;
        if crate::conservation_ledger::scope_is_open() {
            None
        } else if !crate::conservation_ledger::requested() {
            crate::conservation_ledger::declare_absent(crate::conservation_ledger::DISABLED);
            None
        } else if any_separate {
            crate::conservation_ledger::declare_absent("a launched run whose tiles round their wall sums separately; these receipts are booked where every tile keeps exact wall sums");
            None
        } else {
            // the totals a restart continues live where the stages are booked: on every worker
            // under the gathered reference, on the coordinator under the reduction
            let seed = crate::conservation_ledger::take_restart_seed().unwrap_or_default();
            let books = merge == ReceiptMerge::Gather || fabric.is_coordinator();
            Some(crate::conservation_ledger::open_scope_from(if books { seed } else { Default::default() }))
        }
    };
    {
        let sh = shared!();
        let clock = Instant::now();
        let primed = on_primed(&sh, fabric);
        in_callback += clock.elapsed();
        primed.map_err(|e| fail(fabric, e))?;
    }

    let guard_scope = crate::guard_ledger::open_scope();
    // every worker resumes the same retry guard: the streak a checkpoint recorded and the
    // configured thresholds
    {
        let sh = shared!();
        agree_retry_guard(&sh, fabric, cfg.deadline).map_err(|e| fail(fabric, e))?;
    }
    // the horizon excision's sweep count is fixed by the run's radius: every worker holds the
    // same one, checked from both sides, and the excision points are named for a single sweep
    let excise_passes = {
        let local = {
            let sh = shared!();
            (0..n).map(|k| kernels[k].excise_pass_count(sh[k])).max().unwrap_or(0)
        };
        let mut vote = |flag: bool| -> Result<bool, WorkerError> {
            Ok(fabric.collective(OpKind::Any, u64::from(flag), cfg.deadline).map_err(|e| fail(fabric, e.into()))? != 0)
        };
        let sweeping = vote(local > 0)?;
        let still = vote(local == 0)?;
        let repeated = vote(local > 1)?;
        if sweeping && still {
            return Err(fail(fabric, WorkerError::Refused("the workers disagree on whether the run excises".into())));
        }
        if repeated {
            return Err(fail(
                fabric,
                WorkerError::Refused("an excision of more than one sweep per step is outside the distributed first release".into()),
            ));
        }
        usize::from(sweeping)
    };
    let mut tile_run = None;
    // the cap bounds the root iteration itself, a resumed run's checkpointed iterations included
    let end = symbi_march::MarchEnd { time: cfg.t_final, max_steps: cfg.max_steps };
    while let Some(remaining) = end.remaining(report.time, stores[0].iteration) {
        // the entry of this step: the time the march stands at and the steps this launch accepted
        let (t, iter) = (report.time, report.steps);
        // the timestep: every tile's candidate judged before the fold, the fabric minimum over
        // the workers consumed as the coordinator's bits, then the final-time clamp and the cap
        let entered = {
            let sh = shared!();
            agree_entry_timestep(tiles, &sh, kernels, devices, fabric, cfg, t, remaining, iter, &mut timing.collectives)?
        };
        let Some(dt) = entered_timestep(entered, &mut report) else { break };
        // homologous mesh motion: each stage's dispatches bind the geometry and grid-velocity
        // scalars from the tile's motion state, which holds a(t) at the stage's entry; the step
        // entry is kept for a rollback and for the step-tail advance
        let motion_n: Vec<_> = stores.iter().map(|s| s.motion).collect();
        let a_n: Vec<f64> = motion_n.iter().map(|motion| motion.a).collect();
        // the ancestry blend ranks the population's ids 0..next_id, the whole id set: the tile
        // counts and the id bound confirm it once per step
        if has_tracers {
            let sh = shared!();
            let whole = crate::worker_tracers::contiguous_ids(&sh, tiles, n_tiles, fabric, deadline)
                .map_err(|e| fail(fabric, e.into()))?;
            if !whole {
                return Err(fail(
                    fabric,
                    WorkerError::Numerics("the tracer ids are not the range 0..next_id the ancestry blend ranks".into()),
                ));
            }
        }
        // the root step from its candidate, the agreed timestep after its final-time clamp and caps
        let guard = stores[0].retry_guard;
        let mut root = WorkerRootAttempt {
            tiles,
            stores: &mut *stores,
            kernels,
            devices,
            exchange,
            transport,
            fabric: &mut *fabric,
            cfg,
            stage_hook: &mut *stage_hook,
            timing: &mut timing,
            report: &mut report,
            schedule: &schedule,
            stages,
            multistage,
            has_axis_rings,
            has_tracers,
            has_continuous,
            n_cells,
            ring_len,
            excise_passes,
            tracer_layouts: &tracer_layouts,
            motion_n,
            a_n: a_n.clone(),
            iter,
            attempt: 0,
            restorable: false,
            injection_ledgers: Vec::new(),
            tracer_entry: None,
            slip,
            tile_run: &mut tile_run,
        };
        let step = crate::step_transaction::take_root_step(&mut root, &guard, dt, t)?;
        injection_ledgers = std::mem::take(&mut root.injection_ledgers);
        // the accepted attempt's ordinal labels the step tail's exchange points
        let attempt = root.attempt;
        drop(root);
        // the halted step left every store at its entry, on every worker alike
        let Some(dt) = accepted_timestep(step, fabric, cfg, deadline, &mut report)? else { break };
        // the stage refresh moved a; the step-tail advance starts from the step-entry value, as
        // on the single grid
        for (k, s) in stores.iter_mut().enumerate() {
            s.motion.a = a_n[k];
        }
        if has_tracers {
            crate::worker_tracers::spawn_discrete_injection(stores, tiles, exchange.plan(), &injection_ledgers, fabric, deadline)
                .map_err(|e| fail(fabric, e.into()))?;
        }
        // the accepted step's continuous transport: each tile materializes its coefficients and
        // fills their physical ghosts, the cut ghosts cross, the tracers advance and meet the
        // domain's faces, the leavers cross to their cells' tiles, and the injection spawns
        if let Some(context) = continuous.filter(|_| has_continuous) {
            let mut continuous = WorkerContinuous {
                stores: &mut *stores,
                tiles,
                devices,
                exchange,
                transport,
                fabric: &mut *fabric,
                timing: &mut timing,
                report: &mut report,
                context,
                ledgers: &injection_ledgers,
                deadline,
                iter,
                attempt,
            };
            crate::accepted_tail::flat_continuous_step(&mut continuous, dt)?;
        }
        {
            // the post-step recipe on the accepted step: an operation that writes the conserved
            // interior recovers the primitives and refreshes the cut halos at the post-step
            // point, so the next step's first reader and the checkpoint see one state. a
            // recovery the accepted state cannot land ends the run on every worker
            let sh = shared!();
            let mut step = WorkerStep {
                exchange,
                tiles,
                devices,
                transport,
                fabric,
                kernels,
                step: iter,
                attempt,
                deadline,
                spent: &mut timing.exchange,
                failure: None,
                excise_at: exchange.table().stages(),
                excise_passes,
            };
            // a slip run's drain belongs to its palindrome, which the single grid closes without the
            // post-step operators
            let folded = if slip.is_some() { Ok(()) } else { crate::stage::fold_post_step(&sh, kernels, dt, &mut step, |_| true) };
            let failure = step.failure.take();
            if let Some(e) = failure {
                return Err(fail(fabric, e));
            }
            if let Err(e) = folded {
                return Err(fail(fabric, WorkerError::Numerics(e.to_string())));
            }
        }
        // the post-step operators act on the accepted step, after its transaction committed: their
        // receipts become durable here on every worker, ahead of any checkpoint and of the next
        // attempt, whose rejection discards what is pending
        if conservation_scope.is_some() {
            crate::conservation_ledger::step_commit();
        }
        // the root's horizon ledger, once per accepted step: every worker merges its tiles' exact
        // shell partials, the workers' partials merge into the whole grid's, and every tile books
        // the rates rounded once, as the single grid does
        if let Some((index, radius)) = stores.first().and_then(|s| crate::driver::horizon_request(&**s)) {
            let mut local = crate::driver::HorizonPartial::default();
            {
                let sh = shared!();
                for (k, store) in sh.iter().enumerate() {
                    let partial = with_device(devices[tiles[k].0 as usize], || {
                        crate::driver::horizon_partial_of(kernels[k], store, radius)
                    });
                    local.merge(&partial);
                }
            }
            let total = combine_horizon_partials(fabric, exchange.placement().workers as usize, &local, deadline)?;
            let (mdot, edot) = total.rates();
            for s in stores.iter_mut() {
                crate::driver::book_horizon_receipt(&mut **s, index, mdot, edot, dt);
            }
        }
        if stores.iter().any(|s| s.immersed.is_some()) {
            let tile_devices: Vec<i32> = tiles.iter().map(|t| devices[t.0 as usize]).collect();
            let mut bodies = WorkerBodies {
                stores: &mut *stores,
                kernels,
                tiles,
                devices,
                tile_devices: &tile_devices,
                exchange,
                transport,
                fabric: &mut *fabric,
                spent: &mut timing.exchange,
                layouts: &tracer_layouts,
                deadline,
                iter,
                attempt,
            };
            crate::accepted_tail::flat_body_step(&mut bodies, dt)?;
        }
        for s in stores.iter_mut() {
            advance_state_clock(&mut **s, dt);
        }
        // the registered censuses at the tail of the accepted step, at the state's new clock as on
        // the single grid: every worker merges its tiles' exact partials, the workers' partials
        // merge into the whole grid's sample, and every tile records it
        sample_worker_censuses(tiles, &mut *stores, kernels, devices, exchange.placement().workers as usize, fabric, deadline)?;
        if has_tracers {
            for (k, s) in stores.iter_mut().enumerate() {
                let geometry = s.geom.block_geometry(symbi_geometry::Cartesian);
                crate::tracers::refresh_derived_positions_store(&mut **s, &geometry, tracer_layouts[k]);
            }
        }
        let sh = shared!();
        if publish_accepted_step(&mut report, dt, &sh, fabric, &mut on_step, &mut in_callback)?.is_break() {
            break;
        }
    }
    close_report(&mut report, timing, march_start, in_callback, exchange, fabric, &guard_scope);
    report.receipts = RECEIPTS.with(|r| r.get().1);
    report.exchange_profile = crate::plan_exchange::profile_take();
    Ok(report)
}

/// the attempts of one root step of the gas and the staggered field on a worker's tiles, in the
/// fields' own precision: every held tile's retry snapshot, the stages agreed across the workers
/// with the halos crossing at each stage's exchange point, and a rejection restoring every tile
/// with the halos crossing again at the rollback point
struct GridWorkerAttempt<'a, 's, 'p, const D: usize, const DOF: usize, M, Sc, K, T, L>
where
    M: MemorySpace,
    Sc: WorkerScalar,
    K: KernelSet<D, DOF, M, Sc>,
    T: HaloTransport<Sc>,
    L: Link,
{
    tiles: &'a [TileId],
    stores: &'a mut [&'s mut FieldStore<D, DOF, M, Sc>],
    kernels: &'a [&'a K],
    devices: &'a [i32],
    exchange: &'a PlanExchange<'p, D>,
    transport: &'a T,
    fabric: &'a mut Fabric<L>,
    cfg: &'a WorkerConfig,
    timing: &'a mut WorkerTiming,
    report: &'a mut WorkerReport,
    stages: &'a [(f64, f64)],
    has_axis_rings: bool,
    n_cells: [usize; D],
    ring_len: u64,
    iter: u64,
    attempt: u16,
    restorable: bool,
    tile_run: &'a mut Option<TileRun<D, DOF, M, Sc>>,
}

impl<const D: usize, const DOF: usize, M, Sc, K, T, L> GridWorkerAttempt<'_, '_, '_, D, DOF, M, Sc, K, T, L>
where
    M: MemorySpace,
    Sc: WorkerScalar,
    K: KernelSet<D, DOF, M, Sc>,
    T: HaloTransport<Sc>,
    L: Link,
{
    /// the cut halos at `point`, the polar bands signed, the physical ghosts at the cut corners,
    /// and the audit of every shared face `at` where the run audits every point
    fn refresh(&mut self, point: ExchangePoint, at: AuditAt) -> Result<(), WorkerError> {
        let sh: Vec<&FieldStore<D, DOF, M, Sc>> = self.stores.iter().map(|s| &**s).collect();
        refresh_fields(
            self.exchange,
            self.tiles,
            &sh,
            self.kernels,
            self.devices,
            self.transport,
            self.fabric,
            point,
            at,
            self.iter,
            self.attempt,
            self.cfg,
            self.timing,
            self.report,
        )
    }

    /// the stages of the root step across the workers. returns whether the step stands
    fn stages(&mut self, dt: f64) -> Result<bool, WorkerError> {
        let (stages, iter, attempt) = (self.stages, self.iter, self.attempt);
        for stage in stage_schedule(stages) {
            let (retry, settled) = {
                let sh: Vec<&FieldStore<D, DOF, M, Sc>> = self.stores.iter().map(|s| &**s).collect();
                // the stage under an empty hook
                root_stage(
                    stage,
                    dt,
                    stages,
                    &sh,
                    self.kernels,
                    self.tiles,
                    self.devices,
                    self.exchange,
                    self.transport,
                    &mut *self.fabric,
                    &mut *self.timing,
                    &mut *self.report,
                    &mut |_, _, _, _| {},
                    self.cfg,
                    (self.has_axis_rings, self.n_cells, self.ring_len),
                    iter,
                    attempt,
                    &mut *self.tile_run,
                )?
            };
            // the report names the tile schedule of the first stage that settled one
            if let Some(plan) = settled {
                self.report.tile_plan.get_or_insert(plan);
            }
            if retry {
                self.report.rejections += 1;
                return Ok(false);
            }
            self.refresh(ExchangePoint::Stage(stage.index as u8), AuditAt::Stage(stage.index as u8))?;
        }
        Ok(true)
    }
}

impl<const D: usize, const DOF: usize, M, Sc, K, T, L> crate::step_transaction::RootAttempt for GridWorkerAttempt<'_, '_, '_, D, DOF, M, Sc, K, T, L>
where
    M: MemorySpace,
    Sc: WorkerScalar,
    K: KernelSet<D, DOF, M, Sc>,
    T: HaloTransport<Sc>,
    L: Link,
{
    type Error = WorkerError;

    fn rejectable(&mut self) -> bool {
        self.kernels.iter().any(|k| k.fofc_active()) || self.cfg.injection.rejection_armed || !self.cfg.injection.reject_at.is_empty()
    }

    fn capture(&mut self, dt: f64, restorable: bool) -> Result<(), WorkerError> {
        self.restorable = restorable;
        capture_fields(self.tiles, &*self.stores, self.kernels, self.devices, restorable, needs_step_snapshot(self.stages));
        for s in self.stores.iter_mut() {
            s.dt = dt;
        }
        Ok(())
    }

    fn run(&mut self, dt: f64) -> Result<bool, WorkerError> {
        self.stages(dt)
    }

    fn evidence(&mut self, rejections: u32) -> Vec<String> {
        rejection_evidence(self.fabric.me(), self.tiles, &*self.stores, rejections)
    }

    fn restore(&mut self) -> Result<(), WorkerError> {
        assert!(self.restorable, "a root step restored from an incomplete capture");
        // the fields and the state clocks of the step entry, then the halos of the restored state
        {
            let sh: Vec<&FieldStore<D, DOF, M, Sc>> = self.stores.iter().map(|s| &**s).collect();
            restore_fields(self.tiles, &sh, self.kernels, self.devices).map_err(|e| fail(self.fabric, e))?;
        }
        self.refresh(ExchangePoint::Rollback, AuditAt::Rollback)?;
        self.attempt += 1;
        Ok(())
    }

    fn severe_streak(&mut self) -> u32 {
        self.stores[0].severe_streak
    }

    fn set_severe_streak(&mut self, streak: u32) {
        for store in self.stores.iter_mut() {
            store.severe_streak = streak;
        }
    }
}

/// the registered censuses of this worker's tiles at the tail of an accepted step, at the clock
/// the stores then hold: the worker merges its tiles' exact partials, the workers' partials merge
/// into the whole grid's sample, and every tile records it. a run without a census passes through
#[allow(clippy::too_many_arguments)]
fn sample_worker_censuses<const D: usize, const DOF: usize, M, Sc, K, L>(
    tiles: &[TileId],
    stores: &mut [&mut FieldStore<D, DOF, M, Sc>],
    kernels: &[&K],
    devices: &[i32],
    workers: usize,
    fabric: &mut Fabric<L>,
    deadline: Duration,
) -> Result<(), WorkerError>
where
    M: MemorySpace,
    Sc: Scalar + OrderedNumeric,
    K: KernelSet<D, DOF, M, Sc>,
    L: Link,
{
    if stores.first().is_none_or(|s| s.censuses.is_empty()) {
        return Ok(());
    }
    let now = stores[0].time;
    let local = {
        let shared: Vec<&FieldStore<D, DOF, M, Sc>> = stores.iter().map(|s| &**s).collect();
        let tile_devices: Vec<i32> = tiles.iter().map(|t| devices[t.0 as usize]).collect();
        crate::census::tile_census_partials(&shared, &shared[0].censuses, kernels, &tile_devices, 0, None, |_| None, now).expect("the tiles register a census")
    };
    let total = combine_census_partials(fabric, workers, &stores[0].censuses, &local, deadline)?;
    for store in stores.iter_mut() {
        store.record_census(now, 0, &total);
    }
    Ok(())
}

/// evolve the gas and the staggered field of this worker's tiles, in the fields' own precision,
/// from `cfg.start_time` until `cfg.t_final` or `cfg.max_steps`: the march of `evolve_worker` for
/// stores that carry no tracers, bodies, mesh motion or excision, whose side-cars are double
/// precision. the registered censuses are sampled at the tail of every accepted step, each
/// stored value widened to f64 where the census reads it. the timestep, the stages' agreements, the troubled flags and
/// every halo cross the workers as `evolve_worker` carries them, a halo's values in the element of
/// its field. `on_primed` sees the primed state before the first step and `on_step` the state
/// after every accepted step, each with the fabric, so a checkpoint runs there. the session stays
/// open on return.
#[allow(clippy::too_many_arguments)]
pub fn evolve_grid_worker<const D: usize, const DOF: usize, M, Sc, K, T, L, F>(
    tiles: &[TileId],
    stores: &mut [&mut FieldStore<D, DOF, M, Sc>],
    kernels: &[&K],
    devices: &[i32],
    exchange: &PlanExchange<'_, D>,
    transport: &T,
    fabric: &mut Fabric<L>,
    cfg: &WorkerConfig,
    on_primed: &mut dyn FnMut(&[&FieldStore<D, DOF, M, Sc>], &mut Fabric<L>) -> Result<(), WorkerError>,
    mut on_step: F,
) -> Result<WorkerReport, WorkerError>
where
    M: MemorySpace,
    Sc: WorkerScalar,
    K: KernelSet<D, DOF, M, Sc>,
    T: HaloTransport<Sc>,
    L: Link,
    F: FnMut(u64, f64, &[&FieldStore<D, DOF, M, Sc>], &mut Fabric<L>) -> Result<ControlFlow<()>, WorkerError>,
{
    let n = stores.len();
    assert!(n == tiles.len() && n == kernels.len(), "tiles, stores and kernel sets are parallel");
    macro_rules! shared {
        () => {{
            let sh: Vec<&FieldStore<D, DOF, M, Sc>> = stores.iter().map(|s| &**s).collect();
            sh
        }};
    }
    // the stores this march carries hold the gas, the staggered field and the registered censuses
    for store in stores.iter() {
        let carried = if store.tracers.is_some() || store.continuous_tracers.is_some() {
            Some("a tracer population")
        } else if store.has_bodies() {
            Some("immersed bodies")
        } else if store.motion.a != 1.0 || store.motion.a_dot != 0.0 || store.motion_law.is_some() {
            Some("a moving mesh")
        } else {
            None
        };
        if let Some(carried) = carried {
            return Err(fail(fabric, WorkerError::Refused(format!("the grid worker march carries the gas, the staggered field and the registered censuses alone; a store holds {carried}"))));
        }
    }
    // the march folds the stages of a step alone: a set with an operator of the post-step
    // recipe belongs to the march of `evolve_worker`, which folds the recipe
    if let Some(operator) = crate::stage::post_step_demand(&shared!(), kernels) {
        return Err(fail(
            fabric,
            WorkerError::Refused(format!("the grid worker march runs the stages of a step and no post-step recipe; a kernel set carries {operator}, which the worker march of double-precision fields applies")),
        ));
    }
    let deadline = cfg.deadline;
    let mut timing = WorkerTiming::default();
    let march_start = Instant::now();
    let mut in_callback = Duration::ZERO;
    let stages = cfg.timestepping.stages();
    if exchange.table().stages() as usize != stages.len() || exchange.table().substeps() != 0 {
        return Err(fail(
            fabric,
            WorkerError::Refused(format!("the phase table holds {} stages and {} substeps for a scheme of {} stages", exchange.table().stages(), exchange.table().substeps(), stages.len())),
        ));
    }
    // the axis rings of the whole grid, agreed once across the workers
    let (has_axis_rings, n_cells, ring_len) = {
        let sh = shared!();
        agree_axis_rings(&sh, exchange, fabric, deadline)?
    };
    let mut report = WorkerReport::entering(cfg.start_time);
    // prime: the primitives, the halos and the physical ghosts of the entry state, audited and
    // checked. a resumed tile keeps the primitives its checkpoint stored
    {
        let sh = shared!();
        prime_fields(exchange, tiles, &sh, kernels, devices, transport, fabric, (has_axis_rings, n_cells, ring_len), deadline, &mut timing, &mut report)?;
    }
    {
        let sh = shared!();
        let clock = Instant::now();
        let primed = on_primed(&sh, fabric);
        in_callback += clock.elapsed();
        primed.map_err(|e| fail(fabric, e))?;
    }
    let guard_scope = crate::guard_ledger::open_scope();
    // every worker resumes the same retry guard: the streak a checkpoint recorded and the
    // configured thresholds
    {
        let sh = shared!();
        agree_retry_guard(&sh, fabric, deadline).map_err(|e| fail(fabric, e))?;
    }
    let mut tile_run = None;
    let end = symbi_march::MarchEnd { time: cfg.t_final, max_steps: cfg.max_steps };
    while let Some(remaining) = end.remaining(report.time, stores[0].iteration) {
        // the entry of this step: the time the march stands at and the steps this launch accepted
        let (t, iter) = (report.time, report.steps);
        // the timestep: every tile's candidate judged before the fold, the fabric minimum over
        // the workers consumed as the coordinator's bits, then the final-time clamp and the cap
        let entered = {
            let sh = shared!();
            agree_entry_timestep(tiles, &sh, kernels, devices, fabric, cfg, t, remaining, iter, &mut timing.collectives)?
        };
        let Some(dt) = entered_timestep(entered, &mut report) else { break };
        let guard = stores[0].retry_guard;
        let mut root = GridWorkerAttempt {
            tiles,
            stores: &mut *stores,
            kernels,
            devices,
            exchange,
            transport,
            fabric: &mut *fabric,
            cfg,
            timing: &mut timing,
            report: &mut report,
            stages,
            has_axis_rings,
            n_cells,
            ring_len,
            iter,
            attempt: 0,
            restorable: false,
            tile_run: &mut tile_run,
        };
        let step = crate::step_transaction::take_root_step(&mut root, &guard, dt, t)?;
        drop(root);
        // the halted step left every store at its entry, on every worker alike
        let Some(dt) = accepted_timestep(step, fabric, cfg, deadline, &mut report)? else { break };
        // the stores stand on a fixed mesh: each clock advances by the accepted timestep
        for s in stores.iter_mut() {
            (s.time, s.iteration) = advance_clock(s.time, s.iteration, dt);
        }
        // the registered censuses at the tail of the accepted step, at the state's new clock
        sample_worker_censuses(tiles, &mut *stores, kernels, devices, exchange.placement().workers as usize, fabric, deadline)?;
        let sh = shared!();
        if publish_accepted_step(&mut report, dt, &sh, fabric, &mut on_step, &mut in_callback)?.is_break() {
            break;
        }
    }
    close_report(&mut report, timing, march_start, in_callback, exchange, fabric, &guard_scope);
    Ok(report)
}
