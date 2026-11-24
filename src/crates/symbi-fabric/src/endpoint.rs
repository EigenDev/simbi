// =============================================================================
// endpoint.rs
//
// one worker's end of the fabric: the per-transfer buffers and their send and
// receive states, the grant table, and the phase protocol that moves halos
// between workers. a phase opens by posting receives and granting the peers
// that feed them, packs its sends, and then makes progress until every send
// has left and every receive has landed; the caller scatters received payloads
// and closes the phase, which frees every buffer for the next epoch. the
// session ends with a Done exchange: a worker leaves once every peer has said
// Done and its own outbound queue has drained.
//
// the endpoint moves f64 bit patterns under transfer ids and never sees a
// field or a region. `Link` is the byte-frame carrier beneath it: the in-process
// `Loopback` here, the socket mesh in `tcp`. every buffer the endpoint owns is
// allocated at construction and holds its size for the session; the phase
// bookkeeping reuses its vectors, so open, progress, close, and finish allocate
// nothing.
//
// usage:
//  let mut fabric = Fabric::new(link, me, session, workers, axes, &lens, sends_per_peer_axis);
//  fabric.pack(id, |buf| ...)?;
//  fabric.open(PhaseSpec { epoch, sends: &[(id, to)], receives: &[(id, from)] })?;
//  fabric.wait(deadline)?;
//  let values = fabric.payload(id)?; ... fabric.mark_unpacked(id)?;
//  fabric.close()?;
//  fabric.finish(deadline)?;
// =============================================================================

use crate::error::{AbortReason, Deadline, FabricError};
use crate::frame::{HEADER_LEN, Header, Kind, decode_f32s, decode_f64s, encode_f32s, encode_f64s};
use crate::ident::Element;
use crate::grant::GrantTable;
use crate::ident::{Epoch, SessionId, TransferId, WorkerId};
use std::cell::RefCell;
use std::collections::VecDeque;
use std::rc::Rc;
use std::time::{Duration, Instant};

/// a frame carrier between workers. delivery order between one ordered pair of
/// workers is preserved. control frames (no payload or a few bytes) are always
/// accepted; a payload-bearing frame is accepted when `ready` says so, and the
/// carrier holds at most one such frame per peer, so its memory is fixed.
pub trait Link {
    fn send(
        &self,
        from: WorkerId,
        to: WorkerId,
        header: Header,
        payload: &[u8],
    ) -> Result<(), FabricError>;

    /// the oldest complete frame addressed to `me`, its payload copied into `payload`.
    fn poll(
        &self,
        me: WorkerId,
        payload: &mut Vec<u8>,
    ) -> Result<Option<(WorkerId, Header)>, FabricError>;

    /// whether a payload-bearing frame to `to` can be accepted now.
    fn ready(&self, _to: WorkerId) -> bool {
        true
    }

    /// whether a payload-bearing frame of `payload_len` bytes to `to` can be accepted now: a
    /// link with room for it behind the frames it holds says so
    fn ready_for(&self, to: WorkerId, _payload_len: usize) -> bool {
        self.ready(to)
    }

    /// push pending writes and pull pending reads.
    fn drive(&self, _me: WorkerId) -> Result<(), FabricError> {
        Ok(())
    }

    /// stop carrying frames to or from `peer`: it has finished the session.
    fn detach(&self, _peer: WorkerId) {}

    /// the largest payload one frame carries; a link whose frames move whole in memory carries
    /// any size
    fn max_payload(&self) -> usize {
        usize::MAX
    }

    /// whether any frame this worker sent has bytes still to be written.
    fn outbound_pending(&self) -> bool {
        false
    }

    /// push pending writes alone, reading nothing: a link whose inbound stream failed still
    /// delivers what this worker queued (an Abort behind earlier frames). a link moving frames
    /// whole in memory holds nothing to push
    fn flush_writes(&self) -> Result<(), FabricError> {
        Ok(())
    }

    /// the bytes this link has read and written so far, a count that only grows. a link
    /// whose frames move whole reports zero and the frame count alone measures progress.
    fn bytes_moved(&self) -> u64 {
        0
    }
}

type Queued = (WorkerId, WorkerId, Header, Vec<u8>);

/// the in-process reference link: every frame goes through one queue and a
/// worker takes the oldest frame addressed to it. frames are encoded to and
/// decoded from bytes on the way, so the codec is on the path. this link
/// allocates per frame; it is the reference, not the production carrier.
#[derive(Clone, Default)]
pub struct Loopback(Rc<RefCell<VecDeque<Queued>>>);

impl Loopback {
    pub fn new() -> Self {
        Self::default()
    }

    /// place a frame as if `from` had sent it: the test hook for hostile frames.
    pub fn inject(&self, from: WorkerId, to: WorkerId, header: Header, payload: &[u8]) {
        self.send(from, to, header, payload)
            .expect("the loopback accepts every frame");
    }

    pub fn queued(&self) -> usize {
        self.0.borrow().len()
    }

    pub fn queued_of_kind(&self, kind: Kind) -> usize {
        self.0
            .borrow()
            .iter()
            .filter(|(_, _, h, _)| h.kind == kind)
            .count()
    }
}

impl Link for Loopback {
    fn send(
        &self,
        from: WorkerId,
        to: WorkerId,
        header: Header,
        payload: &[u8],
    ) -> Result<(), FabricError> {
        let mut bytes = [0u8; HEADER_LEN];
        header.encode(&mut bytes);
        let decoded = Header::decode(&bytes).expect("an encoded header decodes");
        self.0
            .borrow_mut()
            .push_back((from, to, decoded, payload.to_vec()));
        Ok(())
    }

    fn poll(
        &self,
        me: WorkerId,
        payload: &mut Vec<u8>,
    ) -> Result<Option<(WorkerId, Header)>, FabricError> {
        let mut q = self.0.borrow_mut();
        let Some(pos) = q.iter().position(|(_, to, _, _)| *to == me) else {
            return Ok(None);
        };
        let (from, _, header, bytes) = q.remove(pos).expect("position found above");
        payload.clear();
        payload.extend_from_slice(&bytes);
        Ok(Some((from, header)))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SendState {
    Idle,
    Packed,
    Sent,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecvState {
    Idle,
    Expected,
    Received,
    Unpacked,
}

/// the values of one transfer, held in the element of the field it carries
#[derive(Debug)]
pub enum Values {
    F64(Vec<f64>),
    F32(Vec<f32>),
}

impl Values {
    fn zeros(element: Element, len: usize) -> Self {
        match element {
            Element::F64 => Values::F64(vec![0.0; len]),
            Element::F32 => Values::F32(vec![0.0; len]),
        }
    }

    fn element(&self) -> Element {
        match self {
            Values::F64(_) => Element::F64,
            Values::F32(_) => Element::F32,
        }
    }

    fn len(&self) -> usize {
        match self {
            Values::F64(v) => v.len(),
            Values::F32(v) => v.len(),
        }
    }

    /// the bytes the values take in a halo frame's payload
    fn encoded_len(&self) -> usize {
        self.len() * self.element().bytes()
    }

    fn encode(&self, out: &mut Vec<u8>) {
        match self {
            Values::F64(v) => encode_f64s(v, out),
            Values::F32(v) => encode_f32s(v, out),
        }
    }

    fn decode(&mut self, bytes: &[u8]) {
        match self {
            Values::F64(v) => decode_f64s(bytes, v),
            Values::F32(v) => decode_f32s(bytes, v),
        }
    }
}

/// a scalar a halo transfer carries: the values of a transfer are read and written as a slice
/// of the element its buffer holds
pub trait HaloValue: Copy + 'static {
    const ELEMENT: Element;
    #[doc(hidden)]
    fn slice(values: &Values) -> Option<&[Self]>;
    #[doc(hidden)]
    fn slice_mut(values: &mut Values) -> Option<&mut [Self]>;
}

impl HaloValue for f64 {
    const ELEMENT: Element = Element::F64;
    fn slice(values: &Values) -> Option<&[Self]> {
        match values {
            Values::F64(v) => Some(v),
            Values::F32(_) => None,
        }
    }
    fn slice_mut(values: &mut Values) -> Option<&mut [Self]> {
        match values {
            Values::F64(v) => Some(v),
            Values::F32(_) => None,
        }
    }
}

impl HaloValue for f32 {
    const ELEMENT: Element = Element::F32;
    fn slice(values: &Values) -> Option<&[Self]> {
        match values {
            Values::F32(v) => Some(v),
            Values::F64(_) => None,
        }
    }
    fn slice_mut(values: &mut Values) -> Option<&mut [Self]> {
        match values {
            Values::F32(v) => Some(v),
            Values::F64(_) => None,
        }
    }
}

#[derive(Debug)]
struct Slot {
    buf: Values,
    send: SendState,
    recv: RecvState,
    peer: Option<WorkerId>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Progress {
    Pending,
    Done,
}

/// counters a gate reads to confirm the pressure it set up was real.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Stats {
    /// progress passes in which a send waited for its peer's grant
    pub grant_waits: u64,
    /// progress passes in which a send waited for the link to accept a frame
    pub link_waits: u64,
    pub passes: u64,
    /// frames taken from the link plus halo frames handed to it
    pub transitions: u64,
    pub halo_frames_sent: u64,
    pub halo_frames_received: u64,
    /// the payload bytes of the halo frames handed to the link, their headers apart
    pub halo_payload_bytes_sent: u64,
    /// waiting passes that moved no byte and changed no state, each followed by a pause
    pub idle_pauses: u64,
    /// waiting passes that advanced, each followed at once by the next pass
    pub advancing_passes: u64,
}

/// a global operation. every worker issues the same sequence of operations, so
/// the operation id is the position in that sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum OpKind {
    /// the minimum of f64 bit patterns; every contribution is finite and positive
    Min = 1,
    /// whether any contribution is nonzero
    Any = 2,
    /// whether every contribution is nonzero: the checkpoint may open
    CheckpointOpen = 3,
    /// whether every contribution is nonzero: the checkpoint is complete
    CheckpointClose = 4,
    /// a dense vector assembled from sparse contributions: each worker supplies (index, bits)
    /// pairs over a declared length, every index by at most one worker, and the result holds
    /// each supplied value at its index and `ABSENT` elsewhere. no value is combined with
    /// another, so the result is independent of which worker supplied what
    Assemble = 5,
    /// words left with the coordinator beside a word of flags: each worker supplies its flags and
    /// any number of words, the coordinator keeps every worker's words in arrival order of the
    /// operations until its caller takes them, and the result is the bitwise or of the flags
    /// alone, one word whatever the number of workers
    Deposit = 6,
}

/// the bits an assembled vector holds at an index no worker supplied
pub const ABSENT: u64 = u64::MAX;

impl OpKind {
    fn from_byte(b: u8) -> Option<Self> {
        Some(match b {
            1 => OpKind::Min,
            2 => OpKind::Any,
            3 => OpKind::CheckpointOpen,
            4 => OpKind::CheckpointClose,
            5 => OpKind::Assemble,
            6 => OpKind::Deposit,
            _ => return None,
        })
    }
}

/// the payload of a Contribute or Result frame: the kind byte and its words, little endian. a
/// scalar operation carries one word; an assembled contribution carries the declared length and
/// then (index, bits) pairs, and its result the declared length's words.
/// the windows of an assembled vector of `len` words that frames of `max_payload` bytes carry.
/// a worker's contribution frame holds the kind byte, the window length and one (index, word)
/// pair per word it supplies; the result frame holds the kind byte and the dense window. a
/// window of `w` words thus fits when 9 + 16 w <= max_payload. the last window holds the
/// remainder; a vector of no words has no window.
pub fn assemble_windows(len: u64, max_payload: usize) -> Result<Vec<std::ops::Range<u64>>, String> {
    let words = (max_payload.saturating_sub(9) / 16) as u64;
    if words == 0 {
        return Err(format!("a frame of {max_payload} bytes carries no assembled word"));
    }
    Ok((0..len).step_by(words as usize).map(|lo| lo..(lo + words).min(len)).collect())
}

/// the entries of `window` at the window's own indices; `entries` sorted by index
pub fn window_entries(entries: &[(u64, u64)], window: &std::ops::Range<u64>) -> Vec<(u64, u64)> {
    let lo = entries.partition_point(|e| e.0 < window.start);
    let hi = entries.partition_point(|e| e.0 < window.end);
    entries[lo..hi].iter().map(|&(index, bits)| (index - window.start, bits)).collect()
}

fn encode_op(kind: OpKind, words: &[u64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(1 + 8 * words.len());
    out.push(kind as u8);
    for w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn decode_op(payload: &[u8]) -> Option<(OpKind, Vec<u64>)> {
    if payload.is_empty() || (payload.len() - 1) % 8 != 0 {
        return None;
    }
    let kind = OpKind::from_byte(payload[0])?;
    let words: Vec<u64> = payload[1..]
        .chunks_exact(8)
        .map(|c| u64::from_le_bytes(c.try_into().expect("eight bytes")))
        .collect();
    let well_formed = match kind {
        OpKind::Assemble => !words.is_empty() && words.len() % 2 == 1,
        OpKind::Deposit => !words.is_empty(),
        _ => words.len() == 1,
    };
    well_formed.then_some((kind, words))
}

/// the coordinator's table for one operation: one contribution per worker.
#[derive(Debug)]
struct Gather {
    op: u32,
    kind: Option<OpKind>,
    values: Vec<Option<Vec<u64>>>,
    count: usize,
}

impl Gather {
    fn fresh(op: u32, workers: usize) -> Self {
        Self {
            op,
            kind: None,
            values: vec![None; workers],
            count: 0,
        }
    }

    fn reset(&mut self, op: u32) {
        self.op = op;
        self.kind = None;
        self.values.iter_mut().for_each(|v| *v = None);
        self.count = 0;
    }
}

/// the collective state of one worker. the coordinator keeps two gathers, for
/// the current operation and the next, since a worker that holds the current
/// result may contribute to the next before every worker has the current one.
#[derive(Debug)]
struct Collective {
    next_op: u32,
    pending: Option<(u32, OpKind)>,
    result: Option<Vec<u64>>,
    gathers: [Gather; 2],
    /// the words each worker has deposited with the coordinator since its caller last took them
    deposits: Vec<Vec<u64>>,
    /// results the coordinator holds back for a peer: the race-gate hook
    delay: Option<(WorkerId, Duration)>,
    held: Vec<(WorkerId, Header, Vec<u8>, Instant)>,
}

/// the transfers of one phase from this worker's point of view.
pub struct PhaseSpec<'a> {
    pub epoch: Epoch,
    /// (transfer, destination worker)
    pub sends: &'a [(TransferId, WorkerId)],
    /// (transfer, source worker)
    pub receives: &'a [(TransferId, WorkerId)],
}

/// the open phase's bookkeeping. the vectors are allocated once with room for
/// every transfer and reused by every phase.
#[derive(Debug)]
struct Phase {
    open: bool,
    epoch: Epoch,
    sends: Vec<(TransferId, WorkerId)>,
    receives: Vec<TransferId>,
    /// sends per destination peer in this phase
    send_counts: Vec<u32>,
    /// peers whose grant for this phase has been consumed
    granted: Vec<bool>,
}

pub struct Fabric<L: Link> {
    me: WorkerId,
    session: SessionId,
    workers: usize,
    axes: usize,
    link: L,
    grants: GrantTable,
    slots: Vec<Slot>,
    /// the number of transfers this worker sends to `[peer][axis]` at an exchange point with
    /// no entry in `point_sends`
    sends_per_peer_axis: Vec<Vec<u32>>,
    /// exchange points whose phases move a different set of transfers: a selector over the
    /// point byte with its own `[peer][axis]` send counts, against which a grant for such a
    /// point is validated.
    /// the send counts of every phase of the table, one row per distinct `[peer][axis]` table;
    /// absent, every phase carries `sends_per_peer_axis`
    phase_counts: Option<PhaseCounts>,
    /// the send counts of the exchanges of an iterative point, by (point byte, exchange kind):
    /// `[peer][axis]`
    pass_counts: std::collections::BTreeMap<(usize, u8), Vec<Vec<u32>>>,
    /// the last phase this worker opened, the position of its own sequence
    last_opened: Option<Epoch>,
    /// the phase table's sequence rules, enforced on every peer's grants and on this
    /// worker's opens
    phase_rules: Option<crate::grant::PhaseRules>,
    phase: Phase,
    scratch: Vec<u8>,
    inbox: Vec<u8>,
    stats: Stats,
    /// peers that have sent Done: their sockets may close from here on
    done_from: Vec<bool>,
    finishing: bool,
    collective: Collective,
    blocks: Blocks,
    /// the frame bound every worker of the session honors, agreed at the first windowed
    /// assembly
    agreed_payload: Option<usize>,
    /// the diagnostic wait record SIMBI_FABRIC_TRACE enables
    trace: Option<Box<crate::trace::Trace>>,
}

/// the checkpoint block path. a worker sends blocks to the coordinator under a byte
/// credit; the coordinator stages one block at a time and returns the credit once the
/// block is written.
#[derive(Debug)]
struct Blocks {
    /// bytes this worker may have in flight toward the coordinator
    credit: u32,
    outstanding: u32,
    next_seq: u32,
    /// the coordinator's staged block: sender, sequence, payload
    staged: Option<(WorkerId, u32)>,
    staged_payload: Vec<u8>,
    /// the coordinator's credit granted to each worker, for validating incoming blocks
    granted: Vec<u32>,
}

/// the pause after a waiting pass that advanced nothing.
const POLL_PAUSE: Duration = Duration::from_micros(50);
/// the most rounds of driving the link and taking its frames one `service` call runs
const SERVICE_ROUNDS: usize = 64;

/// the send counts of every phase of a table, each distinct `[peer][axis]` row held once:
/// `class_of[byte]` names the row of phase `byte`. two phases share a row exactly when every
/// count of theirs agrees, so the lookup returns what a dense `[byte][peer][axis]` table holds
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PhaseCounts {
    classes: Vec<Vec<Vec<u32>>>,
    class_of: Vec<u32>,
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

fn none_epoch() -> Epoch {
    Epoch::at(0, 0, Epoch::NO_POINT, Epoch::NO_AXIS)
}

impl<L: Link> Fabric<L> {
    /// `lens` is every transfer's value count indexed by `TransferId`, sent or not;
    /// `sends_per_peer_axis[peer][axis]` the transfers this worker sends to `peer` in an
    /// axis phase, which is the count a valid grant from that peer must carry.
    pub fn new(
        link: L,
        me: WorkerId,
        session: SessionId,
        workers: usize,
        axes: usize,
        lens: &[usize],
        sends_per_peer_axis: Vec<Vec<u32>>,
    ) -> Self {
        assert_eq!(sends_per_peer_axis.len(), workers);
        assert!(sends_per_peer_axis.iter().all(|p| p.len() == axes));
        let largest = lens.iter().copied().max().unwrap_or(0) * 8;
        // a phase lists transfers that carry values: the ones given a length here
        let carried = lens.iter().filter(|&&len| len > 0).count();
        Self {
            me,
            session,
            workers,
            axes,
            link,
            grants: GrantTable::new(workers, axes),
            slots: lens
                .iter()
                .map(|&len| Slot {
                    buf: Values::zeros(Element::F64, len),
                    send: SendState::Idle,
                    recv: RecvState::Idle,
                    peer: None,
                })
                .collect(),
            sends_per_peer_axis,
            phase_counts: None,
            pass_counts: std::collections::BTreeMap::new(),
            last_opened: None,
            phase_rules: None,
            phase: Phase {
                open: false,
                epoch: none_epoch(),
                sends: Vec::with_capacity(carried),
                receives: Vec::with_capacity(carried),
                send_counts: vec![0; workers],
                granted: vec![false; workers],
            },
            scratch: Vec::with_capacity(largest),
            inbox: Vec::with_capacity(largest.max(HEADER_LEN)),
            stats: Stats::default(),
            done_from: vec![false; workers],
            finishing: false,
            collective: Collective {
                next_op: 0,
                pending: None,
                result: None,
                gathers: [Gather::fresh(0, workers), Gather::fresh(1, workers)],
                deposits: vec![Vec::new(); workers],
                delay: None,
                held: Vec::new(),
            },
            agreed_payload: None,
            trace: crate::trace::Trace::from_env(me.0),
            blocks: Blocks {
                credit: 0,
                outstanding: 0,
                next_seq: 0,
                staged: None,
                staged_payload: Vec::new(),
                granted: vec![0; workers],
            },
        }
    }

    /// the send counts of every phase of the table, `[byte][peer][axis]`: a grant for a
    /// phase must carry that count, one for a peer and axis with a zero count is refused,
    /// and a phase byte beyond the table is a protocol error.
    pub fn with_phase_counts(self, counts: Vec<Vec<Vec<u32>>>) -> Self {
        self.with_count_classes(PhaseCounts::from_dense(counts))
    }

    /// the send counts of every phase of the table as distinct rows and each phase's row
    pub fn with_count_classes(mut self, counts: PhaseCounts) -> Self {
        assert!(counts.classes.iter().all(|c| c.len() == self.workers && c.iter().all(|p| p.len() == self.axes)));
        self.phase_counts = Some(counts);
        self
    }

    /// the send counts, `[peer][axis]`, of the exchanges of kind `kind` at the iterative point
    /// `byte`. an exchange's kind is the low two bits of its epoch's `op`
    pub fn with_pass_counts(mut self, byte: usize, kind: u8, counts: Vec<Vec<u32>>) -> Self {
        assert!(kind < PASS_KINDS, "an exchange kind fits two bits");
        assert!(counts.len() == self.workers && counts.iter().all(|p| p.len() == self.axes));
        self.pass_counts.insert((byte, kind), counts);
        self
    }

    /// the send counts a grant for `epoch` must carry, `[peer][axis]`
    fn counts_at(&self, epoch: Epoch) -> Option<&Vec<Vec<u32>>> {
        let byte = epoch.point as usize;
        let iterative = self.phase_rules.as_ref().is_some_and(|r| r.iterative.get(byte).copied().unwrap_or(false));
        if iterative {
            return self.pass_counts.get(&(byte, epoch.op % PASS_KINDS));
        }
        match self.phase_counts.as_ref() {
            Some(table) => table.get(byte),
            None => Some(&self.sends_per_peer_axis),
        }
    }

    /// enforce the phase table's sequence on every peer's grants and on this worker's opens
    pub fn with_phase_rules(mut self, rules: crate::grant::PhaseRules) -> Self {
        self.phase_rules = Some(rules);
        self
    }

    /// whether `peer` owes this worker a grant at phase `byte`: this worker sends it
    /// something there
    fn owed_by(&self, peer: WorkerId, byte: usize) -> bool {
        let owed_in = |counts: &Vec<Vec<u32>>| counts.get(peer.0 as usize).is_some_and(|per_axis| per_axis.iter().any(|&c| c > 0));
        if self.pass_counts.range((byte, 0)..(byte, PASS_KINDS)).any(|(_, c)| owed_in(c)) {
            return true;
        }
        let counts = match self.phase_counts.as_ref() {
            Some(table) => match table.get(byte) {
                Some(c) => c,
                None => return false,
            },
            None => &self.sends_per_peer_axis,
        };
        counts
            .get(peer.0 as usize)
            .is_some_and(|per_axis| per_axis.iter().any(|&c| c > 0))
    }

    /// set the block credit agreed at the handshake: the bytes a worker may have in flight
    /// toward the coordinator. the inbox and the coordinator's staging grow to hold one
    /// block of that size, once, here.
    pub fn with_block_credit(mut self, credit: u32) -> Self {
        self.blocks.credit = credit;
        self.blocks.granted.iter_mut().for_each(|g| *g = credit);
        let need = credit as usize;
        if self.inbox.capacity() < need {
            self.inbox.reserve(need);
        }
        if self.is_coordinator() && self.blocks.staged_payload.capacity() < need {
            self.blocks.staged_payload.reserve(need);
        }
        self
    }

    pub fn block_credit(&self) -> u32 {
        self.blocks.credit
    }

    pub fn is_coordinator(&self) -> bool {
        self.me == WorkerId(0)
    }

    /// hold every Result frame for `peer` back by `duration`: the hook that makes a
    /// peer's grant reach a worker before its own result. coordinator only.
    pub fn delay_result_to(&mut self, peer: WorkerId, duration: Duration) {
        self.collective.delay = Some((peer, duration));
    }

    pub fn me(&self) -> WorkerId {
        self.me
    }

    pub fn session(&self) -> SessionId {
        self.session
    }

    pub fn link(&self) -> &L {
        &self.link
    }

    pub fn grants(&self) -> &GrantTable {
        &self.grants
    }

    pub fn stats(&self) -> Stats {
        self.stats
    }

    /// the bytes this endpoint holds in buffers: fixed for the session.
    pub fn buffer_bytes(&self) -> usize {
        self.slots
            .iter()
            .map(|s| s.buf.encoded_len())
            .sum::<usize>()
            + self.scratch.capacity()
            + self.inbox.capacity()
            + self.phase.sends.capacity() * std::mem::size_of::<(TransferId, WorkerId)>()
            + self.phase.receives.capacity() * std::mem::size_of::<TransferId>()
            + self.blocks.staged_payload.capacity()
    }

    fn local(&self, detail: impl Into<String>) -> FabricError {
        FabricError::protocol(self.me, detail)
    }

    fn slot(&self, id: TransferId) -> Result<&Slot, FabricError> {
        self.slots
            .get(id.0 as usize)
            .ok_or_else(|| self.local(format!("unknown transfer {id:?}")))
    }

    /// hold every transfer's values in the element given for it, in transfer id order: the
    /// precision of the field each transfer carries. an endpoint holds double-precision values
    /// until told otherwise
    pub fn with_elements(mut self, elements: &[Element]) -> Self {
        assert_eq!(elements.len(), self.slots.len(), "one element a transfer");
        for (slot, &element) in self.slots.iter_mut().zip(elements) {
            slot.buf = Values::zeros(element, slot.buf.len());
        }
        self
    }

    /// the element transfer `id` carries
    pub fn element(&self, id: TransferId) -> Result<Element, FabricError> {
        Ok(self.slot(id)?.buf.element())
    }

    /// `pack_as` for a transfer carrying double-precision values
    pub fn pack(&mut self, id: TransferId, fill: impl FnOnce(&mut [f64])) -> Result<(), FabricError> {
        self.pack_as::<f64>(id, fill)
    }

    /// `payload_as` for a transfer carrying double-precision values
    pub fn payload(&self, id: TransferId) -> Result<&[f64], FabricError> {
        self.payload_as::<f64>(id)
    }

    /// fill a send buffer with values of the element the transfer carries. the buffer is leased
    /// from here until the phase closes, so a second pack before then is refused.
    pub fn pack_as<S: HaloValue>(
        &mut self,
        id: TransferId,
        fill: impl FnOnce(&mut [S]),
    ) -> Result<(), FabricError> {
        let state = self.slot(id)?.send;
        if state != SendState::Idle {
            return Err(self.local(format!("pack of {id:?} while its buffer is {state:?}")));
        }
        let held = self.slot(id)?.buf.element();
        let slot = &mut self.slots[id.0 as usize];
        let Some(values) = S::slice_mut(&mut slot.buf) else {
            return Err(FabricError::protocol(self.me, format!("pack of {} values into {id:?}, which carries {}", S::ELEMENT.name(), held.name())));
        };
        fill(values);
        slot.send = SendState::Packed;
        Ok(())
    }

    /// open a phase: post its receives, grant every peer that feeds them, and register the
    /// packed sends. a send that was never packed, a transfer already in flight, a peer that
    /// has finished, or a phase already open is refused. the grants are queued here and leave on
    /// this worker's next pass over its link (`wait`, `progress`, `service`). a peer's transfer
    /// becomes eligible when the grant arrives and starts on that peer's own next pass. a caller
    /// that follows `open` with `wait` at once sends the grants ahead of any other work.
    pub fn open(&mut self, spec: PhaseSpec<'_>) -> Result<(), FabricError> {
        if self.phase.open {
            return Err(self.local(format!(
                "open of {:?} while {:?} is open",
                spec.epoch, self.phase.epoch
            )));
        }
        if self.finishing {
            return Err(self.local(format!("open of {:?} after finish began", spec.epoch)));
        }
        if spec.epoch.axis as usize >= self.axes {
            return Err(self.local(format!(
                "axis {} outside {} axes",
                spec.epoch.axis, self.axes
            )));
        }
        let exchanges_with = |peer: WorkerId| {
            spec.receives
                .iter()
                .chain(spec.sends.iter())
                .any(|&(_, p)| p == peer)
        };
        if let Some(rules) = self.phase_rules.as_ref() {
            // a worker opens every phase of the table itself: all of them are owed
            rules
                .allows(self.last_opened, spec.epoch, |_| true, Some(self.axes))
                .map_err(|why| self.local(format!("open of {:?}: {why}", spec.epoch)))?;
        }
        self.grants.open(spec.epoch, exchanges_with)?;
        if let Some(&(_, peer)) = spec
            .receives
            .iter()
            .chain(spec.sends.iter())
            .find(|(_, peer)| self.done_from[peer.0 as usize])
        {
            return Err(FabricError::protocol(
                peer,
                format!("{:?} exchanges with a peer that has finished", spec.epoch),
            ));
        }
        for &(id, _) in spec.receives {
            let state = self.slot(id)?.recv;
            if state != RecvState::Idle {
                return Err(self.local(format!("receive of {id:?} posted while {state:?}")));
            }
        }
        for &(id, _) in spec.sends {
            let state = self.slot(id)?.send;
            if state != SendState::Packed {
                return Err(self.local(format!("send of {id:?} opened while {state:?}")));
            }
        }
        // every check passed: commit the phase into the reused bookkeeping.
        self.phase.send_counts.iter_mut().for_each(|c| *c = 0);
        self.phase.granted.iter_mut().for_each(|g| *g = false);
        self.phase.sends.clear();
        self.phase.receives.clear();
        for &(id, from) in spec.receives {
            let slot = &mut self.slots[id.0 as usize];
            slot.recv = RecvState::Expected;
            slot.peer = Some(from);
            self.phase.receives.push(id);
        }
        for &(id, to) in spec.sends {
            self.phase.send_counts[to.0 as usize] += 1;
            self.phase.sends.push((id, to));
        }
        for peer in 0..self.workers {
            let count = spec
                .receives
                .iter()
                .filter(|(_, from)| from.0 as usize == peer)
                .count() as u32;
            if count > 0 {
                let header = Header {
                    kind: Kind::Grant,
                    session: self.session,
                    epoch: spec.epoch,
                    id: count,
                    payload_len: 0,
                };
                self.link
                    .send(self.me, WorkerId(peer as u32), header, &[])?;
            }
        }
        self.phase.epoch = spec.epoch;
        self.phase.open = true;
        self.last_opened = Some(spec.epoch);
        Ok(())
    }

    /// take every frame the link holds for this worker. runs inside `progress` and stands
    /// alone while the worker waits between phases, so grants from faster peers are tabled.
    pub fn service(&mut self) -> Result<(), FabricError> {
        self.release_held_results()?;
        // a stream link assembles one frame per peer per drive: the link is driven again after
        // every round that took a frame, up to `SERVICE_ROUNDS` rounds, so the frames a peer
        // sent together are taken in one call and the caller's deadline check stays in reach
        for _ in 0..SERVICE_ROUNDS {
            if let Err(closed) = self.tolerating_done(|link| link.drive(self.me)) {
                return Err(match closed {
                    FabricError::Disconnected { .. } => self.reason_stated_beside(closed),
                    other => other,
                });
            }
            if self.blocks.staged.is_some() {
                return Ok(());
            }
            let mut taken = false;
            loop {
                let mut inbox = std::mem::take(&mut self.inbox);
                let polled = self.link.poll(self.me, &mut inbox);
                let awaited = self.collective.result.is_none();
                let result = match polled {
                    Ok(Some((from, header))) => self.handle(from, header, &inbox).map(|()| true),
                    Ok(None) => Ok(false),
                    Err(e) => Err(e),
                };
                self.inbox = inbox;
                match result {
                    Ok(true) => {
                        taken = true;
                        self.stats.transitions += 1;
                        if self.blocks.staged.is_some() {
                            return Ok(());
                        }
                        // the frame that completes the pending collective ends the call: the
                        // caller takes the result, and whatever its sender sent or did after it,
                        // an abort or a close of the stream, is met by the next call
                        if awaited && self.collective.result.is_some() {
                            return Ok(());
                        }
                    }
                    Ok(false) => break,
                    Err(FabricError::Disconnected { peer, .. }) if self.done_from[peer.0 as usize] => {
                        self.link.detach(peer);
                    }
                    Err(e) => return Err(e),
                }
            }
            if !taken {
                return Ok(());
            }
        }
        Ok(())
    }

    /// the error a session ends on when a peer's stream has closed: the reason another peer
    /// stated before leaving, where the link holds one whole, and the closed stream otherwise.
    /// a worker that ends on a peer's word closes its own streams without one, so the worker
    /// that failed is the one whose reason every other worker reports
    fn reason_stated_beside(&mut self, closed: FabricError) -> FabricError {
        for _ in 0..SERVICE_ROUNDS {
            let mut taken = false;
            loop {
                let mut inbox = std::mem::take(&mut self.inbox);
                let handled = match self.link.poll(self.me, &mut inbox) {
                    Ok(Some((from, header))) => Some(self.handle(from, header, &inbox)),
                    _ => None,
                };
                self.inbox = inbox;
                match handled {
                    Some(Err(stated @ FabricError::PeerAborted { .. })) => return stated,
                    Some(_) => taken = true,
                    None => break,
                }
            }
            if !taken {
                break;
            }
            let _ = self.link.drive(self.me);
        }
        closed
    }

    /// run a link operation; a disconnect from a peer that has already sent Done is the
    /// peer leaving the session, so its slot is detached and the operation counts as done.
    fn tolerating_done(
        &self,
        op: impl Fn(&L) -> Result<(), FabricError>,
    ) -> Result<(), FabricError> {
        match op(&self.link) {
            Err(FabricError::Disconnected { peer, .. }) if self.done_from[peer.0 as usize] => {
                self.link.detach(peer);
                Ok(())
            }
            other => other,
        }
    }

    /// the progress made so far: bytes the link moved plus frames taken and posted.
    /// pending work leaves it unchanged; only a moved byte or a state change raises it.
    fn advance_mark(&self) -> u64 {
        self.link.bytes_moved().wrapping_add(self.stats.transitions)
    }

    /// end one waiting pass that began at `mark`: pause when the pass advanced nothing,
    /// so an idle wait yields the core and a productive one runs its next pass at once.
    /// every waiting loop checks its deadline on each pass, advancing or idle.
    fn pause_if_idle(&mut self, mark: u64) {
        if self.advance_mark() == mark {
            self.stats.idle_pauses += 1;
            match self.trace.as_mut() {
                Some(trace) => {
                    let clock = Instant::now();
                    std::thread::sleep(POLL_PAUSE);
                    trace.slept(clock.elapsed());
                }
                None => std::thread::sleep(POLL_PAUSE),
            }
        } else {
            self.stats.advancing_passes += 1;
        }
    }

    /// service the link for `duration`: what a worker does while it waits for a collective
    /// result, so a faster peer's grant is tabled rather than left on the wire.
    pub fn service_for(&mut self, duration: Duration) -> Result<(), FabricError> {
        let start = Instant::now();
        while start.elapsed() < duration {
            let mark = self.advance_mark();
            self.service()?;
            self.pause_if_idle(mark);
        }
        self.service()
    }

    fn handle(
        &mut self,
        from: WorkerId,
        header: Header,
        payload: &[u8],
    ) -> Result<(), FabricError> {
        if header.session != self.session {
            return Err(FabricError::protocol(
                from,
                format!("frame from session {:?}", header.session),
            ));
        }
        if payload.len() != header.payload_len as usize {
            return Err(FabricError::protocol(
                from,
                format!(
                    "payload of {} bytes under a header stating {}",
                    payload.len(),
                    header.payload_len
                ),
            ));
        }
        match header.kind {
            Kind::Grant => {
                let axis = header.epoch.axis as usize;
                let counts = self.counts_at(header.epoch).ok_or_else(|| {
                    FabricError::protocol(from, format!("grant for {:?}, a phase or exchange kind outside the table", header.epoch))
                })?;
                let expected = counts
                    .get(from.0 as usize)
                    .and_then(|p| p.get(axis))
                    .copied()
                    .unwrap_or(0);
                if expected == 0 {
                    return Err(FabricError::protocol(
                        from,
                        format!(
                            "grant for {:?}, a phase in which this worker sends it nothing",
                            header.epoch
                        ),
                    ));
                }
                if header.id != expected {
                    return Err(FabricError::protocol(
                        from,
                        format!(
                            "grant for {:?} expects {} transfers; this worker sends {expected}",
                            header.epoch, header.id
                        ),
                    ));
                }
                if let Some(rules) = self.phase_rules.as_ref() {
                    let reached = self.grants.reached(from);
                    rules
                        .allows(reached, header.epoch, |b| self.owed_by(from, b), None)
                        .map_err(|why| FabricError::protocol(from, format!("grant for {:?}: {why}", header.epoch)))?;
                }
                self.grants.table(from, header.epoch, header.id)
            }
            Kind::Halo => {
                if !self.phase.open {
                    return Err(FabricError::protocol(
                        from,
                        format!(
                            "halo {} for {:?} with no phase open",
                            header.id, header.epoch
                        ),
                    ));
                }
                if header.epoch != self.phase.epoch {
                    return Err(FabricError::protocol(
                        from,
                        format!(
                            "halo {} for {:?} while {:?} is open",
                            header.id, header.epoch, self.phase.epoch
                        ),
                    ));
                }
                let id = TransferId(header.id);
                let Some(slot) = self.slots.get(id.0 as usize) else {
                    return Err(FabricError::protocol(
                        from,
                        format!("halo for unknown transfer {id:?}"),
                    ));
                };
                if slot.recv != RecvState::Expected {
                    return Err(FabricError::protocol(
                        from,
                        format!("halo for {id:?} while its receive is {:?}", slot.recv),
                    ));
                }
                if slot.peer != Some(from) {
                    return Err(FabricError::protocol(
                        from,
                        format!("halo for {id:?} expected from {:?}", slot.peer),
                    ));
                }
                if header.payload_len as usize != slot.buf.encoded_len() {
                    return Err(FabricError::protocol(
                        from,
                        format!(
                            "halo for {id:?} carries {} bytes for {} {} values",
                            header.payload_len,
                            slot.buf.len(),
                            slot.buf.element().name()
                        ),
                    ));
                }
                let slot = &mut self.slots[id.0 as usize];
                slot.buf.decode(payload);
                slot.recv = RecvState::Received;
                self.stats.halo_frames_received += 1;
                Ok(())
            }
            Kind::Contribute => {
                if !self.is_coordinator() {
                    return Err(FabricError::protocol(from, "Contribute sent to a worker"));
                }
                let Some((kind, words)) = decode_op(payload) else {
                    return Err(FabricError::protocol(from, "malformed Contribute payload"));
                };
                self.table_contribution(from, header.id, kind, words)
            }
            Kind::Result => {
                if self.is_coordinator() {
                    return Err(FabricError::protocol(
                        from,
                        "Result sent to the coordinator",
                    ));
                }
                if from != WorkerId(0) {
                    return Err(FabricError::protocol(from, "Result from a worker"));
                }
                let Some((kind, words)) = decode_op(payload).or_else(|| {
                    // an assembled result is the dense vector, any length but at least one word
                    let kind = OpKind::from_byte(*payload.first()?)?;
                    (kind == OpKind::Assemble && payload.len() > 1 && (payload.len() - 1) % 8 == 0)
                        .then(|| {
                            let words = payload[1..]
                                .chunks_exact(8)
                                .map(|c| u64::from_le_bytes(c.try_into().expect("eight bytes")))
                                .collect();
                            (kind, words)
                        })
                }) else {
                    return Err(FabricError::protocol(from, "malformed Result payload"));
                };
                if let Some(trace) = self.trace.as_mut() {
                    trace.event("recv", u64::from(header.id), 0, 0);
                }
                match self.collective.pending {
                    Some((op, k)) if op == header.id && k == kind => {
                        self.collective.result = Some(words);
                        Ok(())
                    }
                    other => Err(FabricError::protocol(
                        from,
                        format!(
                            "Result for op {} ({kind:?}) while waiting on {other:?}",
                            header.id
                        ),
                    )),
                }
            }
            Kind::Block => {
                if !self.is_coordinator() {
                    return Err(FabricError::protocol(from, "Block sent to a worker"));
                }
                if self.blocks.staged.is_some() {
                    return Err(FabricError::protocol(from, "Block while one is staged"));
                }
                let len = header.payload_len;
                if len > self.blocks.granted[from.0 as usize] {
                    return Err(FabricError::protocol(
                        from,
                        format!(
                            "block of {len} bytes exceeds its credit of {}",
                            self.blocks.granted[from.0 as usize]
                        ),
                    ));
                }
                self.blocks.granted[from.0 as usize] -= len;
                self.blocks.staged_payload.clear();
                self.blocks.staged_payload.extend_from_slice(payload);
                self.blocks.staged = Some((from, header.id));
                Ok(())
            }
            Kind::Credit => {
                if self.is_coordinator() || from != WorkerId(0) {
                    return Err(FabricError::protocol(from, "Credit from a worker"));
                }
                if header.id > self.blocks.outstanding {
                    return Err(FabricError::protocol(
                        from,
                        format!(
                            "credit of {} returned against {} outstanding",
                            header.id, self.blocks.outstanding
                        ),
                    ));
                }
                self.blocks.outstanding -= header.id;
                Ok(())
            }
            Kind::Abort => Err(FabricError::PeerAborted {
                peer: from,
                reason: AbortReason::Protocol,
                detail: String::from_utf8_lossy(payload).into_owned(),
            }),
            Kind::Done => {
                if self.done_from[from.0 as usize] {
                    return Err(FabricError::protocol(from, "duplicate Done"));
                }
                // a peer may finish while this worker still has a phase open, as long as
                // nothing in that phase depends on it.
                if self.phase.open {
                    let owed = self.phase.receives.iter().any(|id| {
                        let s = &self.slots[id.0 as usize];
                        s.recv == RecvState::Expected && s.peer == Some(from)
                    }) || self.phase.sends.iter().any(|(id, to)| {
                        *to == from && self.slots[id.0 as usize].send != SendState::Sent
                    });
                    if owed {
                        return Err(FabricError::protocol(
                            from,
                            format!("Done while {:?} still exchanges with it", self.phase.epoch),
                        ));
                    }
                }
                self.done_from[from.0 as usize] = true;
                Ok(())
            }
            other => Err(FabricError::protocol(
                from,
                format!("unexpected {other:?} frame"),
            )),
        }
    }

    /// the coordinator records one worker's contribution to `op`; the operation completes
    /// once every worker has contributed, and its result goes to every peer and to the
    /// coordinator's own pending slot. a contribution beyond the next operation, a duplicate,
    /// a kind that differs from the others', or a Min value outside the finite positive
    /// range is a protocol error.
    fn table_contribution(
        &mut self,
        from: WorkerId,
        op: u32,
        kind: OpKind,
        words: Vec<u64>,
    ) -> Result<(), FabricError> {
        if let Some(trace) = self.trace.as_mut() {
            trace.event("arrive", u64::from(op), u64::from(from.0), 0);
        }
        let workers = self.workers;
        let current = self.collective.gathers[0].op;
        let slot = if op == current {
            0
        } else if op == current + 1 {
            1
        } else {
            return Err(FabricError::protocol(
                from,
                format!("contribution to op {op} while the coordinator gathers {current}"),
            ));
        };
        if kind == OpKind::Min {
            let v = f64::from_bits(words[0]);
            if !v.is_finite() || v <= 0.0 {
                return Err(FabricError::protocol(
                    from,
                    format!("Min contribution {v:e}"),
                ));
            }
        }
        if kind == OpKind::Assemble {
            let len = words[0];
            if let Some(index) = words[1..].chunks_exact(2).map(|p| p[0]).find(|&i| i >= len) {
                return Err(FabricError::protocol(
                    from,
                    format!("assembled index {index} beyond the declared length {len}"),
                ));
            }
        }
        let gather = &mut self.collective.gathers[slot];
        match gather.kind {
            None => gather.kind = Some(kind),
            Some(k) if k == kind => {}
            Some(k) => {
                return Err(FabricError::protocol(
                    from,
                    format!("op {op} contributed as {kind:?} against {k:?}"),
                ));
            }
        }
        if gather.values[from.0 as usize].is_some() {
            return Err(FabricError::protocol(
                from,
                format!("duplicate contribution to op {op}"),
            ));
        }
        gather.values[from.0 as usize] = Some(words);
        gather.count += 1;
        if slot == 0 && gather.count == workers {
            let kind = gather.kind.expect("set with the first contribution");
            let contributions: Vec<&Vec<u64>> = gather
                .values
                .iter()
                .map(|v| v.as_ref().expect("every worker contributed"))
                .collect();
            let scalars = || contributions.iter().map(|w| w[0]);
            let result: Vec<u64> = match kind {
                OpKind::Min => vec![scalars().map(f64::from_bits).fold(f64::INFINITY, f64::min).to_bits()],
                OpKind::Any => vec![u64::from(scalars().any(|v| v != 0))],
                OpKind::CheckpointOpen | OpKind::CheckpointClose => {
                    vec![u64::from(scalars().all(|v| v != 0))]
                }
                OpKind::Assemble => {
                    let len = contributions[0][0];
                    if let Some(w) = contributions.iter().position(|c| c[0] != len) {
                        return Err(FabricError::protocol(
                            WorkerId(w as u32),
                            format!("op {op} assembled over {} words against {len}", contributions[w][0]),
                        ));
                    }
                    let mut dense = vec![ABSENT; len as usize];
                    for (w, c) in contributions.iter().enumerate() {
                        for pair in c[1..].chunks_exact(2) {
                            if dense[pair[0] as usize] != ABSENT {
                                return Err(FabricError::protocol(
                                    WorkerId(w as u32),
                                    format!("op {op} index {} supplied twice", pair[0]),
                                ));
                            }
                            dense[pair[0] as usize] = pair[1];
                        }
                    }
                    dense
                }
                OpKind::Deposit => vec![scalars().fold(0, |flags, word| flags | word)],
            };
            if kind == OpKind::Deposit {
                for (held, words) in self.collective.deposits.iter_mut().zip(&contributions) {
                    held.extend_from_slice(&words[1..]);
                }
            }
            if let Some(trace) = self.trace.as_mut() {
                trace.event("result", u64::from(op), 0, 0);
            }
            let payload = encode_op(kind, &result);
            let header = Header {
                kind: Kind::Result,
                session: self.session,
                epoch: none_epoch(),
                id: op,
                payload_len: payload.len() as u32,
            };
            for peer in 1..workers {
                let peer = WorkerId(peer as u32);
                match self.collective.delay {
                    Some((held, duration)) if held == peer => {
                        self.collective.held.push((
                            peer,
                            header,
                            payload.clone(),
                            Instant::now() + duration,
                        ));
                    }
                    _ => self.link.send(self.me, peer, header, &payload)?,
                }
            }
            // one nonblocking write attempt per peer, so the results leave before this collective
            // returns: the coordinator's next fabric call may lie a whole compute phase away.
            // bytes a full socket refuses stay queued in frame order and leave at the next drive
            // or flush; a peer that already sent Done is detached as on a drive
            self.tolerating_done(|link| link.flush_writes())?;
            if let Some((pending, _)) = self.collective.pending {
                if pending == op {
                    self.collective.result = Some(result);
                }
            }
            self.collective.gathers.swap(0, 1);
            self.collective.gathers[1].reset(op + 2);
        }
        Ok(())
    }

    fn release_held_results(&mut self) -> Result<(), FabricError> {
        if self.collective.held.is_empty() {
            return Ok(());
        }
        let now = Instant::now();
        let mut i = 0;
        while i < self.collective.held.len() {
            if self.collective.held[i].3 <= now {
                let (peer, header, payload, _) = self.collective.held.remove(i);
                self.link.send(self.me, peer, header, &payload)?;
            } else {
                i += 1;
            }
        }
        Ok(())
    }

    /// issue the next collective operation with this worker's contribution. the result
    /// arrives through `collective_progress`.
    pub fn begin_collective(&mut self, kind: OpKind, value: u64) -> Result<u32, FabricError> {
        if kind == OpKind::Assemble {
            return Err(self.local("an assembled collective begins through begin_assemble"));
        }
        if kind == OpKind::Deposit {
            return Err(self.local("a deposit begins through begin_deposit"));
        }
        if kind == OpKind::Min {
            let v = f64::from_bits(value);
            if !v.is_finite() || v <= 0.0 {
                return Err(self.local(format!("Min contribution {v:e}")));
            }
        }
        self.begin_words(kind, vec![value])
    }

    /// issue an assembled collective over `len` words with this worker's (index, bits) entries.
    /// the result, `len` words with `ABSENT` at every index no worker supplied, arrives through
    /// `collective_vec_progress`.
    pub fn begin_assemble(&mut self, len: u64, entries: &[(u64, u64)]) -> Result<u32, FabricError> {
        if let Some(&(index, _)) = entries.iter().find(|(i, _)| *i >= len) {
            return Err(self.local(format!("assembled index {index} beyond the length {len}")));
        }
        let mut words = Vec::with_capacity(1 + 2 * entries.len());
        words.push(len);
        for &(index, bits) in entries {
            words.push(index);
            words.push(bits);
        }
        self.begin_words(OpKind::Assemble, words)
    }

    fn begin_words(&mut self, kind: OpKind, words: Vec<u64>) -> Result<u32, FabricError> {
        if let Some((op, k)) = self.collective.pending {
            return Err(self.local(format!(
                "collective {kind:?} begun while op {op} ({k:?}) is pending"
            )));
        }
        let op = self.collective.next_op;
        self.collective.next_op += 1;
        self.collective.pending = Some((op, kind));
        self.collective.result = None;
        if let Some(trace) = self.trace.as_mut() {
            trace.begin_collective(op, kind as u8);
        }
        if self.is_coordinator() {
            self.table_contribution(self.me, op, kind, words)?;
        } else {
            let payload = encode_op(kind, &words);
            let header = Header {
                kind: Kind::Contribute,
                session: self.session,
                epoch: none_epoch(),
                id: op,
                payload_len: payload.len() as u32,
            };
            self.link.send(self.me, WorkerId(0), header, &payload)?;
        }
        Ok(op)
    }

    /// service the link; the result bits once the pending operation has completed.
    pub fn collective_progress(&mut self) -> Result<Option<u64>, FabricError> {
        Ok(self.collective_vec_progress()?.map(|words| words[0]))
    }

    /// service the link; the result words once the pending operation has completed.
    pub fn collective_vec_progress(&mut self) -> Result<Option<Vec<u64>>, FabricError> {
        if self.collective.pending.is_none() {
            return Err(self.local("collective progress with no operation pending"));
        }
        self.service()?;
        if let Some(result) = self.collective.result.take() {
            if let (Some(trace), Some((op, _))) = (self.trace.as_mut(), self.collective.pending) {
                trace.end_collective(op);
            }
            self.collective.pending = None;
            return Ok(Some(result));
        }
        Ok(None)
    }

    /// issue a deposit: `flags` enters the bitwise or every worker receives, and `words` stay with
    /// the coordinator. the result arrives through `collective_progress`
    pub fn begin_deposit(&mut self, flags: u64, words: &[u64]) -> Result<u32, FabricError> {
        let mut contribution = Vec::with_capacity(1 + words.len());
        contribution.push(flags);
        contribution.extend_from_slice(words);
        self.begin_words(OpKind::Deposit, contribution)
    }

    /// the top flag of a deposit, set by a worker with words still to send
    const DEPOSIT_CONTINUES: u64 = 1 << 63;

    /// a complete deposit of `words` in frames of the session's agreed bound: one operation
    /// carrying `flags` and as many words as a frame holds, then further operations while any
    /// worker has words left, every worker issuing the same number. returns the bitwise or of
    /// every worker's flags and the count of operations issued. `flags` leaves the top bit clear
    pub fn deposit(&mut self, flags: u64, words: &[u64], deadline: Duration) -> Result<(u64, u32), FabricError> {
        if flags & Self::DEPOSIT_CONTINUES != 0 {
            return Err(self.local("a deposit's flags hold the bit that marks further words"));
        }
        let limit = self.agreed_max_payload(deadline)?;
        // a contribution frame holds the kind byte, the flag word and the words
        let per_frame = limit.saturating_sub(9) / 8;
        if per_frame == 0 && !words.is_empty() {
            return Err(self.local(format!("the frame bound {limit} carries no deposited word")));
        }
        let (mut sent, mut rounds, mut agreed, mut flags) = (0, 0, 0, flags);
        loop {
            let chunk = &words[sent..(sent + per_frame).min(words.len())];
            sent += chunk.len();
            let more = if sent < words.len() { Self::DEPOSIT_CONTINUES } else { 0 };
            let op = self.begin_deposit(flags | more, chunk)?;
            let start = Instant::now();
            let result = loop {
                let mark = self.advance_mark();
                if let Some(result) = self.collective_progress()? {
                    break result;
                }
                if start.elapsed() > deadline {
                    return Err(FabricError::Deadline { phase: Deadline::Transfer, peer: None, epoch: None, pending: 1 + usize::from(op == 0) });
                }
                self.pause_if_idle(mark);
            };
            rounds += 1;
            agreed |= result & !Self::DEPOSIT_CONTINUES;
            flags = 0;
            if result & Self::DEPOSIT_CONTINUES == 0 {
                return Ok((agreed, rounds));
            }
        }
    }

    /// the words every worker has deposited since the last call, by worker: the coordinator's
    /// alone holds any
    pub fn take_deposits(&mut self) -> Vec<Vec<u64>> {
        let workers = self.workers;
        std::mem::replace(&mut self.collective.deposits, vec![Vec::new(); workers])
    }

    /// the frame bound every worker of the session honors: the smallest link bound over the
    /// workers, agreed by one collective at the first call and held from then on. every worker
    /// reaches its first call at the same point of the collective sequence.
    pub fn agreed_max_payload(&mut self, deadline: Duration) -> Result<usize, FabricError> {
        if let Some(limit) = self.agreed_payload {
            return Ok(limit);
        }
        // exact in f64 below 2^53, the bound of every frame length a header can state
        let local = self.link.max_payload().min(1 << 52) as f64;
        let limit = f64::from_bits(self.collective(OpKind::Min, local.to_bits(), deadline)?) as usize;
        self.agreed_payload = Some(limit);
        Ok(limit)
    }

    /// an assembled collective over `len` words in the windows the session's agreed frame bound
    /// carries, one assembled collective per window: the dense result of every window in order.
    /// a bound that carries no word is refused before any window moves.
    pub fn assemble_windowed(
        &mut self,
        len: u64,
        entries: &[(u64, u64)],
        deadline: Duration,
    ) -> Result<Vec<u64>, FabricError> {
        let limit = self.agreed_max_payload(deadline)?;
        let windows = assemble_windows(len, limit).map_err(|detail| self.local(detail))?;
        let mut sorted = entries.to_vec();
        sorted.sort_unstable_by_key(|e| e.0);
        if let Some(&(index, _)) = sorted.last().filter(|e| e.0 >= len) {
            return Err(self.local(format!("assembled index {index} beyond the length {len}")));
        }
        let mut dense = Vec::with_capacity(len as usize);
        for window in &windows {
            dense.extend(self.assemble(window.end - window.start, &window_entries(&sorted, window), deadline)?);
        }
        Ok(dense)
    }

    /// a complete assembled collective: contribute `entries` over `len` words, then service
    /// until the dense result arrives or `deadline` passes
    pub fn assemble(
        &mut self,
        len: u64,
        entries: &[(u64, u64)],
        deadline: Duration,
    ) -> Result<Vec<u64>, FabricError> {
        let op = self.begin_assemble(len, entries)?;
        let start = Instant::now();
        loop {
            let mark = self.advance_mark();
            if let Some(result) = self.collective_vec_progress()? {
                return Ok(result);
            }
            if start.elapsed() > deadline {
                return Err(FabricError::Deadline {
                    phase: Deadline::Transfer,
                    peer: None,
                    epoch: None,
                    pending: 1 + usize::from(op == 0),
                });
            }
            self.pause_if_idle(mark);
        }
    }

    /// a complete collective: contribute, then service until the result arrives or
    /// `deadline` passes. the result is the coordinator's bits, consumed as sent.
    pub fn collective(
        &mut self,
        kind: OpKind,
        value: u64,
        deadline: Duration,
    ) -> Result<u64, FabricError> {
        let op = self.begin_collective(kind, value)?;
        let start = Instant::now();
        loop {
            let mark = self.advance_mark();
            if let Some(result) = self.collective_progress()? {
                return Ok(result);
            }
            if start.elapsed() > deadline {
                return Err(FabricError::Deadline {
                    phase: Deadline::Transfer,
                    peer: None,
                    epoch: None,
                    pending: 1 + usize::from(op == 0),
                });
            }
            self.pause_if_idle(mark);
        }
    }

    /// send one checkpoint block to the coordinator, waiting for credit up to `deadline`.
    /// the coordinator writes its own blocks directly and never calls this.
    pub fn send_block(&mut self, payload: &[u8], deadline: Duration) -> Result<(), FabricError> {
        if self.is_coordinator() {
            return Err(self.local("send_block on the coordinator"));
        }
        let len = payload.len() as u32;
        if len > self.blocks.credit {
            return Err(self.local(format!(
                "block of {len} bytes exceeds the credit of {}",
                self.blocks.credit
            )));
        }
        // both the byte credit and the link's payload slot must be free: two blocks can fit
        // the credit while the first still occupies the outbox
        let start = Instant::now();
        while self.blocks.outstanding + len > self.blocks.credit || !self.link.ready(WorkerId(0)) {
            let mark = self.advance_mark();
            self.service()?;
            if start.elapsed() > deadline {
                return Err(FabricError::Deadline {
                    phase: Deadline::Checkpoint,
                    peer: Some(WorkerId(0)),
                    epoch: None,
                    pending: 1,
                });
            }
            self.pause_if_idle(mark);
        }
        let header = Header {
            kind: Kind::Block,
            session: self.session,
            epoch: none_epoch(),
            id: self.blocks.next_seq,
            payload_len: len,
        };
        self.blocks.next_seq += 1;
        self.blocks.outstanding += len;
        self.link.send(self.me, WorkerId(0), header, payload)?;
        self.link.drive(self.me)
    }

    /// the coordinator's staged block, if one arrived: the sender, its sequence number, and
    /// the payload. the block stays staged, and no further frame is taken, until
    /// `release_block` returns the credit.
    pub fn staged_block(&self) -> Option<(WorkerId, u32, &[u8])> {
        self.blocks
            .staged
            .map(|(from, seq)| (from, seq, self.blocks.staged_payload.as_slice()))
    }

    /// the coordinator has written the staged block: return its credit to the sender.
    pub fn release_block(&mut self) -> Result<(), FabricError> {
        let Some((from, _)) = self.blocks.staged.take() else {
            return Err(self.local("release with no block staged"));
        };
        let len = self.blocks.staged_payload.len() as u32;
        self.blocks.granted[from.0 as usize] += len;
        let header = Header {
            kind: Kind::Credit,
            session: self.session,
            epoch: none_epoch(),
            id: len,
            payload_len: 0,
        };
        self.link.send(self.me, from, header, &[])
    }

    /// the coordinator's count of contributions received for the current operation, for a
    /// coordinator that contributes last.
    pub fn contributions_to_current(&self) -> usize {
        self.collective.gathers[0].count
    }

    /// whether every contribution received so far for the current operation is nonzero:
    /// the workers' verdict, read by a coordinator before it acts and votes last.
    pub fn current_contributions_all_nonzero(&self) -> bool {
        self.collective.gathers[0]
            .values
            .iter()
            .flatten()
            .all(|words| words[0] != 0)
    }

    /// wait until every worker's block traffic and this worker's own sends have drained,
    /// up to `deadline`: the coordinator calls this before verifying the coverage ledger.
    pub fn drain_blocks(&mut self, deadline: Duration) -> Result<(), FabricError> {
        let start = Instant::now();
        while self.blocks.outstanding > 0 || self.link.outbound_pending() {
            let mark = self.advance_mark();
            self.service()?;
            if start.elapsed() > deadline {
                return Err(FabricError::Deadline {
                    phase: Deadline::Checkpoint,
                    peer: None,
                    epoch: None,
                    pending: self.blocks.outstanding as usize,
                });
            }
            self.pause_if_idle(mark);
        }
        Ok(())
    }

    /// service the link and push the open phase forward: sends leave once their peer's
    /// grant is in hand and the link can take the frame. `Done` when every send has left
    /// and every receive has landed.
    pub fn progress(&mut self) -> Result<Progress, FabricError> {
        self.stats.passes += 1;
        self.service()?;
        if !self.phase.open {
            return Err(self.local("progress with no phase open"));
        }
        let epoch = self.phase.epoch;
        let mut all_sent = true;
        // the peer whose stream last refused bytes in this pass
        let mut refused: Option<usize> = None;
        for k in 0..self.phase.sends.len() {
            let (id, to) = self.phase.sends[k];
            let p = to.0 as usize;
            if self.slots[id.0 as usize].send == SendState::Sent {
                continue;
            }
            if !self.phase.granted[p] {
                match self.grants.consume(to, epoch) {
                    Some(count) => {
                        if count != self.phase.send_counts[p] {
                            let sends = self.phase.send_counts[p];
                            return Err(FabricError::protocol(
                                to,
                                format!(
                                    "grant carries {count} transfers; this phase sends it {sends}"
                                ),
                            ));
                        }
                        self.phase.granted[p] = true;
                    }
                    None => {
                        self.stats.grant_waits += 1;
                        all_sent = false;
                        continue;
                    }
                }
            }
            // a link holds the payload frames its buffer has room for: when this one has none,
            // the frames ahead of it are written out first, so every send of the phase leaves in
            // the pass its stream accepts it
            let bytes = self.slots[id.0 as usize].buf.encoded_len();
            if !self.link.ready_for(to, bytes) && refused != Some(p) {
                self.tolerating_done(|link| link.flush_writes())?;
            }
            if !self.link.ready_for(to, bytes) {
                refused = Some(p);
                self.stats.link_waits += 1;
                all_sent = false;
                continue;
            }
            let slot = &mut self.slots[id.0 as usize];
            slot.buf.encode(&mut self.scratch);
            let header = Header {
                kind: Kind::Halo,
                session: self.session,
                epoch,
                id: id.0,
                payload_len: self.scratch.len() as u32,
            };
            self.link.send(self.me, to, header, &self.scratch)?;
            slot.send = SendState::Sent;
            self.stats.transitions += 1;
            self.stats.halo_frames_sent += 1;
            self.stats.halo_payload_bytes_sent += header.payload_len as u64;
        }
        let all_received = self.phase.receives.iter().all(|id| {
            matches!(
                self.slots[id.0 as usize].recv,
                RecvState::Received | RecvState::Unpacked
            )
        });
        self.tolerating_done(|link| link.drive(self.me))?;
        Ok(if all_sent && all_received {
            Progress::Done
        } else {
            Progress::Pending
        })
    }

    /// progress until the open phase is done or `deadline` passes.
    pub fn wait(&mut self, deadline: Duration) -> Result<(), FabricError> {
        let start = Instant::now();
        if let Some(trace) = self.trace.as_mut() {
            trace.event("xbegin", 0, 0, 0);
        }
        loop {
            let mark = self.advance_mark();
            if self.progress()? == Progress::Done {
                if let Some(trace) = self.trace.as_mut() {
                    trace.event("xend", 0, 0, 0);
                }
                return Ok(());
            }
            if start.elapsed() > deadline {
                let pending = self
                    .phase
                    .sends
                    .iter()
                    .filter(|(id, _)| self.slots[id.0 as usize].send != SendState::Sent)
                    .count()
                    + self
                        .phase
                        .receives
                        .iter()
                        .filter(|id| self.slots[id.0 as usize].recv == RecvState::Expected)
                        .count();
                return Err(FabricError::Deadline {
                    phase: Deadline::Transfer,
                    peer: None,
                    epoch: Some(self.phase.epoch),
                    pending,
                });
            }
            self.pause_if_idle(mark);
        }
    }

    /// a received payload, for the caller to scatter, as values of the element the transfer
    /// carries.
    pub fn payload_as<S: HaloValue>(&self, id: TransferId) -> Result<&[S], FabricError> {
        let slot = self.slot(id)?;
        if slot.recv != RecvState::Received {
            return Err(self.local(format!("payload of {id:?} read while {:?}", slot.recv)));
        }
        S::slice(&slot.buf).ok_or_else(|| self.local(format!("payload of {id:?} read as {} values; it carries {}", S::ELEMENT.name(), slot.buf.element().name())))
    }

    pub fn mark_unpacked(&mut self, id: TransferId) -> Result<(), FabricError> {
        let state = self.slot(id)?.recv;
        if state != RecvState::Received {
            return Err(self.local(format!("unpack of {id:?} while {state:?}")));
        }
        self.slots[id.0 as usize].recv = RecvState::Unpacked;
        Ok(())
    }

    /// close the open phase: every send has left and every receive has been unpacked; every
    /// buffer returns to idle.
    pub fn close(&mut self) -> Result<(), FabricError> {
        if !self.phase.open {
            return Err(self.local("close with no phase open"));
        }
        for &(id, _) in &self.phase.sends {
            let s = self.slots[id.0 as usize].send;
            if s != SendState::Sent {
                return Err(self.local(format!("close with send {id:?} {s:?}")));
            }
        }
        for &id in &self.phase.receives {
            let r = self.slots[id.0 as usize].recv;
            if r != RecvState::Unpacked {
                return Err(self.local(format!("close with receive {id:?} {r:?}")));
            }
        }
        for &(id, _) in &self.phase.sends {
            self.slots[id.0 as usize].send = SendState::Idle;
        }
        for &id in &self.phase.receives {
            let slot = &mut self.slots[id.0 as usize];
            slot.recv = RecvState::Idle;
            slot.peer = None;
        }
        self.phase.sends.clear();
        self.phase.receives.clear();
        self.phase.open = false;
        Ok(())
    }

    /// the epoch of the open phase
    pub fn phase_epoch(&self) -> Option<Epoch> {
        self.phase.open.then_some(self.phase.epoch)
    }

    pub fn is_open(&self) -> bool {
        self.phase.open
    }

    /// tell every peer this worker is terminating. best effort: a peer already gone is not
    /// an error here, since the session is ending either way.
    pub fn abort(&mut self, detail: &str) {
        // the link carries payloads up to its bound: a longer reason travels as its leading
        // part, cut at a character boundary
        let mut fits = detail.len().min(self.link.max_payload());
        while !detail.is_char_boundary(fits) {
            fits -= 1;
        }
        let detail = &detail[..fits];
        let header = Header {
            kind: Kind::Abort,
            session: self.session,
            epoch: none_epoch(),
            id: 0,
            payload_len: detail.len() as u32,
        };
        for peer in 0..self.workers {
            let peer = WorkerId(peer as u32);
            if peer != self.me {
                let _ = self.link.send(self.me, peer, header, detail.as_bytes());
            }
        }
        // writes alone: the failure that ends the session may be this worker's inbound stream,
        // which a full drive reports again on every pass
        let start = Instant::now();
        while start.elapsed() < Duration::from_millis(200) {
            if self.link.flush_writes().is_err() || !self.link.outbound_pending() {
                break;
            }
            std::thread::sleep(POLL_PAUSE);
        }
    }

    /// the local end-of-session invariants: no phase open and no grant left tabled.
    pub fn shutdown(&self) -> Result<(), FabricError> {
        if self.phase.open {
            return Err(self.local("shutdown with a phase open"));
        }
        self.grants.assert_drained()
    }

    /// start leaving the session: the local invariants of `shutdown` hold and every peer is
    /// told Done. a socket may close only after both sides have said Done and this worker's
    /// own frames have all left, so a peer that is still driving the link never reads an
    /// unexpected end of file.
    pub fn begin_finish(&mut self) -> Result<(), FabricError> {
        self.shutdown()?;
        if self.collective.pending.is_some() {
            return Err(self.local("finish with a collective pending"));
        }
        if self.finishing {
            return Err(self.local("finish begun twice"));
        }
        self.finishing = true;
        let header = Header {
            kind: Kind::Done,
            session: self.session,
            epoch: none_epoch(),
            id: 0,
            payload_len: 0,
        };
        for peer in 0..self.workers {
            let peer = WorkerId(peer as u32);
            if peer != self.me {
                self.link.send(self.me, peer, header, &[])?;
            }
        }
        Ok(())
    }

    /// service the link; `Done` once every peer has said Done and nothing this worker sent
    /// is still queued or partially written.
    pub fn finish_progress(&mut self) -> Result<Progress, FabricError> {
        if !self.finishing {
            return Err(self.local("finish progress before begin_finish"));
        }
        self.service()?;
        let all_in = (0..self.workers).all(|p| p == self.me.0 as usize || self.done_from[p]);
        Ok(if all_in && !self.link.outbound_pending() {
            Progress::Done
        } else {
            Progress::Pending
        })
    }

    /// leave the session: Done to every peer, Done from every peer, own frames drained,
    /// within `deadline`.
    pub fn finish(&mut self, deadline: Duration) -> Result<(), FabricError> {
        self.begin_finish()?;
        let start = Instant::now();
        loop {
            let mark = self.advance_mark();
            if self.finish_progress()? == Progress::Done {
                return Ok(());
            }
            if start.elapsed() > deadline {
                let pending = (0..self.workers)
                    .filter(|&p| p != self.me.0 as usize && !self.done_from[p])
                    .count()
                    + usize::from(self.link.outbound_pending());
                return Err(FabricError::Deadline {
                    phase: Deadline::Shutdown,
                    peer: None,
                    epoch: None,
                    pending,
                });
            }
            self.pause_if_idle(mark);
        }
    }
}
