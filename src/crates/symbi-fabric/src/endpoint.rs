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
// `Loopback` here, the socket mesh in `tcp`. fixed halo buffers are
// allocated at construction and hold their size for the session; the phase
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

mod agreement;
pub use agreement::{OpKind, ABSENT, MIN_ASSEMBLY_PAYLOAD, assemble_windows, window_entries};
use agreement::{encode_op, decode_op, Gather, Collective};

mod blocks;

mod collective;

mod counts;
use counts::{Blocks, POLL_PAUSE, SERVICE_ROUNDS, none_epoch};
pub use counts::{PhaseCounts, PhaseCountsBuilder, PASS_KINDS};

mod link;
pub use link::{Link, Loopback};

mod neighbors;

mod progress;

mod receive;

mod shutdown;

use crate::error::{AbortReason, Deadline, FabricError};

use crate::frame::{HEADER_LEN, Header, Kind, decode_f32s, decode_f64s, encode_f32s, encode_f64s};

use crate::ident::Element;

use crate::grant::GrantTable;

use crate::ident::{Epoch, SessionId, TransferId, WorkerId};

use std::cell::RefCell;

use std::collections::VecDeque;

use std::rc::Rc;

use std::time::{Duration, Instant};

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
    neighbors: bool,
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
            neighbors: false,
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

    /// the active value bytes across the halo buffers.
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
}
