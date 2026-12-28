// =============================================================================
// agreement.rs
//
// describe the operation peers agree on for each collective.
//
// usage:
//   cargo check -p symbi-fabric
// =============================================================================

use super::{Duration, Header, Instant, WorkerId};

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
    /// one independent any vote per bit of a single word
    BitOr = 7,
}

/// the bits an assembled vector holds at an index no worker supplied
pub const ABSENT: u64 = u64::MAX;

impl OpKind {
    pub(super) fn from_byte(b: u8) -> Option<Self> {
        Some(match b {
            1 => OpKind::Min,
            2 => OpKind::Any,
            3 => OpKind::CheckpointOpen,
            4 => OpKind::CheckpointClose,
            5 => OpKind::Assemble,
            6 => OpKind::Deposit,
            7 => OpKind::BitOr,
            _ => return None,
        })
    }
}

const ASSEMBLY_HEADER: usize = 1 + size_of::<u64>();
const ASSEMBLY_ENTRY: usize = 2 * size_of::<u64>();

/// bytes for the kind, vector length and one (index, bits) pair.
pub const MIN_ASSEMBLY_PAYLOAD: usize = ASSEMBLY_HEADER + ASSEMBLY_ENTRY;

/// the windows of an assembled vector of `len` words that frames of `max_payload` bytes carry.
/// a worker's contribution frame holds the kind byte, the window length and one (index, word)
/// pair per word it supplies; the result frame holds the kind byte and the dense window. a
/// window of `w` words thus fits when 9 + 16 w <= max_payload. the last window holds the
/// remainder; a vector of no words has no window.
pub fn assemble_windows(len: u64, max_payload: usize) -> Result<Vec<std::ops::Range<u64>>, String> {
    let words = (max_payload.saturating_sub(ASSEMBLY_HEADER) / ASSEMBLY_ENTRY) as u64;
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

pub(super) fn encode_op(kind: OpKind, words: &[u64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(1 + 8 * words.len());
    out.push(kind as u8);
    for w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

pub(super) fn decode_op(payload: &[u8]) -> Option<(OpKind, Vec<u64>)> {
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
pub(super) struct Gather {
    pub(super) op: u32,
    pub(super) kind: Option<OpKind>,
    pub(super) values: Vec<Option<Vec<u64>>>,
    pub(super) count: usize,
}

impl Gather {
    pub(super) fn fresh(op: u32, workers: usize) -> Self {
        Self {
            op,
            kind: None,
            values: vec![None; workers],
            count: 0,
        }
    }

    pub(super) fn reset(&mut self, op: u32) {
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
pub(super) struct Collective {
    pub(super) next_op: u32,
    pub(super) pending: Option<(u32, OpKind)>,
    pub(super) result: Option<Vec<u64>>,
    pub(super) gathers: [Gather; 2],
    /// the words each worker has deposited with the coordinator since its caller last took them
    pub(super) deposits: Vec<Vec<u64>>,
    /// results the coordinator holds back for a peer: the race-gate hook
    pub(super) delay: Option<(WorkerId, Duration)>,
    pub(super) held: Vec<(WorkerId, Header, Vec<u8>, Instant)>,
}
