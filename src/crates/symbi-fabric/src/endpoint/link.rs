// =============================================================================
// link.rs
//
// poll the transport for incoming messages.
//
// usage:
//   cargo check -p symbi-fabric
// =============================================================================

use super::{FabricError, HEADER_LEN, Header, Kind, Rc, RefCell, VecDeque, WorkerId};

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
