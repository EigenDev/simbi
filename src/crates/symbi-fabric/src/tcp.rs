// =============================================================================
// tcp.rs
//
// the socket mesh link: one nonblocking TCP stream per peer, driven by the
// endpoint's progress loop. every read and write may be partial; a frame is
// assembled from as many reads as the stream delivers and written in as many
// writes as the socket accepts.
//
// each peer has one outbox and one inbox, both allocated at attach and never
// resized. the outbox is a single ordered queue: frames leave in the order
// they were pushed, the frame at the front owns the socket until its last byte
// is written, and one payload-bearing frame at a time may be queued. the inbox
// holds one frame of at most `max_payload` bytes; a header stating more is a
// protocol error raised before any payload byte is read. end of file and
// resets are a disconnect reported with the peer's id.
//
// the outbox and inbox are generic over the stream so their sequencing is
// tested against deterministic short writers and readers.
//
// usage:
//  let link = TcpLink::new(me, workers, max_payload);
//  link.attach(peer, stream)?;
//  // then hand the link to Fabric::new
// =============================================================================

mod receive;
pub use receive::{ReadOutcome, Inbox, ReadError};

mod send;
pub use send::{Outbox, PushError};

use crate::endpoint::Link;

use crate::error::FabricError;

use crate::frame::{HEADER_LEN, Header};

use crate::ident::WorkerId;

use std::cell::RefCell;

use std::collections::VecDeque;

use std::io::{self, ErrorKind, Read, Write};

use std::net::TcpStream;

/// payloads at or below this size travel as control frames in the small slots.
pub const CONTROL_PAYLOAD: usize = 64;

/// control frames held per peer before a push is refused; the protocol issues
/// at most one grant per axis plus Done and Abort between drains.
pub const CONTROL_QUEUE: usize = 16;

/// counters a gate reads to confirm the stream was split where it claims.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LinkStats {
    /// drive passes that left a frame partially written
    pub partial_writes: u64,
    /// drive passes that left a frame partially read
    pub partial_reads: u64,
    /// bytes every peer's stream has accepted and delivered, detached peers included
    pub bytes_moved: u64,
}

struct Peer {
    stream: TcpStream,
    inbox: Inbox,
    outbox: Outbox,
}

pub struct TcpLink {
    me: WorkerId,
    max_payload: usize,
    peers: RefCell<Vec<Option<Peer>>>,
    next_poll: RefCell<usize>,
    stats: RefCell<LinkStats>,
}

fn disconnected(peer: WorkerId) -> FabricError {
    FabricError::Disconnected { peer, epoch: None }
}

fn io_to_fabric(e: io::Error, peer: WorkerId) -> FabricError {
    match e.kind() {
        ErrorKind::BrokenPipe
        | ErrorKind::ConnectionReset
        | ErrorKind::ConnectionAborted
        | ErrorKind::WriteZero
        | ErrorKind::UnexpectedEof => disconnected(peer),
        _ => FabricError::Io(e),
    }
}

impl TcpLink {
    pub fn new(me: WorkerId, workers: usize, max_payload: usize) -> Self {
        Self {
            me,
            max_payload,
            peers: RefCell::new((0..workers).map(|_| None).collect()),
            next_poll: RefCell::new(0),
            stats: RefCell::new(LinkStats::default()),
        }
    }

    pub fn stats(&self) -> LinkStats {
        *self.stats.borrow()
    }

    pub fn me(&self) -> WorkerId {
        self.me
    }

    pub fn max_payload(&self) -> usize {
        self.max_payload
    }

    /// bind a peer's stream; the stream becomes nonblocking here and the peer's inbox and
    /// outbox are allocated once.
    pub fn attach(&self, peer: WorkerId, stream: TcpStream) -> Result<(), FabricError> {
        stream.set_nonblocking(true)?;
        stream.set_nodelay(true)?;
        let slot = &mut self.peers.borrow_mut()[peer.0 as usize];
        if slot.is_some() {
            return Err(FabricError::Rendezvous {
                detail: format!("{peer:?} attached twice"),
            });
        }
        *slot = Some(Peer {
            stream,
            inbox: Inbox::new(self.max_payload),
            outbox: Outbox::new(self.max_payload),
        });
        Ok(())
    }

    pub fn attached(&self) -> usize {
        self.peers.borrow().iter().flatten().count()
    }

    /// queue raw bytes to `to` behind whatever is queued: the test hook for a malformed
    /// stream.
    pub fn inject_raw(&self, to: WorkerId, bytes: &[u8]) {
        let mut peers = self.peers.borrow_mut();
        let peer = peers[to.0 as usize].as_mut().expect("peer attached");
        peer.outbox.push_raw(bytes);
    }

    /// the bytes held in every peer's inbox and outbox, fixed for the session.
    pub fn peer_buffer_bytes(&self) -> usize {
        self.peers
            .borrow()
            .iter()
            .flatten()
            .map(|p| p.inbox.capacity_bytes() + p.outbox.capacity_bytes())
            .sum()
    }

    fn drive_peer(
        peer_id: WorkerId,
        peer: &mut Peer,
        stats: &mut LinkStats,
    ) -> Result<(), FabricError> {
        let before = peer.outbox.written() + peer.inbox.read();
        let wrote = peer.outbox.write_to(&mut peer.stream);
        let read = peer.inbox.read_from(&mut peer.stream);
        stats.bytes_moved += peer.outbox.written() + peer.inbox.read() - before;
        match wrote {
            Ok(true) => {}
            Ok(false) => stats.partial_writes += 1,
            Err(e) => {
                // a peer that closed with our bytes unread resets the connection, and every
                // write fails from then on while the frames it sent before closing stay readable:
                // a complete frame is handed over first (its last words, an Abort among them),
                // and the disconnection reported once no complete frame is left
                let err = io_to_fabric(e, peer_id);
                if matches!(err, FabricError::Disconnected { .. }) && peer.inbox.is_complete() {
                    return Ok(());
                }
                return Err(err);
            }
        }
        match read {
            Ok(ReadOutcome::Complete) => Ok(()),
            Ok(ReadOutcome::Blocked) => {
                if peer.inbox.mid_frame() {
                    stats.partial_reads += 1;
                }
                Ok(())
            }
            Ok(ReadOutcome::Eof) => Err(disconnected(peer_id)),
            Err(ReadError::Io(e)) => Err(io_to_fabric(e, peer_id)),
            Err(ReadError::Protocol(detail)) => Err(FabricError::protocol(peer_id, detail)),
        }
    }
}

impl Link for TcpLink {
    fn max_payload(&self) -> usize {
        self.max_payload
    }

    fn send(
        &self,
        _from: WorkerId,
        to: WorkerId,
        header: Header,
        payload: &[u8],
    ) -> Result<(), FabricError> {
        let mut peers = self.peers.borrow_mut();
        let Some(peer) = peers[to.0 as usize].as_mut() else {
            return Err(FabricError::protocol(
                self.me,
                format!("send to unattached {to:?}"),
            ));
        };
        peer.outbox
            .push(header, payload)
            .map_err(|e| FabricError::protocol(self.me, format!("send to {to:?}: {e:?}")))
    }

    fn poll(
        &self,
        _me: WorkerId,
        payload: &mut Vec<u8>,
    ) -> Result<Option<(WorkerId, Header)>, FabricError> {
        let mut peers = self.peers.borrow_mut();
        let n = peers.len();
        let start = *self.next_poll.borrow();
        for k in 0..n {
            let idx = (start + k) % n;
            let Some(peer) = peers[idx].as_mut() else {
                continue;
            };
            if let Some(header) = peer.inbox.take(payload) {
                *self.next_poll.borrow_mut() = (idx + 1) % n;
                return Ok(Some((WorkerId(idx as u32), header)));
            }
        }
        Ok(None)
    }

    fn ready(&self, to: WorkerId) -> bool {
        self.peers.borrow()[to.0 as usize]
            .as_ref()
            .is_some_and(|p| !p.outbox.has_large())
    }

    fn ready_for(&self, to: WorkerId, payload_len: usize) -> bool {
        self.peers.borrow()[to.0 as usize]
            .as_ref()
            .is_some_and(|p| p.outbox.fits(payload_len))
    }

    fn drive(&self, _me: WorkerId) -> Result<(), FabricError> {
        let mut peers = self.peers.borrow_mut();
        let mut stats = self.stats.borrow_mut();
        // every peer is driven before the first failure is reported: the frames the others
        // sent, a stated reason among them, are whole in their inboxes beside a closed stream
        let mut failed = None;
        for (idx, peer) in peers.iter_mut().enumerate() {
            if let Some(peer) = peer.as_mut() {
                if let Err(e) = Self::drive_peer(WorkerId(idx as u32), peer, &mut stats) {
                    failed.get_or_insert(e);
                }
            }
        }
        failed.map_or(Ok(()), Err)
    }

    fn detach(&self, peer: WorkerId) {
        self.peers.borrow_mut()[peer.0 as usize] = None;
    }

    fn flush_writes(&self) -> Result<(), FabricError> {
        let mut peers = self.peers.borrow_mut();
        let mut stats = self.stats.borrow_mut();
        for (idx, peer) in peers.iter_mut().enumerate() {
            if let Some(peer) = peer.as_mut() {
                let before = peer.outbox.written();
                let wrote = peer.outbox.write_to(&mut peer.stream);
                stats.bytes_moved += peer.outbox.written() - before;
                match wrote {
                    Ok(true) => {}
                    Ok(false) => stats.partial_writes += 1,
                    Err(e) => return Err(io_to_fabric(e, WorkerId(idx as u32))),
                }
            }
        }
        Ok(())
    }

    fn outbound_pending(&self) -> bool {
        self.peers
            .borrow()
            .iter()
            .flatten()
            .any(|p| p.outbox.pending())
    }

    fn bytes_moved(&self) -> u64 {
        self.stats.borrow().bytes_moved
    }
}

#[cfg(test)]
mod tests;
