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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Slot {
    /// a payload frame at these bytes of the large buffer
    Large(usize, usize),
    Control(usize),
    Raw,
}

#[derive(Debug, Clone, Copy)]
struct Queued {
    slot: Slot,
    sent: usize,
}

/// the ordered outbound queue of one peer with its preallocated storage.
pub struct Outbox {
    large: Vec<u8>,
    control: Vec<Vec<u8>>,
    free_control: Vec<usize>,
    raw: Vec<u8>,
    queue: VecDeque<Queued>,
    written: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PushError {
    ControlQueueFull,
    LargeInFlight,
    PayloadTooLarge,
    HeaderMisstatesPayload,
}

impl Outbox {
    pub fn new(max_payload: usize) -> Self {
        Self {
            large: Vec::with_capacity(HEADER_LEN + max_payload),
            control: (0..CONTROL_QUEUE)
                .map(|_| Vec::with_capacity(HEADER_LEN + CONTROL_PAYLOAD))
                .collect(),
            free_control: (0..CONTROL_QUEUE).rev().collect(),
            raw: Vec::new(),
            queue: VecDeque::with_capacity(CONTROL_QUEUE + 2),
            written: 0,
        }
    }

    /// whether a payload-bearing frame is queued or in flight.
    pub fn has_large(&self) -> bool {
        self.queue.iter().any(|q| matches!(q.slot, Slot::Large(..)))
    }

    /// whether a payload frame of `payload_len` bytes can be queued now: the large buffer is
    /// free, or holds queued payload frames with room for this one behind them
    pub fn fits(&self, payload_len: usize) -> bool {
        let held = if self.has_large() { self.large.len() } else { 0 };
        held + HEADER_LEN + payload_len <= self.large.capacity()
    }

    pub fn pending(&self) -> bool {
        !self.queue.is_empty()
    }

    /// the bytes the stream has accepted from this outbox since construction.
    pub fn written(&self) -> u64 {
        self.written
    }

    /// the bytes this outbox holds, fixed at construction.
    pub fn capacity_bytes(&self) -> usize {
        self.large.capacity() + self.control.iter().map(Vec::capacity).sum::<usize>()
    }

    /// queue a frame behind everything already queued. storage is reused; nothing is
    /// allocated here.
    pub fn push(&mut self, header: Header, payload: &[u8]) -> Result<(), PushError> {
        if payload.len() != header.payload_len as usize {
            return Err(PushError::HeaderMisstatesPayload);
        }
        let mut head = [0u8; HEADER_LEN];
        header.encode(&mut head);
        let slot = if payload.len() <= CONTROL_PAYLOAD {
            let Some(i) = self.free_control.pop() else {
                return Err(PushError::ControlQueueFull);
            };
            let buf = &mut self.control[i];
            buf.clear();
            buf.extend_from_slice(&head);
            buf.extend_from_slice(payload);
            Slot::Control(i)
        } else {
            if HEADER_LEN + payload.len() > self.large.capacity() {
                return Err(PushError::PayloadTooLarge);
            }
            if !self.fits(payload.len()) {
                return Err(PushError::LargeInFlight);
            }
            // payload frames queue end to end in the large buffer while any of them is unwritten
            if !self.has_large() {
                self.large.clear();
            }
            let start = self.large.len();
            self.large.extend_from_slice(&head);
            self.large.extend_from_slice(payload);
            Slot::Large(start, self.large.len())
        };
        self.queue.push_back(Queued { slot, sent: 0 });
        Ok(())
    }

    /// queue raw bytes: the hostile-stream test hook. this is the one path that allocates.
    pub fn push_raw(&mut self, bytes: &[u8]) {
        self.raw = bytes.to_vec();
        self.queue.push_back(Queued {
            slot: Slot::Raw,
            sent: 0,
        });
    }

    fn bytes_of(&self, slot: Slot) -> &[u8] {
        match slot {
            Slot::Large(start, end) => &self.large[start..end],
            Slot::Control(i) => &self.control[i],
            Slot::Raw => &self.raw,
        }
    }

    /// the payload frames queued one after another at the front, as one run of the large
    /// buffer: the bytes still to write, and the end of the run
    fn front_run(&self) -> Option<(usize, usize)> {
        let Slot::Large(start, mut end) = self.queue.front()?.slot else {
            return None;
        };
        let from = start + self.queue.front()?.sent;
        for q in self.queue.iter().skip(1) {
            match q.slot {
                Slot::Large(next, stop) if next == end => end = stop,
                _ => break,
            }
        }
        Some((from, end))
    }

    /// take `n` written bytes off the payload frames at the front
    fn advance_run(&mut self, mut n: usize) {
        while n > 0 {
            let front = self.queue.front_mut().expect("written bytes belong to a queued frame");
            let Slot::Large(start, end) = front.slot else {
                unreachable!("a run holds payload frames");
            };
            let left = end - start - front.sent;
            if n < left {
                front.sent += n;
                return;
            }
            n -= left;
            self.queue.pop_front();
        }
    }

    /// write as much of the queue as the stream accepts, front frame first and whole.
    /// `Ok(true)` when the queue is empty afterwards.
    pub fn write_to(&mut self, stream: &mut impl Write) -> io::Result<bool> {
        while let Some(front) = self.queue.front().copied() {
            // payload frames queued one after another leave in one write, in their order
            if let Some((from, end)) = self.front_run() {
                if from < end {
                    match stream.write(&self.large[from..end]) {
                        Ok(0) => return Err(io::Error::from(ErrorKind::WriteZero)),
                        Ok(n) => {
                            self.written += n as u64;
                            self.advance_run(n);
                        }
                        Err(e) if e.kind() == ErrorKind::WouldBlock => return Ok(false),
                        Err(e) if e.kind() == ErrorKind::Interrupted => {}
                        Err(e) => return Err(e),
                    }
                } else {
                    self.queue.pop_front();
                }
                continue;
            }
            let mut sent = front.sent;
            loop {
                let bytes = self.bytes_of(front.slot);
                if sent == bytes.len() {
                    break;
                }
                match stream.write(&bytes[sent..]) {
                    Ok(0) => return Err(io::Error::from(ErrorKind::WriteZero)),
                    Ok(n) => {
                        sent += n;
                        self.written += n as u64;
                    }
                    Err(e) if e.kind() == ErrorKind::WouldBlock => {
                        self.queue.front_mut().expect("front exists").sent = sent;
                        return Ok(false);
                    }
                    Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                    Err(e) => return Err(e),
                }
            }
            self.queue.pop_front();
            if let Slot::Control(i) = front.slot {
                self.free_control.push(i);
            }
        }
        Ok(true)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReadOutcome {
    /// no complete frame yet; the stream has nothing more right now
    Blocked,
    /// a frame is complete and waits to be taken
    Complete,
    /// the peer closed the stream
    Eof,
}

/// the inbound assembler of one peer: one frame at a time into preallocated storage.
pub struct Inbox {
    header_bytes: [u8; HEADER_LEN],
    header_have: usize,
    header: Option<Header>,
    payload: Vec<u8>,
    payload_have: usize,
    complete: bool,
    max_payload: usize,
    read: u64,
}

#[derive(Debug)]
pub enum ReadError {
    Io(io::Error),
    /// a header that failed to decode or states a payload over the bound
    Protocol(String),
}

impl From<io::Error> for ReadError {
    fn from(e: io::Error) -> Self {
        ReadError::Io(e)
    }
}

impl Inbox {
    pub fn new(max_payload: usize) -> Self {
        Self {
            header_bytes: [0; HEADER_LEN],
            header_have: 0,
            header: None,
            payload: vec![0; max_payload],
            payload_have: 0,
            complete: false,
            max_payload,
            read: 0,
        }
    }

    pub fn is_complete(&self) -> bool {
        self.complete
    }

    /// whether a frame is partly read and waits for more bytes.
    pub fn mid_frame(&self) -> bool {
        !self.complete && (self.header_have > 0 || self.header.is_some())
    }

    pub fn capacity_bytes(&self) -> usize {
        self.payload.capacity()
    }

    /// the bytes taken from the stream since construction.
    pub fn read(&self) -> u64 {
        self.read
    }

    /// read toward one complete frame. a complete frame is held until `take`, and the
    /// stream is left unread meanwhile, which is the backpressure toward the sender.
    pub fn read_from(&mut self, stream: &mut impl Read) -> Result<ReadOutcome, ReadError> {
        if self.complete {
            return Ok(ReadOutcome::Complete);
        }
        loop {
            if self.header.is_none() {
                match stream.read(&mut self.header_bytes[self.header_have..]) {
                    Ok(0) => return Ok(ReadOutcome::Eof),
                    Ok(n) => {
                        self.header_have += n;
                        self.read += n as u64;
                    }
                    Err(e) if e.kind() == ErrorKind::WouldBlock => return Ok(ReadOutcome::Blocked),
                    Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                    Err(e) => return Err(e.into()),
                }
                if self.header_have < HEADER_LEN {
                    continue;
                }
                let header = Header::decode(&self.header_bytes)
                    .map_err(|e| ReadError::Protocol(format!("frame header: {e}")))?;
                if header.payload_len as usize > self.max_payload {
                    return Err(ReadError::Protocol(format!(
                        "payload of {} bytes exceeds the {}-byte bound",
                        header.payload_len, self.max_payload
                    )));
                }
                self.header = Some(header);
                self.payload_have = 0;
            }
            let want = self.header.expect("set above").payload_len as usize;
            while self.payload_have < want {
                match stream.read(&mut self.payload[self.payload_have..want]) {
                    Ok(0) => return Ok(ReadOutcome::Eof),
                    Ok(n) => {
                        self.payload_have += n;
                        self.read += n as u64;
                    }
                    Err(e) if e.kind() == ErrorKind::WouldBlock => return Ok(ReadOutcome::Blocked),
                    Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                    Err(e) => return Err(e.into()),
                }
            }
            self.complete = true;
            return Ok(ReadOutcome::Complete);
        }
    }

    /// hand over the complete frame: the header, with the payload copied into `out`.
    pub fn take(&mut self, out: &mut Vec<u8>) -> Option<Header> {
        if !self.complete {
            return None;
        }
        let header = self.header.take().expect("a complete frame has a header");
        out.clear();
        out.extend_from_slice(&self.payload[..header.payload_len as usize]);
        self.header_have = 0;
        self.payload_have = 0;
        self.complete = false;
        Some(header)
    }
}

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
mod tests {
    use super::*;
    use crate::frame::Kind;
    use crate::ident::{Epoch, SessionId};

    /// accepts at most `limit` bytes per write and then blocks once.
    struct ShortWriter {
        out: Vec<u8>,
        limit: usize,
        block_next: bool,
    }

    impl Write for ShortWriter {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            if self.block_next {
                self.block_next = false;
                return Err(io::Error::from(ErrorKind::WouldBlock));
            }
            let n = buf.len().min(self.limit);
            self.out.extend_from_slice(&buf[..n]);
            self.block_next = true;
            Ok(n)
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    /// delivers one byte per read and blocks between bytes.
    struct TrickleReader {
        data: Vec<u8>,
        pos: usize,
        block_next: bool,
    }

    impl Read for TrickleReader {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            if self.block_next {
                self.block_next = false;
                return Err(io::Error::from(ErrorKind::WouldBlock));
            }
            if self.pos >= self.data.len() {
                return Ok(0);
            }
            buf[0] = self.data[self.pos];
            self.pos += 1;
            self.block_next = true;
            Ok(1)
        }
    }

    fn header(kind: Kind, id: u32, payload_len: u32) -> Header {
        Header {
            kind,
            session: SessionId(5),
            epoch: Epoch::at(1, 0, 1, 0),
            id,
            payload_len,
        }
    }

    fn encoded(h: Header, payload: &[u8]) -> Vec<u8> {
        let mut bytes = [0u8; HEADER_LEN];
        h.encode(&mut bytes);
        let mut v = bytes.to_vec();
        v.extend_from_slice(payload);
        v
    }

    /// a control frame that stalled mid-write keeps the stream until it is complete; a halo
    /// queued behind it follows whole. the byte stream is the two frames in push order.
    #[test]
    fn a_halo_never_splices_into_a_partially_written_control_frame() {
        let mut outbox = Outbox::new(1024);
        let grant = header(Kind::Grant, 1, 0);
        outbox.push(grant, &[]).unwrap();
        let mut w = ShortWriter {
            out: Vec::new(),
            limit: 5,
            block_next: false,
        };
        assert!(!outbox.write_to(&mut w).unwrap());
        assert_eq!(w.out.len(), 5, "the control frame is five bytes in");
        let payload: Vec<u8> = (0..200u8).collect();
        let halo = header(Kind::Halo, 7, 200);
        outbox.push(halo, &payload).unwrap();
        let mut rounds = 0;
        while !outbox.write_to(&mut w).unwrap() {
            rounds += 1;
            assert!(rounds < 1000);
        }
        let mut want = encoded(grant, &[]);
        want.extend(encoded(halo, &payload));
        assert_eq!(w.out, want);
    }

    #[test]
    fn frames_leave_in_push_order_and_control_slots_recycle() {
        let mut outbox = Outbox::new(64);
        let mut want = Vec::new();
        let mut w = ShortWriter {
            out: Vec::new(),
            limit: 7,
            block_next: false,
        };
        for round in 0..3 {
            for i in 0..CONTROL_QUEUE as u32 {
                let h = header(Kind::Grant, round * 100 + i, 0);
                outbox.push(h, &[]).unwrap();
                want.extend(encoded(h, &[]));
            }
            assert_eq!(
                outbox.push(header(Kind::Grant, 999, 0), &[]),
                Err(PushError::ControlQueueFull)
            );
            while !outbox.write_to(&mut w).unwrap() {}
        }
        assert_eq!(w.out, want);
        assert!(!outbox.pending());
    }

    /// counts the writes it accepts whole
    struct CountingWriter {
        out: Vec<u8>,
        writes: usize,
    }

    impl Write for CountingWriter {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.writes += 1;
            self.out.extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    /// payload frames that fit the buffer together queue behind one another and leave in one
    /// write, in order; a control frame queued between two of them keeps its place; a frame the
    /// buffer has no room for is refused until the queued ones are written
    #[test]
    fn payload_frames_sharing_the_buffer_leave_in_one_write_in_order() {
        let mut outbox = Outbox::new(3 * (HEADER_LEN + 100));
        let frame = |k: u32| (header(Kind::Halo, k, 100), vec![k as u8; 100]);
        let mut want = Vec::new();
        for k in 1..=3 {
            let (h, payload) = frame(k);
            assert!(outbox.fits(100), "frame {k} of three has room");
            outbox.push(h, &payload).unwrap();
            want.extend(encoded(h, &payload));
        }
        // three frames and their headers fill all but one header of the buffer
        assert!(!outbox.fits(100));
        let (h, payload) = frame(4);
        assert_eq!(outbox.push(h, &payload), Err(PushError::LargeInFlight));
        let mut w = CountingWriter { out: Vec::new(), writes: 0 };
        assert!(outbox.write_to(&mut w).unwrap());
        assert_eq!((w.writes, &w.out), (1, &want), "three queued payload frames took {} writes", w.writes);
        assert!(!outbox.has_large() && outbox.fits(100));
        // a control frame between two payload frames is written between them
        let (h1, p1) = frame(5);
        let (h2, p2) = frame(6);
        let credit = header(Kind::Credit, 9, 0);
        outbox.push(h1, &p1).unwrap();
        outbox.push(credit, &[]).unwrap();
        outbox.push(h2, &p2).unwrap();
        let mut w = CountingWriter { out: Vec::new(), writes: 0 };
        assert!(outbox.write_to(&mut w).unwrap());
        let ordered: Vec<u8> = [encoded(h1, &p1), encoded(credit, &[]), encoded(h2, &p2)].concat();
        assert_eq!((w.writes, w.out), (3, ordered));
    }

    /// a stream that takes a run of payload frames a few bytes at a time, stalling between,
    /// delivers every byte once and in order
    #[test]
    fn a_run_of_payload_frames_survives_short_writes() {
        let mut outbox = Outbox::new(4 * (HEADER_LEN + 70));
        let mut want = Vec::new();
        for k in 1..=4u32 {
            let payload: Vec<u8> = (0..70).map(|ii| (k as u8).wrapping_mul(31).wrapping_add(ii)).collect();
            let h = header(Kind::Halo, k, 70);
            outbox.push(h, &payload).unwrap();
            want.extend(encoded(h, &payload));
        }
        let mut w = ShortWriter { out: Vec::new(), limit: 37, block_next: false };
        let mut stalls = 0;
        while !outbox.write_to(&mut w).unwrap() {
            stalls += 1;
            assert!(outbox.has_large() && stalls < 1000);
        }
        assert!(stalls > 0, "the stream never stalled; the run was never resumed");
        assert_eq!(w.out, want);
        assert!(!outbox.pending());
    }

    #[test]
    fn one_payload_frame_at_a_time_and_the_bound_holds() {
        let mut outbox = Outbox::new(100);
        let payload = vec![1u8; 100];
        outbox.push(header(Kind::Halo, 1, 100), &payload).unwrap();
        assert_eq!(
            outbox.push(header(Kind::Halo, 2, 100), &payload),
            Err(PushError::LargeInFlight)
        );
        let mut w = ShortWriter {
            out: Vec::new(),
            limit: 1000,
            block_next: false,
        };
        while !outbox.write_to(&mut w).unwrap() {}
        let big = vec![1u8; 101];
        assert_eq!(
            outbox.push(header(Kind::Halo, 3, 101), &big),
            Err(PushError::PayloadTooLarge)
        );
        assert_eq!(
            outbox.push(header(Kind::Halo, 4, 99), &payload),
            Err(PushError::HeaderMisstatesPayload)
        );
    }

    #[test]
    fn outbox_capacity_is_fixed_across_pushes() {
        let mut outbox = Outbox::new(256);
        let before = outbox.capacity_bytes();
        let payload = vec![9u8; 256];
        let mut w = ShortWriter {
            out: Vec::new(),
            limit: 4096,
            block_next: false,
        };
        for i in 0..50 {
            outbox.push(header(Kind::Halo, i, 256), &payload).unwrap();
            outbox.push(header(Kind::Grant, i, 0), &[]).unwrap();
            while !outbox.write_to(&mut w).unwrap() {}
        }
        assert_eq!(outbox.capacity_bytes(), before);
    }

    /// a frame arriving one byte per read, the header split at every offset.
    #[test]
    fn inbox_assembles_a_trickled_frame() {
        let payload: Vec<u8> = (0..37u8).collect();
        let h = header(Kind::Halo, 3, 37);
        let mut r = TrickleReader {
            data: encoded(h, &payload),
            pos: 0,
            block_next: false,
        };
        let mut inbox = Inbox::new(64);
        let mut blocked = 0;
        loop {
            match inbox.read_from(&mut r).unwrap() {
                ReadOutcome::Complete => break,
                ReadOutcome::Blocked => blocked += 1,
                ReadOutcome::Eof => panic!("eof before the frame completed"),
            }
        }
        assert!(
            blocked >= HEADER_LEN + 36,
            "the stream blocked between bytes"
        );
        let mut out = Vec::new();
        assert_eq!(inbox.take(&mut out), Some(h));
        assert_eq!(out, payload);
        r.block_next = false;
        assert_eq!(inbox.read_from(&mut r).unwrap(), ReadOutcome::Eof);
    }

    /// one peer with fifty frames waiting and another with one: a drive takes one frame
    /// from each, so the quiet peer's frame is among the first two handed over.
    #[test]
    fn a_busy_peer_leaves_the_quiet_peer_served_on_the_same_pass() {
        use std::net::TcpListener;
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let link = TcpLink::new(WorkerId(0), 3, 64);
        let mut far = Vec::new();
        let mut near = Vec::new();
        for peer in [1u32, 2] {
            let theirs = TcpStream::connect(addr).unwrap();
            let (mine, _) = listener.accept().unwrap();
            near.push(mine.try_clone().unwrap());
            link.attach(WorkerId(peer), mine).unwrap();
            far.push(theirs);
        }
        let busy: Vec<u8> = (0..50)
            .flat_map(|k| encoded(header(Kind::Credit, k, 0), &[]))
            .collect();
        far[0].write_all(&busy).unwrap();
        far[1]
            .write_all(&encoded(header(Kind::Credit, 999, 0), &[]))
            .unwrap();
        let mut order = Vec::new();
        let mut payload = Vec::new();
        let start = std::time::Instant::now();
        // the first drive finds both peers' bytes in the socket: every busy frame and the quiet
        // peer's one have arrived before it runs
        let mut seen = vec![0u8; busy.len()];
        for (stream, want) in near.iter().zip([busy.len(), HEADER_LEN]) {
            while stream.peek(&mut seen).map_or(0, |n| n) < want {
                assert!(start.elapsed() < std::time::Duration::from_secs(5), "a peer's frames never arrived");
                std::thread::yield_now();
            }
        }
        while order.len() < 51 {
            link.drive(WorkerId(0)).unwrap();
            while let Some((from, _)) = link.poll(WorkerId(0), &mut payload).unwrap() {
                order.push(from);
            }
            assert!(start.elapsed() < std::time::Duration::from_secs(5), "{order:?}");
        }
        let quiet = order.iter().position(|w| *w == WorkerId(2)).unwrap();
        let busy_before = order[..quiet].iter().filter(|w| **w == WorkerId(1)).count();
        assert!(order.contains(&WorkerId(1)), "the busy peer never delivered");
        assert!(
            busy_before <= 1,
            "{busy_before} frames of the busy peer preceded the quiet peer's one"
        );
    }

    /// the far end writes its last frame, an Abort, and closes with bytes of ours unread, so the
    /// close resets the connection; this link is still sending when the reset lands, and its write
    /// fails. the Abort already in the socket is handed over, and the disconnection follows it
    #[test]
    fn a_frame_read_before_a_failed_write_is_handed_over_before_the_disconnection() {
        use std::net::TcpListener;
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let link = TcpLink::new(WorkerId(1), 2, 64);
        let mut far = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (mine, _) = listener.accept().unwrap();
        link.attach(WorkerId(0), mine).unwrap();
        // our frames reach the far end, which leaves them unread
        for k in 0..64 {
            link.send(WorkerId(1), WorkerId(0), header(Kind::Credit, k, 0), &[]).unwrap();
            link.drive(WorkerId(1)).unwrap();
        }
        assert!(!link.outbound_pending(), "the frames left before the far end closes");
        far.write_all(&encoded(header(Kind::Abort, 0, 4), b"done")).unwrap();
        drop(far);
        // the reset has landed once a write to the far end fails
        std::thread::sleep(std::time::Duration::from_millis(100));
        link.send(WorkerId(1), WorkerId(0), header(Kind::Credit, 99, 0), &[]).unwrap();
        let mut payload = Vec::new();
        let start = std::time::Instant::now();
        let delivered = loop {
            match link.drive(WorkerId(1)) {
                Ok(()) => {
                    if let Some((from, h)) = link.poll(WorkerId(1), &mut payload).unwrap() {
                        break (from, h);
                    }
                }
                Err(e) => panic!("the link reported {e:?} before handing over the Abort"),
            }
            assert!(start.elapsed() < std::time::Duration::from_secs(5), "no frame arrived");
        };
        assert_eq!((delivered.0, delivered.1.kind), (WorkerId(0), Kind::Abort));
        assert_eq!(payload, b"done");
        let after = (0..100).find_map(|_| link.drive(WorkerId(1)).err());
        assert!(matches!(after, Some(FabricError::Disconnected { .. })), "{after:?}");
    }

    /// the far end's stream is malformed, so every drive fails on its read; a large frame and an
    /// Abort queued behind it still leave whole through writes alone
    #[test]
    fn writes_alone_deliver_a_queued_abort_past_a_failed_inbound_stream() {
        use std::net::TcpListener;
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let big = 4 << 20;
        let link = TcpLink::new(WorkerId(0), 2, big);
        let mut far = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (mine, _) = listener.accept().unwrap();
        link.attach(WorkerId(1), mine).unwrap();
        far.write_all(b"this is not a frame at all, and it is long enough to cover a header").unwrap();
        let payload = vec![3u8; big];
        link.send(WorkerId(0), WorkerId(1), header(Kind::Halo, 1, big as u32), &payload).unwrap();
        link.send(WorkerId(0), WorkerId(1), header(Kind::Abort, 0, 4), b"done").unwrap();
        assert!(
            matches!(link.drive(WorkerId(0)), Err(FabricError::Protocol { .. })),
            "the malformed inbound stream fails the drive"
        );
        assert!(link.outbound_pending(), "one pass leaves the queued frames partly written; the gate is vacuous");
        // the far end reads from here on: the first drive met a socket nobody was draining
        let reader = std::thread::spawn(move || {
            let mut got = Vec::new();
            far.set_read_timeout(Some(std::time::Duration::from_secs(5))).unwrap();
            let mut buf = vec![0u8; 1 << 16];
            let want = 2 * HEADER_LEN + big + 4;
            while got.len() < want {
                match far.read(&mut buf) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => got.extend_from_slice(&buf[..n]),
                }
            }
            got
        });
        let start = std::time::Instant::now();
        while link.outbound_pending() {
            link.flush_writes().unwrap();
            assert!(start.elapsed() < std::time::Duration::from_secs(5), "the queued frames never left");
        }
        let got = reader.join().unwrap();
        let mut want = encoded(header(Kind::Halo, 1, big as u32), &payload);
        want.extend(encoded(header(Kind::Abort, 0, 4), b"done"));
        assert!(got == want, "the far end read {} of {} bytes", got.len(), want.len());
    }

    #[test]
    fn inbox_rejects_an_oversize_header_before_reading_the_payload() {
        let h = header(Kind::Halo, 3, 65);
        let mut r = TrickleReader {
            data: encoded(h, &[0u8; 65]),
            pos: 0,
            block_next: false,
        };
        let mut inbox = Inbox::new(64);
        let err = loop {
            match inbox.read_from(&mut r) {
                Ok(ReadOutcome::Blocked) => continue,
                Ok(other) => panic!("{other:?}"),
                Err(e) => break e,
            }
        };
        assert!(matches!(err, ReadError::Protocol(_)));
        assert_eq!(r.pos, HEADER_LEN, "no payload byte was read");
    }
}
