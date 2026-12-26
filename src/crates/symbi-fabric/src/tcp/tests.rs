// =============================================================================
// tests.rs
//
// tcp checks.
//
// usage:
//   cargo test -p symbi-fabric --lib tests::
// =============================================================================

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
