// =============================================================================
// send.rs
//
// queue outgoing blocks and track partial writes.
//
// usage:
//   cargo check -p symbi-fabric
// =============================================================================

use std::io;
use super::{CONTROL_PAYLOAD, CONTROL_QUEUE, ErrorKind, HEADER_LEN, Header, VecDeque, Write};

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
    pub(super) large: Vec<u8>,
    pub(super) control: Vec<Vec<u8>>,
    pub(super) free_control: Vec<usize>,
    pub(super) raw: Vec<u8>,
    queue: VecDeque<Queued>,
    pub(super) written: u64,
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
