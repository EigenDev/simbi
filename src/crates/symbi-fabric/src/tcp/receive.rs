// =============================================================================
// receive.rs
//
// reassemble blocks from incoming bytes.
//
// usage:
//   cargo check -p symbi-fabric
// =============================================================================

use std::io;
use super::{ErrorKind, HEADER_LEN, Header, Read};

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
    pub(super) header_bytes: [u8; HEADER_LEN],
    pub(super) header_have: usize,
    pub(super) header: Option<Header>,
    pub(super) payload: Vec<u8>,
    pub(super) payload_have: usize,
    pub(super) complete: bool,
    pub(super) max_payload: usize,
    pub(super) read: u64,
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
