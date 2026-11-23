// =============================================================================
// rendezvous.rs
//
// the session handshake. every worker binds a listener, connects to the
// coordinator, and sends a Hello carrying its identity: protocol version,
// credential, build and configuration digests, plan digest, placement digest,
// halo width, worker count, block credit, listen port, byte order. the
// coordinator admits the session only when every Hello equals its own, then
// sends each worker a Welcome with the session id and the listen table; the
// workers complete a full mesh and the streams become the TCP link. no
// simulation frame travels before the Welcome.
//
// every worker listens on `bind` and is reached by its peers at `advertise`,
// a host name or address carried in its Hello and distributed in the Welcome
// table, so the mesh spans hosts. the coordinator publishes its advertised
// address in the rendezvous file, which it creates readable by its owner alone;
// when the session credential is left to the file (zero), the coordinator
// draws a fresh one and writes it there, and the other workers read it.
//
// a mismatch is refused by category: build or configuration, numerical plan,
// or placement (a launcher error). every blocking step honors the startup
// deadline.
//
// usage:
//  let (link, session) = rendezvous::connect(&Rendezvous { .. }, max_payload)?;
// =============================================================================

use crate::error::{Deadline, FabricError};
use crate::frame::{HEADER_LEN, Header, Kind};
use crate::ident::{Digest, Epoch, SessionId, WorkerId};
use crate::tcp::TcpLink;
use std::io::{Read, Write};
use std::net::{IpAddr, SocketAddr, TcpListener, TcpStream};
use std::time::{Duration, Instant};

/// the handshake states the one wire protocol version.
pub const PROTOCOL: u16 = crate::frame::VERSION;
const LITTLE_ENDIAN: u8 = 1;

/// what a worker must agree on with every other worker before the session commits.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Identity {
    pub credential: u64,
    pub build_id: String,
    pub config_digest: Digest,
    pub plan_digest: Digest,
    pub placement_digest: Digest,
    /// the phase table every worker walks: its digest, so two workers with different
    /// tables part at the handshake
    pub phase_table_digest: Digest,
    pub ng: u32,
    pub workers: u32,
    pub block_credit: u32,
    /// the precision of the fields this worker holds and exchanges
    pub field_element: crate::ident::Element,
}

#[derive(Debug, Clone)]
pub struct Rendezvous {
    pub me: WorkerId,
    /// where the coordinator listens. with `announce` set the coordinator binds this
    /// address with port zero and publishes the advertised address; the workers read it.
    pub coordinator: SocketAddr,
    /// the rendezvous file: written by the coordinator once bound, polled by the workers.
    pub announce: Option<std::path::PathBuf>,
    /// the address this worker's listener binds; absent, the coordinator address's.
    pub bind: Option<IpAddr>,
    /// the host name or address peers reach this worker at; absent, the bound address,
    /// which serves a single host.
    pub advertise: Option<String>,
    /// `identity.credential` zero leaves the credential to the rendezvous file: the
    /// coordinator draws one and writes it, every other worker reads it.
    pub identity: Identity,
    pub startup: Duration,
}

/// a session credential from the operating system's hash seed, never zero.
fn fresh_credential() -> u64 {
    use std::hash::{BuildHasher, Hasher};
    loop {
        let a = std::collections::hash_map::RandomState::new().build_hasher().finish();
        let b = std::collections::hash_map::RandomState::new().build_hasher().finish();
        let c = a ^ b.rotate_left(32);
        if c != 0 {
            return c & (u64::MAX >> 1);
        }
    }
}

/// write the rendezvous record, readable by its owner alone, under its final name at once:
/// the advertised `host:port`, then the credential.
fn publish(path: &std::path::Path, host: &str, port: u16, credential: u64) -> Result<(), FabricError> {
    let tmp = path.with_extension("tmp");
    let _ = std::fs::remove_file(&tmp);
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(&tmp)?;
    file.write_all(format!("{host}:{port}\n{credential}\n").as_bytes())?;
    drop(file);
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// every address `host:port` resolves to, tried in turn until one connects or the startup
/// deadline passes.
fn connect_to(host: &str, port: u16, start: Instant, budget: Duration) -> Result<TcpStream, FabricError> {
    use std::net::ToSocketAddrs;
    loop {
        let left = match remaining(start, budget) {
            Ok(left) => left,
            Err(_) => {
                return Err(FabricError::Rendezvous {
                    detail: format!(
                        "no connection to {host}:{port} within the startup deadline of {budget:?}"
                    ),
                });
            }
        };
        if let Ok(addrs) = (host, port).to_socket_addrs() {
            for addr in addrs {
                if let Ok(s) = TcpStream::connect_timeout(&addr, left.min(Duration::from_millis(200))) {
                    return Ok(s);
                }
            }
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// the coordinator's advertised host and port and the session credential, from the
/// rendezvous file once it appears whole.
fn announced(
    path: &std::path::Path,
    start: Instant,
    budget: Duration,
) -> Result<(String, u16, u64), FabricError> {
    loop {
        remaining(start, budget)?;
        if let Ok(text) = std::fs::read_to_string(path) {
            let mut lines = text.lines();
            let address = lines.next().and_then(|l| l.trim().rsplit_once(':'));
            let credential = lines.next().and_then(|l| l.trim().parse::<u64>().ok());
            if let (Some((host, port)), Some(credential)) = (address, credential) {
                if let Ok(port) = port.parse::<u16>() {
                    let host = host.trim_start_matches('[').trim_end_matches(']').to_string();
                    return Ok((host, port, credential));
                }
            }
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn none_epoch() -> Epoch {
    Epoch::at(0, 0, Epoch::NO_POINT, Epoch::NO_AXIS)
}

fn put_u16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn put_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn put_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

struct Cursor<'a>(&'a [u8], usize);

impl Cursor<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8], FabricError> {
        if self.1 + n > self.0.len() {
            return Err(FabricError::Rendezvous {
                detail: "truncated handshake payload".into(),
            });
        }
        let s = &self.0[self.1..self.1 + n];
        self.1 += n;
        Ok(s)
    }
    /// a length-prefixed host name of at most 255 bytes.
    fn host(&mut self) -> Result<String, FabricError> {
        let n = self.u16()? as usize;
        if n == 0 || n > 255 {
            return Err(FabricError::Rendezvous {
                detail: format!("advertised host of {n} bytes"),
            });
        }
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
    fn u8(&mut self) -> Result<u8, FabricError> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16, FabricError> {
        Ok(u16::from_le_bytes(
            self.take(2)?.try_into().expect("two bytes"),
        ))
    }
    fn u32(&mut self) -> Result<u32, FabricError> {
        Ok(u32::from_le_bytes(
            self.take(4)?.try_into().expect("four bytes"),
        ))
    }
    fn u64(&mut self) -> Result<u64, FabricError> {
        Ok(u64::from_le_bytes(
            self.take(8)?.try_into().expect("eight bytes"),
        ))
    }
}

/// the Hello payload.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Hello {
    protocol: u16,
    identity: Identity,
    port: u16,
    /// the host peers reach this worker at
    host: String,
    byte_order: u8,
}

impl Hello {
    fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        put_u16(&mut out, self.protocol);
        put_u64(&mut out, self.identity.credential);
        put_u32(&mut out, self.identity.build_id.len() as u32);
        out.extend_from_slice(self.identity.build_id.as_bytes());
        put_u64(&mut out, self.identity.config_digest.0);
        put_u64(&mut out, self.identity.plan_digest.0);
        put_u64(&mut out, self.identity.placement_digest.0);
        put_u64(&mut out, self.identity.phase_table_digest.0);
        put_u32(&mut out, self.identity.ng);
        put_u32(&mut out, self.identity.workers);
        put_u32(&mut out, self.identity.block_credit);
        out.push(self.identity.field_element.tag());
        put_u16(&mut out, self.port);
        put_u16(&mut out, self.host.len() as u16);
        out.extend_from_slice(self.host.as_bytes());
        out.push(self.byte_order);
        out
    }

    fn decode(bytes: &[u8]) -> Result<Self, FabricError> {
        let mut c = Cursor(bytes, 0);
        let protocol = c.u16()?;
        let credential = c.u64()?;
        let n = c.u32()? as usize;
        if n > 4096 {
            return Err(FabricError::Rendezvous {
                detail: "build id longer than 4096 bytes".into(),
            });
        }
        let build_id = String::from_utf8_lossy(c.take(n)?).into_owned();
        let config_digest = Digest(c.u64()?);
        let plan_digest = Digest(c.u64()?);
        let placement_digest = Digest(c.u64()?);
        let phase_table_digest = Digest(c.u64()?);
        let ng = c.u32()?;
        let workers = c.u32()?;
        let block_credit = c.u32()?;
        let field_tag = c.u8()?;
        let field_element = crate::ident::Element::of_tag(field_tag).ok_or_else(|| FabricError::Rendezvous { detail: format!("a hello names the field element tag {field_tag}, which this build does not hold") })?;
        let port = c.u16()?;
        let host = c.host()?;
        let byte_order = c.u8()?;
        Ok(Self {
            protocol,
            identity: Identity {
                credential,
                build_id,
                config_digest,
                plan_digest,
                placement_digest,
                phase_table_digest,
                ng,
                workers,
                block_credit,
                field_element,
            },
            port,
            host,
            byte_order,
        })
    }
}

/// the category a disagreement is reported under.
fn disagreement(mine: &Hello, theirs: &Hello, worker: WorkerId) -> Option<String> {
    let m = &mine.identity;
    let t = &theirs.identity;
    if theirs.protocol != mine.protocol {
        return Some(format!(
            "{worker:?} speaks protocol {} against {}",
            theirs.protocol, mine.protocol
        ));
    }
    if theirs.byte_order != LITTLE_ENDIAN {
        return Some(format!("{worker:?} is not little-endian"));
    }
    if t.credential != m.credential {
        return Some(format!(
            "{worker:?} presented a different session credential"
        ));
    }
    if t.build_id != m.build_id
        || t.config_digest != m.config_digest
        || t.ng != m.ng
        || t.workers != m.workers
        || t.block_credit != m.block_credit
    {
        return Some(format!(
            "build or configuration disagreement with {worker:?}"
        ));
    }
    // the precision is named ahead of the plan, whose digest it also enters
    if t.field_element != m.field_element {
        return Some(format!(
            "field precision disagreement with {worker:?}: this worker holds {} fields, {worker:?} holds {}",
            m.field_element.name(),
            t.field_element.name()
        ));
    }
    if t.plan_digest != m.plan_digest {
        return Some(format!("numerical plan disagreement with {worker:?}"));
    }
    if t.placement_digest != m.placement_digest {
        return Some(format!(
            "placement disagreement with {worker:?} (launcher error)"
        ));
    }
    if t.phase_table_digest != m.phase_table_digest {
        return Some(format!("phase table disagreement with {worker:?}"));
    }
    None
}

fn remaining(start: Instant, budget: Duration) -> Result<Duration, FabricError> {
    let elapsed = start.elapsed();
    if elapsed >= budget {
        return Err(FabricError::Deadline {
            phase: Deadline::Startup,
            peer: None,
            epoch: None,
            pending: 0,
        });
    }
    Ok(budget - elapsed)
}

/// a short socket timeout: every partial read or write returns to the caller to recheck the
/// absolute deadline, so trickled progress cannot extend the handshake past it.
const SLICE: Duration = Duration::from_millis(50);

fn write_frame(
    stream: &mut TcpStream,
    header: Header,
    payload: &[u8],
    start: Instant,
    budget: Duration,
) -> Result<(), FabricError> {
    let mut head = [0u8; HEADER_LEN];
    header.encode(&mut head);
    for bytes in [&head[..], payload] {
        let mut sent = 0;
        while sent < bytes.len() {
            stream.set_write_timeout(Some(remaining(start, budget)?.min(SLICE)))?;
            match stream.write(&bytes[sent..]) {
                Ok(0) => {
                    return Err(FabricError::Rendezvous {
                        detail: "peer closed during the handshake".into(),
                    });
                }
                Ok(n) => sent += n,
                Err(e)
                    if matches!(
                        e.kind(),
                        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                    ) => {}
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e.into()),
            }
        }
    }
    Ok(())
}

fn read_exact_by(
    stream: &mut TcpStream,
    buf: &mut [u8],
    start: Instant,
    budget: Duration,
) -> Result<(), FabricError> {
    let mut have = 0;
    while have < buf.len() {
        stream.set_read_timeout(Some(remaining(start, budget)?.min(SLICE)))?;
        match stream.read(&mut buf[have..]) {
            Ok(0) => {
                return Err(FabricError::Rendezvous {
                    detail: "peer closed during the handshake".into(),
                });
            }
            Ok(n) => have += n,
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) => {}
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e.into()),
        }
    }
    Ok(())
}

fn read_frame(
    stream: &mut TcpStream,
    start: Instant,
    budget: Duration,
    max_payload: usize,
) -> Result<(Header, Vec<u8>), FabricError> {
    let mut head = [0u8; HEADER_LEN];
    read_exact_by(stream, &mut head, start, budget)?;
    let header = Header::decode(&head).map_err(|e| FabricError::Rendezvous {
        detail: format!("handshake frame: {e}"),
    })?;
    if header.payload_len as usize > max_payload {
        return Err(FabricError::Rendezvous {
            detail: format!("handshake payload of {} bytes", header.payload_len),
        });
    }
    let mut payload = vec![0u8; header.payload_len as usize];
    read_exact_by(stream, &mut payload, start, budget)?;
    Ok((header, payload))
}

fn abort_frame(detail: &str) -> Header {
    Header {
        kind: Kind::Abort,
        session: SessionId(0),
        epoch: none_epoch(),
        id: 0,
        payload_len: detail.len() as u32,
    }
}

fn fresh_session() -> SessionId {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    SessionId(nanos ^ (u64::from(std::process::id()) << 40) ^ 0x9e37_79b9_7f4a_7c15)
}

const HANDSHAKE_PAYLOAD: usize = 8192;

/// establish the session and return the connected link. the coordinator is worker 0 and
/// listens at `r.coordinator`; every other worker connects there. streams are blocking
/// with the startup deadline through the handshake and nonblocking once attached.
pub fn connect(r: &Rendezvous, max_payload: usize) -> Result<(TcpLink, SessionId), FabricError> {
    let start = Instant::now();
    let budget = r.startup;
    let workers = r.identity.workers as usize;
    let bind_ip = r.bind.unwrap_or_else(|| r.coordinator.ip());
    let listener = if r.me == WorkerId(0) {
        TcpListener::bind((bind_ip, r.coordinator.port()))?
    } else {
        TcpListener::bind((bind_ip, 0))?
    };
    let port = listener.local_addr()?.port();
    let host = r
        .advertise
        .clone()
        .unwrap_or_else(|| listener.local_addr().map(|a| a.ip().to_string()).unwrap_or_default());
    let mut identity = r.identity.clone();
    let (coordinator_host, coordinator_port) = match (&r.announce, r.me) {
        (Some(path), WorkerId(0)) => {
            if identity.credential == 0 {
                identity.credential = fresh_credential();
            }
            publish(path, &host, port, identity.credential)?;
            (host.clone(), port)
        }
        (Some(path), _) => {
            let (h, p, credential) = announced(path, start, budget)?;
            if identity.credential == 0 {
                identity.credential = credential;
            }
            (h, p)
        }
        (None, _) => (r.coordinator.ip().to_string(), r.coordinator.port()),
    };
    if identity.credential == 0 {
        return Err(FabricError::Rendezvous {
            detail: "no session credential: give one or a rendezvous file".into(),
        });
    }
    let mine = Hello {
        protocol: PROTOCOL,
        identity,
        port,
        host: host.clone(),
        byte_order: LITTLE_ENDIAN,
    };
    let welcome_bound = HANDSHAKE_PAYLOAD.max(64 + workers * 320);
    let link = TcpLink::new(r.me, workers, max_payload);
    let mut table: Vec<(String, u16)> = vec![(String::new(), 0); workers];
    let session;

    if r.me == WorkerId(0) {
        listener.set_nonblocking(true)?;
        let mut streams: Vec<Option<TcpStream>> = (0..workers).map(|_| None).collect();
        let mut hellos: Vec<Option<Hello>> = (0..workers).map(|_| None).collect();
        table[0] = (host.clone(), port);
        let mut admitted = 1;
        while admitted < workers {
            remaining(start, budget)?;
            match listener.accept() {
                Ok((mut stream, _)) => {
                    stream.set_nonblocking(false)?;
                    let (header, payload) =
                        read_frame(&mut stream, start, budget, HANDSHAKE_PAYLOAD)?;
                    if header.kind != Kind::Hello {
                        return Err(FabricError::Rendezvous {
                            detail: format!("expected Hello, got {:?}", header.kind),
                        });
                    }
                    let worker = WorkerId(header.id);
                    if worker.0 as usize >= workers
                        || worker == WorkerId(0)
                        || streams[worker.0 as usize].is_some()
                    {
                        return Err(FabricError::Rendezvous {
                            detail: format!("unexpected or duplicate worker id {}", header.id),
                        });
                    }
                    let hello = Hello::decode(&payload)?;
                    if let Some(detail) = disagreement(&mine, &hello, worker) {
                        let _ = write_frame(
                            &mut stream,
                            abort_frame(&detail),
                            detail.as_bytes(),
                            start,
                            budget,
                        );
                        for s in streams.iter_mut().flatten() {
                            let _ = write_frame(
                                s,
                                abort_frame(&detail),
                                detail.as_bytes(),
                                start,
                                budget,
                            );
                        }
                        return Err(FabricError::Rendezvous { detail });
                    }
                    table[worker.0 as usize] = (hello.host.clone(), hello.port);
                    hellos[worker.0 as usize] = Some(hello);
                    streams[worker.0 as usize] = Some(stream);
                    admitted += 1;
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(1));
                }
                Err(e) => return Err(e.into()),
            }
        }
        session = fresh_session();
        let mut welcome = Vec::new();
        put_u64(&mut welcome, session.0);
        for (h, p) in &table {
            put_u16(&mut welcome, h.len() as u16);
            welcome.extend_from_slice(h.as_bytes());
            put_u16(&mut welcome, *p);
        }
        let header = Header {
            kind: Kind::Welcome,
            session,
            epoch: none_epoch(),
            id: 0,
            payload_len: welcome.len() as u32,
        };
        for (idx, stream) in streams.iter_mut().enumerate() {
            if let Some(stream) = stream {
                write_frame(stream, header, &welcome, start, budget)?;
                link.attach(WorkerId(idx as u32), stream.try_clone()?)?;
            }
        }
    } else {
        let mut stream = connect_to(&coordinator_host, coordinator_port, start, budget)?;
        let payload = mine.encode();
        let header = Header {
            kind: Kind::Hello,
            session: SessionId(0),
            epoch: none_epoch(),
            id: r.me.0,
            payload_len: payload.len() as u32,
        };
        write_frame(&mut stream, header, &payload, start, budget)?;
        let (header, payload) = read_frame(&mut stream, start, budget, welcome_bound)?;
        match header.kind {
            Kind::Welcome => {}
            Kind::Abort => {
                return Err(FabricError::Rendezvous {
                    detail: String::from_utf8_lossy(&payload).into_owned(),
                });
            }
            other => {
                return Err(FabricError::Rendezvous {
                    detail: format!("expected Welcome, got {other:?}"),
                });
            }
        }
        let mut c = Cursor(&payload, 0);
        session = SessionId(c.u64()?);
        for slot in table.iter_mut() {
            let h = c.host()?;
            *slot = (h, c.u16()?);
        }
        link.attach(WorkerId(0), stream)?;
        // the mesh among workers 1..n: connect to every lower id, accept every higher id.
        let me = r.me.0 as usize;
        for j in 1..me {
            let mut s = connect_to(&table[j].0, table[j].1, start, budget)?;
            let header = Header {
                kind: Kind::Hello,
                session,
                epoch: none_epoch(),
                id: r.me.0,
                payload_len: 0,
            };
            write_frame(&mut s, header, &[], start, budget)?;
            link.attach(WorkerId(j as u32), s)?;
        }
        listener.set_nonblocking(true)?;
        let mut pending = workers - me - 1;
        while pending > 0 {
            remaining(start, budget)?;
            match listener.accept() {
                Ok((mut s, _)) => {
                    s.set_nonblocking(false)?;
                    let (header, _) = read_frame(&mut s, start, budget, HANDSHAKE_PAYLOAD)?;
                    if header.kind != Kind::Hello || header.session != session {
                        return Err(FabricError::Rendezvous {
                            detail: "unexpected peer preamble".into(),
                        });
                    }
                    let j = header.id as usize;
                    if j <= me || j >= workers {
                        return Err(FabricError::Rendezvous {
                            detail: format!("peer {j} connected out of order"),
                        });
                    }
                    link.attach(WorkerId(j as u32), s)?;
                    pending -= 1;
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(1));
                }
                Err(e) => return Err(e.into()),
            }
        }
    }
    if link.attached() != workers - 1 {
        return Err(FabricError::Rendezvous {
            detail: format!("{} of {} peers attached", link.attached(), workers - 1),
        });
    }
    Ok((link, session))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn identity() -> Identity {
        Identity {
            credential: 7,
            build_id: "test".into(),
            config_digest: Digest(1),
            plan_digest: Digest(2),
            placement_digest: Digest(3),
            phase_table_digest: Digest(4),
            ng: 2,
            workers: 2,
            block_credit: 4096,
            field_element: crate::ident::Element::F64,
        }
    }

    #[test]
    fn hello_round_trips() {
        let h = Hello {
            protocol: PROTOCOL,
            identity: identity(),
            port: 4242,
            host: "127.0.0.1".into(),
            byte_order: LITTLE_ENDIAN,
        };
        assert_eq!(Hello::decode(&h.encode()).unwrap(), h);
    }

    #[test]
    fn disagreements_are_categorized() {
        let mine = Hello {
            protocol: PROTOCOL,
            identity: identity(),
            port: 1,
            host: "127.0.0.1".into(),
            byte_order: LITTLE_ENDIAN,
        };
        // a worker built before the phase index widened past one byte is refused at the handshake
        let mut previous = mine.clone();
        previous.protocol = 7;
        assert!(
            disagreement(&mine, &previous, WorkerId(1))
                .unwrap()
                .contains("protocol 7 against 10")
        );
        let mut table = mine.clone();
        table.identity.phase_table_digest = Digest(11);
        assert!(
            disagreement(&mine, &table, WorkerId(1))
                .unwrap()
                .contains("phase table")
        );
        // a worker holding its fields in another precision is refused by that name, ahead of the
        // plan whose digest the precision also changes
        let mut precision = mine.clone();
        precision.identity.field_element = crate::ident::Element::F32;
        precision.identity.plan_digest = Digest(9);
        let said = disagreement(&mine, &precision, WorkerId(1)).unwrap();
        assert!(said.contains("field precision") && said.contains("holds f64 fields") && said.contains("holds f32"), "{said}");
        let mut plan = mine.clone();
        plan.identity.plan_digest = Digest(9);
        assert!(
            disagreement(&mine, &plan, WorkerId(1))
                .unwrap()
                .contains("numerical plan")
        );
        let mut place = mine.clone();
        place.identity.placement_digest = Digest(9);
        assert!(
            disagreement(&mine, &place, WorkerId(1))
                .unwrap()
                .contains("launcher")
        );
        let mut build = mine.clone();
        build.identity.build_id = "other".into();
        assert!(
            disagreement(&mine, &build, WorkerId(1))
                .unwrap()
                .contains("build or configuration")
        );
        assert!(disagreement(&mine, &mine, WorkerId(1)).is_none());
    }
}

#[cfg(test)]
mod publish_tests {
    use super::*;

    #[test]
    fn the_rendezvous_record_is_owner_only_and_round_trips() {
        let path = std::env::temp_dir().join(format!("symbi_rv_publish_{}", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let credential = fresh_credential();
        assert_ne!(credential, 0);
        assert_ne!(credential, fresh_credential(), "two draws differ");
        publish(&path, "node-a.cluster", 40123, credential).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }
        let (host, port, read) = announced(&path, Instant::now(), Duration::from_secs(2)).unwrap();
        assert_eq!((host.as_str(), port, read), ("node-a.cluster", 40123, credential));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn a_half_written_record_is_not_accepted() {
        let path = std::env::temp_dir().join(format!("symbi_rv_half_{}", std::process::id()));
        std::fs::write(&path, "10.0.0.5:4000\n").unwrap();
        let err = announced(&path, Instant::now(), Duration::from_millis(100)).unwrap_err();
        assert!(matches!(err, FabricError::Deadline { phase: Deadline::Startup, .. }));
        let _ = std::fs::remove_file(&path);
    }
}

#[cfg(test)]
mod trickle_tests {
    use super::*;

    /// a client that writes a valid Hello one byte every 100 ms holds the coordinator's
    /// read open far past a one-second startup deadline; the coordinator must give up at
    /// the deadline, not when the trickle ends.
    #[test]
    fn a_trickled_hello_cannot_extend_the_startup_deadline() {
        let file = std::env::temp_dir().join(format!("symbi_rv_trickle_{}", std::process::id()));
        let _ = std::fs::remove_file(&file);
        let r = Rendezvous {
            me: WorkerId(0),
            coordinator: "127.0.0.1:0".parse().unwrap(),
            announce: Some(file.clone()),
            bind: None,
            advertise: None,
            identity: Identity {
                credential: 1,
                build_id: "trickle".into(),
                config_digest: Digest(1),
                plan_digest: Digest(2),
                placement_digest: Digest(3),
                phase_table_digest: Digest(4),
                ng: 2,
                workers: 2,
                block_credit: 1,
                field_element: crate::ident::Element::F64,
            },
            startup: Duration::from_secs(1),
        };
        let coordinator = std::thread::spawn(move || {
            let started = Instant::now();
            let result = connect(&r, 1024);
            (result.err(), started.elapsed())
        });
        let addr = announced(&file, Instant::now(), Duration::from_secs(5)).unwrap();
        let (host, port, credential) = addr;
        assert_eq!(credential, 1, "the file carries the session credential");
        let mut stream = TcpStream::connect((host.as_str(), port)).unwrap();
        let hello = Hello {
            protocol: PROTOCOL,
            identity: Identity {
                credential: 1,
                build_id: "trickle".into(),
                config_digest: Digest(1),
                plan_digest: Digest(2),
                placement_digest: Digest(3),
                phase_table_digest: Digest(4),
                ng: 2,
                workers: 2,
                block_credit: 1,
                field_element: crate::ident::Element::F64,
            },
            port: 1,
            host: "127.0.0.1".into(),
            byte_order: LITTLE_ENDIAN,
        };
        let payload = hello.encode();
        let header = Header {
            kind: Kind::Hello,
            session: SessionId(0),
            epoch: none_epoch(),
            id: 1,
            payload_len: payload.len() as u32,
        };
        let mut head = [0u8; HEADER_LEN];
        header.encode(&mut head);
        let mut bytes = head.to_vec();
        bytes.extend(payload);
        // trickle until the coordinator gives up; a broken pipe ends the trickle
        for b in bytes {
            if stream.write_all(&[b]).is_err() {
                break;
            }
            std::thread::sleep(Duration::from_millis(100));
            if coordinator.is_finished() {
                break;
            }
        }
        let (err, elapsed) = coordinator.join().unwrap();
        let _ = std::fs::remove_file(&file);
        assert!(
            matches!(
                err,
                Some(FabricError::Deadline {
                    phase: Deadline::Startup,
                    ..
                })
            ),
            "{err:?}"
        );
        assert!(
            elapsed < Duration::from_millis(2500),
            "gave up after {elapsed:?}"
        );
    }
}
