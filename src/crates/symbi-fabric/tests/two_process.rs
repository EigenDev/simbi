// =============================================================================
// two_process.rs
//
// the fabric across real processes. every test spawns this test binary again
// as worker processes that rendezvous over TCP on the loopback interface and
// run one scenario; the parent is the outer watchdog and reads exit codes and
// stderr. a scenario passes when every worker exits zero within the deadline
// and no watchdog kill was needed; a refusal scenario passes when every worker
// exits nonzero within the deadline for the stated reason.
//
// the payload of transfer 0 is sized by the scenario so that one frame
// exceeds any socket buffer, which makes partial writes and partial reads the
// ordinary path rather than an edge.
//
// a phase's grant is queued by `open` and leaves on the opener's next pass over
// its link, and a sender writes a transfer once it holds that grant. the
// backpressure scenario therefore orders its two workers through a file: the
// receiver makes one pass, which puts its grant on the wire, and then leaves its
// socket unread until the sender has created the file, which the sender does
// after a pass that left its frame partly written.
//
// run: cargo test -p symbi-fabric --test two_process
// =============================================================================

use std::alloc::{GlobalAlloc, Layout, System};
use std::io::{BufRead, BufReader, Read};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};
use symbi_fabric::rendezvous::{Identity, Rendezvous, connect};
use symbi_fabric::{Digest, Epoch, Fabric, FabricError, OpKind, PhaseSpec, TransferId, WorkerId};

/// every allocation in this binary is counted, so a worker can show that a phase and the
/// session end allocate nothing and never raise the high-water mark.
struct Counting;

static ALLOCS: AtomicU64 = AtomicU64::new(0);
static LIVE: AtomicUsize = AtomicUsize::new(0);
static HIGH: AtomicUsize = AtomicUsize::new(0);

// safety: System owns every allocation and receives each pointer and layout unchanged. the
// counters use allocation-free operations.
unsafe impl GlobalAlloc for Counting {
    // safety: the allocator caller supplies a valid nonzero layout, which is forwarded unchanged
    // to System.
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        let live = LIVE.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
        HIGH.fetch_max(live, Ordering::Relaxed);
        // safety: the allocator caller supplies a valid nonzero layout, which is forwarded
        // unchanged to System.
        unsafe { System.alloc(layout) }
    }
    // safety: the caller transfers a live System allocation and its original layout exactly once.
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
        // safety: the caller transfers a live System allocation and its original layout exactly
        // once.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

const ROLE: &str = "SYMBI_FABRIC_TEST_ROLE";
const TRANSFER_DEADLINE: Duration = Duration::from_secs(4);
const STARTUP_DEADLINE: Duration = Duration::from_secs(6);
const WATCHDOG: Duration = Duration::from_secs(25);
const EXIT_FABRIC: i32 = 2;

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn value(worker: u32, transfer: u32, i: usize) -> f64 {
    1.0 + f64::from(worker) * 0.5 + f64::from(transfer) * 0.01 + i as f64 * 1e-6
}

fn epoch(point: u32, axis: u8) -> Epoch {
    Epoch {
        round: 0,
        op: 0,
        step: 1,
        attempt: 0,
        point,
        axis,
    }
}

/// the scenario a worker process runs, from its environment.
struct Scenario {
    me: WorkerId,
    workers: u32,
    len0: usize,
    /// service the link this long before opening axis 0 (a pending collective result)
    wait_before_open_ms: u64,
    /// service the link this long between axis 0 and axis 1
    delay_axis1_ms: u64,
    /// the file through which the sender of transfer 0 reports that a pass left its frame
    /// partly written, and until which the receiver leaves its socket unread
    backpressure_signal: Option<std::path::PathBuf>,
    /// worker 1 writes garbage to worker 0 before opening
    garbage: bool,
    /// print READY after the handshake and then stall forever (the kill target)
    stall_after_ready: bool,
    expect_grant_waits: bool,
    /// the phases and the session end must allocate nothing and hold the high-water mark
    expect_no_alloc: bool,
    expect_partial_writes: bool,
    expect_partial_reads: bool,
    expect_early_grant: bool,
    /// three workers: 1 and 2 exchange after a collective whose result the coordinator
    /// delays to worker 2, so worker 1's grant reaches worker 2 before its own result
    race: bool,
    /// two workers run one thousand consecutive collectives and report the mean latency
    latency: bool,
    /// worker 1 streams blocks of varying size to a slow coordinator under a credit that
    /// admits two small blocks while a large one still occupies the outbox
    blocks: bool,
    /// two workers run many axis phases of several small transfers each way and report the
    /// mean phase cost with the waiting-loop counters
    exchange: bool,
    /// every worker leaves this many words with the coordinator in each of many deposits, after
    /// as many plain votes, and reports the mean cost of each
    deposit_words: usize,
}

impl Scenario {
    fn from_env() -> Self {
        Self {
            me: WorkerId(env_u64("W_ME", 0) as u32),
            workers: env_u64("W_N", 2) as u32,
            len0: env_u64("W_LEN0", 1000) as usize,
            wait_before_open_ms: env_u64("W_WAIT_OPEN_MS", 0),
            delay_axis1_ms: env_u64("W_DELAY_AXIS1_MS", 0),
            backpressure_signal: std::env::var_os("W_BACKPRESSURE_SIGNAL").map(std::path::PathBuf::from),
            garbage: env_u64("W_GARBAGE", 0) == 1,
            stall_after_ready: env_u64("W_STALL", 0) == 1,
            expect_grant_waits: env_u64("W_EXPECT_GRANT_WAITS", 0) == 1,
            expect_no_alloc: env_u64("W_EXPECT_NO_ALLOC", 0) == 1,
            expect_partial_writes: env_u64("W_EXPECT_PARTIAL_WRITES", 0) == 1,
            expect_partial_reads: env_u64("W_EXPECT_PARTIAL_READS", 0) == 1,
            expect_early_grant: env_u64("W_EXPECT_EARLY_GRANT", 0) == 1,
            deposit_words: env_u64("W_DEPOSIT_WORDS", 0) as usize,
            race: env_u64("W_RACE", 0) == 1,
            latency: env_u64("W_LATENCY", 0) == 1,
            blocks: env_u64("W_BLOCKS", 0) == 1,
            exchange: env_u64("W_EXCHANGE", 0) == 1,
        }
    }
}

fn identity(workers: u32) -> Identity {
    Identity {
        credential: env_u64("W_CRED", 0xC0FFEE),
        build_id: "two_process".into(),
        config_digest: Digest(env_u64("W_CONFIG", 11)),
        plan_digest: Digest(env_u64("W_PLAN", 22)),
        placement_digest: Digest(env_u64("W_PLACEMENT", 33)),
        phase_table_digest: Digest(7),
        ng: 2,
        workers,
        block_credit: BLOCK_CREDIT,
        field_element: symbi_fabric::Element::F64,
    }
}

/// transfers: 0 is A -> B on axis 0 (len0), 1 is B -> A on axis 0 (len 3), 2 is A -> B on
/// axis 1 (len 2), 3 is B -> A on axis 1 (len 2). a third worker, when present, exchanges
/// nothing and only takes part in the handshake.
/// a peer built against protocol version 1: it reads the coordinator's address from the
/// rendezvous record and sends one well-formed header that states version 1, then waits for
/// the coordinator to close the stream.
fn speak_the_previous_protocol() -> ! {
    use std::io::Write;
    let path = std::env::var("W_COORD").expect("rendezvous file");
    let start = Instant::now();
    let address = loop {
        if let Ok(text) = std::fs::read_to_string(&path) {
            if let Some(line) = text.lines().next().filter(|l| l.contains(':')) {
                break line.to_string();
            }
        }
        if start.elapsed() > STARTUP_DEADLINE {
            eprintln!("no rendezvous record appeared");
            std::process::exit(4);
        }
        std::thread::sleep(Duration::from_millis(5));
    };
    let mut stream = std::net::TcpStream::connect(&address).expect("coordinator reachable");
    let header = symbi_fabric::Header {
        kind: symbi_fabric::Kind::Hello,
        session: symbi_fabric::SessionId(0),
        epoch: epoch(0, 0),
        id: 0,
        payload_len: 0,
    };
    let mut bytes = [0u8; symbi_fabric::HEADER_LEN];
    header.encode(&mut bytes);
    bytes[4..6].copy_from_slice(&1u16.to_le_bytes());
    stream.write_all(&bytes).expect("header written");
    let mut rest = Vec::new();
    let _ = stream.read_to_end(&mut rest);
    eprintln!("previous-protocol peer: the coordinator closed the stream");
    std::process::exit(3);
}

fn run_worker(s: &Scenario) -> Result<(), FabricError> {
    if env_u64("W_OLD_PROTOCOL", 0) == 1 {
        speak_the_previous_protocol();
    }
    let r = Rendezvous {
        me: s.me,
        coordinator: "127.0.0.1:0".parse().expect("socket address"),
        announce: Some(std::path::PathBuf::from(
            std::env::var("W_COORD").expect("rendezvous file"),
        )),
        bind: None,
        advertise: None,
        identity: identity(s.workers),
        startup: STARTUP_DEADLINE,
    };
    if s.exchange {
        return run_exchange(s, &r);
    }
    let lens = [s.len0, 3, 2, 2];
    let max_payload = (lens.iter().max().copied().unwrap() * 8).max(BLOCK_CREDIT as usize);
    let (link, session) = connect(&r, max_payload)?;
    println!("READY");
    if s.stall_after_ready {
        std::thread::sleep(Duration::from_secs(60));
    }
    let a = WorkerId(0);
    let b = WorkerId(1);
    let n = s.workers as usize;
    let mut sends = vec![vec![0u32; 2]; n];
    if s.race {
        if s.me == WorkerId(1) {
            sends[2] = vec![1, 0];
        } else if s.me == WorkerId(2) {
            sends[1] = vec![1, 0];
        }
    } else if s.me == a {
        sends[1] = vec![1, 1];
    } else if s.me == b {
        sends[0] = vec![1, 1];
    }
    // every attached peer holds one inbox and one outbox of the same fixed size
    let attached = link.attached();
    let per_peer_bytes = link.peer_buffer_bytes() / attached;
    assert_eq!(per_peer_bytes * attached, link.peer_buffer_bytes(), "the peers hold buffers of different sizes");
    let mut fabric =
        Fabric::new(link, s.me, session, n, 2, &lens, sends).with_block_credit(BLOCK_CREDIT);
    // a local failure tells every peer before this worker leaves
    let result = run_phases(s, &mut fabric, per_peer_bytes);
    if let Err(e) = &result {
        fabric.abort(&e.to_string());
    }
    result
}

const BLOCK_MAX: usize = 2 << 20;
const BLOCK_CREDIT: u32 = 2 * BLOCK_MAX as u32;
const BLOCK_COUNT: u32 = 9;

fn block_len(seq: u32) -> usize {
    [BLOCK_MAX, BLOCK_MAX / 3, BLOCK_MAX / 2][seq as usize % 3]
}

/// the block scenario: worker 1 sends nine blocks whose sizes cycle large, third, half;
/// the coordinator sleeps before releasing each one, so the socket fills and the sender
/// must wait for the outbox as well as for credit.
fn run_blocks(s: &Scenario, fabric: &mut Fabric<symbi_fabric::TcpLink>) -> Result<(), FabricError> {
    if s.me == WorkerId(0) {
        let mut received = 0u32;
        let start = Instant::now();
        while received < BLOCK_COUNT {
            fabric.service()?;
            if let Some((from, seq, payload)) = fabric.staged_block() {
                if from != WorkerId(1) || seq != received || payload.len() != block_len(seq) {
                    eprintln!(
                        "block {seq} from {from:?} of {} bytes; expected {} of {}",
                        payload.len(),
                        received,
                        block_len(received)
                    );
                    std::process::exit(4);
                }
                if payload.iter().any(|&b| b != seq as u8) {
                    eprintln!("block {seq} payload corrupted");
                    std::process::exit(4);
                }
                std::thread::sleep(Duration::from_millis(30));
                fabric.release_block()?;
                received += 1;
            }
            if start.elapsed() > TRANSFER_DEADLINE * 3 {
                eprintln!("blocks stalled at {received}");
                std::process::exit(4);
            }
            std::thread::sleep(Duration::from_micros(50));
        }
    } else {
        let mut payload = vec![0u8; BLOCK_MAX];
        for seq in 0..BLOCK_COUNT {
            let len = block_len(seq);
            payload[..len].fill(seq as u8);
            fabric.send_block(&payload[..len], TRANSFER_DEADLINE)?;
        }
        fabric.drain_blocks(TRANSFER_DEADLINE)?;
    }
    fabric.finish(TRANSFER_DEADLINE)
}

/// the latency scenario: one thousand Min collectives back to back, the mean cost printed by
/// every worker. the floor a coordinator round trip costs on this host's loopback, against
/// which a cross-node measurement is read.
fn run_latency(
    s: &Scenario,
    fabric: &mut Fabric<symbi_fabric::TcpLink>,
) -> Result<(), FabricError> {
    const ROUNDS: u32 = 1000;
    let start = Instant::now();
    for i in 0..ROUNDS {
        let mine = (1.0 + f64::from(s.me.0) + f64::from(i)).to_bits();
        let got = fabric.collective(OpKind::Min, mine, TRANSFER_DEADLINE)?;
        if f64::from_bits(got) != 1.0 + f64::from(i) {
            eprintln!("round {i}: min gave {}", f64::from_bits(got));
            std::process::exit(4);
        }
    }
    let each = start.elapsed().as_secs_f64() / f64::from(ROUNDS);
    println!(
        "LATENCY worker={} mean_collective_us={:.1}",
        s.me.0,
        each * 1e6
    );
    fabric.finish(TRANSFER_DEADLINE)
}

const DEPOSIT_ROUNDS: u32 = 400;

/// the word worker `from` deposits at `index` in `round`
fn deposit_word(from: u32, round: u32, index: usize) -> u64 {
    (u64::from(from) << 48) | (u64::from(round) << 24) | index as u64
}

/// the deposit scenario: `DEPOSIT_ROUNDS` plain votes, then as many deposits in which every
/// worker leaves the same number of words with the coordinator. the coordinator checks every
/// word of every worker in every round and records the most payload words it held at once; each
/// worker prints the mean cost of a vote and of a deposit
fn run_deposits(s: &Scenario, fabric: &mut Fabric<symbi_fabric::TcpLink>) -> Result<(), FabricError> {
    let n = s.workers as usize;
    let start = Instant::now();
    for _ in 0..DEPOSIT_ROUNDS {
        fabric.collective(OpKind::Any, 0, TRANSFER_DEADLINE)?;
    }
    let vote = start.elapsed().as_secs_f64() / f64::from(DEPOSIT_ROUNDS);
    let mut payload = vec![0u64; s.deposit_words];
    let (mut peak, mut total) = (0usize, 0usize);
    let start = Instant::now();
    for round in 0..DEPOSIT_ROUNDS {
        for (index, word) in payload.iter_mut().enumerate() {
            *word = deposit_word(s.me.0, round, index);
        }
        let (flags, operations) = fabric.deposit(u64::from(s.me.0 == 1), &payload, TRANSFER_DEADLINE)?;
        if flags != 1 || operations != 1 {
            eprintln!("round {round}: the deposit returned the flags {flags} in {operations} operations");
            std::process::exit(4);
        }
        if fabric.is_coordinator() {
            let held = fabric.take_deposits();
            let words: usize = held.iter().map(Vec::len).sum();
            peak = peak.max(words);
            total += words;
            for (from, part) in held.iter().enumerate() {
                if part.len() != s.deposit_words || part.iter().enumerate().any(|(index, word)| *word != deposit_word(from as u32, round, index)) {
                    eprintln!("round {round}: worker {from}'s deposit arrived as {} words or with other contents", part.len());
                    std::process::exit(4);
                }
            }
        } else if fabric.take_deposits().iter().any(|part| !part.is_empty()) {
            eprintln!("round {round}: a worker other than the coordinator holds deposits");
            std::process::exit(4);
        }
    }
    let deposit = start.elapsed().as_secs_f64() / f64::from(DEPOSIT_ROUNDS);
    println!(
        "DEPOSIT worker={} workers={n} words={} vote_us={:.1} deposit_us={:.1} coordinator_words_per_operation={} coordinator_peak_words={peak}",
        s.me.0,
        s.deposit_words,
        vote * 1e6,
        deposit * 1e6,
        total / DEPOSIT_ROUNDS as usize,
    );
    fabric.finish(TRANSFER_DEADLINE)
}

const EXCHANGE_EACH_WAY: u32 = 8;
const EXCHANGE_VALUES: usize = 32;
const EXCHANGE_ROUNDS: u32 = 2000;

/// the exchange scenario: each round is one axis phase in which either worker sends the
/// other eight transfers of thirty-two values, the shape of a four-field cut with a
/// periodic wrap on a sixteen-cell edge. every payload is checked, and each worker prints
/// the mean phase cost, the frames it moved, and how its waiting passes divided between
/// advancing and idle.
fn run_exchange(s: &Scenario, r: &Rendezvous) -> Result<(), FabricError> {
    let n = EXCHANGE_EACH_WAY;
    let lens = vec![EXCHANGE_VALUES; 2 * n as usize];
    let (link, session) = connect(r, EXCHANGE_VALUES * 8)?;
    println!("READY");
    let peer = WorkerId(1 - s.me.0);
    let mut per_peer = vec![vec![0u32; 1]; 2];
    per_peer[peer.0 as usize][0] = n;
    let mut fabric = Fabric::new(link, s.me, session, 2, 1, &lens, per_peer);
    // worker 0 sends transfers 0..n and worker 1 sends n..2n
    let first = |w: WorkerId| w.0 * n;
    let sends: Vec<_> = (0..n).map(|k| (TransferId(first(s.me) + k), peer)).collect();
    let receives: Vec<_> = (0..n).map(|k| (TransferId(first(peer) + k), peer)).collect();
    let result = (|| {
        let start = Instant::now();
        for round in 0..EXCHANGE_ROUNDS {
            let e = Epoch::at(u64::from(round), 0, 1, 0);
            for &(id, _) in &sends {
                fabric.pack(id, |buf| {
                    for (i, v) in buf.iter_mut().enumerate() {
                        *v = value(s.me.0, id.0, i) + f64::from(round);
                    }
                })?;
            }
            fabric.open(PhaseSpec {
                epoch: e,
                sends: &sends,
                receives: &receives,
            })?;
            fabric.wait(TRANSFER_DEADLINE)?;
            for &(id, _) in &receives {
                let got = fabric.payload(id)?;
                for (i, v) in got.iter().enumerate() {
                    if *v != value(peer.0, id.0, i) + f64::from(round) {
                        eprintln!("round {round}: transfer {id:?} value {i} is {v}");
                        std::process::exit(4);
                    }
                }
                fabric.mark_unpacked(id)?;
            }
            fabric.close()?;
        }
        let each = start.elapsed().as_secs_f64() / f64::from(EXCHANGE_ROUNDS);
        let st = fabric.stats();
        println!(
            "EXCHANGE worker={} mean_phase_us={:.1} frames_sent_per_phase={} \
             frames_received_per_phase={} passes_per_phase={:.1} idle_pauses_per_phase={:.2} \
             advancing_passes_per_phase={:.2}",
            s.me.0,
            each * 1e6,
            st.halo_frames_sent / u64::from(EXCHANGE_ROUNDS),
            st.halo_frames_received / u64::from(EXCHANGE_ROUNDS),
            st.passes as f64 / f64::from(EXCHANGE_ROUNDS),
            st.idle_pauses as f64 / f64::from(EXCHANGE_ROUNDS),
            st.advancing_passes as f64 / f64::from(EXCHANGE_ROUNDS),
        );
        fabric.finish(TRANSFER_DEADLINE)
    })();
    if let Err(e) = &result {
        fabric.abort(&e.to_string());
    }
    result
}

/// the race scenario: worker 0 coordinates and holds worker 2's result for 300 ms; workers
/// 1 and 2 contribute, then exchange transfers 0 (1 -> 2) and 1 (2 -> 1) on axis 0. worker 1
/// gets its result at once, opens, and grants worker 2, whose result is still on hold.
fn run_race(s: &Scenario, fabric: &mut Fabric<symbi_fabric::TcpLink>) -> Result<(), FabricError> {
    let e = epoch(1, 0);
    let one = WorkerId(1);
    let two = WorkerId(2);
    if s.me == WorkerId(0) {
        fabric.delay_result_to(two, Duration::from_millis(300));
    }
    let result = fabric.collective(OpKind::Any, u64::from(s.me == one), TRANSFER_DEADLINE)?;
    if result != 1 {
        eprintln!("Any over (0, 1, 0) gave {result}");
        std::process::exit(4);
    }
    if s.me == two && !fabric.grants().is_tabled(one, e) {
        eprintln!("worker 2's result arrived before worker 1's grant; the race was not exercised");
        std::process::exit(4);
    }
    let (send, recv) = match s.me {
        WorkerId(1) => (Some((TransferId(0), two)), Some((TransferId(1), two))),
        WorkerId(2) => (Some((TransferId(1), one)), Some((TransferId(0), one))),
        _ => (None, None),
    };
    if let Some((id, _)) = send {
        fabric.pack(id, |buf| {
            for (i, v) in buf.iter_mut().enumerate() {
                *v = value(s.me.0, id.0, i);
            }
        })?;
    }
    let sends: Vec<_> = send.into_iter().collect();
    let receives: Vec<_> = recv.into_iter().collect();
    fabric.open(PhaseSpec {
        epoch: e,
        sends: &sends,
        receives: &receives,
    })?;
    fabric.wait(TRANSFER_DEADLINE)?;
    if let Some((id, from)) = recv {
        for (i, v) in fabric.payload(id)?.iter().enumerate() {
            if v.to_bits() != value(from.0, id.0, i).to_bits() {
                eprintln!("transfer {id:?} value {i} wrong");
                std::process::exit(4);
            }
        }
        fabric.mark_unpacked(id)?;
    }
    fabric.close()?;
    // the second axis is local-only for everyone; a second collective closes the run
    fabric.open(PhaseSpec {
        epoch: epoch(1, 1),
        sends: &[],
        receives: &[],
    })?;
    fabric.wait(TRANSFER_DEADLINE)?;
    fabric.close()?;
    let dt = fabric.collective(
        OpKind::Min,
        (0.5 + f64::from(s.me.0)).to_bits(),
        TRANSFER_DEADLINE,
    )?;
    if f64::from_bits(dt) != 0.5 {
        eprintln!("Min gave {}", f64::from_bits(dt));
        std::process::exit(4);
    }
    fabric.finish(TRANSFER_DEADLINE)
}

fn run_phases(
    s: &Scenario,
    fabric: &mut Fabric<symbi_fabric::TcpLink>,
    per_peer_bytes: usize,
) -> Result<(), FabricError> {
    if s.race {
        return run_race(s, fabric);
    }
    if s.latency {
        return run_latency(s, fabric);
    }
    if s.deposit_words > 0 {
        return run_deposits(s, fabric);
    }
    if s.blocks {
        return run_blocks(s, fabric);
    }
    let a = WorkerId(0);
    let b = WorkerId(1);
    let bytes_before = fabric.buffer_bytes();
    let allocs_before = ALLOCS.load(Ordering::Relaxed);
    let high_before = HIGH.load(Ordering::Relaxed);
    if s.garbage && s.me == b {
        fabric.link().inject_raw(
            a,
            b"this is not a frame at all, and it is long enough to cover a header",
        );
    }
    let (my_sends, my_receives): ([(TransferId, WorkerId); 2], [(TransferId, WorkerId); 2]) =
        if s.me == a {
            (
                [(TransferId(0), b), (TransferId(2), b)],
                [(TransferId(1), b), (TransferId(3), b)],
            )
        } else if s.me == b {
            (
                [(TransferId(1), a), (TransferId(3), a)],
                [(TransferId(0), a), (TransferId(2), a)],
            )
        } else {
            // a bystander: local-only phases throughout
            for axis in 0..2u8 {
                fabric.open(PhaseSpec {
                    epoch: epoch(1, axis),
                    sends: &[],
                    receives: &[],
                })?;
                fabric.wait(TRANSFER_DEADLINE)?;
                fabric.close()?;
            }
            return fabric.finish(TRANSFER_DEADLINE);
        };
    let peer = if s.me == a { b } else { a };
    for axis in 0..2usize {
        let e = epoch(1, axis as u8);
        let (send, recv) = (my_sends[axis], my_receives[axis]);
        fabric.pack(send.0, |buf| {
            for (i, v) in buf.iter_mut().enumerate() {
                *v = value(s.me.0, send.0.0, i);
            }
        })?;
        if axis == 0 && s.wait_before_open_ms > 0 {
            fabric.service_for(Duration::from_millis(s.wait_before_open_ms))?;
            if s.expect_early_grant && !fabric.grants().is_tabled(peer, e) {
                eprintln!("the peer's grant for {e:?} was not tabled while waiting");
                std::process::exit(4);
            }
        }
        if axis == 1 && s.delay_axis1_ms > 0 {
            fabric.service_for(Duration::from_millis(s.delay_axis1_ms))?;
        }
        fabric.open(PhaseSpec {
            epoch: e,
            sends: &[send],
            receives: &[recv],
        })?;
        if let Some(signal) = s.backpressure_signal.as_deref().filter(|_| axis == 0) {
            let frame_bytes = 8 * s.len0 as u64;
            let start = Instant::now();
            if s.me == b {
                // the receiver: one pass puts the grant on the wire; the socket then stays unread
                // while the sender fills it
                fabric.service()?;
                while !signal.exists() {
                    if start.elapsed() > TRANSFER_DEADLINE {
                        eprintln!("the sender reported no partly written frame within the deadline");
                        std::process::exit(4);
                    }
                    std::thread::sleep(Duration::from_millis(1));
                }
                if fabric.link().stats().bytes_moved >= frame_bytes {
                    eprintln!("the receiver held the whole frame before it began to drain");
                    std::process::exit(4);
                }
            } else {
                // the sender: passes over the link until one leaves the frame partly written,
                // which the unread socket forces once its buffers are full
                loop {
                    let done = fabric.progress()? == symbi_fabric::Progress::Done;
                    let link = fabric.link().stats();
                    if link.partial_writes > 0 {
                        if link.bytes_moved >= frame_bytes {
                            eprintln!("the socket took the whole frame while the receiver left it unread");
                            std::process::exit(4);
                        }
                        if let Err(e) = std::fs::File::create(signal) {
                            eprintln!("the backpressure signal {}: {e}", signal.display());
                            std::process::exit(4);
                        }
                        break;
                    }
                    if done || start.elapsed() > TRANSFER_DEADLINE {
                        eprintln!("no pass left the frame partly written (phase done: {done}); the payload never filled the socket");
                        std::process::exit(4);
                    }
                    std::thread::sleep(Duration::from_micros(200));
                }
            }
        }
        fabric.wait(TRANSFER_DEADLINE)?;
        let got = fabric.payload(recv.0)?;
        for (i, v) in got.iter().enumerate() {
            let want = value(peer.0, recv.0.0, i);
            if v.to_bits() != want.to_bits() {
                eprintln!("transfer {:?} value {i}: {v} != {want}", recv.0);
                std::process::exit(4);
            }
        }
        fabric.mark_unpacked(recv.0)?;
        fabric.close()?;
        if fabric.grants().tabled(peer) > 2 {
            eprintln!("grant table exceeds the axis count");
            std::process::exit(4);
        }
    }
    fabric.finish(TRANSFER_DEADLINE)?;
    let allocs = ALLOCS.load(Ordering::Relaxed) - allocs_before;
    let high_after = HIGH.load(Ordering::Relaxed);
    let stats = fabric.stats();
    let link_stats = fabric.link().stats();
    // the fabric's own buffers and those of every peer still attached hold their first size. a
    // peer that finished and closed its stream while this worker still drove the link, as a
    // bystander does, is detached and its buffers released, whenever its close was seen
    let attached = fabric.link().attached();
    if fabric.buffer_bytes() != bytes_before
        || fabric.link().peer_buffer_bytes() != attached * per_peer_bytes
    {
        eprintln!(
            "buffer bytes changed during the session: the fabric holds {} of {bytes_before}, {attached} attached peers hold {} at {per_peer_bytes} each",
            fabric.buffer_bytes(),
            fabric.link().peer_buffer_bytes()
        );
        std::process::exit(4);
    }
    if s.expect_no_alloc && (allocs != 0 || high_after != high_before) {
        eprintln!("the phases allocated {allocs} times; high-water {high_before} -> {high_after}");
        std::process::exit(4);
    }
    if s.expect_grant_waits && stats.grant_waits == 0 {
        eprintln!("no send waited for a grant; the delay exerted no pressure");
        std::process::exit(4);
    }
    if s.expect_partial_writes && link_stats.partial_writes == 0 {
        eprintln!("no frame was written in parts; the payload never filled the socket");
        std::process::exit(4);
    }
    if s.expect_partial_reads && link_stats.partial_reads == 0 {
        eprintln!("no frame was read in parts");
        std::process::exit(4);
    }
    println!(
        "STATS grant_waits={} link_waits={} passes={} partial_writes={} partial_reads={} allocs={allocs}",
        stats.grant_waits,
        stats.link_waits,
        stats.passes,
        link_stats.partial_writes,
        link_stats.partial_reads
    );
    Ok(())
}

fn worker_main() -> ! {
    let s = Scenario::from_env();
    match run_worker(&s) {
        Ok(()) => std::process::exit(0),
        Err(e) => {
            eprintln!("worker {:?}: {e}", s.me);
            std::process::exit(EXIT_FABRIC);
        }
    }
}

struct Spawned {
    child: Child,
    stderr: std::process::ChildStderr,
    stdout: BufReader<std::process::ChildStdout>,
}

/// a fresh rendezvous file path; the coordinator writes its bound address there.
fn rendezvous_file() -> std::path::PathBuf {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("symbi_fabric_rv_{}_{n}", std::process::id()));
    let _ = std::fs::remove_file(&path);
    path
}

fn spawn(
    test: &str,
    me: u32,
    workers: u32,
    coord: &std::path::Path,
    extra: &[(&str, String)],
) -> Spawned {
    let exe = std::env::current_exe().unwrap();
    let mut cmd = Command::new(exe);
    cmd.args([test, "--exact", "--nocapture", "--test-threads=1"])
        .env(ROLE, "worker")
        .env("W_ME", me.to_string())
        .env("W_N", workers.to_string())
        .env("W_COORD", coord)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for (k, v) in extra {
        cmd.env(k, v);
    }
    let mut child = cmd.spawn().unwrap();
    let stderr = child.stderr.take().unwrap();
    let stdout = BufReader::new(child.stdout.take().unwrap());
    Spawned {
        child,
        stderr,
        stdout,
    }
}

/// wait for READY on a worker's stdout.
fn wait_ready(s: &mut Spawned) {
    let start = Instant::now();
    let mut line = String::new();
    loop {
        line.clear();
        let n = s.stdout.read_line(&mut line).unwrap();
        // libtest prints the test name without a newline, so READY may end that same line
        if n == 0 || line.trim_end().ends_with("READY") {
            return;
        }
        assert!(start.elapsed() < WATCHDOG, "no READY before the watchdog");
    }
}

struct Outcome {
    code: Option<i32>,
    stderr: String,
    stdout: String,
    elapsed: Duration,
}

/// the outer watchdog: every worker must exit on its own before `WATCHDOG`; a kill here is
/// a test failure, never a recovery.
fn collect(mut spawned: Vec<Spawned>) -> Vec<Outcome> {
    let start = Instant::now();
    let mut out: Vec<Option<Outcome>> = (0..spawned.len()).map(|_| None).collect();
    loop {
        let mut all = true;
        for (i, s) in spawned.iter_mut().enumerate() {
            if out[i].is_some() {
                continue;
            }
            match s.child.try_wait().unwrap() {
                Some(status) => {
                    let mut stderr = String::new();
                    s.stderr.read_to_string(&mut stderr).unwrap();
                    let mut rest = String::new();
                    s.stdout.read_to_string(&mut rest).unwrap();
                    out[i] = Some(Outcome {
                        code: status.code(),
                        stderr,
                        stdout: rest,
                        elapsed: start.elapsed(),
                    });
                }
                None => all = false,
            }
        }
        if all {
            break;
        }
        if start.elapsed() > WATCHDOG {
            for s in spawned.iter_mut() {
                let _ = s.child.kill();
            }
            panic!("the watchdog had to intervene");
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    out.into_iter().map(|o| o.expect("collected")).collect()
}

fn in_worker_role() -> bool {
    std::env::var(ROLE).is_ok()
}

fn run_pair(test: &str, extra_a: &[(&str, String)], extra_b: &[(&str, String)]) -> Vec<Outcome> {
    let coord = rendezvous_file();
    let a = spawn(test, 0, 2, &coord, extra_a);
    let b = spawn(test, 1, 2, &coord, extra_b);
    collect(vec![a, b])
}

fn assert_all_ok(outcomes: &[Outcome]) {
    let report: String = outcomes
        .iter()
        .enumerate()
        .map(|(i, o)| {
            format!(
                "worker {i}: exit {:?} after {:?}\n{}",
                o.code, o.elapsed, o.stderr
            )
        })
        .collect();
    for o in outcomes {
        assert_eq!(o.code, Some(0), "{report}");
    }
}

fn assert_all_refused(outcomes: &[Outcome], within: Duration) {
    for (i, o) in outcomes.iter().enumerate() {
        assert_ne!(o.code, Some(0), "worker {i} exited zero:\n{}", o.stderr);
        assert!(
            o.elapsed < within,
            "worker {i} took {:?} to terminate",
            o.elapsed
        );
    }
}

#[test]
fn seed_exchange_across_two_processes() {
    if in_worker_role() {
        worker_main();
    }
    let no_alloc = [("W_EXPECT_NO_ALLOC", "1".to_string())];
    assert_all_ok(&run_pair(
        "seed_exchange_across_two_processes",
        &no_alloc,
        &no_alloc,
    ));
}

/// transfer 0 is 32 MB: many partial writes on the sender and partial reads on the receiver.
#[test]
fn a_payload_larger_than_the_socket_buffer_completes() {
    if in_worker_role() {
        worker_main();
    }
    let len = [
        ("W_LEN0", (4usize << 20).to_string()),
        ("W_EXPECT_NO_ALLOC", "1".to_string()),
    ];
    assert_all_ok(&run_pair(
        "a_payload_larger_than_the_socket_buffer_completes",
        &len,
        &len,
    ));
}

/// the receiver puts its grant on the wire and leaves its socket unread until the sender reports
/// a pass that left its 16 MB frame partly written: the sender has then filled the socket's
/// buffers with a part of the frame, the receiver drains and reads the frame in parts, every
/// value arrives, and neither side allocates or raises its high-water mark under that
/// backpressure.
#[test]
fn a_slow_receiver_leaves_buffers_bounded() {
    if in_worker_role() {
        worker_main();
    }
    let signal = rendezvous_file().with_extension("backpressure");
    let _ = std::fs::remove_file(&signal);
    let shared = [
        ("W_LEN0", (2usize << 20).to_string()),
        ("W_BACKPRESSURE_SIGNAL", signal.to_string_lossy().into_owned()),
        ("W_EXPECT_NO_ALLOC", "1".to_string()),
    ];
    let outcomes = run_pair(
        "a_slow_receiver_leaves_buffers_bounded",
        &[shared.as_slice(), &[("W_EXPECT_PARTIAL_WRITES", "1".into())]].concat(),
        &[shared.as_slice(), &[("W_EXPECT_PARTIAL_READS", "1".into())]].concat(),
    );
    let signaled = signal.exists();
    let _ = std::fs::remove_file(&signal);
    assert_all_ok(&outcomes);
    assert!(signaled, "the sender never reported a partly written frame");
}

/// worker 1 services the link for a while before opening axis 0, as it will while waiting
/// for a collective result; worker 0's grant arrives during that wait and is tabled. no
/// collective exists yet, so this establishes early-grant tabling alone; the ordering of a
/// grant against a real Result frame is a collective gate.
#[test]
fn early_grant_tabled_while_servicing() {
    if in_worker_role() {
        worker_main();
    }
    assert_all_ok(&run_pair(
        "early_grant_tabled_while_servicing",
        &[],
        &[
            ("W_WAIT_OPEN_MS", "500".into()),
            ("W_EXPECT_EARLY_GRANT", "1".into()),
        ],
    ));
}

/// worker 1 opens axis 1 late; worker 0's axis-1 send waits for the grant.
#[test]
fn peer_opens_next_axis_late() {
    if in_worker_role() {
        worker_main();
    }
    assert_all_ok(&run_pair(
        "peer_opens_next_axis_late",
        &[("W_EXPECT_GRANT_WAITS", "1".into())],
        &[("W_DELAY_AXIS1_MS", "500".into())],
    ));
}

/// a third worker that exchanges nothing: local-only phases on a live mesh.
#[test]
fn a_bystander_worker_runs_local_only_phases() {
    if in_worker_role() {
        worker_main();
    }
    let coord = rendezvous_file();
    let test = "a_bystander_worker_runs_local_only_phases";
    let outcomes = collect(vec![
        spawn(test, 0, 3, &coord, &[]),
        spawn(test, 1, 3, &coord, &[]),
        spawn(test, 2, 3, &coord, &[]),
    ]);
    assert_all_ok(&outcomes);
}

#[test]
fn garbage_frame_aborts_every_worker() {
    if in_worker_role() {
        worker_main();
    }
    let outcomes = run_pair(
        "garbage_frame_aborts_every_worker",
        &[],
        &[("W_GARBAGE", "1".into())],
    );
    assert_all_refused(&outcomes, TRANSFER_DEADLINE * 3);
    assert!(
        outcomes[0].stderr.contains("protocol violation"),
        "{}",
        outcomes[0].stderr
    );
    assert!(
        outcomes[1].stderr.contains("aborted"),
        "the peer must learn of the failure by Abort:\n{}",
        outcomes[1].stderr
    );
}

#[test]
fn killed_peer_aborts_the_survivor() {
    if in_worker_role() {
        worker_main();
    }
    let coord = rendezvous_file();
    let test = "killed_peer_aborts_the_survivor";
    let a = spawn(test, 0, 2, &coord, &[]);
    let mut b = spawn(test, 1, 2, &coord, &[("W_STALL", "1".into())]);
    wait_ready(&mut b);
    b.child.kill().unwrap();
    let outcomes = collect(vec![a, b]);
    assert_ne!(outcomes[0].code, Some(0));
    assert!(
        outcomes[0].elapsed < TRANSFER_DEADLINE * 3,
        "survivor took {:?}",
        outcomes[0].elapsed
    );
    assert!(
        outcomes[0].stderr.contains("disconnected"),
        "{}",
        outcomes[0].stderr
    );
}

#[test]
fn mismatched_plan_digest_refused() {
    if in_worker_role() {
        worker_main();
    }
    let outcomes = run_pair(
        "mismatched_plan_digest_refused",
        &[],
        &[("W_PLAN", "9999".into())],
    );
    assert_all_refused(&outcomes, STARTUP_DEADLINE * 2);
    assert!(
        outcomes[0].stderr.contains("numerical plan"),
        "{}",
        outcomes[0].stderr
    );
    assert!(
        outcomes[1].stderr.contains("numerical plan"),
        "{}",
        outcomes[1].stderr
    );
}

#[test]
fn mismatched_placement_digest_refused() {
    if in_worker_role() {
        worker_main();
    }
    let outcomes = run_pair(
        "mismatched_placement_digest_refused",
        &[],
        &[("W_PLACEMENT", "9999".into())],
    );
    assert_all_refused(&outcomes, STARTUP_DEADLINE * 2);
    assert!(
        outcomes[0].stderr.contains("launcher"),
        "{}",
        outcomes[0].stderr
    );
}

/// a peer speaking the previous protocol version is refused on its first frame: the
/// coordinator names the version and exits before the handshake completes, so no worker
/// reaches READY and no simulation frame is ever interpreted under the wrong byte meanings.
#[test]
fn a_peer_on_the_previous_protocol_version_is_refused_at_the_handshake() {
    if in_worker_role() {
        worker_main();
    }
    let outcomes = run_pair(
        "a_peer_on_the_previous_protocol_version_is_refused_at_the_handshake",
        &[],
        &[("W_OLD_PROTOCOL", "1".into())],
    );
    assert_all_refused(&outcomes, STARTUP_DEADLINE * 2);
    assert!(
        outcomes[0].stderr.contains("version 1"),
        "{}",
        outcomes[0].stderr
    );
    assert!(
        outcomes.iter().all(|o| !o.stdout.contains("READY")),
        "a worker completed the handshake with a previous-version peer"
    );
}

#[test]
fn mismatched_credential_refused() {
    if in_worker_role() {
        worker_main();
    }
    let outcomes = run_pair(
        "mismatched_credential_refused",
        &[],
        &[("W_CRED", "1".into())],
    );
    assert_all_refused(&outcomes, STARTUP_DEADLINE * 2);
    assert!(
        outcomes[0].stderr.contains("credential"),
        "{}",
        outcomes[0].stderr
    );
}

#[test]
fn a_missing_worker_trips_the_startup_deadline() {
    if in_worker_role() {
        worker_main();
    }
    let coord = rendezvous_file();
    let outcomes = collect(vec![spawn(
        "a_missing_worker_trips_the_startup_deadline",
        0,
        2,
        &coord,
        &[],
    )]);
    assert_ne!(outcomes[0].code, Some(0));
    assert!(
        outcomes[0].stderr.contains("Startup"),
        "{}",
        outcomes[0].stderr
    );
}

/// a real collective result racing a peer's grant: the coordinator holds worker 2's Result
/// while worker 1, already holding its own, opens the next phase and grants worker 2. the
/// grant is tabled during worker 2's wait and consumed after its result arrives.
#[test]
fn a_peer_grant_arrives_before_the_collective_result() {
    if in_worker_role() {
        worker_main();
    }
    let coord = rendezvous_file();
    let test = "a_peer_grant_arrives_before_the_collective_result";
    let race = [("W_RACE", "1".to_string())];
    let outcomes = collect(vec![
        spawn(test, 0, 3, &coord, &race),
        spawn(test, 1, 3, &coord, &race),
        spawn(test, 2, 3, &coord, &race),
    ]);
    assert_all_ok(&outcomes);
}

/// variable-sized blocks to a slow coordinator: credit for two small blocks does not make
/// the outbox free, so the sender waits for both before each send.
#[test]
fn variable_sized_blocks_complete_under_backpressure() {
    if in_worker_role() {
        worker_main();
    }
    let blocks = [("W_BLOCKS", "1".to_string())];
    assert_all_ok(&run_pair(
        "variable_sized_blocks_complete_under_backpressure",
        &blocks,
        &blocks,
    ));
}

/// the loopback cost of an axis phase of several small transfers: recorded, not judged.
#[test]
fn small_transfer_phase_cost_on_the_loopback() {
    if in_worker_role() {
        worker_main();
    }
    let flags = [("W_EXCHANGE", "1".to_string())];
    let outcomes = run_pair("small_transfer_phase_cost_on_the_loopback", &flags, &flags);
    assert_all_ok(&outcomes);
    for o in &outcomes {
        for line in o.stdout.lines().filter(|l| l.contains("EXCHANGE")) {
            println!("{line}");
        }
    }
}

/// the loopback floor of a collective: recorded, not judged.
// every worker leaves a part of fixed size with the coordinator, on 2 to 32 workers: every word
// of every part arrives in every round, the coordinator holds exactly one part per worker and
// the other workers hold none, and each deposit is one operation. the lines printed give the
// mean cost of a plain vote and of a deposit on this host's loopback at each worker count
#[test]
fn deposits_of_a_fixed_part_reach_the_coordinator_whole_as_the_workers_grow() {
    if in_worker_role() {
        worker_main();
    }
    let test = "deposits_of_a_fixed_part_reach_the_coordinator_whole_as_the_workers_grow";
    const WORDS: usize = 71;
    for workers in [2u32, 4, 8, 16, 32] {
        let coord = rendezvous_file();
        let flags = [("W_DEPOSIT_WORDS", WORDS.to_string())];
        let outcomes = collect((0..workers).map(|me| spawn(test, me, workers, &coord, &flags)).collect());
        assert_all_ok(&outcomes);
        let field = |line: &str, name: &str| -> f64 {
            line.split_whitespace().find_map(|kv| kv.strip_prefix(&format!("{name}="))).unwrap_or_else(|| panic!("no {name} in {line}")).parse().unwrap()
        };
        let lines: Vec<&str> = outcomes.iter().map(|o| o.stdout.lines().find(|l| l.contains("DEPOSIT ")).expect("a worker's report")).collect();
        let coordinator = lines.iter().find(|line| field(line, "worker") == 0.0).expect("the coordinator's report");
        assert_eq!(field(coordinator, "coordinator_words_per_operation") as usize, workers as usize * WORDS);
        assert_eq!(field(coordinator, "coordinator_peak_words") as usize, workers as usize * WORDS);
        let mean = |name: &str| lines.iter().map(|line| field(line, name)).sum::<f64>() / lines.len() as f64;
        println!(
            "DEPOSIT SCALING workers={workers} part_words={WORDS} coordinator_payload_bytes_per_operation={} coordinator_peak_payload_bytes={} vote_us={:.1} deposit_us={:.1}",
            8 * workers as usize * WORDS,
            8 * field(coordinator, "coordinator_peak_words") as usize,
            mean("vote_us"),
            mean("deposit_us"),
        );
    }
}

#[test]
fn collective_latency_on_the_loopback() {
    if in_worker_role() {
        worker_main();
    }
    let flags = [("W_LATENCY", "1".to_string())];
    let outcomes = run_pair("collective_latency_on_the_loopback", &flags, &flags);
    assert_all_ok(&outcomes);
    for o in &outcomes {
        for line in o.stdout.lines().filter(|l| l.contains("LATENCY")) {
            println!("{line}");
        }
    }
}
