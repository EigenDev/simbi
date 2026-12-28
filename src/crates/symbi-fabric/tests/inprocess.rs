// =============================================================================
// inprocess.rs
//
// the phase protocol between two in-process endpoints over the loopback link,
// and the frames it refuses: a halo without a grant, a halo for another epoch
// or of the wrong length, a duplicate halo, a grant with the wrong count or for
// a phase this worker never sends in, a buffer packed twice. every refusal is a
// protocol error; every valid sequence, including a grant that arrives before
// the receiver has opened the phase, completes with no error.
// a transfer carries its values in the element its endpoint was told: the same
// strip is 8 bytes a value as f64 and 4 as f32 on the link, the header apart,
// the f32 values arrive bit for bit, and a pack, a read or a frame of the other
// element is refused by name.
//
// run: cargo test -p symbi-fabric --test inprocess
// =============================================================================

use std::cell::Cell;
use std::time::{Duration, Instant};
use symbi_fabric::frame::encode_f64s;
use symbi_fabric::{
    ABSENT, Element, Epoch, Fabric, FabricError, Header, Kind, Link, Loopback, OpKind, PhaseSpec, Progress,
    SessionId, TransferId, WorkerId, assemble_windows, window_entries,
};

const S: SessionId = SessionId(99);
const A: WorkerId = WorkerId(0);
const B: WorkerId = WorkerId(1);
const C: WorkerId = WorkerId(2);
// transfer 0: A -> B on axis 0; 1: B -> A on axis 0; 2: A -> B on axis 1; 3: B -> A on axis 1.
const LENS: [usize; 4] = [3, 3, 2, 2];
const T0: TransferId = TransferId(0);
const T1: TransferId = TransferId(1);
const T2: TransferId = TransferId(2);
const T3: TransferId = TransferId(3);

fn epoch(attempt: u16, point: u32, axis: u8) -> Epoch {
    Epoch {
        round: 0,
        op: 0,
        step: 3,
        attempt,
        point,
        axis,
    }
}

fn pair(link: &Loopback) -> (Fabric<Loopback>, Fabric<Loopback>) {
    let a = Fabric::new(
        link.clone(),
        A,
        S,
        3,
        2,
        &LENS,
        vec![vec![0, 0], vec![1, 1], vec![0, 0]],
    );
    let b = Fabric::new(
        link.clone(),
        B,
        S,
        3,
        2,
        &LENS,
        vec![vec![1, 1], vec![0, 0], vec![0, 0]],
    );
    (a, b)
}

fn halo(epoch: Epoch, id: TransferId, values: &[f64]) -> (Header, Vec<u8>) {
    let mut bytes = Vec::new();
    encode_f64s(values, &mut bytes);
    (
        Header {
            kind: Kind::Halo,
            session: S,
            epoch,
            id: id.0,
            payload_len: bytes.len() as u32,
        },
        bytes,
    )
}

fn grant(epoch: Epoch, count: u32) -> Header {
    Header {
        kind: Kind::Grant,
        session: S,
        epoch,
        id: count,
        payload_len: 0,
    }
}

/// interleave the endpoints until every one reports done; a stall is a failure.
fn drive(fabrics: &mut [&mut Fabric<Loopback>]) -> Result<(), FabricError> {
    for _ in 0..16 {
        let mut done = true;
        for f in fabrics.iter_mut() {
            if f.progress()? == Progress::Pending {
                done = false;
            }
        }
        if done {
            return Ok(());
        }
    }
    panic!("the phase made no progress in 16 rounds");
}

fn open_axis0(a: &mut Fabric<Loopback>, b: &mut Fabric<Loopback>, e: Epoch) {
    a.pack(T0, |buf| buf.copy_from_slice(&[1.0, 2.0, 3.0]))
        .unwrap();
    b.pack(T1, |buf| buf.copy_from_slice(&[-1.0, -2.0, -3.0]))
        .unwrap();
    a.open(PhaseSpec {
        epoch: e,
        sends: &[(T0, B)],
        receives: &[(T1, B)],
    })
    .unwrap();
    b.open(PhaseSpec {
        epoch: e,
        sends: &[(T1, A)],
        receives: &[(T0, A)],
    })
    .unwrap();
}

fn finish_axis0(a: &mut Fabric<Loopback>, b: &mut Fabric<Loopback>) {
    assert_eq!(a.payload(T1).unwrap(), &[-1.0, -2.0, -3.0]);
    assert_eq!(b.payload(T0).unwrap(), &[1.0, 2.0, 3.0]);
    a.mark_unpacked(T1).unwrap();
    b.mark_unpacked(T0).unwrap();
    a.close().unwrap();
    b.close().unwrap();
}

#[test]
fn two_workers_exchange_a_phase_and_drain() {
    let link = Loopback::new();
    let (mut a, mut b) = pair(&link);
    let e = epoch(0, 1, 0);
    open_axis0(&mut a, &mut b, e);
    drive(&mut [&mut a, &mut b]).unwrap();
    finish_axis0(&mut a, &mut b);
    assert_eq!(link.queued(), 0);
    a.shutdown().unwrap();
    b.shutdown().unwrap();
}

#[test]
fn halo_without_grant_rejected() {
    let link = Loopback::new();
    let (_a, mut b) = pair(&link);
    let (h, p) = halo(epoch(0, 1, 0), T0, &[1.0, 2.0, 3.0]);
    link.inject(A, B, h, &p);
    let err = b.service().unwrap_err();
    assert!(err.is_protocol(), "{err}");
}

#[test]
fn wrong_epoch_rejected() {
    let link = Loopback::new();
    let (mut a, mut b) = pair(&link);
    open_axis0(&mut a, &mut b, epoch(0, 1, 0));
    let (h, p) = halo(epoch(1, 1, 0), T0, &[1.0, 2.0, 3.0]);
    link.inject(A, B, h, &p);
    assert!(b.service().unwrap_err().is_protocol());
}

#[test]
fn wrong_length_rejected() {
    let link = Loopback::new();
    let (mut a, mut b) = pair(&link);
    open_axis0(&mut a, &mut b, epoch(0, 1, 0));
    let (h, p) = halo(epoch(0, 1, 0), T0, &[1.0, 2.0]);
    link.inject(A, B, h, &p);
    assert!(b.service().unwrap_err().is_protocol());
}

#[test]
fn header_and_payload_length_disagreement_rejected() {
    let link = Loopback::new();
    let (mut a, mut b) = pair(&link);
    open_axis0(&mut a, &mut b, epoch(0, 1, 0));
    let (mut h, p) = halo(epoch(0, 1, 0), T0, &[1.0, 2.0, 3.0]);
    h.payload_len = 8;
    link.inject(A, B, h, &p);
    assert!(b.service().unwrap_err().is_protocol());
}

#[test]
fn duplicate_halo_rejected() {
    let link = Loopback::new();
    let (mut a, mut b) = pair(&link);
    let e = epoch(0, 1, 0);
    open_axis0(&mut a, &mut b, e);
    drive(&mut [&mut a, &mut b]).unwrap();
    let (h, p) = halo(e, T0, &[1.0, 2.0, 3.0]);
    link.inject(A, B, h, &p);
    assert!(b.service().unwrap_err().is_protocol());
}

#[test]
fn halo_from_the_wrong_peer_rejected() {
    let link = Loopback::new();
    let (mut a, mut b) = pair(&link);
    let e = epoch(0, 1, 0);
    open_axis0(&mut a, &mut b, e);
    let (h, p) = halo(e, T0, &[1.0, 2.0, 3.0]);
    link.inject(C, B, h, &p);
    assert!(b.service().unwrap_err().is_protocol());
}

#[test]
fn grant_count_mismatch_rejected() {
    let link = Loopback::new();
    let (mut a, _b) = pair(&link);
    link.inject(B, A, grant(epoch(0, 1, 0), 2), &[]);
    assert!(a.service().unwrap_err().is_protocol());
}

#[test]
fn grant_for_a_phase_this_worker_never_sends_in_rejected() {
    let link = Loopback::new();
    let (mut a, _b) = pair(&link);
    link.inject(C, A, grant(epoch(0, 1, 0), 1), &[]);
    assert!(a.service().unwrap_err().is_protocol());
}

#[test]
fn grant_tabled_while_result_pending() {
    let link = Loopback::new();
    let (mut a, mut b) = pair(&link);
    let e = epoch(0, 2, 0);
    // a holds its collective result and opens stage 1; b is still waiting for the same result
    // and only services the link.
    a.pack(T0, |buf| buf.copy_from_slice(&[1.0, 2.0, 3.0]))
        .unwrap();
    a.open(PhaseSpec {
        epoch: e,
        sends: &[(T0, B)],
        receives: &[(T1, B)],
    })
    .unwrap();
    assert_eq!(a.progress().unwrap(), Progress::Pending);
    b.service().unwrap();
    assert!(b.grants().is_tabled(A, e));
    // b's result arrives and it opens the same phase: the tabled grant is consumed.
    b.pack(T1, |buf| buf.copy_from_slice(&[-1.0, -2.0, -3.0]))
        .unwrap();
    b.open(PhaseSpec {
        epoch: e,
        sends: &[(T1, A)],
        receives: &[(T0, A)],
    })
    .unwrap();
    drive(&mut [&mut a, &mut b]).unwrap();
    finish_axis0(&mut a, &mut b);
    assert_eq!(b.grants().tabled(A), 0);
    a.shutdown().unwrap();
    b.shutdown().unwrap();
}

#[test]
fn grant_for_the_other_branch_rejected_at_open() {
    let link = Loopback::new();
    let (mut a, mut b) = pair(&link);
    // a took the accept branch into stage 1
    a.pack(T0, |buf| buf.copy_from_slice(&[1.0, 2.0, 3.0]))
        .unwrap();
    a.open(PhaseSpec {
        epoch: epoch(0, 2, 0),
        sends: &[(T0, B)],
        receives: &[(T1, B)],
    })
    .unwrap();
    b.service().unwrap();
    // b's result said rollback
    b.pack(T1, |buf| buf.copy_from_slice(&[0.0; 3])).unwrap();
    let err = b
        .open(PhaseSpec {
            epoch: epoch(0, 0xF0, 0),
            sends: &[(T1, A)],
            receives: &[(T0, A)],
        })
        .unwrap_err();
    assert!(err.is_protocol(), "{err}");
}

#[test]
fn axis_one_grant_survives_axis_zero() {
    let link = Loopback::new();
    let (mut a, mut b) = pair(&link);
    let e0 = epoch(0, 1, 0);
    let e1 = epoch(0, 1, 1);
    // b tables a's grants for both axes before opening either
    link.inject(A, B, grant(e0, 1), &[]);
    link.inject(A, B, grant(e1, 1), &[]);
    b.service().unwrap();
    assert_eq!(b.grants().tabled(A), 2);
    // a opens axis 0 for real; b opens, sends under the tabled axis-0 grant
    a.pack(T0, |buf| buf.copy_from_slice(&[1.0, 2.0, 3.0]))
        .unwrap();
    a.open(PhaseSpec {
        epoch: e0,
        sends: &[(T0, B)],
        receives: &[(T1, B)],
    })
    .unwrap();
    // the real grant duplicates the injected one
    assert!(b.service().unwrap_err().is_protocol());
}

#[test]
fn axis_one_grant_survives_axis_zero_in_a_valid_sequence() {
    let link = Loopback::new();
    let (mut a, mut b) = pair(&link);
    let e0 = epoch(0, 1, 0);
    let e1 = epoch(0, 1, 1);
    open_axis0(&mut a, &mut b, e0);
    drive(&mut [&mut a, &mut b]).unwrap();
    finish_axis0(&mut a, &mut b);
    // a closes axis 0 and opens axis 1 at once; b has not opened axis 1
    a.pack(T2, |buf| buf.copy_from_slice(&[5.0, 6.0])).unwrap();
    a.open(PhaseSpec {
        epoch: e1,
        sends: &[(T2, B)],
        receives: &[(T3, B)],
    })
    .unwrap();
    b.service().unwrap();
    assert!(b.grants().is_tabled(A, e1));
    b.pack(T3, |buf| buf.copy_from_slice(&[-5.0, -6.0]))
        .unwrap();
    b.open(PhaseSpec {
        epoch: e1,
        sends: &[(T3, A)],
        receives: &[(T2, A)],
    })
    .unwrap();
    drive(&mut [&mut a, &mut b]).unwrap();
    assert_eq!(a.payload(T3).unwrap(), &[-5.0, -6.0]);
    assert_eq!(b.payload(T2).unwrap(), &[5.0, 6.0]);
    a.mark_unpacked(T3).unwrap();
    b.mark_unpacked(T2).unwrap();
    a.close().unwrap();
    b.close().unwrap();
    a.shutdown().unwrap();
    b.shutdown().unwrap();
}

/// a peer with no transfer in a point's later phases finishes the point and opens the next
/// one while this worker still opens an empty phase of the earlier point; the next-point
/// grant it tabled stays through that open and is consumed when the next point opens here
#[test]
fn a_peer_one_point_ahead_through_an_empty_phase_is_no_violation() {
    let link = Loopback::new();
    let (mut a, mut b) = pair(&link);
    let p1 = epoch(0, 1, 0);
    let p1_axis1 = epoch(0, 1, 1);
    let p2 = epoch(0, 2, 0);
    open_axis0(&mut a, &mut b, p1);
    drive(&mut [&mut a, &mut b]).unwrap();
    finish_axis0(&mut a, &mut b);
    // b runs through the empty axis-1 phase and opens the next point, granting a
    let empty = |e: Epoch| PhaseSpec {
        epoch: e,
        sends: &[],
        receives: &[],
    };
    b.open(empty(p1_axis1)).unwrap();
    b.close().unwrap();
    b.pack(T1, |buf| buf.copy_from_slice(&[-7.0, -8.0, -9.0]))
        .unwrap();
    b.open(PhaseSpec {
        epoch: p2,
        sends: &[(T1, A)],
        receives: &[(T0, A)],
    })
    .unwrap();
    // a tables that grant, then opens its own empty axis-1 phase of the earlier point
    a.service().unwrap();
    assert!(a.grants().is_tabled(B, p2));
    a.open(empty(p1_axis1)).unwrap();
    a.close().unwrap();
    a.pack(T0, |buf| buf.copy_from_slice(&[7.0, 8.0, 9.0]))
        .unwrap();
    a.open(PhaseSpec {
        epoch: p2,
        sends: &[(T0, B)],
        receives: &[(T1, B)],
    })
    .unwrap();
    drive(&mut [&mut a, &mut b]).unwrap();
    assert_eq!(a.payload(T1).unwrap(), &[-7.0, -8.0, -9.0]);
    assert_eq!(b.payload(T0).unwrap(), &[7.0, 8.0, 9.0]);
    a.mark_unpacked(T1).unwrap();
    b.mark_unpacked(T0).unwrap();
    a.close().unwrap();
    b.close().unwrap();
    a.shutdown().unwrap();
    b.shutdown().unwrap();
}

#[test]
fn local_only_axis_issues_no_grant() {
    let link = Loopback::new();
    let (mut a, _b) = pair(&link);
    a.open(PhaseSpec {
        epoch: epoch(0, 1, 1),
        sends: &[],
        receives: &[],
    })
    .unwrap();
    assert_eq!(link.queued_of_kind(Kind::Grant), 0);
    assert_eq!(a.progress().unwrap(), Progress::Done);
    a.close().unwrap();
}

#[test]
fn posted_buffer_is_leased() {
    let link = Loopback::new();
    let (mut a, _b) = pair(&link);
    a.pack(T0, |buf| buf.fill(1.0)).unwrap();
    assert!(a.pack(T0, |buf| buf.fill(2.0)).unwrap_err().is_protocol());
    // an unpacked send cannot open
    assert!(
        a.open(PhaseSpec {
            epoch: epoch(0, 1, 1),
            sends: &[(T2, B)],
            receives: &[],
        })
        .unwrap_err()
        .is_protocol()
    );
}

#[test]
fn an_abort_frame_surfaces_as_peer_aborted() {
    let link = Loopback::new();
    let (mut a, _b) = pair(&link);
    link.inject(
        B,
        A,
        Header {
            kind: Kind::Abort,
            session: S,
            epoch: Epoch {
                round: 0,
                op: 0,
                step: 0,
                attempt: 0,
                point: Epoch::NO_POINT,
                axis: Epoch::NO_AXIS,
            },
            id: 0,
            payload_len: 3,
        },
        b"nan",
    );
    assert!(matches!(
        a.service().unwrap_err(),
        FabricError::PeerAborted { peer: B, .. }
    ));
}

#[test]
fn a_frame_from_another_session_is_rejected() {
    let link = Loopback::new();
    let (mut a, _b) = pair(&link);
    let mut h = grant(epoch(0, 1, 0), 1);
    h.session = SessionId(1);
    link.inject(B, A, h, &[]);
    assert!(a.service().unwrap_err().is_protocol());
}

/// the session-end barrier over the loopback: both sides say Done and each leaves once it
/// has heard the other.
#[test]
fn finish_exchanges_done_both_ways() {
    let link = Loopback::new();
    let mut a = Fabric::new(
        link.clone(),
        A,
        S,
        2,
        2,
        &LENS,
        vec![vec![0, 0], vec![1, 1]],
    );
    let mut b = Fabric::new(
        link.clone(),
        B,
        S,
        2,
        2,
        &LENS,
        vec![vec![1, 1], vec![0, 0]],
    );
    open_axis0(&mut a, &mut b, epoch(0, 1, 0));
    drive(&mut [&mut a, &mut b]).unwrap();
    finish_axis0(&mut a, &mut b);
    a.begin_finish().unwrap();
    assert_eq!(a.finish_progress().unwrap(), Progress::Pending);
    b.begin_finish().unwrap();
    assert_eq!(b.finish_progress().unwrap(), Progress::Done);
    assert_eq!(a.finish_progress().unwrap(), Progress::Done);
    assert!(a.begin_finish().unwrap_err().is_protocol());
}

/// a Done from a peer this worker still expects a halo from is a protocol error.
#[test]
fn done_from_a_peer_still_owed_a_halo_rejected() {
    let link = Loopback::new();
    let (mut a, mut b) = pair(&link);
    open_axis0(&mut a, &mut b, epoch(0, 1, 0));
    link.inject(
        A,
        B,
        Header {
            kind: Kind::Done,
            session: S,
            epoch: Epoch {
                round: 0,
                op: 0,
                step: 0,
                attempt: 0,
                point: Epoch::NO_POINT,
                axis: Epoch::NO_AXIS,
            },
            id: 0,
            payload_len: 0,
        },
        &[],
    );
    assert!(b.service().unwrap_err().is_protocol());
}

/// a Done from a peer with nothing owed in the open phase is tabled; opening a later phase
/// that exchanges with that peer is refused.
#[test]
fn done_from_an_uninvolved_peer_is_tabled_and_bars_later_phases() {
    let link = Loopback::new();
    let (mut a, _b) = pair(&link);
    a.open(PhaseSpec {
        epoch: epoch(0, 1, 1),
        sends: &[],
        receives: &[],
    })
    .unwrap();
    link.inject(
        C,
        A,
        Header {
            kind: Kind::Done,
            session: S,
            epoch: Epoch {
                round: 0,
                op: 0,
                step: 0,
                attempt: 0,
                point: Epoch::NO_POINT,
                axis: Epoch::NO_AXIS,
            },
            id: 0,
            payload_len: 0,
        },
        &[],
    );
    a.service().unwrap();
    a.close().unwrap();
    // c has finished; a phase that would receive from c is refused
    assert!(
        a.open(PhaseSpec {
            epoch: epoch(0, 2, 0),
            sends: &[],
            receives: &[(T1, C)],
        })
        .unwrap_err()
        .is_protocol()
    );
}

/// a link that holds every frame until released, so this worker's own Done stays queued
/// while every peer's Done has already arrived.
#[derive(Clone)]
struct Held {
    inner: Loopback,
    open: std::rc::Rc<std::cell::Cell<bool>>,
    queue: std::rc::Rc<std::cell::RefCell<Vec<(WorkerId, WorkerId, Header, Vec<u8>)>>>,
}

impl symbi_fabric::Link for Held {
    fn send(
        &self,
        from: WorkerId,
        to: WorkerId,
        header: Header,
        payload: &[u8],
    ) -> Result<(), FabricError> {
        self.queue
            .borrow_mut()
            .push((from, to, header, payload.to_vec()));
        Ok(())
    }
    fn poll(
        &self,
        me: WorkerId,
        payload: &mut Vec<u8>,
    ) -> Result<Option<(WorkerId, Header)>, FabricError> {
        self.inner.poll(me, payload)
    }
    fn drive(&self, _me: WorkerId) -> Result<(), FabricError> {
        if self.open.get() {
            for (from, to, header, payload) in self.queue.borrow_mut().drain(..) {
                self.inner.inject(from, to, header, &payload);
            }
        }
        Ok(())
    }
    fn outbound_pending(&self) -> bool {
        !self.queue.borrow().is_empty()
    }
}

/// every peer's Done is in hand but this worker's own Done has not left the link: finish
/// stays pending until the outbound queue drains.
#[test]
fn finish_waits_for_outbound_drain() {
    let link = Loopback::new();
    let held = Held {
        inner: link.clone(),
        open: std::rc::Rc::new(std::cell::Cell::new(false)),
        queue: std::rc::Rc::new(std::cell::RefCell::new(Vec::new())),
    };
    let mut a = Fabric::new(
        held.clone(),
        A,
        S,
        2,
        2,
        &LENS,
        vec![vec![0, 0], vec![1, 1]],
    );
    link.inject(
        B,
        A,
        Header {
            kind: Kind::Done,
            session: S,
            epoch: Epoch {
                round: 0,
                op: 0,
                step: 0,
                attempt: 0,
                point: Epoch::NO_POINT,
                axis: Epoch::NO_AXIS,
            },
            id: 0,
            payload_len: 0,
        },
        &[],
    );
    a.begin_finish().unwrap();
    assert_eq!(
        a.finish_progress().unwrap(),
        Progress::Pending,
        "own Done still queued"
    );
    assert_eq!(a.finish_progress().unwrap(), Progress::Pending);
    held.open.set(true);
    assert_eq!(a.finish_progress().unwrap(), Progress::Done);
    assert_eq!(
        link.queued_of_kind(Kind::Done),
        1,
        "the Done reached the link"
    );
}

fn pair2(link: &Loopback) -> (Fabric<Loopback>, Fabric<Loopback>) {
    let a = Fabric::new(
        link.clone(),
        A,
        S,
        2,
        2,
        &LENS,
        vec![vec![0, 0], vec![1, 1]],
    );
    let b = Fabric::new(
        link.clone(),
        B,
        S,
        2,
        2,
        &LENS,
        vec![vec![1, 1], vec![0, 0]],
    );
    (a, b)
}

/// drive a collective on both endpoints until both hold the result.
fn run_collective(
    a: &mut Fabric<Loopback>,
    b: &mut Fabric<Loopback>,
    kind: OpKind,
    va: u64,
    vb: u64,
) -> (u64, u64) {
    a.begin_collective(kind, va).unwrap();
    b.begin_collective(kind, vb).unwrap();
    let (mut ra, mut rb) = (None, None);
    for _ in 0..16 {
        if ra.is_none() {
            ra = a.collective_progress().unwrap();
        }
        if rb.is_none() {
            rb = b.collective_progress().unwrap();
        }
        if ra.is_some() && rb.is_some() {
            return (ra.unwrap(), rb.unwrap());
        }
    }
    panic!("the collective made no progress");
}

#[test]
fn min_broadcasts_the_smaller_candidate_as_bits() {
    let link = Loopback::new();
    let (mut a, mut b) = pair2(&link);
    let (ra, rb) = run_collective(
        &mut a,
        &mut b,
        OpKind::Min,
        0.25f64.to_bits(),
        0.125f64.to_bits(),
    );
    assert_eq!(f64::from_bits(ra), 0.125);
    assert_eq!(ra, rb);
    let (ra, rb) = run_collective(&mut a, &mut b, OpKind::Any, 0, 1);
    assert_eq!((ra, rb), (1, 1));
    let (ra, rb) = run_collective(&mut a, &mut b, OpKind::Any, 0, 0);
    assert_eq!((ra, rb), (0, 0));
    let (ra, _) = run_collective(&mut a, &mut b, OpKind::CheckpointOpen, 1, 0);
    assert_eq!(ra, 0);
}

#[test]
fn flag_reduction_preserves_independent_bits_on_both_peers() {
    let link = Loopback::new();
    let (mut a, mut b) = pair2(&link);
    for (left, right) in [(0, 0), (0, 2), (1, 0), (2, 1), (3, 3), (1 << 63, 5)] {
        let result = run_collective(&mut a, &mut b, OpKind::BitOr, left, right);
        assert_eq!(result, (left | right, left | right));
    }
    assert_eq!(run_collective(&mut a, &mut b, OpKind::Any, 2, 4), (1, 1));
}

#[test]
fn an_invalid_min_candidate_is_refused_locally() {
    let link = Loopback::new();
    let (mut a, _b) = pair2(&link);
    assert!(
        a.begin_collective(OpKind::Min, f64::NAN.to_bits())
            .unwrap_err()
            .is_protocol()
    );
    assert!(
        a.begin_collective(OpKind::Min, 0.0f64.to_bits())
            .unwrap_err()
            .is_protocol()
    );
}

#[test]
fn a_result_for_an_unexpected_op_is_rejected() {
    let link = Loopback::new();
    let (_a, mut b) = pair2(&link);
    let mut payload = [0u8; 9];
    payload[0] = OpKind::Any as u8;
    link.inject(
        A,
        B,
        Header {
            kind: Kind::Result,
            session: S,
            epoch: Epoch {
                round: 0,
                op: 0,
                step: 0,
                attempt: 0,
                point: Epoch::NO_POINT,
                axis: Epoch::NO_AXIS,
            },
            id: 0,
            payload_len: 9,
        },
        &payload,
    );
    assert!(b.service().unwrap_err().is_protocol());
}

#[test]
fn a_contribution_two_ops_ahead_is_rejected() {
    let link = Loopback::new();
    let (mut a, _b) = pair2(&link);
    let mut payload = [0u8; 9];
    payload[0] = OpKind::Any as u8;
    let contribute = |op| Header {
        kind: Kind::Contribute,
        session: S,
        epoch: Epoch {
            round: 0,
            op: 0,
            step: 0,
            attempt: 0,
            point: Epoch::NO_POINT,
            axis: Epoch::NO_AXIS,
        },
        id: op,
        payload_len: 9,
    };
    // one ahead is tabled
    link.inject(B, A, contribute(1), &payload);
    a.service().unwrap();
    // two ahead is refused
    link.inject(B, A, contribute(2), &payload);
    assert!(a.service().unwrap_err().is_protocol());
}

/// a grant arriving while this worker's collective is pending is tabled, and consumed once
/// the result lets the worker open the phase.
#[test]
fn a_grant_during_a_pending_collective_is_tabled() {
    let link = Loopback::new();
    let (mut a, mut b) = pair2(&link);
    b.begin_collective(OpKind::Any, 0).unwrap();
    assert_eq!(b.collective_progress().unwrap(), None);
    let e = epoch(0, 1, 0);
    link.inject(A, B, grant(e, 1), &[]);
    assert_eq!(b.collective_progress().unwrap(), None);
    assert!(b.grants().is_tabled(A, e));
    a.begin_collective(OpKind::Any, 0).unwrap();
    assert_eq!(a.collective_progress().unwrap(), Some(0));
    assert_eq!(b.collective_progress().unwrap(), Some(0));
    b.pack(T1, |buf| buf.fill(1.0)).unwrap();
    b.open(PhaseSpec {
        epoch: e,
        sends: &[(T1, A)],
        receives: &[(T0, A)],
    })
    .unwrap();
    assert_eq!(b.progress().unwrap(), Progress::Pending);
    assert!(
        !b.grants().is_tabled(A, e),
        "the grant was consumed at open"
    );
}

#[test]
fn finish_refuses_with_a_collective_pending() {
    let link = Loopback::new();
    let (mut a, _b) = pair2(&link);
    a.begin_collective(OpKind::Any, 0).unwrap();
    assert!(a.begin_finish().unwrap_err().is_protocol());
}

/// a link whose byte count rises on every drive while no frame ever completes: a peer that
/// trickles a frame forever.
#[derive(Default)]
struct Restless {
    moved: Cell<u64>,
}

impl Link for Restless {
    fn send(&self, _: WorkerId, _: WorkerId, _: Header, _: &[u8]) -> Result<(), FabricError> {
        Ok(())
    }

    fn poll(
        &self,
        _: WorkerId,
        _: &mut Vec<u8>,
    ) -> Result<Option<(WorkerId, Header)>, FabricError> {
        Ok(None)
    }

    fn drive(&self, _: WorkerId) -> Result<(), FabricError> {
        self.moved.set(self.moved.get() + 1);
        Ok(())
    }

    fn bytes_moved(&self) -> u64 {
        self.moved.get()
    }
}

fn is_deadline(e: &FabricError) -> bool {
    matches!(e, FabricError::Deadline { .. })
}

/// a wait whose every pass moves bytes runs without pausing, and its deadline still ends it.
#[test]
fn the_deadline_ends_a_wait_whose_every_pass_advances() {
    let mut a = Fabric::new(
        Restless::default(),
        A,
        S,
        2,
        2,
        &LENS,
        vec![vec![0, 0], vec![1, 1]],
    );
    a.open(PhaseSpec {
        epoch: epoch(0, 1, 0),
        sends: &[],
        receives: &[(T1, B)],
    })
    .unwrap();
    let start = Instant::now();
    let err = a.wait(Duration::from_millis(100)).unwrap_err();
    assert!(is_deadline(&err), "{err}");
    assert!(start.elapsed() < Duration::from_secs(2));
    let st = a.stats();
    assert!(
        st.advancing_passes > 0,
        "the link never reported progress; the gate is vacuous"
    );
    assert_eq!(st.idle_pauses, 0, "a pass that moved bytes paused");
}

/// a send held back by a missing grant is pending work: no byte moves and no state changes,
/// so every waiting pass pauses.
#[test]
fn pending_work_alone_pauses_every_pass() {
    let link = Loopback::new();
    let (mut a, _b) = pair(&link);
    a.pack(T0, |buf| buf.fill(1.0)).unwrap();
    a.open(PhaseSpec {
        epoch: epoch(0, 1, 0),
        sends: &[(T0, B)],
        receives: &[],
    })
    .unwrap();
    let err = a.wait(Duration::from_millis(50)).unwrap_err();
    assert!(is_deadline(&err), "{err}");
    let st = a.stats();
    assert!(st.grant_waits > 0, "the send never waited for its grant");
    assert!(st.idle_pauses > 0);
    assert_eq!(
        st.advancing_passes, 0,
        "a pass with only pending work counted as progress"
    );
}


/// drive an assembled collective on both endpoints until both hold the result.
fn run_assemble(
    a: &mut Fabric<Loopback>,
    b: &mut Fabric<Loopback>,
    len: u64,
    ea: &[(u64, u64)],
    eb: &[(u64, u64)],
) -> Result<(Vec<u64>, Vec<u64>), FabricError> {
    a.begin_assemble(len, ea)?;
    b.begin_assemble(len, eb)?;
    let (mut ra, mut rb) = (None, None);
    for _ in 0..16 {
        if ra.is_none() {
            ra = a.collective_vec_progress()?;
        }
        if rb.is_none() {
            rb = b.collective_vec_progress()?;
        }
        if let (Some(ra), Some(rb)) = (&ra, &rb) {
            return Ok((ra.clone(), rb.clone()));
        }
    }
    panic!("the assembled collective made no progress");
}

#[test]
fn an_assembled_vector_places_every_supplied_value_and_marks_the_rest_absent() {
    let link = Loopback::new();
    let (mut a, mut b) = pair2(&link);
    let (ra, rb) = run_assemble(
        &mut a,
        &mut b,
        5,
        &[(0, 1.5f64.to_bits()), (3, (-2.0f64).to_bits())],
        &[(1, 0.25f64.to_bits())],
    )
    .unwrap();
    assert_eq!(ra, rb, "every worker holds the same vector");
    assert_eq!(ra, vec![1.5f64.to_bits(), 0.25f64.to_bits(), ABSENT, (-2.0f64).to_bits(), ABSENT]);
    // the scalar collectives keep their sequence after an assembled one
    let (ra, rb) = run_collective(&mut a, &mut b, OpKind::Any, 0, 1);
    assert_eq!((ra, rb), (1, 1));
}

#[test]
fn an_index_supplied_by_two_workers_is_a_protocol_error() {
    let link = Loopback::new();
    let (mut a, mut b) = pair2(&link);
    let err = run_assemble(&mut a, &mut b, 3, &[(2, 1.0f64.to_bits())], &[(2, 1.0f64.to_bits())]).unwrap_err();
    assert!(err.is_protocol(), "{err:?}");
}

#[test]
fn an_index_beyond_the_declared_length_is_refused_locally() {
    let link = Loopback::new();
    let (mut a, _b) = pair2(&link);
    assert!(a.begin_assemble(3, &[(3, 0)]).unwrap_err().is_protocol());
}

// a deposit leaves each worker's words with the coordinator and returns the or of the flags
// to both: the coordinator holds every deposit by worker until it takes them, the other worker
// holds none, and a second deposit before the take appends
#[test]
fn a_deposit_stays_with_the_coordinator_and_returns_the_flags() {
    let link = Loopback::new();
    let (mut a, mut b) = pair2(&link);
    let deposit = |a: &mut Fabric<Loopback>, b: &mut Fabric<Loopback>, fa: u64, wa: &[u64], fb: u64, wb: &[u64]| {
        a.begin_deposit(fa, wa).unwrap();
        b.begin_deposit(fb, wb).unwrap();
        let (mut ra, mut rb) = (None, None);
        for _ in 0..8 {
            if ra.is_none() {
                ra = a.collective_progress().unwrap();
            }
            if rb.is_none() {
                rb = b.collective_progress().unwrap();
            }
        }
        (ra.expect("the coordinator's result"), rb.expect("the worker's result"))
    };
    let odd = [0x7ff0_0000_0000_0001, u64::MAX, (-0.0f64).to_bits()];
    assert_eq!(deposit(&mut a, &mut b, 0b01, &[7, 8], 0b100, &odd), (0b101, 0b101));
    assert_eq!(deposit(&mut a, &mut b, 0, &[], 0, &[9]), (0, 0));
    assert_eq!(a.take_deposits(), vec![vec![7, 8], vec![odd[0], odd[1], odd[2], 9]]);
    assert_eq!(b.take_deposits(), vec![Vec::<u64>::new(), Vec::new()]);
    assert_eq!(deposit(&mut a, &mut b, 0, &[], 0, &[]), (0, 0));
    assert_eq!(a.take_deposits(), vec![Vec::<u64>::new(), Vec::new()], "the take emptied the table");
    assert!(a.begin_collective(OpKind::Deposit, 1).unwrap_err().is_protocol());
}

/// the frame that carries `words` assembled words exactly: 9 bytes of kind and length and 16
/// per (index, word) pair in a contribution, which bounds the dense result as well
fn frame_of(words: u64) -> usize {
    9 + 16 * words as usize
}

#[test]
fn assembled_windows_tile_the_vector_at_the_frame_bound() {
    // an exact boundary: every window full
    assert_eq!(assemble_windows(12, frame_of(4)).unwrap(), vec![0..4, 4..8, 8..12]);
    // a partial final window holds the remainder
    assert_eq!(assemble_windows(10, frame_of(4)).unwrap(), vec![0..4, 4..8, 8..10]);
    // one byte short of a word narrows the window by one
    assert_eq!(assemble_windows(6, frame_of(3) - 1).unwrap(), vec![0..2, 2..4, 4..6]);
    // a vector of no words has no window; a frame that carries no word is refused
    assert!(assemble_windows(0, frame_of(4)).unwrap().is_empty());
    assert!(assemble_windows(5, frame_of(1) - 1).unwrap_err().contains("carries no assembled word"));
}

/// replay `entries_a` and `entries_b` window by window over two in-process workers: the dense
/// vectors both hold, concatenated
fn windowed(len: u64, frame: usize, entries_a: &[(u64, u64)], entries_b: &[(u64, u64)]) -> (Vec<u64>, Vec<u64>) {
    let link = Loopback::new();
    let (mut a, mut b) = pair2(&link);
    let (mut da, mut db) = (Vec::new(), Vec::new());
    let windows = assemble_windows(len, frame).unwrap();
    for window in &windows {
        let (wa, wb) = (window_entries(entries_a, window), window_entries(entries_b, window));
        // each window's contribution fits the bound it was cut for
        assert!(9 + 16 * wa.len() <= frame && 9 + 16 * wb.len() <= frame);
        let (ra, rb) = run_assemble(&mut a, &mut b, window.end - window.start, &wa, &wb).unwrap();
        da.extend(ra);
        db.extend(rb);
    }
    (da, db)
}

#[test]
fn a_windowed_assembly_reproduces_every_word_through_small_frames() {
    // records of seven words from two tiles, with bit patterns a float codec would disturb: a
    // signalling nan, a negative zero, the largest word below the absent marker
    let words = |base: u64, n: u64| -> Vec<u64> {
        (0..n)
            .map(|k| match k % 4 {
                0 => 0x7ff0_0000_0000_0001,
                1 => (-0.0f64).to_bits(),
                2 => u64::MAX - 1,
                _ => base + k,
            })
            .collect()
    };
    for (len_a, len_b, frame) in [
        // an exact boundary: 28 words in windows of 7
        (14, 14, frame_of(7)),
        // a partial final window: 31 words in windows of 4
        (17, 14, frame_of(4)),
        // an empty contributor: worker a supplies nothing
        (0, 23, frame_of(5)),
    ] {
        let a: Vec<(u64, u64)> = words(1000, len_a).into_iter().enumerate().map(|(i, w)| (i as u64, w)).collect();
        let b: Vec<(u64, u64)> =
            words(2000, len_b).into_iter().enumerate().map(|(i, w)| (len_a + i as u64, w)).collect();
        let want: Vec<u64> = a.iter().chain(&b).map(|e| e.1).collect();
        let len = len_a + len_b;
        assert!(assemble_windows(len, frame).unwrap().len() > 1, "the bound leaves one window; the arm is vacuous");
        let (da, db) = windowed(len, frame, &a, &b);
        assert_eq!(da, want, "worker a's vector ({len_a} + {len_b} words, frame {frame})");
        assert_eq!(db, want, "worker b's vector ({len_a} + {len_b} words, frame {frame})");
    }
}

/// a table whose phase 1 repeats: prime 0, the iterative solve 1, the stage 2 (the accept point),
/// post-step 3, rollback 4, its audit 5, the checkpoint audit 6
fn iterative_rules() -> symbi_fabric::PhaseRules {
    let mut init_only = vec![false; 7];
    init_only[0] = true;
    let mut iterative = vec![false; 7];
    iterative[1] = true;
    symbi_fabric::PhaseRules {
        skippable: vec![false, true, false, true, true, true, true],
        init_only,
        iterative,
        accept: 2,
        post_step: 3,
        rollback: 4,
        rollback_audit: 5,
        checkpoint_audit: 6,
    }
}

/// the pair under the iterative rules, the solve's exchanges of kinds 0 and 1 each sending one
/// transfer per axis to the peer
fn iterative_pair(link: &Loopback) -> (Fabric<Loopback>, Fabric<Loopback>) {
    let (a, b) = pair(link);
    let to = |peer: usize| -> Vec<Vec<u32>> { (0..3).map(|p| if p == peer { vec![1, 1] } else { vec![0, 0] }).collect() };
    let a = (0..2u8).fold(a.with_phase_rules(iterative_rules()), |f, kind| f.with_pass_counts(1, kind, to(1)));
    let b = (0..2u8).fold(b.with_phase_rules(iterative_rules()), |f, kind| f.with_pass_counts(1, kind, to(0)));
    (a, b)
}

fn pass(round: u32, op: u8, axis: u8) -> Epoch {
    Epoch { step: 3, attempt: 0, point: 1, round, op, axis }
}

/// one exchange of both axes at `e0` (its axis-0 epoch): the values name the pass and the exchange,
/// so a payload left over from another one would show
fn exchange_both_axes(a: &mut Fabric<Loopback>, b: &mut Fabric<Loopback>, e0: Epoch) {
    let tag = f64::from(e0.round) * 10.0 + f64::from(e0.op);
    for (axis, (ta, tb), len) in [(0u8, (T0, T1), 3usize), (1, (T2, T3), 2)] {
        let e = Epoch { axis, ..e0 };
        let va: Vec<f64> = (0..len).map(|i| tag + i as f64 * 0.1).collect();
        let vb: Vec<f64> = va.iter().map(|v| -v).collect();
        a.pack(ta, |buf| buf.copy_from_slice(&va)).unwrap();
        b.pack(tb, |buf| buf.copy_from_slice(&vb)).unwrap();
        a.open(PhaseSpec { epoch: e, sends: &[(ta, B)], receives: &[(tb, B)] }).unwrap();
        b.open(PhaseSpec { epoch: e, sends: &[(tb, A)], receives: &[(ta, A)] }).unwrap();
        drive(&mut [a, b]).unwrap();
        assert_eq!(a.payload(tb).unwrap(), &vb[..], "{e:?}");
        assert_eq!(b.payload(ta).unwrap(), &va[..], "{e:?}");
        a.mark_unpacked(tb).unwrap();
        b.mark_unpacked(ta).unwrap();
        a.close().unwrap();
        b.close().unwrap();
    }
}

#[test]
fn an_iterative_point_carries_more_exchanges_than_the_point_bytes_could_name() {
    let link = Loopback::new();
    let (mut a, mut b) = iterative_pair(&link);
    // 300 passes of two exchanges: 600 exchanges inside one point, past the 255 point bytes
    for round in 0..300u32 {
        for op in 0..2u8 {
            exchange_both_axes(&mut a, &mut b, pass(round, op, 0));
        }
    }
    exchange_both_axes(&mut a, &mut b, Epoch::at(3, 0, 2, 0));
    assert_eq!(link.queued(), 0);
    a.shutdown().unwrap();
    b.shutdown().unwrap();
}

#[test]
fn a_halo_of_the_previous_exchange_of_an_iterative_point_is_refused() {
    let link = Loopback::new();
    let (mut a, mut b) = iterative_pair(&link);
    exchange_both_axes(&mut a, &mut b, pass(7, 0, 0));
    open_axis0(&mut a, &mut b, pass(7, 1, 0));
    let (h, p) = halo(pass(7, 0, 0), T0, &[1.0, 2.0, 3.0]);
    link.inject(A, B, h, &p);
    assert!(b.service().unwrap_err().is_protocol(), "a stale exchange's halo was accepted");
}

#[test]
fn a_pass_at_a_point_that_does_not_repeat_is_refused_at_open() {
    let link = Loopback::new();
    let (a, _) = pair(&link);
    let mut a = a.with_phase_rules(iterative_rules());
    a.pack(T0, |buf| buf.copy_from_slice(&[1.0, 2.0, 3.0])).unwrap();
    let opened = a.open(PhaseSpec { epoch: Epoch { round: 1, ..Epoch::at(3, 0, 2, 0) }, sends: &[(T0, B)], receives: &[(T1, B)] });
    let err = opened.expect_err("a stage opened with a pass");
    assert!(format!("{err:?}").contains("does not repeat"), "{err:?}");
}

#[test]
fn a_grant_for_an_exchange_kind_the_point_does_not_carry_is_refused() {
    let link = Loopback::new();
    let (_, mut b) = iterative_pair(&link);
    // kind 3 (op 3) is no exchange of the solve
    link.inject(A, B, grant(pass(0, 3, 0), 1), &[]);
    let err = b.service().unwrap_err();
    assert!(err.is_protocol() && format!("{err:?}").contains("exchange kind outside the table"), "{err:?}");
}


/// two endpoints over a real stream: every strip of a phase leaves in the pass that holds the
/// peer's grant, and the receiver takes every strip that has arrived in one pass. the strips are
/// payload frames, which the stream link carries one at a time per peer
#[test]
fn every_strip_of_a_phase_crosses_a_stream_in_one_pass_each_way() {
    use std::net::{TcpListener, TcpStream};
    use symbi_fabric::{HEADER_LEN, TcpLink};
    const STRIPS: usize = 32;
    const WORDS: usize = 64;
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let theirs = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (mine, _) = listener.accept().unwrap();
    let arriving = theirs.try_clone().unwrap();
    let (link_a, link_b) = (TcpLink::new(A, 2, WORDS * 8), TcpLink::new(B, 2, WORDS * 8));
    link_a.attach(B, mine).unwrap();
    link_b.attach(A, theirs).unwrap();
    let lens = [WORDS; STRIPS];
    let mut a = Fabric::new(link_a, A, S, 2, 1, &lens, vec![vec![0], vec![STRIPS as u32]]);
    let mut b = Fabric::new(link_b, B, S, 2, 1, &lens, vec![vec![0], vec![0]]);
    let e = epoch(0, 1, 0);
    let ids: Vec<TransferId> = (0..STRIPS as u32).map(TransferId).collect();
    for id in &ids {
        a.pack(*id, |buf| buf.iter_mut().enumerate().for_each(|(ii, v)| *v = (id.0 as usize * WORDS + ii) as f64)).unwrap();
    }
    let sends: Vec<(TransferId, WorkerId)> = ids.iter().map(|id| (*id, B)).collect();
    let receives: Vec<(TransferId, WorkerId)> = ids.iter().map(|id| (*id, A)).collect();
    b.open(PhaseSpec { epoch: e, sends: &[], receives: &receives }).unwrap();
    assert_eq!(b.progress().unwrap(), Progress::Pending);
    a.open(PhaseSpec { epoch: e, sends: &sends, receives: &[] }).unwrap();
    // the sender's passes until the grant has arrived: the strips leave together in that pass
    let start = Instant::now();
    loop {
        let progress = a.progress().unwrap();
        let sent = a.stats().halo_frames_sent;
        assert!(sent == 0 || sent == STRIPS as u64, "{sent} of {STRIPS} strips left in one pass");
        if sent > 0 {
            assert_eq!(progress, Progress::Done, "the stream took every strip");
            break;
        }
        assert!(start.elapsed() < Duration::from_secs(5), "the grant never arrived");
        std::thread::yield_now();
    }
    // every strip is in the receiver's socket before its next pass
    let mut seen = vec![0u8; STRIPS * (HEADER_LEN + WORDS * 8)];
    while arriving.peek(&mut seen).map_or(0, |n| n) < seen.len() {
        assert!(start.elapsed() < Duration::from_secs(5), "the strips never arrived");
        std::thread::yield_now();
    }
    assert_eq!(b.stats().halo_frames_received, 0);
    assert_eq!(b.progress().unwrap(), Progress::Done, "one pass took {} of {STRIPS} strips", b.stats().halo_frames_received);
    for id in &ids {
        let want: Vec<f64> = (0..WORDS).map(|ii| (id.0 as usize * WORDS + ii) as f64).collect();
        assert_eq!(b.payload(*id).unwrap(), &want[..]);
        b.mark_unpacked(*id).unwrap();
    }
    a.close().unwrap();
    b.close().unwrap();
}

/// the axis-0 phase with both transfers held in `element`, the strip `values` sent each way;
/// the payload bytes each endpoint handed to the link and the frames it sent
fn strip_bytes(element: Element, values: [f64; 3]) -> (u64, u64) {
    let link = Loopback::new();
    let (a, b) = pair(&link);
    let (mut a, mut b) = (a.with_elements(&[element; 4]), b.with_elements(&[element; 4]));
    let e = epoch(0, 0, 0);
    match element {
        Element::F64 => {
            a.pack_as::<f64>(T0, |buf| buf.copy_from_slice(&values)).unwrap();
            b.pack_as::<f64>(T1, |buf| buf.copy_from_slice(&values)).unwrap();
        }
        Element::F32 => {
            a.pack_as::<f32>(T0, |buf| buf.copy_from_slice(&values.map(|v| v as f32))).unwrap();
            b.pack_as::<f32>(T1, |buf| buf.copy_from_slice(&values.map(|v| v as f32))).unwrap();
        }
    }
    a.open(PhaseSpec { epoch: e, sends: &[(T0, B)], receives: &[(T1, B)] }).unwrap();
    b.open(PhaseSpec { epoch: e, sends: &[(T1, A)], receives: &[(T0, A)] }).unwrap();
    drive(&mut [&mut a, &mut b]).unwrap();
    match element {
        Element::F64 => assert_eq!(b.payload_as::<f64>(T0).unwrap(), &values),
        Element::F32 => {
            let got: Vec<u32> = b.payload_as::<f32>(T0).unwrap().iter().map(|v| v.to_bits()).collect();
            assert_eq!(got, values.map(|v| (v as f32).to_bits()), "the f32 strip arrived as other bits");
            // the element a transfer carries is the one it is read as
            let refused = b.payload_as::<f64>(T0).unwrap_err().to_string();
            assert!(refused.contains("read as f64 values; it carries f32"), "{refused}");
        }
    }
    (a.stats().halo_payload_bytes_sent, a.stats().halo_frames_sent)
}

#[test]
fn a_strip_takes_four_bytes_a_value_in_single_precision_and_eight_in_double() {
    // values no single-precision number holds exactly, so a strip widened on the way differs
    let values = [0.1, -2.0 / 3.0, 1.0e-3];
    let (wide, wide_frames) = strip_bytes(Element::F64, values);
    let (narrow, narrow_frames) = strip_bytes(Element::F32, values);
    assert_eq!((wide_frames, narrow_frames), (1, 1), "one halo frame a strip");
    assert_eq!(wide, 8 * values.len() as u64, "the f64 strip's payload");
    assert_eq!(narrow, 4 * values.len() as u64, "the f32 strip's payload");
    assert_eq!(symbi_fabric::HEADER_LEN, 44, "the header a frame adds to either payload");
}

#[test]
fn a_pack_or_a_frame_of_another_element_is_refused_by_name() {
    let link = Loopback::new();
    let (a, b) = pair(&link);
    let (mut a, mut b) = (a.with_elements(&[Element::F32; 4]), b.with_elements(&[Element::F32; 4]));
    let refused = a.pack(T0, |buf| buf.fill(1.0)).unwrap_err().to_string();
    assert!(refused.contains("pack of f64 values") && refused.contains("carries f32"), "{refused}");
    // a peer that sends the strip as f64: twice the bytes the receiver's transfer holds
    let e = epoch(0, 0, 0);
    a.pack_as::<f32>(T0, |buf| buf.fill(1.0)).unwrap();
    b.pack_as::<f32>(T1, |buf| buf.fill(2.0)).unwrap();
    a.open(PhaseSpec { epoch: e, sends: &[(T0, B)], receives: &[(T1, B)] }).unwrap();
    let (header, bytes) = halo(e, T1, &[2.0, 2.0, 2.0]);
    link.inject(B, A, header, &bytes);
    let mut refused = None;
    for _ in 0..8 {
        if let Err(e) = a.progress() {
            refused = Some(e.to_string());
            break;
        }
    }
    let refused = refused.expect("the f64 frame for an f32 transfer is refused");
    assert!(refused.contains("carries 24 bytes for 3 f32 values"), "{refused}");
}
