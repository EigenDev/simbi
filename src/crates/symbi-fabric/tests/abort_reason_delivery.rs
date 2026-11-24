// =============================================================================
// abort_reason_delivery.rs
//
// a worker's parting abort reaches its peer with its reason whatever the
// reason's length: the link carries payloads up to a bound fixed by the
// session's largest strip, and a reason longer than the bound is sent as its
// leading part, cut at a character boundary. two fabrics in one process share
// a connected socket pair whose bound is far under the reason's length.
//
// usage:
//   cargo test -p symbi-fabric --test abort_reason_delivery
// =============================================================================

use std::net::{TcpListener, TcpStream};
use std::time::Duration;
use symbi_fabric::tcp::TcpLink;
use symbi_fabric::{Fabric, FabricError, SessionId, WorkerId};

const BOUND: usize = 96;

fn connected() -> (Fabric<TcpLink>, Fabric<TcpLink>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let dialed = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (accepted, _) = listener.accept().unwrap();
    let fabric = |me: WorkerId, peer: WorkerId, stream| {
        let link = TcpLink::new(me, 2, BOUND);
        link.attach(peer, stream).unwrap();
        Fabric::new(link, me, SessionId(7), 2, 1, &[], vec![vec![0], vec![0]])
    };
    (fabric(WorkerId(0), WorkerId(1), accepted), fabric(WorkerId(1), WorkerId(0), dialed))
}

fn reason_seen_by_the_peer(reason: &str) -> String {
    let (mut leaving, mut peer) = connected();
    leaving.abort(reason);
    drop(leaving);
    std::thread::sleep(Duration::from_millis(100));
    match peer.service() {
        Err(FabricError::PeerAborted { peer: WorkerId(0), detail, .. }) => detail,
        other => panic!("the peer of an aborting worker saw {other:?} in place of the abort and its reason"),
    }
}

#[test]
fn a_reason_longer_than_the_links_payload_bound_arrives_as_its_leading_part() {
    let reason = format!("the retry guard differs across the workers: {}", "here and there ".repeat(40));
    assert!(reason.len() > 4 * BOUND, "the reason fits the link; the fixture exercises no cut");
    let seen = reason_seen_by_the_peer(&reason);
    assert_eq!(seen, reason[..BOUND], "the peer holds another part of the reason");
}

#[test]
fn a_cut_reason_ends_on_a_character_boundary() {
    // three-byte characters behind one single-byte character: the bound falls inside a character
    let reason = "\u{20ac}".repeat(BOUND);
    assert_eq!((BOUND - 1) % 3, 2);
    let shifted = format!("a{reason}");
    let seen = reason_seen_by_the_peer(&shifted);
    assert_eq!(seen, shifted[..BOUND - 2], "the cut fell inside a character or short of the last whole one");
}

#[test]
fn a_reason_within_the_bound_arrives_whole() {
    let reason = "the session does not start";
    assert_eq!(reason_seen_by_the_peer(reason), reason);
}

/// three fabrics in one process, every pair joined by its own socket pair
fn three_connected() -> Vec<Fabric<TcpLink>> {
    let links: Vec<TcpLink> = (0..3).map(|me| TcpLink::new(WorkerId(me), 3, BOUND)).collect();
    for (low, high) in [(0usize, 1usize), (0, 2), (1, 2)] {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let dialed = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (accepted, _) = listener.accept().unwrap();
        links[low].attach(WorkerId(high as u32), accepted).unwrap();
        links[high].attach(WorkerId(low as u32), dialed).unwrap();
    }
    links
        .into_iter()
        .enumerate()
        .map(|(me, link)| Fabric::new(link, WorkerId(me as u32), SessionId(7), 3, 1, &[], vec![vec![0], vec![0], vec![0]]))
        .collect()
}

// one worker states its reason and leaves; a second, having heard it, leaves without a word.
// the third, whose links hold the reason from one peer and a closed stream from the other, ends
// on the reason, whichever of the two peers its link reads first
#[test]
fn a_stated_reason_outranks_another_peers_closed_stream() {
    let reason = "the seed of this worker's tiles failed";
    for (stating, silent, waiting) in [(1usize, 2usize, 0usize), (1, 0, 2), (2, 0, 1), (0, 1, 2)] {
        let mut fabrics: Vec<Option<Fabric<TcpLink>>> = three_connected().into_iter().map(Some).collect();
        let mut leaving = fabrics[stating].take().unwrap();
        leaving.abort(reason);
        drop(leaving);
        drop(fabrics[silent].take());
        std::thread::sleep(Duration::from_millis(100));
        let mut left = fabrics[waiting].take().unwrap();
        match left.service() {
            Err(FabricError::PeerAborted { peer, detail, .. }) => assert_eq!((peer, detail.as_str()), (WorkerId(stating as u32), reason)),
            other => panic!("with worker {stating} stating its reason and worker {silent} closing, worker {waiting} saw {other:?}"),
        }
    }
}
