// =============================================================================
// neighbor_words.rs
//
// direct, bounded exchanges between changing subsets of a TCP mesh.
// the coordinator sits out the first exchange and joins the second.
//
// usage:
//   cargo test -p symbi-fabric --test neighbor_words
// =============================================================================
use std::net::{TcpListener, TcpStream};
use std::time::Duration;
use symbi_fabric::{Fabric, Loopback, SessionId, TcpLink, WorkerId};

#[test]
fn asymmetric_windows_preserve_bits_and_skip_idle_peers() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let mut sockets: [Vec<(WorkerId, TcpStream)>; 3] = Default::default();
    for ii in 0..3 {
        for jj in ii + 1..3 {
            let stream = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
            sockets[ii].push((WorkerId(jj as u32), stream));
            sockets[jj].push((WorkerId(ii as u32), listener.accept().unwrap().0));
        }
    }
    std::thread::scope(|scope| {
        for (rr, peers) in sockets.into_iter().enumerate() {
            scope.spawn(move || {
                let me = WorkerId(rr as u32);
                let link = TcpLink::new(me, 3, 256 + rr * 128);
                for (peer, stream) in peers {
                    link.attach(peer, stream).unwrap();
                }
                let mut fabric = Fabric::new(link, me, SessionId(52), 3, 1, &[], vec![vec![0]; 3]);
                fabric.enable_neighbors().unwrap();
                let wait = Duration::from_secs(5);
                let data: Vec<_> = (0..97).map(|ii| u64::MAX - ii).collect();
                let mut packets = match rr {
                    1 => vec![(WorkerId(2), data.clone())],
                    2 => vec![(WorkerId(1), vec![])],
                    _ => vec![],
                };
                fabric.exchange_words(&mut packets, wait).unwrap();
                assert_eq!(fabric.stats().halo_frames_sent, if rr == 0 { 0 } else { 5 });
                assert_eq!(fabric.stats().halo_payload_bytes_sent, [0, 98 * 8, 8][rr]);
                match rr {
                    1 => assert!(packets[0].1.is_empty()),
                    2 => assert_eq!(packets[0].1, data),
                    _ => assert!(packets.is_empty()),
                }
                let mut packets: Vec<_> = (0..3)
                    .map(WorkerId)
                    .filter(|&p| p != me)
                    .map(|p| (p, vec![me.0 as u64; p.0 as usize + 1]))
                    .collect();
                fabric.exchange_words(&mut packets, wait).unwrap();
                for (peer, words) in packets {
                    assert_eq!(words, vec![peer.0 as u64; rr + 1]);
                }
                fabric.finish(wait).unwrap();
            });
        }
    });
}

#[test]
fn refuses_shared_slots_and_malformed_peer_lists_before_open() {
    let make = |slots: &[usize]| {
        Fabric::new(
            Loopback::new(),
            WorkerId(0),
            SessionId(23),
            3,
            1,
            slots,
            vec![vec![0]; 3],
        )
    };
    assert!(make(&[1]).enable_neighbors().is_err());
    let mut fabric = make(&[]);
    fabric.enable_neighbors().unwrap();
    for ids in [vec![0], vec![3], vec![1, 1], vec![2, 1]] {
        let mut packets: Vec<_> = ids.into_iter().map(|ii| (WorkerId(ii), vec![1])).collect();
        assert!(fabric.exchange_words(&mut packets, Duration::ZERO).is_err());
    }
    assert_eq!(fabric.stats().halo_frames_sent, 0);
}

#[test]
fn every_peer_must_release_its_fixed_buffers_before_switching() {
    use symbi_fabric::TransferId;

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let left = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let right = listener.accept().unwrap().0;
    std::thread::scope(|scope| {
        for (rank, stream) in [left, right].into_iter().enumerate() {
            scope.spawn(move || {
                let me = WorkerId(rank as u32);
                let link = TcpLink::new(me, 2, 256);
                link.attach(WorkerId(1 - me.0), stream).unwrap();
                let mut fabric =
                    Fabric::new(link, me, SessionId(83), 2, 2, &[1], vec![vec![0; 2]; 2]);
                if rank == 1 {
                    fabric
                        .pack(TransferId(0), |values| values[0] = 1.0)
                        .unwrap();
                }
                let error = fabric
                    .finish_seed_exchanges(Duration::from_secs(5))
                    .unwrap_err();
                assert!(
                    error.to_string().contains("completed seed transfers"),
                    "{error}"
                );
                if rank == 1 {
                    assert!(fabric.pack(TransferId(0), |_| {}).is_err());
                }
            });
        }
    });
}
