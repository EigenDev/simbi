// =============================================================================
// workers.rs
//
// compare disjoint TCP workers with a single periodic hierarchy. inject a
// late fine-stage failure and check both the halted and replayed endpoints.
//
// usage:
//   cargo test -p symbi --test rmhd_coupled_rk3 tiles::workers
// =============================================================================
use super::*;
use std::process::{Child, Command};
use std::time::{Duration, Instant};
use symbi::sim::evolve::CoupledWorker;
use symbi_fabric::rendezvous::{Identity, Rendezvous, connect};
use symbi_fabric::{Digest, Element, Fabric, TcpLink, WorkerId};
use symbi_fabric::{FabricError, Header, Kind, Link, OpKind, SessionId};

const ROLE: &str = "SYMBI_COUPLED_RANK";
const WAIT: Duration = Duration::from_secs(30);

struct Children(Vec<Child>);
impl Drop for Children {
    fn drop(&mut self) {
        for child in &mut self.0 {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

fn launch(count: usize) {
    let mut children = Children(Vec::new());
    let addr = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap();
    for rr in 0..count {
        children.0.push(
            Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    std::thread::current().name().unwrap(),
                    "--nocapture",
                ])
                .env("SYMBI_TEST_GROUP", std::process::id().to_string())
                .env(ROLE, rr.to_string())
                .env("SYMBI_COUPLED_SIZE", count.to_string())
                .env("SYMBI_COUPLED_ADDR", addr.to_string())
                .env("RAYON_NUM_THREADS", "2")
                .spawn()
                .unwrap(),
        );
    }
    let start = Instant::now();
    for child in &mut children.0 {
        loop {
            if let Some(status) = child.try_wait().unwrap() {
                assert!(status.success(), "worker {status}");
                break;
            }
            assert!(
                start.elapsed() < Duration::from_secs(150),
                "collective stalled"
            );
            std::thread::sleep(Duration::from_millis(20));
        }
    }
}

fn session(rank: usize, count: usize) -> (TcpLink, SessionId) {
    let me = WorkerId(rank as u32);
    let rv = Rendezvous {
        me,
        coordinator: std::env::var("SYMBI_COUPLED_ADDR")
            .unwrap()
            .parse()
            .unwrap(),
        announce: None,
        bind: Some("127.0.0.1".parse().unwrap()),
        advertise: None,
        startup: WAIT,
        identity: Identity {
            credential: 1234,
            build_id: "coupled".into(),
            config_digest: Digest(1),
            plan_digest: Digest(2),
            placement_digest: Digest(3),
            phase_table_digest: Digest(4),
            ng: 5,
            workers: count as u32,
            block_credit: 1,
            field_element: Element::F64,
        },
    };
    connect(&rv, 65536).unwrap()
}

fn check_primed_cut(rank: usize, net: &mut Fabric<TcpLink>, dt: f64) {
    // the lower tile holds the refined patch up to its high y cut.
    // each rank primes its own seed before the first collective.
    let (mut tiles, partition) = pieces(Profile::Moving, [vec![], vec![11]]);
    let mut held = [tiles.remove(rank)];
    drop(tiles);
    assert_eq!(held[0].levels.len(), if rank == 0 { 2 } else { 1 });
    assert_eq!(held[0].transports_registers(), rank == 0);
    held[0].prime();
    let mut plan =
        CoupledWorker::subcycled_with_fallback(&mut held, &[rank], &partition, net, WAIT).unwrap();
    let mut reference = build(Profile::Moving, 1);
    let initial = totals(&reference);
    let mut local = CoupledHierarchy::subcycled_with_fallback(&mut reference).unwrap();
    let expected = if rank == 0 {
        [16 * 11, 16 * 12]
    } else {
        [16 * 5, 0]
    };
    assert_eq!(equal_owned(plan.states(), local.state()), expected);
    plan.advance_to(dt).unwrap();
    local.advance_to(dt).unwrap();
    assert_eq!(equal_owned(plan.states(), local.state()), expected);
    check_steps(local.state(), initial, dt, 1, 2);
}

#[test]
fn collective_intervals() {
    let Ok(rank) = std::env::var(ROLE) else {
        launch(3);
        launch(2);
        return;
    };
    let rank = rank.parse::<usize>().unwrap();
    let size = std::env::var("SYMBI_COUPLED_SIZE")
        .unwrap()
        .parse()
        .unwrap();
    let (link, id) = session(rank, size);
    let mut net = Fabric::new(
        link,
        WorkerId(rank as u32),
        id,
        size,
        2,
        &[],
        vec![vec![0; 2]; size],
    );
    let dt = END / 16.;
    if size == 2 {
        check_primed_cut(rank, &mut net, dt);
    }
    for case in [Profile::Moving, Profile::Jet, Profile::Constant] {
        let fallback = matches!(case, Profile::Jet);
        let limited = matches!(case, Profile::Constant);
        let (cuts, owners, depth) = if size == 3 {
            ([vec![4, 9], vec![]], vec![0, 1, 2], 1)
        } else if fallback {
            ([vec![4, 9], vec![]], vec![1, 0, 1], 1)
        } else {
            ([vec![8], vec![8]], vec![1, 0, 0, 1], 2)
        };
        let (mut all, p) = nested(case, cuts, depth);
        let limit = if limited {
            all[2].levels[1].kernels.cfl_number = 0.01;
            let value = all[2].root_cfl_dt();
            assert!(value > 0. && all[0].root_cfl_dt() > 1.5 * value);
            value
        } else {
            dt
        };
        let ids: Vec<_> = (0..all.len()).filter(|&ii| owners[ii] == rank).collect();
        let mut held: Vec<_> = all
            .into_iter()
            .zip(owners)
            .filter_map(|(h, rr)| (rr == rank).then_some(h))
            .collect();
        assert!(held.len() < p.n_tiles());
        if size == 3 && rank == 0 {
            assert_eq!(held[0].levels.len(), 1);
        }
        if fallback {
            for tile in &mut held {
                tile.levels[0].state.retry_guard.max_rejections = 0;
            }
        }
        if limited {
            if rank == 0 {
                held[0].levels[0].state.retry_guard.max_rejections += 1;
            }
            let err = CoupledWorker::subcycled_with_fallback(&mut held, &ids, &p, &mut net, WAIT)
                .err()
                .expect("guard disagreement admitted");
            assert!(err.detail.contains("step policy"), "{err}");
            if rank == 0 {
                held[0].levels[0].state.retry_guard.max_rejections -= 1;
            }
            let tamper = |h: &Tree, delta: f64| {
                let s = &h.levels[0].state;
                let face = &s.fields.mhd.as_ref().unwrap().bface[0];
                let c = [s.geom.interior.spaces[0].hi, 1];
                let x = *face.at(c);
                face.set(c, delta);
                x
            };
            let saved = (rank == 0).then(|| tamper(&held[0], 1e3));
            let err = CoupledWorker::subcycled_with_fallback(&mut held, &ids, &p, &mut net, WAIT)
                .err()
                .expect("inconsistent face admitted");
            assert!(err.detail.contains("shared magnetic face"), "{err}");
            if let Some(value) = saved {
                assert_eq!(tamper(&held[0], value), 1e3);
            }
        }
        let mut plan =
            CoupledWorker::subcycled_with_fallback(&mut held, &ids, &p, &mut net, WAIT).unwrap();
        if fallback && size == 3 {
            let state = &plan.states()[0].levels[0].state;
            assert_eq!(
                state
                    .geom
                    .interior
                    .iter()
                    .any(|c| *state.fields.prim.vel[0].at(c) > 0.7),
                rank == 0
            );
        }
        let mut reference = build(case, depth);
        let initial = totals(&reference);
        let mut local = CoupledHierarchy::subcycled_with_fallback(&mut reference).unwrap();
        let compare = |plan: &CoupledWorker<'_, TcpLink>, h: &Tree| {
            let counts = equal_owned(plan.states(), h);
            assert!(counts[0] > 0);
            for (ll, n) in counts.iter().enumerate() {
                assert_eq!(
                    *n,
                    plan.states()
                        .iter()
                        .filter_map(|tile| tile.levels.get(ll))
                        .map(|l| l.state.geom.interior.iter().count())
                        .sum::<usize>()
                );
            }
        };
        compare(&plan, local.state());
        if limited {
            let err = plan
                .advance_to(if rank == 0 { 0. } else { limit })
                .unwrap_err();
            assert!(err.detail.contains("common finite target"));
            compare(&plan, local.state());
            plan.advance_to(1.5 * limit).unwrap();
            local.advance_to(limit).unwrap();
            local.advance_to(1.5 * limit).unwrap();
            assert_eq!(plan.counts().predicted, 2);
            compare(&plan, local.state());
            continue;
        }
        if !fallback {
            plan.advance_to(dt).unwrap();
            local.advance_to(dt).unwrap();
            compare(&plan, local.state());
        }
        let forced = ids.iter().position(|&id| id == 2);
        if let Some(ii) = forced {
            let fine = &plan.states()[ii].levels[1].state;
            let cell = fine.geom.interior.iter().next().unwrap();
            if fallback {
                *fine.workspace.troubled_once.lock().unwrap() = Some((1, 2, cell, false));
            } else {
                assert_eq!(fine.iteration, 2);
                fine.workspace
                    .unrecoverable_once
                    .lock()
                    .unwrap()
                    .push((3, 2, cell, false));
            }
        }
        let stop = if fallback { 2. * dt } else { 3. * dt };
        if fallback {
            let err = plan.advance_to(stop).unwrap_err();
            assert!(err.detail.contains("synchronized fallback"), "{err}");
            assert_eq!(
                plan.counts(),
                PredictionCounts {
                    retries: 1,
                    ..Default::default()
                }
            );
            compare(&plan, local.state());
        } else {
            local.advance_to(2. * dt).unwrap();
        }
        plan.advance_to(stop).unwrap();
        if let Some(ii) = forced {
            let w = &plan.states()[ii].levels[1].state.workspace;
            if fallback {
                assert!(w.troubled_once.lock().unwrap().unwrap().3);
            } else {
                assert!(w.unrecoverable_once.lock().unwrap()[0].3);
            }
        }
        local.advance_to(stop).unwrap();
        assert_eq!(
            plan.counts(),
            PredictionCounts {
                retries: 1,
                ..local.counts()
            }
        );
        compare(&plan, local.state());
        check_steps(
            local.state(),
            initial,
            stop,
            if fallback { 2 } else { 3 },
            if fallback { 1 } else { 2 },
        );
        // a marked, recoverable fine cell can pass the subsequent
        // restriction check. its stage vote must still force a replay.
        if !fallback && size == 3 {
            if let Some(ii) = forced {
                let fine = &plan.states()[ii].levels[1].state;
                assert_eq!(fine.iteration, 6);
                let cell = fine.geom.interior.iter().next().unwrap();
                *fine.workspace.troubled_once.lock().unwrap() = Some((7, 2, cell, false));
            }
            plan.advance_to(5. * dt).unwrap();
            if let Some(ii) = forced {
                assert!(
                    plan.states()[ii].levels[1]
                        .state
                        .workspace
                        .troubled_once
                        .lock()
                        .unwrap()
                        .unwrap()
                        .3
                );
            }
            assert_eq!(
                plan.counts(),
                PredictionCounts {
                    predicted: 5,
                    retries: 2,
                    ..Default::default()
                }
            );
            local.advance_to(4. * dt).unwrap();
            local.advance_to(5. * dt).unwrap();
            compare(&plan, local.state());
            check_steps(local.state(), initial, 5. * dt, 5, 2);
        }
    }
    assert!(
        net.stats().halo_payload_bytes_sent > 0,
        "worker sent no peer data"
    );
    net.finish(WAIT).unwrap();
}

#[test]
fn restart_on_swapped_owners_rebuilds_the_interlevel_stencils() {
    let Ok(rank) = std::env::var(ROLE) else {
        launch(2);
        return;
    };
    let rank = rank.parse::<usize>().unwrap();
    let (link, id) = session(rank, 2);
    let mut net = Fabric::new(
        link,
        WorkerId(rank as u32),
        id,
        2,
        2,
        &[],
        vec![vec![0; 2]; 2],
    );
    let group = std::env::var("SYMBI_TEST_GROUP").unwrap();
    let file = |ii| std::env::temp_dir().join(format!("symbi_coupled_{group}_{ii}.h5"));
    let profile = Profile::Moving;
    let take = |owner| {
        let (trees, p) = nested(profile, [vec![8], vec![8]], 2);
        let (ids, held): (Vec<_>, Vec<_>) = trees
            .into_iter()
            .enumerate()
            .filter(|(ii, _)| [1, 0, 0, 1][*ii] == owner)
            .unzip();
        (ids, held, p)
    };
    let dt = END / 16.;
    let mut reference = build(profile, 2);
    let initial = totals(&reference);
    let mut local = CoupledHierarchy::subcycled_with_fallback(&mut reference).unwrap();
    local.advance_to(dt).unwrap();
    let original = {
        let (ids, mut held, p) = take(rank);
        let mut plan =
            CoupledWorker::subcycled_with_fallback(&mut held, &ids, &p, &mut net, WAIT).unwrap();
        plan.advance_to(dt).unwrap();
        assert_eq!(plan.counts().predicted, 1);
        equal_owned(plan.states(), local.state());
        for (kk, &ii) in ids.iter().enumerate() {
            plan.write_tile_checkpoint(kk, file(ii).to_str().unwrap())
                .unwrap();
        }
        ids
    };
    net.collective(OpKind::Any, 0, WAIT).unwrap();
    let (ids, held, p) = take(1 - rank);
    assert_eq!(ids.len(), 2);
    assert!(ids.iter().all(|ii| !original.contains(ii)));
    let names: Vec<_> = ids.iter().map(|&ii| file(ii)).collect();
    let paths: Vec<_> = names.iter().map(|path| path.to_str().unwrap()).collect();
    let mut misplaced = paths.clone();
    if rank == 0 {
        misplaced.swap(0, 1);
    }
    let error = CoupledWorker::restart(take(1 - rank).1, &ids, &misplaced, &p, &mut net, WAIT)
        .err()
        .expect("wrong tile file accepted");
    if rank == 0 {
        assert!(
            error.detail.contains("invalid RK3 carry") || error.detail.contains("level"),
            "{error}"
        );
    } else {
        assert!(error.detail.contains("peer refused"), "{error}");
    }
    let mut plan = CoupledWorker::restart(held, &ids, &paths, &p, &mut net, WAIT).unwrap();
    equal_state(plan.states(), local.state(), false);
    plan.advance_to(2. * dt).unwrap();
    local.advance_to(2. * dt).unwrap();
    assert_eq!(plan.counts().predicted, 1);
    assert!(
        equal_owned(plan.states(), local.state())
            .into_iter()
            .all(|n| n > 0)
    );
    check_steps(local.state(), initial, 2. * dt, 2, 2);
    drop(plan);
    net.finish(WAIT).unwrap();
    for ii in ids {
        std::fs::remove_file(file(ii)).unwrap();
    }
}

enum Probe {
    // the fine owner reaches its second fine corrector before this vote.
    Interrupt,
    TruncatedTrace,
    Ring(std::cell::Cell<u32>),
}
struct Observed(TcpLink, Probe);
impl Link for Observed {
    fn send(
        &self,
        from: WorkerId,
        to: WorkerId,
        header: Header,
        payload: &[u8],
    ) -> Result<(), FabricError> {
        if let Probe::Ring(mask) = &self.1 {
            if header.kind == Kind::Halo {
                assert_eq!(
                    from.0.abs_diff(to.0) % 2,
                    1,
                    "opposite slab received stencil data"
                );
                mask.set(mask.get() | 1 << to.0);
            }
        } else if matches!(self.1, Probe::TruncatedTrace) {
            // the first full window in this partition carries variable
            // face traces. invalidate its leading record length only.
            if from.0 == 1
                && header.kind == Kind::Halo
                && header.epoch.point == 1
                && payload.len() == 65536
            {
                let mut bytes = payload.to_vec();
                let n = u64::from_le_bytes(bytes[..8].try_into().unwrap());
                assert!(n >= 51 && (n - 20) % 31 == 0);
                bytes[..8].fill(0);
                return self.0.send(from, to, header, &bytes);
            }
        } else if header.kind == Kind::Contribute
            && payload.first() == Some(&(OpKind::Any as u8))
            && payload[1..] == 1u64.to_le_bytes()
        {
            return Err(FabricError::protocol(to, "interrupted rejection vote"));
        }
        self.0.send(from, to, header, payload)
    }
    fn poll(
        &self,
        me: WorkerId,
        payload: &mut Vec<u8>,
    ) -> Result<Option<(WorkerId, Header)>, FabricError> {
        self.0.poll(me, payload)
    }
    fn ready(&self, to: WorkerId) -> bool {
        self.0.ready(to)
    }
    fn ready_for(&self, to: WorkerId, len: usize) -> bool {
        self.0.ready_for(to, len)
    }
    fn drive(&self, me: WorkerId) -> Result<(), FabricError> {
        self.0.drive(me)
    }
    fn max_payload(&self) -> usize {
        self.0.max_payload()
    }
    fn outbound_pending(&self) -> bool {
        self.0.outbound_pending()
    }
    fn flush_writes(&self) -> Result<(), FabricError> {
        self.0.flush_writes()
    }
    fn bytes_moved(&self) -> u64 {
        self.0.bytes_moved()
    }
}

#[test]
fn interrupted_vote_restores_both_workers() {
    interrupted(Probe::Interrupt, "interrupted rejection vote");
}
#[test]
fn malformed_history_aborts_peers_and_restores_both_workers() {
    interrupted(Probe::TruncatedTrace, "invalid peer trace payload");
}
fn interrupted(probe: Probe, reason: &str) {
    let vote = matches!(probe, Probe::Interrupt);
    let Ok(rank) = std::env::var(ROLE) else {
        return launch(2);
    };
    let rank = rank.parse::<usize>().unwrap();
    let (link, id) = session(rank, 2);
    let mut net = Fabric::new(
        Observed(link, probe),
        WorkerId(rank as u32),
        id,
        2,
        2,
        &[],
        vec![vec![0; 2]; 2],
    );
    let (mut all, p) = pieces(Profile::Moving, [vec![8], vec![]]);
    let mut resident = [all.remove(rank)];
    drop(all);
    let mut plan =
        CoupledWorker::subcycled_with_fallback(&mut resident, &[rank], &p, &mut net, WAIT).unwrap();
    if vote && rank == 1 {
        let fine = &plan.states()[0].levels[1].state;
        let cell = fine.geom.interior.iter().next().unwrap();
        fine.workspace
            .unrecoverable_once
            .lock()
            .unwrap()
            .push((1, 2, cell, false));
    }
    let err = plan.advance_to(END / 8.).unwrap_err();
    assert!(err.detail.contains(reason), "{err}");
    if vote && rank == 1 {
        assert!(
            plan.states()[0].levels[1]
                .state
                .workspace
                .unrecoverable_once
                .lock()
                .unwrap()[0]
                .3
        );
    }
    assert_eq!(plan.counts(), PredictionCounts::default());
    let reference = build(Profile::Moving, 1);
    let counts = equal_owned(plan.states(), &reference);
    assert!(counts.into_iter().all(|n| n > 0));
    assert!(
        plan.advance_to(END / 8.)
            .unwrap_err()
            .detail
            .contains("exchange ended")
    );
}

#[test]
fn periodic_slabs_contact_only_adjacent_workers() {
    let Ok(rank) = std::env::var(ROLE) else {
        return launch(4);
    };
    let rank = rank.parse::<usize>().unwrap();
    let (link, id) = session(rank, 4);
    let mut net = Fabric::new(
        Observed(link, Probe::Ring(Default::default())),
        WorkerId(rank as u32),
        id,
        4,
        2,
        &[],
        vec![vec![0; 2]; 4],
    );
    let (mut all, p) = pieces(Profile::Moving, [vec![4, 8, 12], vec![]]);
    let mut held = [all.remove(rank)];
    drop(all);
    assert_eq!(
        held[0].levels.len(),
        if matches!(rank, 1 | 2) { 2 } else { 1 }
    );
    let mut reference = build(Profile::Moving, 1);
    let initial = totals(&reference);
    let stop = END / 16.;
    {
        let mut plan =
            CoupledWorker::subcycled_with_fallback(&mut held, &[rank], &p, &mut net, WAIT).unwrap();
        let mut local = CoupledHierarchy::subcycled_with_fallback(&mut reference).unwrap();
        plan.advance_to(stop).unwrap();
        local.advance_to(stop).unwrap();
        assert_eq!(plan.counts().predicted, 1);
        check_steps(local.state(), initial, stop, 1, 2);
        let cells = equal_owned(plan.states(), local.state());
        assert_eq!(cells[0], 4 * 16);
        assert_eq!(cells[1], if matches!(rank, 1 | 2) { 8 * 12 } else { 0 });
    }
    let Probe::Ring(mask) = &net.link().1 else {
        unreachable!()
    };
    assert_eq!(mask.get(), if rank % 2 == 0 { 0b1010 } else { 0b0101 });
    eprintln!(
        "slab {rank}: {} peer payload bytes",
        net.stats().halo_payload_bytes_sent
    );
    net.finish(WAIT).unwrap();
}
