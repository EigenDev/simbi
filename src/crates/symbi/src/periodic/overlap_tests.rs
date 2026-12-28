// =============================================================================
// overlap_tests.rs
//
// the first poll waits for the interior sweep to report its
// completed cells. a disconnect then exercises the join on failure.
//
// usage:
//   cargo test -p symbi --lib periodic::overlap_tests
// =============================================================================

use super::dependencies::Pass;
use super::operators::Advance;
use super::{Error, Placement, Plan, Session, WorkerError, WorkerId};
use crate::stencil::Schedule;
use std::cell::Cell;
use std::sync::{Mutex, mpsc};
use std::time::Duration;
use symbi_fabric::{Epoch, FabricError, Header, Kind, Link, SessionId};
use symbi_sim::decomp::Partition;

const WAIT: Duration = Duration::from_secs(5);

struct Peer {
    queued: Cell<Option<(WorkerId, Epoch)>>,
    grant: mpsc::Sender<usize>,
    completed: mpsc::Receiver<usize>,
    expected: usize,
}

impl Link for Peer {
    fn send(
        &self,
        _: WorkerId,
        peer: WorkerId,
        header: Header,
        _: &[u8],
    ) -> Result<(), FabricError> {
        if header.kind == Kind::Grant {
            self.queued.set(Some((peer, header.epoch)));
        }
        Ok(())
    }

    fn poll(
        &self,
        _: WorkerId,
        _: &mut Vec<u8>,
    ) -> Result<Option<(WorkerId, Header)>, FabricError> {
        if let Some((peer, epoch)) = self.queued.take() {
            self.grant.send(epoch.axis as usize).unwrap();
            assert_eq!(self.completed.recv_timeout(WAIT).unwrap(), self.expected);
            return Err(FabricError::Disconnected {
                peer,
                epoch: Some(epoch),
            });
        }
        Ok(None)
    }
}

fn placement() -> Placement {
    Placement::new(2, vec![WorkerId(0), WorkerId(1)]).unwrap()
}

fn check<const D: usize>(plan: &Plan<D>, pass: Pass, axis: usize, expected: usize) {
    let (grant, opened) = mpsc::channel();
    let (done, completed) = mpsc::channel();
    let opened = Mutex::new(opened);
    let peer = Peer {
        queued: Cell::new(None),
        grant,
        completed,
        expected,
    };
    let mut run = Session::bind(plan, WorkerId(0), WAIT, |exchange| {
        Ok(exchange.fabric(peer, SessionId(1)))
    })
    .unwrap();
    assert_eq!(run.tiles().len(), 1);
    let result = run.sweep_regions(
        pass,
        |_, tile, region| {
            assert_eq!(opened.lock().unwrap().recv_timeout(WAIT).unwrap(), axis);
            for point in region.iter() {
                tile.next.set(point, 1.);
            }
            done.send(region.volume()).unwrap();
            region.volume()
        },
        usize::saturating_add,
    );
    assert!(
        matches!(
            result,
            Err(Error::Worker(WorkerError::Fabric(
                FabricError::Disconnected {
                    peer: WorkerId(1),
                    ..
                }
            )))
        ),
        "{result:?}"
    );
    assert_eq!(run.halo_exchanges(), 0);
    let tile = &run.resident()[0];
    let mut written = 0;
    for point in tile.cells.iter() {
        assert_eq!(*tile.current.at(point), 0.);
        written += *tile.next.at(point) as usize;
    }
    assert_eq!(written, expected);
}

#[test]
fn fused_and_residual_sweeps_use_their_own_reach_on_the_same_plan() {
    let mesh = Partition::explicit([15], [vec![8]]).unwrap();
    let plan = Plan::line(&mesh, placement(), Schedule::Fused).unwrap();
    let Advance::Fused(pass) = plan.line_ops().diffusion else {
        panic!("expected fused step")
    };
    check(&plan, pass, 0, 4);
    check(&plan, plan.line_ops().residual, 0, 6);
}

#[test]
fn the_first_remote_axis_can_follow_a_local_phase() {
    let mesh = Partition::explicit([7, 11], [vec![], vec![6]]).unwrap();
    let plan = Plan::plane(&mesh, placement()).unwrap();
    check(&plan, plan.plane_ops().predict, 1, 20);
}
