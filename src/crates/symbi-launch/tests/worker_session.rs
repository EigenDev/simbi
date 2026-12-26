// =============================================================================
// worker_session.rs
//
// start two workers over loopback with independent plans and agree on a step.
//
// usage:
//  cargo test -p symbi-launch --test worker_session
// =============================================================================

use std::time::Duration;
use symbi_fabric::{Digest, Element, OpKind};
use symbi_launch::{ExchangeSequence, WorkerLaunch, connection};
use symbi_sim::atlas::{ExchangePlan, FieldSchema};
use symbi_sim::decomp::{Partition, Topology};
use symbi_sim::distributed_checkpoint::block_credit_for;
use symbi_sim::phase_table::PhaseTable;
use symbi_sim::plan_exchange::PlanRole;

fn launch_pair(element: Element, with_closure: bool) {
    let path = std::env::temp_dir().join(format!(
        "symbi-worker-pair-{}-{element:?}-{with_closure}",
        std::process::id()
    ));
    assert!(!path.exists());
    let start = |worker: usize| {
        let launch = WorkerLaunch {
            worker,
            workers: 2,
            owner: vec![1, 0],
            rendezvous: path.display().to_string(),
            credential: 982,
            build_id: "launch-test".into(),
            bind: "127.0.0.1".into(),
            advertise: "127.0.0.1".into(),
            staging_cells: 11,
            config_digest: 456,
        };
        let partition = Partition::uniform([16, 8], [2, 1]).unwrap();
        let (placement, me, held) = launch.held_tiles(partition.n_tiles()).unwrap();
        assert_eq!(held, [1 - worker]);
        let compile = |field| {
            let schema = FieldSchema::new().cell(field).held_in(element);
            ExchangePlan::compile(&partition, &Topology::open(), &schema, 2).unwrap()
        };
        let plan = compile("density");
        let mut sequence = ExchangeSequence::new(me, PhaseTable::flat(2).unwrap());
        let root = sequence.place(&plan, &placement, PlanRole::RootState);
        let closure_plan = with_closure.then(|| compile("iso_cs2"));
        let closure = closure_plan
            .as_ref()
            .map(|p| sequence.place(p, &placement, PlanRole::Closure));
        let mut plans = vec![&root];
        plans.extend(closure.iter());
        let digest = if with_closure {
            Digest(17)
        } else {
            plan.digest
        };
        let (mut fabric, _) = connection::open(&launch, &plans, digest, element).unwrap();
        assert_eq!(fabric.me(), me);
        assert_eq!(fabric.block_credit(), block_credit_for(11, 2));
        let deadline = Duration::from_secs(10);
        let step = [0.25_f64, 0.125][worker];
        let agreed = fabric
            .collective(OpKind::Min, step.to_bits(), deadline)
            .unwrap();
        assert_eq!(f64::from_bits(agreed), 0.125);
        fabric.finish(deadline).unwrap();
        fabric.session()
    };
    std::thread::scope(|scope| {
        let peer = scope.spawn(|| start(1));
        let coordinator = start(0);
        assert_eq!(coordinator, peer.join().unwrap());
    });
    if path.exists() {
        std::fs::remove_file(path).unwrap();
    }
}

#[test]
fn double_precision_workers_agree_on_the_step() {
    launch_pair(Element::F64, false);
}

#[test]
fn single_precision_workers_agree_on_the_step() {
    launch_pair(Element::F32, false);
}

#[test]
fn workers_share_the_link_with_a_closure_exchange() {
    launch_pair(Element::F64, true);
}
