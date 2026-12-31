// =============================================================================
// connection.rs
//
// agree on the launched run's identity and size the link for its halo transfers
// and checkpoint blocks. the plans are in fabric transfer id order.
//
// usage:
//  let (fabric, elapsed) = connection::open(launch, &plans, digest, element)?;
// =============================================================================

use std::net::{IpAddr, SocketAddr};
use std::time::{Duration, Instant};

use symbi_fabric::rendezvous::{Identity, Rendezvous, connect};
use symbi_fabric::{Digest, Element, Fabric, TcpLink};
use symbi_sim::distributed_checkpoint::block_credit_for;
use symbi_sim::plan_exchange::{PlanExchange, fabric_for};

use crate::WorkerLaunch;

impl WorkerLaunch {
    /// each worker binds a local socket before advertising its address to peers.
    pub fn bind_address(&self) -> Result<IpAddr, String> {
        self.bind
            .parse()
            .map_err(|err| format!("bind address '{}': {err}", self.bind))
    }

    /// the checkpoint writer and its peers reserve at least one cell per block.
    pub fn checkpoint_budget(&self) -> usize {
        self.staging_cells.max(1)
    }
}

/// the root supplies the placement, halo depth and phase table. a refined
/// launch identifies the entire hierarchy by its combined plan digest.
fn rendezvous<const D: usize>(
    launch: &WorkerLaunch,
    root: &PlanExchange<'_, D>,
    plan_digest: Digest,
    field_element: Element,
) -> Result<Rendezvous, String> {
    let bind = launch.bind_address()?;
    let (me, workers) = launch.ranks()?;
    Ok(Rendezvous {
        me,
        coordinator: SocketAddr::new(bind, 0),
        announce: Some(launch.rendezvous.clone().into()),
        bind: Some(bind),
        advertise: Some(launch.advertise.clone()),
        identity: Identity {
            credential: launch.credential,
            build_id: launch.build_id.clone(),
            config_digest: Digest(launch.config_digest),
            plan_digest,
            placement_digest: root.placement().digest(),
            phase_table_digest: root.table().digest(),
            ng: root.plan().reach as u32,
            workers,
            block_credit: block_credit_for(launch.checkpoint_budget(), D),
            field_element,
        },
        startup: Duration::from_secs(120),
    })
}

/// the link carries one indexed collective word and reserves eight bytes
/// per halo value for either field precision.
/// checkpoint credit already includes the block header and is measured in bytes.
fn max_payload<const D: usize>(plans: &[&PlanExchange<'_, D>], credit: u32) -> usize {
    let largest = plans
        .iter()
        .flat_map(|exchange| exchange.plan().transfers())
        .map(|transfer| transfer.len)
        .max()
        .unwrap_or(0);
    (largest * 8)
        .max(credit as usize)
        .max(symbi_fabric::endpoint::MIN_ASSEMBLY_PAYLOAD)
}

pub fn open<const D: usize>(
    launch: &WorkerLaunch,
    plans: &[&PlanExchange<'_, D>],
    plan_digest: Digest,
    element: Element,
) -> Result<(Fabric<TcpLink>, Duration), String> {
    let root = plans
        .first()
        .ok_or("a worker session requires a root state exchange")?;
    let request = rendezvous(launch, root, plan_digest, element)?;
    let credit = request.identity.block_credit;
    let capacity = max_payload(plans, credit);
    let started = Instant::now();
    let (link, session) = connect(&request, capacity).map_err(|e| e.to_string())?;
    let elapsed = started.elapsed();
    Ok((
        fabric_for(plans, link, session).with_block_credit(credit),
        elapsed,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use symbi_fabric::WorkerId;
    use symbi_sim::atlas::{ExchangePlan, FieldSchema, Placement};
    use symbi_sim::decomp::{Partition, Topology};
    use symbi_sim::phase_table::PhaseTable;

    use super::super::test_launch as launch;

    fn plan(rows: usize, element: Element) -> ExchangePlan<2> {
        let partition = Partition::uniform([16, rows], [2, 1]).unwrap();
        let schema = FieldSchema::new().cell("density").held_in(element);
        ExchangePlan::compile(&partition, &Topology::wrapping([false; 2]), &schema, 2).unwrap()
    }

    #[test]
    fn handshake_identifies_the_whole_run_and_the_root_layout() {
        let launch = launch();
        let placement = Placement::new(2, vec![WorkerId(1), WorkerId(0)]).unwrap();
        let table = PhaseTable::flat(2).unwrap();
        for element in [Element::F32, Element::F64] {
            let state = plan(8, element);
            let root = PlanExchange::new(&state, &placement, WorkerId(1), table.clone());
            let combined = Digest(97);
            assert_ne!(combined, state.digest);
            let request = rendezvous(&launch, &root, combined, element).unwrap();
            assert_eq!(request.me, WorkerId(1));
            assert_eq!(request.coordinator, "127.0.0.1:0".parse().unwrap());
            assert_eq!(request.bind, Some(request.coordinator.ip()));
            assert_eq!(request.advertise.as_deref(), Some("compute-1"));
            assert_eq!(request.announce, Some("workers.addr".into()));
            assert_eq!(
                request.identity,
                Identity {
                    credential: 37,
                    build_id: "fixture-37".into(),
                    config_digest: Digest(53),
                    plan_digest: combined,
                    placement_digest: placement.digest(),
                    phase_table_digest: table.digest(),
                    ng: 2,
                    workers: 2,
                    block_credit: block_credit_for(1, 2),
                    field_element: element,
                }
            );
        }
    }

    #[test]
    fn largest_halo_or_checkpoint_block_sets_the_link_capacity() {
        let placement = Placement::new(2, vec![WorkerId(1), WorkerId(0)]).unwrap();
        let table = PhaseTable::flat(2).unwrap();
        let small = plan(8, Element::F32);
        let large = plan(32, Element::F32);
        let root = PlanExchange::new(&small, &placement, WorkerId(1), table.clone());
        let other = PlanExchange::new(&large, &placement, WorkerId(1), table);
        let largest = |p: &ExchangePlan<2>| p.transfers().map(|t| t.len).max().unwrap();
        assert!(largest(&large) > largest(&small));
        let plans = [&root, &other];
        let bytes = largest(&large) * 8;
        assert_eq!(max_payload(&plans, 1), bytes);
        let credit = block_credit_for(bytes, 2);
        assert!(credit as usize > bytes);
        assert_eq!(max_payload(&plans, credit), credit as usize);
    }

    #[test]
    fn a_single_cell_staging_budget_carries_an_indexed_collective_word() {
        let partition = Partition::uniform([8], [2]).unwrap();
        let schema = FieldSchema::new().cell("density");
        let mesh =
            ExchangePlan::compile(&partition, &Topology::wrapping([true]), &schema, 1).unwrap();
        let placement = Placement::new(2, vec![WorkerId(1), WorkerId(0)]).unwrap();
        let table = PhaseTable::flat(1).unwrap();
        let plan = PlanExchange::new(&mesh, &placement, WorkerId(1), table);
        let credit = block_credit_for(launch().checkpoint_budget(), 1);
        let windows = symbi_fabric::assemble_windows;
        assert!(windows(1, credit as usize).is_err());
        assert_eq!(mesh.transfers().map(|t| t.len).max(), Some(1));
        let capacity = max_payload(&[&plan], credit);
        assert_eq!(windows(1, capacity).unwrap(), vec![0..1]);
    }

    #[test]
    fn invalid_bind_address_is_named_before_connecting() {
        let mut launch = launch();
        launch.bind = "bad-bind".into();
        let placement = Placement::new(2, vec![WorkerId(1), WorkerId(0)]).unwrap();
        let state = plan(8, Element::F64);
        let root = PlanExchange::new(
            &state,
            &placement,
            WorkerId(1),
            PhaseTable::flat(2).unwrap(),
        );
        let error = rendezvous(&launch, &root, state.digest, Element::F64).unwrap_err();
        assert!(error.starts_with("bind address 'bad-bind': "), "{error}");
    }
}
