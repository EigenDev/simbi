// =============================================================================
// primitive_halo_freshness.rs
//
// what a store records about its primitive halo after each exchange point, and
// what the stage-open check of a flux makes of it. two tiles of a 64 x 64 box
// cut at x = 32, held by one worker, exchange through the worker's exchange
// point over the in-process fabric.
// - after a recovery the halo is behind the interior, and the flux is held at
//   its place
// - a troubled-flag exchange carries the neighbor's flags into the ghost band
//   and leaves the primitive ghosts on their old bits: the halo stays behind
//   and the flux stays held
// - the stage exchange writes the neighbor's primitives into the same ghosts:
//   the halo is current and the flux may run as the stage opens
// - a troubled-flag exchange after that leaves the primitive ghosts and the
//   current halo as they were
// - a tile with no neighbor across a cut has no halo to bring up, at any point
//
// run: cargo test -p symbi --test primitive_halo_freshness
// =============================================================================

use std::time::Duration;
use symbi::regimes::substrate_newton::AdiabaticSubstrateKernelSet;
use symbi::sim::decomp::{LocalCopy, Partition, Topology, plan_fields, plan_schema, unflatten};
use symbi::sim::evolve::KernelSet;
use symbi::sim::state::{Boundaries, BoundaryType, FieldStore, SimStateGeneric, Timestepping};
use symbi_fabric::{Loopback, SessionId};
use symbi_geometry::Cartesian;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::newtonian::Newtonian;
use symbi_sim::atlas::{ExchangePlan, ExchangePoint, Placement, TileId, WorkerId};
use symbi_sim::phase_table::PhaseTable;
use symbi_sim::plan_exchange::PlanExchange;
use symbi_sim::stage_readiness::{Declined, Part, holds_at_stage_open};
use symbi_sim::worker::exchange_point;
use symbi_xpu::{CpuSpace, HostMemory};

type Hydro = SimStateGeneric<Newtonian, 2, 2, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>;
type Store = FieldStore<2, 2, HostMemory, f64>;

const N: usize = 64;
const CUT: usize = 32;
const NG: usize = 2;
const GAMMA: f64 = 1.4;

fn tile(p: &Partition<2>, flat: usize) -> Hydro {
    let ext = p.tile_extents(unflatten(flat, p.counts()));
    Hydro::new_at(
        Newtonian,
        IdealGas { gamma: GAMMA },
        Cartesian,
        [0, 0],
        [ext[0].1, ext[1].1],
        [ext[0].0 as f64, ext[1].0 as f64],
        [1.0, 1.0],
        NG,
        Boundaries::uniform(BoundaryType::Outflow),
        0.4,
        Timestepping::Rk2,
        0,
    )
    .unwrap()
}

/// a value naming its tile, its field and its cell: tile 1's primitives lie above 10, tile 0's
/// under 10
fn seed(flat: usize, tag: usize, c: [isize; 2]) -> f64 {
    10.0 * flat as f64 + tag as f64 + 0.001 * c[0] as f64 + 0.00007 * c[1] as f64 + 0.5
}

/// every primitive of the store on its seed over the whole allocation, and its flag on `flag`
fn fill(store: &Store, flat: usize, flag: f64) {
    let fields = plan_fields(store);
    let last = fields.len() - 1;
    for (tag, field) in fields.into_iter().enumerate() {
        let mut view = field.view_mut();
        for c in field.domain().iter() {
            *view.at_mut(c) = if tag == last { flag } else { seed(flat, tag, c) };
        }
    }
}

/// the bits field `tag` of the store holds over `cells`
fn bits(store: &Store, tag: usize, cells: &[[isize; 2]]) -> Vec<u64> {
    let fields = plan_fields(store);
    let view = fields[tag].view();
    cells.iter().map(|c| view.at(*c).to_bits()).collect()
}

#[test]
fn a_flag_exchange_leaves_the_primitive_halo_as_current_as_it_was() {
    let partition = Partition::explicit([N, N], [vec![CUT], vec![]]).unwrap();
    let tiles = [tile(&partition, 0), tile(&partition, 1)];
    let stores: Vec<&Store> = tiles.iter().map(|s| &**s).collect();
    let plan = ExchangePlan::compile(&partition, &Topology::open(), &plan_schema(stores[0]), NG).unwrap();
    let placement = Placement::new(1, vec![WorkerId(0); 2]).unwrap();
    let exchange = PlanExchange::new(&plan, &placement, WorkerId(0), PhaseTable::flat(2).unwrap());
    let mut fabric = exchange.fabric(Loopback::new(), SessionId(11));
    let held = [TileId(0), TileId(1)];
    let devices = [0i32; 2];
    let mut spent = Duration::ZERO;
    let mut at = |point: ExchangePoint, step: u64| {
        exchange_point(&exchange, &held, &stores, &devices, &LocalCopy, &mut fabric, point, step, 0, Duration::from_secs(20), &mut spent).unwrap();
    };

    // tile 1 troubled over its whole allocation, tile 0 clean
    fill(stores[0], 0, 0.0);
    fill(stores[1], 1, 1.0);
    let flag = plan_fields(stores[0]).len() - 1;
    // the ghost band of tile 0 the flags of tile 1 land in, one layer beyond the cut
    let band: Vec<[isize; 2]> = exchange.trouble_regions(TileId(0)).iter().flat_map(|region| region.iter()).collect();
    // one layer beyond the cut, the transverse ghost layer either end included
    assert!(band.len() == N + 2 && band.iter().all(|c| c[0] == CUT as isize), "the flag band of tile 0 across the cut at x = {CUT}: {band:?}");
    assert!(exchange.trouble_regions(TileId(1)).len() == 1, "tile 1 takes tile 0's flags across the same cut");

    let set = AdiabaticSubstrateKernelSet::<HostMemory, f64, 2>::new(GAMMA, 0.4, &tiles[0].geom.allocated);
    let inputs = KernelSet::<2, 2, HostMemory, f64>::flux_inputs(&set, stores[0]).expect("the adiabatic set declares its flux inputs");
    assert!(inputs.iter().any(|input| input.part == Part::Halo && input.reach > 0), "the flux consumes the primitive halo: {inputs:?}");
    let eligible = |k: usize| holds_at_stage_open(&inputs, stores[k].stage_open_facts());

    // a recovered interior under a halo from before the recovery
    for store in &stores {
        store.mark_primitives_recovered();
        assert!(matches!(eligible_of(&inputs, store), Err(Declined::HaloBehind(_))));
    }
    let old: Vec<Vec<u64>> = (0..flag).map(|tag| bits(stores[0], tag, &band)).collect();
    assert!(bits(stores[0], flag, &band).iter().all(|&b| f64::from_bits(b) == 0.0));

    // the flags cross; the primitive ghosts keep their bits and the halo stays behind
    at(ExchangePoint::Troubled(0), 0);
    assert!(bits(stores[0], flag, &band).iter().all(|&b| f64::from_bits(b) == 1.0), "tile 1's flags did not reach tile 0's ghost band");
    for tag in 0..flag {
        assert_eq!(bits(stores[0], tag, &band), old[tag], "a flag exchange wrote primitive {tag} of tile 0's ghosts");
    }
    for k in 0..2 {
        assert!(matches!(eligible(k), Err(Declined::HaloBehind(_))), "tile {k}: a flag exchange made the flux eligible: {:?}", eligible(k));
    }

    // the stage exchange brings the neighbor's primitives into the same ghosts
    at(ExchangePoint::Stage(0), 0);
    for tag in 0..flag {
        let fields = plan_fields(stores[0]);
        let view = fields[tag].view();
        for c in &band {
            let want = seed(1, tag, [c[0] - CUT as isize, c[1]]);
            assert!(view.at(*c).to_bits() == want.to_bits(), "primitive {tag} of tile 0's ghost {c:?} holds {:e}, the neighbor's cell holds {want:e}", view.at(*c));
        }
    }
    for k in 0..2 {
        assert_eq!(eligible(k), Ok(()), "tile {k}: the stage exchange left the flux held");
    }

    // a flag exchange over a current halo: tile 0 now troubled, tile 1 clean
    let current: Vec<Vec<u64>> = (0..flag).map(|tag| bits(stores[0], tag, &band)).collect();
    {
        let fields = plan_fields(stores[1]);
        let mut view = fields[flag].view_mut();
        for c in fields[flag].domain().iter() {
            *view.at_mut(c) = 0.0;
        }
    }
    at(ExchangePoint::Troubled(1), 0);
    assert!(bits(stores[0], flag, &band).iter().all(|&b| f64::from_bits(b) == 0.0), "the second flag exchange did not reach tile 0's ghost band");
    for tag in 0..flag {
        assert_eq!(bits(stores[0], tag, &band), current[tag], "the second flag exchange wrote primitive {tag} of tile 0's ghosts");
    }
    for k in 0..2 {
        assert_eq!(eligible(k), Ok(()), "tile {k}: a flag exchange took a current halo back");
    }

    // the next recovery leaves the halo behind again
    stores[0].mark_primitives_recovered();
    assert!(matches!(eligible(0), Err(Declined::HaloBehind(_))));
}

fn eligible_of(inputs: &[symbi_sim::stage_readiness::StageInput], store: &Store) -> Result<(), Declined> {
    holds_at_stage_open(inputs, store.stage_open_facts())
}

/// the plan's own answer for each kind of point: the state moves at the prime, the stage and
/// the rollback points and the flag band alone at the troubled points; a grid of one tile has
/// no transfer and so nothing to wait for at any point
#[test]
fn the_plan_names_the_points_that_bring_a_halo_up() {
    let partition = Partition::explicit([N, N], [vec![CUT], vec![]]).unwrap();
    let tiles = [tile(&partition, 0), tile(&partition, 1)];
    let plan = ExchangePlan::compile(&partition, &Topology::open(), &plan_schema(&*tiles[0]), NG).unwrap();
    let placement = Placement::new(1, vec![WorkerId(0); 2]).unwrap();
    let exchange = PlanExchange::new(&plan, &placement, WorkerId(0), PhaseTable::flat(2).unwrap());
    for k in 0..2 {
        for point in [ExchangePoint::Prime, ExchangePoint::Stage(0), ExchangePoint::Stage(1), ExchangePoint::Rollback] {
            assert!(exchange.refreshes_state_halo(TileId(k), point), "tile {k} at {point:?}");
        }
        for point in [ExchangePoint::Troubled(0), ExchangePoint::Troubled(1), ExchangePoint::EquilibriumTroubled] {
            assert!(!exchange.refreshes_state_halo(TileId(k), point), "tile {k} at {point:?}");
        }
    }

    let whole = Partition::explicit([N, N], [vec![], vec![]]).unwrap();
    let alone = tile(&whole, 0);
    let plan = ExchangePlan::compile(&whole, &Topology::open(), &plan_schema(&*alone), NG).unwrap();
    let placement = Placement::new(1, vec![WorkerId(0)]).unwrap();
    let exchange = PlanExchange::new(&plan, &placement, WorkerId(0), PhaseTable::flat(2).unwrap());
    assert!(exchange.trouble_regions(TileId(0)).is_empty());
    for point in [ExchangePoint::Stage(0), ExchangePoint::Troubled(0)] {
        assert!(exchange.refreshes_state_halo(TileId(0), point), "one tile at {point:?}");
    }
}

#[test]
fn a_stage_plan_requires_the_selected_reconstructions_full_stencil() {
    use symbi::sim::decomp::stage_schema;
    use symbi_discretize::Recon;

    let partition = Partition::explicit([N, N], [vec![CUT], vec![]]).unwrap();
    let sim = tile(&partition, 0);
    let store: &Store = &sim;
    let kernel = |recon| {
        AdiabaticSubstrateKernelSet::<HostMemory, f64, 2>::new(GAMMA, 0.4, &store.geom.allocated)
            .reconstruction(recon)
    };
    let plm = stage_schema(store, &kernel(Recon::Plm)).unwrap();
    let compile = |schema, ng| ExchangePlan::compile(&partition, &Topology::open(), schema, ng);
    let plan = compile(&plm, NG).unwrap();
    let full = plan_schema(store);
    let legacy = compile(&full, NG).unwrap();
    assert_eq!(plan.axes, legacy.axes);
    assert_eq!(plan.digest, legacy.digest);
    assert!(
        plan.transfers()
            .any(|tt| plan.moves_at(tt, ExchangePoint::Troubled(0)))
    );
    assert!(
        compile(&plm, 1)
            .unwrap_err()
            .to_string()
            .contains("require 2 ghost layers")
    );

    let ppm = kernel(Recon::Ppm);
    let reads = KernelSet::flux_inputs(&ppm, store).expect("the PPM manifest is available");
    assert!(
        reads
            .iter()
            .any(|read| read.part == Part::Halo && read.reach == 3)
    );
    assert_eq!(store.geom.ng, 2);
    let error = stage_schema(store, &ppm).unwrap_err();
    assert!(
        error.contains("require 3 ghost layers") && error.contains("holds 2"),
        "{error}"
    );
}

#[test]
fn an_inactive_correction_reserves_no_flag_transfers() {
    use symbi::sim::decomp::stage_schema;

    struct Gas;
    impl KernelSet<2, 2, HostMemory, f64> for Gas {
        fn flux(&self, _: &Store, _: usize) {
            unreachable!()
        }
        fn godunov_stage(&self, _: &Store, _: f64, _: f64, _: f64) {
            unreachable!()
        }
        fn c2p(&self, _: &Store) {
            unreachable!()
        }
        fn snapshot(&self, _: &Store) {
            unreachable!()
        }
        fn cfl(&self, _: &Store) -> f64 {
            unreachable!()
        }
        fn ghost_fill(&self, _: &Store) {
            unreachable!()
        }
    }

    let partition = Partition::explicit([N, N], [vec![CUT], vec![]]).unwrap();
    let sim = tile(&partition, 0);
    let store: &Store = &sim;
    assert!(!Gas.fofc_active());
    let schema = stage_schema(store, &Gas).unwrap();
    let plan = ExchangePlan::compile(&partition, &Topology::open(), &schema, NG).unwrap();
    assert_eq!(
        schema
            .entries
            .iter()
            .map(|entry| entry.name.as_str())
            .collect::<Vec<_>>(),
        ["rho", "v0", "v1", "pre"]
    );
    assert_eq!(plan.transfers().count(), 8);
    for tt in plan.transfers() {
        assert!(plan.moves_at(tt, ExchangePoint::Stage(0)));
        assert!(!plan.moves_at(tt, ExchangePoint::Troubled(0)));
    }
}
