// =============================================================================
// exchange_scan_scaling.rs
//
// what one worker pays to stage the same halo exchange as tiles it shares
// nothing with are added to the grid. the worker holds one 16 x 16 tile of a
// periodic flat newtonian MHD plane, every tile on its own worker, so its four
// neighbors, its strips and its payload stay as they are while the partition
// grows from 3 x 3 to 96 x 96 tiles. measured per partition:
// - the transfers the plan lists on the axes, the ones this worker has a part
//   in, and the ones its stage walks
// - the bytes the worker packs for its neighbors, the bytes of every listed
//   transfer, and the bytes of transfer buffers its fabric endpoint holds
// - the time to build the endpoint, to stage a state exchange with its packs,
//   and to stage it with the packs left out, which is the walk alone
// - the field lists the worker's exchange point builds for a call, and the
//   time to build them
// the worker walks its own share of the plan, derived once when its exchange
// is built, and its endpoint holds buffers for that share: the walked
// transfers and the held bytes are the same on every partition, asserted, and
// so is the one field list a call builds. the times are printed.
//
// run: cargo test -p symbi --test exchange_scan_scaling -- --nocapture
// =============================================================================

use std::time::Instant;
use symbi::sim::decomp::{LocalCopy, Partition, Topology, plan_schema};
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_fabric::{Loopback, SessionId, WorkerId};
use symbi_geometry::Cartesian;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::mhd_state::MhdPrim;
use symbi_hydro::newtonian_mhd::NewtonianMhd;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::state::Prim;
use symbi_sim::atlas::{ExchangePlan, ExchangePoint, Placement, TileId};
use symbi_sim::phase_table::PhaseTable;
use symbi_sim::plan_exchange::{PlanExchange, StagingFault};
use symbi_sim::worker::field_lists;
use symbi_xpu::{CpuSpace, HostMemory};

type Sim = SimStateGeneric<NewtonianMhd, 2, 3, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>;

const N: usize = 16;

fn tile() -> Sim {
    Sim::build(NewtonianMhd, IdealGas { gamma: 5.0 / 3.0 }, Cartesian)
        .cells([N, N])
        .spacing([1.0 / N as f64; 2])
        .boundaries(Boundaries::uniform(BoundaryType::CoarseFine))
        .cfl(0.3)
        .timestepping(Timestepping::Rk2)
        .allocate()
        .expect("a tile")
        .set_initial(|[x, y]| {
            MhdPrim::new(
                Prim::adiabatic(Density(1.0 + 0.1 * x), Tensor::new([0.1 * (6.0 * y).sin(), 0.0, 0.0]), Pressure(1.0)),
                Tensor::new([0.0, 0.2, 0.0]),
            )
        })
        .seed_faces_uniform([0.0, 0.2])
        .build()
}

/// what the worker holding the middle tile of a `side` x `side` partition pays for one exchange
#[derive(Debug)]
struct Cost {
    side: usize,
    listed: usize,
    mine: usize,
    walked: usize,
    endpoint_bytes: usize,
    sends: usize,
    receives: usize,
    packed_bytes: usize,
    held_bytes: usize,
    own_bytes: usize,
    build_micros: f64,
    stage_micros: f64,
    walk_micros: f64,
    lists: usize,
    lists_micros: f64,
}

fn measure(sim: &Sim, side: usize) -> Cost {
    let partition = Partition::uniform([N * side, N * side], [side, side]).unwrap();
    let schema = plan_schema(&**sim);
    let plan = ExchangePlan::compile(&partition, &Topology::wrapping([true; 2]), &schema, sim.geom.ng).expect("plan");
    let tiles = plan.n_tiles();
    let placement = Placement::new(tiles as u32, (0..tiles as u32).map(WorkerId).collect()).expect("placement");
    let held = TileId((tiles / 2 + side / 2) as u32);
    let me = placement.owner_of(held);
    let exchange = PlanExchange::new(&plan, &placement, me, PhaseTable::flat(2).unwrap());
    let point = ExchangePoint::Stage(0);
    let has_part = |t: &symbi_sim::atlas::Transfer<2>| t.src == held || t.dst == held;
    let moved: Vec<_> = plan.transfers().filter(|t| exchange.moves(t, point)).collect();
    let clock = Instant::now();
    let mut fabric = exchange.fabric(Loopback::new(), SessionId(1));
    let build_micros = clock.elapsed().as_secs_f64() * 1.0e6;
    let endpoint_bytes = fabric.buffer_bytes();
    // the field lists as the worker's exchange point builds them on every call: one list for
    // each held tile
    let stores = [&**sim];
    let clock = Instant::now();
    let reps = 200;
    for _ in 0..reps {
        std::hint::black_box(field_lists(&exchange, &[held], &stores));
    }
    let lists_micros = clock.elapsed().as_secs_f64() * 1.0e6 / reps as f64;
    let fields = field_lists(&exchange, &[held], &stores);
    let lists = fields.len();
    let devices = vec![0i32; tiles];
    let epoch = |axis: usize| exchange.epoch(point, 0, 0, axis);
    // the walk alone: every send left unpacked, the fabric's buffers as they were
    let reps = 20;
    let clock = Instant::now();
    let mut receives = 0;
    for _ in 0..reps {
        receives = 0;
        for axis in 0..2 {
            let (sends, posted) = exchange.stage_axis_faulted(&fields, &devices, &LocalCopy, &mut fabric, epoch(axis), Some(StagingFault::Drop)).expect("the walk");
            assert!(sends.is_empty());
            receives += posted.len();
        }
    }
    let walk_micros = clock.elapsed().as_secs_f64() * 1.0e6 / reps as f64;
    // the exchange as a march stages it, its packs included
    let clock = Instant::now();
    let mut sends = 0;
    for axis in 0..2 {
        sends += exchange.stage_axis(&fields, &devices, &LocalCopy, &mut fabric, epoch(axis)).expect("the stage").0.len();
    }
    let stage_micros = clock.elapsed().as_secs_f64() * 1.0e6;
    Cost {
        side,
        listed: plan.axes.iter().map(|axis| axis.transfers.len()).sum(),
        mine: moved.iter().filter(|t| has_part(t)).count(),
        walked: (0..2).map(|axis| exchange.held_transfers(axis).count()).sum(),
        endpoint_bytes,
        sends,
        receives,
        packed_bytes: moved.iter().filter(|t| t.src == held).map(|t| 8 * t.len).sum(),
        held_bytes: plan.transfers().map(|t| 8 * t.len).sum(),
        own_bytes: plan.transfers().filter(|t| has_part(t)).map(|t| 8 * t.len).sum(),
        build_micros,
        stage_micros,
        walk_micros,
        lists,
        lists_micros,
    }
}

#[test]
fn a_worker_with_four_fixed_neighbors_stages_its_exchange_at_one_cost_on_every_partition() {
    let sim = tile();
    let costs: Vec<Cost> = [3, 6, 12, 24, 48, 96].into_iter().map(|side| measure(&sim, side)).collect();
    println!("tiles    listed walked  mine sends recvs  packed B   listed B   own B endpoint B  build us  stage us   walk us lists  lists us");
    for c in &costs {
        println!(
            "{:>5} {:>9} {:>6} {:>5} {:>5} {:>5} {:>9} {:>10} {:>7} {:>10} {:>9.0} {:>9.1} {:>9.1} {:>5} {:>9.2}",
            c.side * c.side, c.listed, c.walked, c.mine, c.sends, c.receives, c.packed_bytes, c.held_bytes, c.own_bytes, c.endpoint_bytes, c.build_micros, c.stage_micros, c.walk_micros, c.lists, c.lists_micros
        );
    }
    let first = &costs[0];
    assert!(costs.last().unwrap().listed > 100 * first.listed, "the partitions grow too little to tell a walk of the plan from a walk of the share");
    assert!(first.sends > 0 && first.sends == first.receives, "the held tile sends {} strips and receives {}", first.sends, first.receives);
    for c in &costs {
        // the worker's own part of the exchange is the same on every partition
        assert_eq!((c.mine, c.sends, c.receives, c.packed_bytes, c.own_bytes), (first.mine, first.sends, first.receives, first.packed_bytes, first.own_bytes), "{c:?}");
        // the plan lists the same strips for every tile, so the listed transfers grow with the grid
        assert_eq!(c.listed * 9, first.listed * c.side * c.side, "{c:?}");
        // the stage walks the worker's share, and the endpoint holds that share's buffers
        assert_eq!((c.walked, c.endpoint_bytes), (first.walked, first.endpoint_bytes), "{c:?}");
        assert!(c.walked < first.listed && c.endpoint_bytes < first.held_bytes, "{c:?}");
        // the exchange point builds one field list, the held tile's, whatever the grid holds
        assert_eq!(c.lists, 1, "{c:?}");
    }
}
