// =============================================================================
// halo_traffic_profile.rs
//
// the halo traffic rows of the SYMBI_PROFILE report: strips and cells booked per (source device,
// destination device) pair by the transport the tiled driver wraps.
// - one primitive exchange over an uneven 2 x 2 cut books, per ordered neighbor pair, one strip
//   per exchanged field. a strip across the first axis holds halo width x the pair's shared
//   interior extent and the halo beside the domain's outer face, whose cells the physical fill
//   wrote; a strip across the second axis spans the first axis's halo on both sides, the outer
//   one and the one the first axis's strips filled, which is how a corner value reaches its
//   diagonal neighbor
// - tiles sharing a corner alone exchange nothing directly
// - the production march of four RK2 steps books the priming exchange as its startup, one
//   exchange's strips and cells on every pair, and eight exchanges on every pair for its steps,
//   one per stage; it enters the exchange phase nine times; every strip is its own payload
// - the same march on the batched transport books the same strips and cells, at startup and
//   over the steps, one payload per directed neighbor per axis per exchange carrying all four
//   fields' bytes, two completions
//   per exchange, a peak of payload and offset bytes in use equal to the larger axis's payloads
//   held twice with their offsets, and an allocation that covers both axes' lanes
//
// the profiler latches SYMBI_PROFILE once per process, so this binary holds these checks alone
// and its one test sets the variable before the first profiled call.
//
// run: cargo test -p symbi --test halo_traffic_profile
// =============================================================================
use std::collections::BTreeMap;
use std::ops::ControlFlow;
use symbi::regimes::substrate_newton::AdiabaticSubstrateKernelSet;
use symbi::sim::decomp::{LocalCopy, Partition, Schedule, Tallied, evolve_scheduled, exchange_grid, unflatten};
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_geometry::Cartesian;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::newtonian::Newtonian;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::state::Prim;
use symbi_sim::driver::{report_halo_scratch_allocated_peak, report_halo_scratch_peak, report_halo_startup, report_halo_traffic, report_halo_transfers, report_phase_calls, reset_profile};
use symbi_sim::halo_batch::BatchedCopy;
use symbi_xpu::{CpuSpace, HostMemory};

type Sim = SimState<Newtonian, 2, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>;
type Kern = AdiabaticSubstrateKernelSet<HostMemory, f64, 2>;
type Store = FieldStore<2, 2, HostMemory, f64>;

const CELLS: [usize; 2] = [28, 20];
const CUTS: [usize; 2] = [20, 6];
const H: f64 = 1.0 / 28.0;
const GAMMA: f64 = 1.4;
// density, two velocities and pressure
const FIELDS: u64 = 4;

/// a smooth flow on an open domain: outflow outer faces, every cut face filled by the exchange
fn tile(partition: &Partition<2>, flat: usize) -> (Sim, Kern) {
    let counts = partition.counts();
    let tc = unflatten(flat, counts);
    let ext = partition.tile_extents(tc);
    let bnd = Boundaries(std::array::from_fn(|a| {
        let face = |on_edge: bool| if on_edge { BoundaryType::Outflow } else { BoundaryType::CoarseFine };
        [face(tc[a] == 0), face(tc[a] + 1 == counts[a])]
    }));
    let sim = Sim::build(Newtonian, IdealGas { gamma: GAMMA }, Cartesian)
        .cells([ext[0].1, ext[1].1])
        .origin([0.0, 0.0])
        .spacing([H, H])
        .index_offset([ext[0].0 as isize, ext[1].0 as isize])
        .boundaries(bnd)
        .cfl(0.3)
        .timestepping(Timestepping::Rk2)
        .allocate()
        .expect("sim")
        .set_initial(|[x, y]| Prim::adiabatic(Density(1.0 + 0.1 * (3.0 * x).sin() * (2.0 * y).cos()), Tensor::new([0.2, -0.1]), Pressure(1.0)))
        .build();
    let k = Kern::new(GAMMA, 0.3, &sim.geom.allocated);
    (sim, k)
}

/// the booked traffic as (strips, cells) per (source, destination) pair
fn traffic() -> BTreeMap<(i32, i32), (u64, u64)> {
    report_halo_traffic().into_iter().collect()
}

#[path = "support/test_env.rs"]
mod test_env;

#[test]
fn the_profile_books_each_strip_on_its_device_pair() {
    if test_env::rerun("the_profile_books_each_strip_on_its_device_pair", "SYMBI_PROFILE") {
        return;
    }
    let partition = Partition::explicit(CELLS, [vec![CUTS[0]], vec![CUTS[1]]]).unwrap();
    let (sims, _): (Vec<Sim>, Vec<Kern>) = (0..partition.n_tiles()).map(|f| tile(&partition, f)).unzip();
    let ng = sims[0].geom.ng as u64;
    let schedule = Schedule::open(partition.counts(), ng as usize);
    let devices: Vec<i32> = (0..4).collect();
    // tile t = 2 i + j holds the i-th span of the first axis and the j-th of the second
    let span = [[CUTS[0] as u64, (CELLS[0] - CUTS[0]) as u64], [CUTS[1] as u64, (CELLS[1] - CUTS[1]) as u64]];

    reset_profile();
    {
        let stores: Vec<&Store> = sims.iter().map(|s| &**s).collect();
        exchange_grid(&stores, &schedule, &devices, &Tallied(&LocalCopy));
    }
    let one = traffic();
    let mut expected = BTreeMap::new();
    for a in 0..2i32 {
        for b in 0..2i32 {
            // across the first axis: tiles (0, b) and (1, b), over the second axis's interior span
            // and its halo beside the outer face
            let first = (FIELDS, FIELDS * ng * (span[1][b as usize] + ng));
            expected.insert((b, 2 + b), first);
            expected.insert((2 + b, b), first);
            // across the second axis: tiles (a, 0) and (a, 1), over the first axis's interior span
            // and its halo on both sides
            let second = (FIELDS, FIELDS * ng * (span[0][a as usize] + 2 * ng));
            expected.insert((2 * a, 2 * a + 1), second);
            expected.insert((2 * a + 1, 2 * a), second);
        }
    }
    assert_eq!(one, expected, "one primitive exchange over the uneven 2 x 2 cut");
    assert!(!one.contains_key(&(0, 3)) && !one.contains_key(&(1, 2)), "tiles sharing a corner alone exchanged directly");

    // two stages of each of four steps, after the priming exchange
    const EXCHANGES: u64 = 8;
    let one_exchange: Vec<((i32, i32), (u64, u64))> = expected.iter().map(|(&pair, &counts)| (pair, counts)).collect();
    let whole_exchanges: BTreeMap<(i32, i32), (u64, u64)> = expected.iter().map(|(&pair, &(strips, cells))| (pair, (EXCHANGES * strips, EXCHANGES * cells))).collect();
    let entries = |phase: &str| report_phase_calls().into_iter().find(|(name, _)| *name == phase).map_or(0, |(_, count)| count);

    reset_profile();
    march(&partition, &schedule, &devices, &LocalCopy);
    assert_eq!(traffic(), whole_exchanges, "the steps of the march on the strip transport");
    assert_eq!(report_halo_startup(), (one_exchange.clone(), Vec::new()), "the startup of the march on the strip transport");
    assert_eq!(entries("exchange"), EXCHANGES + 1, "the march entered the exchange phase another number of times");
    assert!(report_halo_transfers().is_empty(), "the strip transport booked batched payloads");

    reset_profile();
    march(&partition, &schedule, &devices, &BatchedCopy::default());
    assert_eq!(traffic(), whole_exchanges, "the march on the batched transport moved other strips");
    let payloads: BTreeMap<(i32, i32), (u64, u64)> = report_halo_transfers().into_iter().collect();
    let one_payload_per_exchange: BTreeMap<(i32, i32), (u64, u64)> = expected.iter().map(|(&pair, &(_, cells))| (pair, (EXCHANGES, EXCHANGES * 8 * cells))).collect();
    assert_eq!(payloads, one_payload_per_exchange, "the batched transport's payloads and bytes per directed pair over the steps");
    let startup_payloads: Vec<((i32, i32), (u64, u64))> = expected.iter().map(|(&pair, &(_, cells))| (pair, (1, 8 * cells))).collect();
    assert_eq!(report_halo_startup(), (one_exchange, startup_payloads), "the startup of the march on the batched transport");
    assert_eq!(entries("halo_complete"), 2 * (EXCHANGES + 1), "the batched transport completed other than once per axis per exchange");
    // an axis's four lanes each hold their payload packed and received, with a 4-byte offset per
    // cell: 20 bytes per cell; the first axis's pairs are (b, 2 + b), the second's (2a, 2a + 1)
    let axis_cells = |first: bool| expected.iter().filter(|(pair, _)| ((pair.0 - pair.1).abs() == 2) == first).map(|(_, counts)| counts.1).sum::<u64>();
    let in_use = 20 * axis_cells(true).max(axis_cells(false));
    assert_eq!(report_halo_scratch_peak() as u64, in_use, "the batched transport's peak payload and offset bytes in use");
    // every lane's buffers stay allocated across scatters, so the allocation covers both axes'
    // payloads at once, with the landing records
    assert!(
        report_halo_scratch_allocated_peak() as u64 >= 20 * (axis_cells(true) + axis_cells(false)),
        "the batched transport's allocated scratch {} is below the two axes' payloads, {} bytes",
        report_halo_scratch_allocated_peak(),
        20 * (axis_cells(true) + axis_cells(false))
    );
}

/// four RK2 steps of the production march over the uneven 2 x 2 cut with `transport`
fn march<T: symbi::sim::decomp::HaloTransport>(partition: &Partition<2>, schedule: &Schedule<2>, devices: &[i32], transport: &T) {
    let (mut sims, kernel_sets): (Vec<Sim>, Vec<Kern>) = (0..partition.n_tiles()).map(|f| tile(partition, f)).unzip();
    let mut stores: Vec<&mut Store> = sims.iter_mut().map(|s| &mut **s).collect();
    let kernels: Vec<&Kern> = kernel_sets.iter().collect();
    let mut steps = 0u64;
    evolve_scheduled(&mut stores, &kernels, schedule, devices, Timestepping::Rk2, 0.0, 1.0, 1, transport, |iteration, _, _| {
        steps = iteration;
        if iteration >= 4 { ControlFlow::Break(()) } else { ControlFlow::Continue(()) }
    });
    assert_eq!(steps, 4, "the march stopped after {steps} steps where four were asked");
}
