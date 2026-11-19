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
// - the production march books whole strips on the same pairs, the two directions of a pair
//   equal in strips and cells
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
use symbi_sim::driver::{report_halo_traffic, reset_profile};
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

#[test]
fn the_profile_books_each_strip_on_its_device_pair() {
    // sound here because this binary runs only this test
    unsafe { std::env::set_var("SYMBI_PROFILE", "1") };
    let partition = Partition::explicit(CELLS, [vec![CUTS[0]], vec![CUTS[1]]]).unwrap();
    let (mut sims, kernel_sets): (Vec<Sim>, Vec<Kern>) = (0..partition.n_tiles()).map(|f| tile(&partition, f)).unzip();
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

    reset_profile();
    let mut steps = 0u64;
    {
        let mut stores: Vec<&mut Store> = sims.iter_mut().map(|s| &mut **s).collect();
        let kernels: Vec<&Kern> = kernel_sets.iter().collect();
        // four steps of a march whose end time lies far beyond them; the traffic includes the
        // priming exchange before the first step
        evolve_scheduled(&mut stores, &kernels, &schedule, &devices, Timestepping::Rk2, 0.0, 1.0, 1, &LocalCopy, |iteration, _, _| {
            steps = iteration;
            if iteration >= 4 { ControlFlow::Break(()) } else { ControlFlow::Continue(()) }
        });
    }
    assert_eq!(steps, 4, "the march stopped after {steps} steps where four were asked");
    let march = traffic();
    assert_eq!(march.keys().collect::<Vec<_>>(), expected.keys().collect::<Vec<_>>(), "the march moved strips between other pairs than one exchange does");
    for (&(src, dst), &(strips, cells)) in &march {
        assert_eq!(march[&(dst, src)], (strips, cells), "the two directions of pair {src}-{dst} differ");
        println!("pair {src}->{dst}: {strips} strips, {cells} cells over the priming exchange and {steps} steps");
    }
}
