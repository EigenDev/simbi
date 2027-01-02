// =============================================================================
// decomp_deferred_transport.rs
//
// the halo exchange's completion points, held through the production tiled march by a
// transport that models a queued device transfer: a strip's source is read when the strip is
// handed over (the gather is launched), and a strip bound for one chosen tile is written only
// when the exchange calls `complete`, while the strips of every other tile land at once.
//
// a viscous vortex array on an uneven 2 x 2 cut reads its cut corners through the stress's
// cross derivative, so the march equals the single tile bit for bit only if
// - every strip has landed before the destination tile's next reader, and
// - the first axis's strips have landed before the second axis gathers the ghosts they wrote,
//   which is how a corner value reaches the diagonal tile.
// the test asserts the transport held strips back and that none stayed queued.
//
// run: cargo test -p symbi --test decomp_deferred_transport
// =============================================================================
use std::cell::{Cell, RefCell};
use std::f64::consts::PI;
use std::ops::ControlFlow;
use symbi::regimes::substrate_newton::AdiabaticSubstrateKernelSet;
use symbi::sim::decomp::{HaloTransport, LocalCopy, Partition, Schedule, evolve_scheduled, unflatten};
use symbi::sim::state::*;
use symbi_algebra::{Domain, Tensor};
use symbi_geometry::Cartesian;
use symbi_grid::Field;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::newtonian::Newtonian;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::state::Prim;
use symbi_sim::substrate_seam::WithViscosity;
use symbi_xpu::{CpuSpace, HostMemory, MemorySpace};

type Sim = SimState<Newtonian, 2, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>;
type Kern = AdiabaticSubstrateKernelSet<HostMemory, f64, 2>;
type Store = FieldStore<2, 2, HostMemory, f64>;

const N: usize = 32;
const H: f64 = 1.0 / N as f64;
const GAMMA: f64 = 1.4;
const NU: f64 = 0.02;
const STEPS: u64 = 6;
/// the tile whose incoming strips wait for `complete`
const HELD: i32 = 3;

/// a vortex array in a density ripple on an open domain: outflow outer faces, every cut face
/// filled by the exchange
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
        .set_initial(|[x, y]| {
            Prim::adiabatic(
                Density(1.0 + 0.1 * (2.0 * PI * x).cos() * (2.0 * PI * y).cos()),
                Tensor::new([0.3 * (2.0 * PI * y).sin() * (2.0 * PI * x).cos(), -0.3 * (2.0 * PI * x).sin() * (2.0 * PI * y).cos()]),
                Pressure(1.0),
            )
        })
        .build();
    let k = Kern::new(GAMMA, 0.3, &sim.geom.allocated).with_viscosity(NU);
    (sim, k)
}

/// a strip gathered and waiting to be written: the destination field's storage, the flat
/// offsets of the destination cells, and the values read from the source
struct Strip {
    base: *mut f64,
    offsets: Vec<usize>,
    values: Vec<f64>,
}

impl Strip {
    fn land(self) {
        for (offset, value) in self.offsets.into_iter().zip(self.values) {
            // the offsets index the destination field's own allocation, which outlives the march
            // safety: the deferred transfer retains the backing field through completion. the
            // destination offset belongs to its allocated halo.
            unsafe { *self.base.add(offset) = value };
        }
    }
}

/// reads every strip's source at once; writes a strip bound for `HELD` at the next `complete`
/// and every other strip immediately
#[derive(Default)]
struct Deferred {
    queue: RefCell<Vec<Strip>>,
    held_back: Cell<usize>,
}

impl HaloTransport for Deferred {
    fn copy_region<const D: usize, M: MemorySpace>(&self, src: &Field<f64, D, M>, src_region: &Domain<D>, dst: &Field<f64, D, M>, dst_region: &Domain<D>, _src_dev: i32, dst_dev: i32) {
        let view = src.view();
        let strip = Strip {
            base: dst.as_mut_ptr(),
            offsets: dst_region.iter().map(|c| dst.domain().flat_index(c)).collect(),
            values: src_region.iter().map(|c| *view.at(c)).collect(),
        };
        if dst_dev == HELD {
            self.held_back.set(self.held_back.get() + 1);
            self.queue.borrow_mut().push(strip);
        } else {
            strip.land();
        }
    }

    fn complete(&self) {
        for strip in self.queue.borrow_mut().drain(..) {
            strip.land();
        }
    }
}

/// the conserved density, momentum and energy of every cell of the whole grid after `STEPS`
/// steps of the production march over `partition` with `transport`
fn march<T: HaloTransport>(partition: &Partition<2>, transport: &T) -> Vec<u64> {
    let (mut sims, kernel_sets): (Vec<Sim>, Vec<Kern>) = (0..partition.n_tiles()).map(|f| tile(partition, f)).unzip();
    let schedule = Schedule::open(partition.counts(), sims[0].geom.ng);
    let devices: Vec<i32> = (0..partition.n_tiles() as i32).collect();
    let kernels: Vec<&Kern> = kernel_sets.iter().collect();
    let mut steps = 0;
    {
        let mut stores: Vec<&mut Store> = sims.iter_mut().map(|s| &mut **s).collect();
        evolve_scheduled(&mut stores, &kernels, &schedule, &devices, Timestepping::Rk2, 0.0, 1.0, 1, transport, |iteration, _, _| {
            steps = iteration;
            if iteration >= STEPS { ControlFlow::Break(()) } else { ControlFlow::Continue(()) }
        });
    }
    assert_eq!(steps, STEPS, "the march stopped after {steps} steps");
    let counts = partition.counts();
    let mut out = vec![0u64; 4 * N * N];
    for (flat, sim) in sims.iter().enumerate() {
        let ext = partition.tile_extents(unflatten(flat, counts));
        let lo = [sim.geom.interior.spaces[0].lo, sim.geom.interior.spaces[1].lo];
        let c = &sim.fields.cons;
        let (den, m0, m1, nrg) = (c.den.view(), c.mom[0].view(), c.mom[1].view(), c.nrg_field().expect("energy").view());
        for cell in sim.geom.interior.iter() {
            let g = (ext[0].0 + (cell[0] - lo[0]) as usize) * N + ext[1].0 + (cell[1] - lo[1]) as usize;
            out[4 * g] = den.at(cell).to_bits();
            out[4 * g + 1] = m0.at(cell).to_bits();
            out[4 * g + 2] = m1.at(cell).to_bits();
            out[4 * g + 3] = nrg.at(cell).to_bits();
        }
    }
    out
}

#[test]
fn a_tile_whose_strips_wait_for_completion_marches_as_the_single_tile() {
    let one = march(&Partition::explicit([N, N], [Vec::new(), Vec::new()]).unwrap(), &LocalCopy);
    let uneven = Partition::explicit([N, N], [vec![20], vec![12]]).unwrap();
    let immediate = march(&uneven, &LocalCopy);
    assert_eq!(immediate, one, "four tiles with immediate strips differ from one tile; the comparison's premise fails");
    let deferred = Deferred::default();
    let held = march(&uneven, &deferred);
    assert!(deferred.held_back.get() > 0, "no strip was held back; the gate tests nothing");
    assert!(deferred.queue.borrow().is_empty(), "the march ended with strips still queued");
    let differing = held.iter().zip(&one).filter(|(a, b)| a != b).count();
    assert_eq!(differing, 0, "{differing} conserved values differ from the single tile after strips bound for tile {HELD} waited for completion");
}
