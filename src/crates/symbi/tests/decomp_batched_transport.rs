// =============================================================================
// decomp_batched_transport.rs
//
// the batched host transport against the strip transport, through the production tiled march
// of a viscous vortex array on an uneven 2 x 2 cut (the viscous stress reads the cut corners
// through its cross derivative, so a corner value that arrives late changes the result).
// - every conserved and primitive field of every tile, ghost cells included, equals the strip
//   transport's bit for bit, and the interiors equal the single tile's
// - a destination whose scatter is held until every other destination has scattered still
//   holds the payload it was sent, bit for bit, while the others land, and the march keeps
//   the strip transport's bits: the next axis read that tile's corners after its scatter
// - a scatter that lands one completion late, after the next axis gathered, changes the
//   result, so the completion the second check holds is the one the corners depend on
// - the cell-field and ito-coefficient exchanges deliver each tile's corner ghost from the tile
//   diagonal to it, on both transports: with every tile's interior holding its own mark, the
//   ghost beside each cut and the ghost at the shared corner hold the marks of the three
//   neighbors
// - a strip whose destination field's last handle is dropped before the completion keeps that
//   field's allocation alive until it has landed, and releases it then
//
// run: cargo test -p symbi --test decomp_batched_transport
// =============================================================================
use std::cell::{Cell, RefCell};
use std::f64::consts::PI;
use std::ops::ControlFlow;
use symbi::regimes::substrate_newton::AdiabaticSubstrateKernelSet;
use symbi::sim::decomp::{HaloTransport, LocalCopy, Partition, Schedule, evolve_scheduled, exchange_cell_field, exchange_ito_coefficients, unflatten};
use symbi::sim::state::*;
use symbi_algebra::{Domain, Tensor};
use symbi_geometry::Cartesian;
use symbi_grid::Field;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::newtonian::Newtonian;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::state::Prim;
use symbi_sim::halo_batch::BatchedCopy;
use symbi_sim::substrate_seam::WithViscosity;
use symbi_xpu::{CpuSpace, HostMemory, MemorySpace, MemoryStorage};

type Sim = SimState<Newtonian, 2, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>;
type Kern = AdiabaticSubstrateKernelSet<HostMemory, f64, 2>;
type Store = FieldStore<2, 2, HostMemory, f64>;

const N: usize = 32;
const H: f64 = 1.0 / N as f64;
const GAMMA: f64 = 1.4;
const NU: f64 = 0.02;
const STEPS: u64 = 6;
/// the tile whose scatter the delaying transports hold: the one diagonal to tile 0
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

/// the state a march left: every conserved and primitive field of every tile over its whole
/// allocation, and the conserved interior assembled on the whole grid
struct Marched {
    tiles: Vec<Vec<u64>>,
    interior: Vec<u64>,
}

/// `STEPS` steps of the production march over `partition` with `transport`
fn march<T: HaloTransport>(partition: &Partition<2>, transport: &T) -> Marched {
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
    let mut interior = vec![0u64; 4 * N * N];
    let mut tiles = Vec::new();
    for (flat, sim) in sims.iter().enumerate() {
        let fields: Vec<&Field<f64, 2, HostMemory>> = sim.fields.cons.exchange_fields().into_iter().chain(sim.fields.prim.exchange_fields()).collect();
        assert_eq!(fields.len(), 8, "four conserved and four primitive fields");
        tiles.push(fields.iter().flat_map(|f| f.domain().iter().map(|c| f.view().at(c).to_bits()).collect::<Vec<_>>()).collect());
        let ext = partition.tile_extents(unflatten(flat, counts));
        let lo = [sim.geom.interior.spaces[0].lo, sim.geom.interior.spaces[1].lo];
        for cell in sim.geom.interior.iter() {
            let g = (ext[0].0 + (cell[0] - lo[0]) as usize) * N + ext[1].0 + (cell[1] - lo[1]) as usize;
            for (k, field) in fields[..4].iter().enumerate() {
                interior[4 * g + k] = field.view().at(cell).to_bits();
            }
        }
    }
    Marched { tiles, interior }
}

fn uneven() -> Partition<2> {
    Partition::explicit([N, N], [vec![20], vec![12]]).unwrap()
}

/// the values of `got` differing from `want`, tile by tile
fn differing(got: &Marched, want: &Marched) -> Vec<usize> {
    got.tiles.iter().zip(&want.tiles).map(|(a, b)| a.iter().zip(b).filter(|(x, y)| x != y).count()).collect()
}

#[test]
fn the_batched_transport_leaves_every_field_the_strip_transport_leaves() {
    let one = march(&Partition::explicit([N, N], [Vec::new(), Vec::new()]).unwrap(), &LocalCopy);
    let strips = march(&uneven(), &LocalCopy);
    assert_eq!(strips.interior, one.interior, "four tiles on the strip transport differ from one tile; the comparison's premise fails");
    let batched = march(&uneven(), &BatchedCopy::default());
    assert_eq!(differing(&batched, &strips), [0; 4], "values differing per tile, ghost cells included, between the batched and the strip transport");
    assert_eq!(batched.interior, one.interior, "four tiles on the batched transport differ from one tile");
}

/// completes by moving every payload, scattering every destination but `HELD`, checking that
/// `HELD` still holds the payload it was sent, and scattering `HELD` last
struct HeldScatter {
    inner: BatchedCopy,
    /// completions at which another destination scattered while `HELD` waited
    overtaken: Cell<usize>,
}

impl HaloTransport for HeldScatter {
    fn copy_region<const D: usize, M: MemorySpace>(&self, src: &Field<f64, D, M>, src_region: &Domain<D>, dst: &Field<f64, D, M>, dst_region: &Domain<D>, src_dev: i32, dst_dev: i32) {
        self.inner.copy_region(src, src_region, dst, dst_region, src_dev, dst_dev)
    }

    fn complete(&self) {
        self.inner.move_payloads();
        let waiting = self.inner.awaiting_scatter();
        if !waiting.contains(&HELD) {
            waiting.into_iter().for_each(|dst| self.inner.scatter(dst));
            return;
        }
        let sent = self.inner.received_bits(HELD);
        assert!(!sent.is_empty(), "the held destination holds an empty payload");
        let others: Vec<i32> = waiting.into_iter().filter(|&dst| dst != HELD).collect();
        for &dst in &others {
            self.inner.scatter(dst);
        }
        assert_eq!(self.inner.awaiting_scatter(), [HELD], "the held destination alone still awaits its scatter");
        assert_eq!(self.inner.received_bits(HELD), sent, "the held destination's payload changed while the other destinations scattered");
        if !others.is_empty() {
            self.overtaken.set(self.overtaken.get() + 1);
        }
        self.inner.scatter(HELD);
    }
}

#[test]
fn a_held_scatter_keeps_its_payload_while_the_other_destinations_land() {
    let strips = march(&uneven(), &LocalCopy);
    let held = HeldScatter { inner: BatchedCopy::default(), overtaken: Cell::new(0) };
    let marched = march(&uneven(), &held);
    // the priming exchange, then per step one exchange after each of the two stages and one
    // after the viscous pass's recovery; two axes each
    assert_eq!(held.overtaken.get() as u64, 2 * (1 + 3 * STEPS), "the completions at which another destination scattered while tile {HELD} waited");
    assert_eq!(differing(&marched, &strips), [0; 4], "values differing per tile after tile {HELD}'s scatter ran last at every completion");
}

/// scatters `HELD`'s payload one completion late: at the start of the next completion, after
/// the strips of the axis between were gathered
struct LateScatter {
    inner: BatchedCopy,
    late: RefCell<bool>,
}

impl HaloTransport for LateScatter {
    fn copy_region<const D: usize, M: MemorySpace>(&self, src: &Field<f64, D, M>, src_region: &Domain<D>, dst: &Field<f64, D, M>, dst_region: &Domain<D>, src_dev: i32, dst_dev: i32) {
        self.inner.copy_region(src, src_region, dst, dst_region, src_dev, dst_dev)
    }

    fn complete(&self) {
        if self.late.replace(false) {
            self.inner.scatter(HELD);
        }
        self.inner.move_payloads();
        for dst in self.inner.awaiting_scatter() {
            if dst == HELD {
                *self.late.borrow_mut() = true;
            } else {
                self.inner.scatter(dst);
            }
        }
    }
}

#[test]
fn a_scatter_one_completion_late_changes_the_result() {
    let strips = march(&uneven(), &LocalCopy);
    let late = march(&uneven(), &LateScatter { inner: BatchedCopy::default(), late: RefCell::new(false) });
    assert_ne!(late.interior, strips.interior, "a scatter landing after the next axis gathered left the interiors unchanged; the held-scatter check tests no dependency");
}

/// the mark tile `k`'s interior holds
fn mark(k: usize) -> f64 {
    10.0 + k as f64
}

/// a field over `sim`'s allocation, zero in the ghosts and `value` over the interior
fn marked(sim: &Sim, value: f64) -> Field<f64, 2, HostMemory> {
    let field = Field::zeros(&sim.geom.allocated).expect("field");
    let mut view = field.view_mut();
    for cell in sim.geom.interior.iter() {
        *view.at_mut(cell) = value;
    }
    field
}

/// with tile t = 2 i + j holding `mark(t)`, the first ghost cells of every tile beside its two
/// cuts and at the corner they share hold the marks of the tile across each cut and of the
/// diagonal tile
fn assert_neighbor_marks(what: &str, sims: &[Sim], fields: &[&Field<f64, 2, HostMemory>]) {
    for (t, (sim, field)) in sims.iter().zip(fields).enumerate() {
        let (i, j) = (t / 2, t % 2);
        let interior = &sim.geom.interior;
        // the first ghost index past the cut and the interior index beside it, per axis
        let past = |axis: usize, low_tile: bool| if low_tile { interior.spaces[axis].hi } else { interior.spaces[axis].lo - 1 };
        let beside = |axis: usize, low_tile: bool| if low_tile { interior.spaces[axis].hi - 1 } else { interior.spaces[axis].lo };
        let view = field.view();
        let across_first = 2 * (1 - i) + j;
        let across_second = 2 * i + (1 - j);
        let diagonal = 2 * (1 - i) + (1 - j);
        assert_eq!(*view.at([past(0, i == 0), beside(1, j == 0)]), mark(across_first), "{what}: tile {t}'s ghost across the first axis's cut");
        assert_eq!(*view.at([beside(0, i == 0), past(1, j == 0)]), mark(across_second), "{what}: tile {t}'s ghost across the second axis's cut");
        assert_eq!(*view.at([past(0, i == 0), past(1, j == 0)]), mark(diagonal), "{what}: tile {t}'s corner ghost, which the diagonal tile {diagonal} owns");
    }
}

fn four_tiles() -> (Vec<Sim>, Schedule<2>, Vec<i32>) {
    let partition = uneven();
    let sims: Vec<Sim> = (0..4).map(|f| tile(&partition, f).0).collect();
    let schedule = Schedule::open(partition.counts(), sims[0].geom.ng);
    (sims, schedule, (0..4).collect())
}

fn cell_field_corners<T: HaloTransport>(what: &str, transport: &T) {
    let (sims, schedule, devices) = four_tiles();
    let fields: Vec<Field<f64, 2, HostMemory>> = sims.iter().enumerate().map(|(k, sim)| marked(sim, mark(k))).collect();
    let stores: Vec<&Store> = sims.iter().map(|s| &**s).collect();
    let borrowed: Vec<&Field<f64, 2, HostMemory>> = fields.iter().collect();
    exchange_cell_field(&stores, &borrowed, &schedule, &devices, transport);
    assert_neighbor_marks(what, &sims, &borrowed);
}

fn ito_corners<T: HaloTransport>(what: &str, transport: &T) {
    let (mut sims, schedule, devices) = four_tiles();
    for k in 0..4 {
        let coefficients = symbi_sim::tracers::ItoCoefficientFields {
            drift: std::array::from_fn(|_| marked(&sims[k], mark(k))),
            variance: std::array::from_fn(|_| marked(&sims[k], mark(k))),
            third: std::array::from_fn(|_| marked(&sims[k], mark(k))),
        };
        sims[k].ito_coefficients = Some(coefficients);
    }
    let stores: Vec<&Store> = sims.iter().map(|s| &**s).collect();
    exchange_ito_coefficients(&stores, &schedule, &devices, transport);
    for axis in 0..2 {
        for (name, pick) in [("drift", 0), ("variance", 1), ("third", 2)] {
            let fields: Vec<&Field<f64, 2, HostMemory>> = sims
                .iter()
                .map(|sim| {
                    let c = sim.ito_coefficients.as_ref().expect("coefficients");
                    [&c.drift[axis], &c.variance[axis], &c.third[axis]][pick]
                })
                .collect();
            assert_neighbor_marks(&format!("{what}, {name} along axis {axis}"), &sims, &fields);
        }
    }
}

#[test]
fn the_cell_field_exchange_delivers_the_diagonal_tiles_corner() {
    cell_field_corners("strip transport", &LocalCopy);
    cell_field_corners("batched transport", &BatchedCopy::default());
}

#[test]
fn the_ito_coefficient_exchange_delivers_the_diagonal_tiles_corner() {
    ito_corners("strip transport", &LocalCopy);
    ito_corners("batched transport", &BatchedCopy::default());
}

/// host memory that counts its live allocations
struct CountedHost;

static LIVE_ALLOCATIONS: std::sync::atomic::AtomicIsize = std::sync::atomic::AtomicIsize::new(0);

// safety: allocation accounting forwards the original host layout and synchronization contract.
unsafe impl MemoryStorage for CountedHost {
    type HostAccess = CountedHost;
    const IS_HOST_ACCESSIBLE: bool = HostMemory::IS_HOST_ACCESSIBLE;
    const IS_HOST_RESIDENT: bool = HostMemory::IS_HOST_RESIDENT;
    const IS_DEVICE_ACCESSIBLE: bool = HostMemory::IS_DEVICE_ACCESSIBLE;
    const IS_UNIFIED: bool = HostMemory::IS_UNIFIED;
    const PREFERRED_ALIGNMENT: usize = HostMemory::PREFERRED_ALIGNMENT;

    fn allocate(bytes: usize) -> symbi_xpu::Result<*mut u8> {
        LIVE_ALLOCATIONS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        HostMemory::allocate(bytes)
    }

    // safety: the owner returns the original pointer and layout once after the final use.
    unsafe fn deallocate(ptr: *mut u8, bytes: usize) {
        LIVE_ALLOCATIONS.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
        // safety: allocation delegated to the host with this same size.
        unsafe { HostMemory::deallocate(ptr, bytes) }
    }

    // safety: the caller supplies disjoint ranges valid for the byte count, with initialized
    // source bytes, exclusive destination access and completed prior writes.
    unsafe fn copy_to_host(dst: *mut u8, src: *const u8, bytes: usize) -> symbi_xpu::Result<()> {
        // safety: the copy contract supplies disjoint live ranges of the requested length and
        // exclusive access to the destination.
        unsafe { HostMemory::copy_to_host(dst, src, bytes) }
    }

    // safety: the caller supplies disjoint ranges valid for the byte count, with initialized
    // source bytes, exclusive destination access and completed prior writes.
    unsafe fn copy_from_host(dst: *mut u8, src: *const u8, bytes: usize) -> symbi_xpu::Result<()> {
        // safety: the copy contract supplies disjoint live ranges of the requested length and
        // exclusive access to the destination.
        unsafe { HostMemory::copy_from_host(dst, src, bytes) }
    }
}

// safety: allocation accounting forwards the original host layout and synchronization contract.
unsafe impl MemorySpace for CountedHost {}

/// the destination field's last handle is dropped between the strip's packing and the
/// completion: the queue keeps the allocation until the strip has landed, then releases it.
/// this binary's other tests allocate host memory, so the count moves with these fields alone
#[test]
fn a_queued_strip_owns_its_destination_until_it_lands() {
    let live = || LIVE_ALLOCATIONS.load(std::sync::atomic::Ordering::SeqCst);
    let domain = four_tiles().0[0].geom.allocated.clone();
    let src: Field<f64, 2, CountedHost> = Field::zeros(&domain).expect("source");
    let dst: Field<f64, 2, CountedHost> = Field::zeros(&domain).expect("destination");
    assert_eq!(live(), 2, "the source and the destination");
    let transport = BatchedCopy::default();
    transport.copy_region(&src, &domain, &dst, &domain, 0, 1);
    drop(dst);
    assert_eq!(live(), 2, "the destination's allocation was freed while its strip was queued; the completion would write into freed memory");
    transport.complete();
    assert!(transport.awaiting_scatter().is_empty(), "the completion left a payload queued");
    assert_eq!(live(), 1, "the queue kept the destination's allocation after its strip landed");
}
