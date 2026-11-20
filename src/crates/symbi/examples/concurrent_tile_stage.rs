// =============================================================================
// concurrent_tile_stage.rs
//
// times the adiabatic flux -> conserved update -> recovery sequence over
// independent 2d cartesian tiles under two schedules at one thread count, and
// writes the bits of the conserved fields after the update, of the primitives
// after the recovery and of the recovery status to a file:
// - production: the march thread visits the tiles in order through each tile's
//   kernel set, every dispatch under the executor's own policy
// - concurrent: one tile per pool thread through the kernel set's stage read
//   set, every dispatch a single serial block; the bits equal the same
//   dispatches made in tile order
// the kernel set's methods and the read set's methods are one implementation.
// one cell of one tile carries a conserved energy the recovery refuses; both
// schedules flag that cell alone. every sweep starts from the same input.
//
// the read set is `Send + Sync` and each tile is owned by one thread at a time
// (`Send`), both checked at compile time.
//
// inputs (environment):
//   TILE_STAGE_ARM    production | concurrent
//   TILE_STAGE_OUT    file that receives the bits
//   TILE_STAGE_TILES  tile count (default 64), TILE_STAGE_SWEEPS timed sweeps (default 100)
//   SYMBI_BLOCK       unset for production; an edge past the tile for concurrent
//   RAYON_NUM_THREADS the thread budget of both arms
// usage:
//  TILE_STAGE_ARM=production RAYON_NUM_THREADS=6 cargo run --release -p symbi --example concurrent_tile_stage
//  TILE_STAGE_ARM=concurrent SYMBI_BLOCK=4096 RAYON_NUM_THREADS=6 cargo run --release -p symbi --example concurrent_tile_stage
// =============================================================================

use rayon::iter::{IndexedParallelIterator, IntoParallelRefMutIterator, ParallelIterator};
use symbi::regimes::substrate_newton::{AdiabaticStageRead, AdiabaticSubstrateKernelSet};
use symbi::sim::state::*;
use symbi::sim::substrate_seam::KernelSet;
use symbi_algebra::Tensor;
use symbi_geometry::Cartesian;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::newtonian::Newtonian;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::state::Prim;
use symbi_xpu::{CpuSpace, HostMemory};

const GAMMA: f64 = 5.0 / 3.0;
const NX: usize = 128;
const NY: usize = 64;
const DT: f64 = 5.0e-4;
/// the tile and the cell whose conserved energy the recovery refuses
const BAD_TILE: usize = 5;
const BAD_CELL: [isize; 2] = [37, 21];

type Tile = SimState<Newtonian, 2, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>;
type Kernels = AdiabaticSubstrateKernelSet<HostMemory, f64, 2>;

const fn shared_across_threads<T: Send + Sync>() {}
const fn owned_by_one_thread<T: Send>() {}
const _: () = shared_across_threads::<AdiabaticStageRead>();
const _: () = owned_by_one_thread::<Tile>();

/// a sheared layer with a transverse ripple, its phase set by the tile index
fn tile(kk: usize) -> Tile {
    let (dx, dy) = (1.0 / NX as f64, 1.0 / NY as f64);
    let phase = 0.37 * kk as f64;
    Tile::build(Newtonian, IdealGas { gamma: GAMMA }, Cartesian)
        .cells([NX, NY])
        .spacing([dx, dy])
        .boundaries(Boundaries::uniform(BoundaryType::Periodic))
        .allocate()
        .expect("the tile allocates")
        .set_initial(move |x| {
            let layer = ((x[1] - 0.5) / 0.05).tanh();
            let ripple = (std::f64::consts::TAU * (2.0 * x[0] + phase)).sin();
            Prim::adiabatic(
                Density(1.5 + 0.5 * layer + 0.1 * ripple),
                Tensor::new([0.5 * layer, 0.1 * ripple * (-(x[1] - 0.5).powi(2) / 0.01).exp()]),
                Pressure(2.5 + 0.2 * (std::f64::consts::TAU * (x[1] + phase)).cos()),
            )
        })
        .build()
}

/// the fields a sweep reads and overwrites: conserved, then primitive
fn state_fields(tile: &Tile) -> [&symbi::symbi_grid::Field<f64, 2, HostMemory>; 8] {
    let (cons, prim) = (&tile.fields.cons, &tile.fields.prim);
    [
        &cons.den,
        &cons.mom[0],
        &cons.mom[1],
        cons.nrg_field().expect("cons.nrg"),
        &prim.rho,
        &prim.vel[0],
        &prim.vel[1],
        prim.pre_field().expect("prim.pre"),
    ]
}

fn save(tiles: &[Tile]) -> Vec<Vec<Vec<f64>>> {
    tiles.iter().map(|tile| state_fields(tile).iter().map(|field| field.download().expect("a host field")).collect()).collect()
}

fn restore(tiles: &[Tile], input: &[Vec<Vec<f64>>]) {
    for (tile, saved) in tiles.iter().zip(input) {
        for (field, values) in state_fields(tile).iter().zip(saved) {
            field.upload(values).expect("a host field");
        }
    }
}

/// the bits of fields `which` of the state over every tile's interior
fn interior_bits(tiles: &[Tile], which: std::ops::Range<usize>) -> Vec<u64> {
    let mut out = Vec::new();
    for tile in tiles {
        for field in &state_fields(tile)[which.clone()] {
            let view = field.view();
            out.extend(tile.geom.interior.iter().map(|cc| view.at(cc).to_bits()));
        }
    }
    out
}

/// the recovery status bits over every interior, and the cells it marks refused
fn recovery(tiles: &[Tile]) -> (Vec<u64>, Vec<(usize, [isize; 2])>) {
    let (mut bits, mut refused) = (Vec::new(), Vec::new());
    for (kk, tile) in tiles.iter().enumerate() {
        let status = tile.fields.c2p_error.view();
        for cc in tile.geom.interior.iter() {
            let value = *status.at(cc);
            bits.push(value.to_bits());
            if value != 0.0 {
                refused.push((kk, cc));
            }
        }
    }
    (bits, refused)
}

/// how a schedule runs one span of the sequence over every tile
trait Schedule {
    fn update(&self, tiles: &mut [Tile]);
    fn recover(&self, tiles: &mut [Tile]);
    fn sequence(&self, tiles: &mut [Tile]);
}

/// tile order on the march thread, through each tile's kernel set
struct Production<'a>(&'a [Kernels]);

impl Schedule for Production<'_> {
    fn update(&self, tiles: &mut [Tile]) {
        for (tile, set) in tiles.iter().zip(self.0) {
            set.flux(tile, 0);
            set.flux(tile, 1);
            set.godunov_stage(tile, DT, 0.0, 1.0);
        }
    }
    fn recover(&self, tiles: &mut [Tile]) {
        for (tile, set) in tiles.iter().zip(self.0) {
            set.c2p(tile);
        }
    }
    fn sequence(&self, tiles: &mut [Tile]) {
        for (tile, set) in tiles.iter().zip(self.0) {
            set.flux(tile, 0);
            set.flux(tile, 1);
            set.godunov_stage(tile, DT, 0.0, 1.0);
            set.c2p(tile);
        }
    }
}

fn update_from_read(tile: &mut Tile, read: &AdiabaticStageRead) {
    read.flux(&*tile, 0);
    read.flux(&*tile, 1);
    read.godunov(&*tile, DT, 0.0, 1.0, None);
}

/// through each tile's read set: tile order on the march thread, or one tile per pool thread
struct FromRead<'a> {
    reads: &'a [AdiabaticStageRead],
    together: bool,
    /// the pool threads that ran a tile
    workers: std::sync::Mutex<std::collections::BTreeSet<Option<usize>>>,
}

impl FromRead<'_> {
    fn each(&self, tiles: &mut [Tile], op: impl Fn(&mut Tile, &AdiabaticStageRead) + Sync) {
        if self.together {
            tiles.par_iter_mut().with_max_len(1).enumerate().for_each(|(kk, tile)| {
                op(tile, &self.reads[kk]);
                self.workers.lock().unwrap().insert(rayon::current_thread_index());
            });
        } else {
            for (kk, tile) in tiles.iter_mut().enumerate() {
                op(tile, &self.reads[kk]);
            }
        }
    }
}

impl Schedule for FromRead<'_> {
    fn update(&self, tiles: &mut [Tile]) {
        self.each(tiles, update_from_read);
    }
    fn recover(&self, tiles: &mut [Tile]) {
        self.each(tiles, |tile, read| read.c2p(&*tile));
    }
    fn sequence(&self, tiles: &mut [Tile]) {
        self.each(tiles, |tile, read| {
            update_from_read(tile, read);
            read.c2p(&*tile);
        });
    }
}

/// the bits one schedule produces from the input: conserved after the update, primitives and
/// recovery status after the recovery, with the refused cell asserted
fn checked(schedule: &impl Schedule, tiles: &mut [Tile], kernels: &[Kernels], input: &[Vec<Vec<f64>>]) -> Vec<u64> {
    restore(tiles, input);
    let before = interior_bits(tiles, 0..4);
    schedule.update(tiles);
    let mut bits = interior_bits(tiles, 0..4);
    assert!(bits != before, "the update left the conserved fields as they were");
    assert!(bits.iter().all(|&b| f64::from_bits(b).is_finite()));
    schedule.recover(tiles);
    bits.extend(interior_bits(tiles, 4..8));
    let (status, refused) = recovery(tiles);
    assert_eq!(refused, vec![(BAD_TILE, BAD_CELL)], "the recovery refuses the planted cell alone");
    for (kk, (tile, set)) in tiles.iter().zip(kernels).enumerate() {
        assert_eq!(set.recovery_status(tile) != 0, kk == BAD_TILE, "tile {kk}'s recovery status");
    }
    bits.extend(status);
    // the whole sequence tile by tile lands on the same bits as the two spans
    restore(tiles, input);
    schedule.sequence(tiles);
    let mut whole = interior_bits(tiles, 0..4);
    whole.extend(interior_bits(tiles, 4..8));
    whole.extend(recovery(tiles).0);
    assert!(whole == bits, "the sequence run whole differs from the sequence run in two spans");
    bits
}

/// microseconds per sequence over `sweeps` timed sweeps after a warm-up, each from the restored
/// input: median, min, max
fn time(sweeps: usize, schedule: &impl Schedule, tiles: &mut [Tile], input: &[Vec<Vec<f64>>]) -> (f64, f64, f64) {
    let mut each = Vec::with_capacity(sweeps);
    for sweep in 0..sweeps + 10 {
        restore(tiles, input);
        let start = std::time::Instant::now();
        schedule.sequence(tiles);
        if sweep >= 10 {
            each.push(start.elapsed().as_secs_f64() * 1e6);
        }
    }
    each.sort_by(f64::total_cmp);
    (each[each.len() / 2], each[0], each[each.len() - 1])
}

fn main() {
    let arm = std::env::var("TILE_STAGE_ARM").expect("TILE_STAGE_ARM is production or concurrent");
    let count: usize = std::env::var("TILE_STAGE_TILES").map_or(64, |v| v.parse().expect("a tile count"));
    let sweeps: usize = std::env::var("TILE_STAGE_SWEEPS").map_or(100, |v| v.parse().expect("a sweep count"));
    let block = std::env::var("SYMBI_BLOCK").ok();
    assert!(count > BAD_TILE);
    let bits = symbi::symbi_exec::policy::march_in_own_pool("stage-march", 64 * 1024 * 1024, move || {
        assert_eq!(rayon::current_thread_index(), Some(0), "the march is worker 0 of its pool");
        let threads = rayon::current_num_threads();
        let mut tiles: Vec<Tile> = (0..count).map(tile).collect();
        let kernels: Vec<Kernels> = tiles.iter().map(|tile| Kernels::new(GAMMA, 0.4, &tile.geom.allocated)).collect();
        for (tile, set) in tiles.iter().zip(&kernels) {
            set.c2p(tile);
            set.ghost_fill(tile);
            set.snapshot(tile);
            assert!(!set.fuse_runtime && set.fused_source.is_none() && set.runtime_source.is_none(), "the set's update is the plain one");
        }
        // primitives stay physical there, so the flux is finite and the update carries the energy on
        tiles[BAD_TILE].fields.cons.nrg_field().expect("cons.nrg").set(BAD_CELL, -1.0e3);
        let input = save(&tiles);
        match arm.as_str() {
            "production" => {
                assert!(block.is_none(), "production runs under the executor's own policy");
                let schedule = Production(&kernels);
                let bits = checked(&schedule, &mut tiles, &kernels, &input);
                let (median, low, high) = time(sweeps, &schedule, &mut tiles, &input);
                println!("arm=production tiles={count} threads={threads} values={} sequence_us median={median:.1} min={low:.1} max={high:.1}", bits.len());
                bits
            }
            "concurrent" => {
                let edge: usize = block.as_deref().and_then(|v| v.parse().ok()).expect("SYMBI_BLOCK is one edge");
                assert!(edge > NX.max(NY) + 1, "each dispatch is one serial block");
                let reads: Vec<AdiabaticStageRead> = kernels.iter().map(Kernels::stage_read).collect();
                let in_order = FromRead { reads: &reads, together: false, workers: Default::default() };
                let together = FromRead { reads: &reads, together: true, workers: Default::default() };
                let reference = checked(&in_order, &mut tiles, &kernels, &input);
                let bits = checked(&together, &mut tiles, &kernels, &input);
                let workers = together.workers.lock().unwrap().len();
                assert!(threads == 1 || workers > 1, "the checked tiles all ran on one thread of {threads}; the comparison is vacuous");
                assert!(bits == reference, "a value differs between the in-order and the concurrent sequence");
                let (median, low, high) = time(sweeps.min(30), &in_order, &mut tiles, &input);
                println!("arm=in-order-serial-kernel tiles={count} threads=1 sequence_us median={median:.1} min={low:.1} max={high:.1}");
                let (median, low, high) = time(sweeps, &together, &mut tiles, &input);
                println!("arm=concurrent tiles={count} threads={threads} workers_seen={workers} values={} bitwise=equal sequence_us median={median:.1} min={low:.1} max={high:.1}", bits.len());
                bits
            }
            other => panic!("unknown arm {other}"),
        }
    });
    if let Ok(path) = std::env::var("TILE_STAGE_OUT") {
        let bytes: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
        std::fs::write(&path, bytes).expect("the bits file is written");
    }
}
