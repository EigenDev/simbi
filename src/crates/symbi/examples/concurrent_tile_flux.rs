// =============================================================================
// concurrent_tile_flux.rs
//
// times the adiabatic face-flux operator over independent 2d tiles under two
// schedules at one thread count, and writes every flux value's bits to a file:
// - production: the march thread visits the tiles in order and each dispatch
//   runs under the executor's own policy, through the tile's kernel set
// - concurrent: one tile per pool thread, each dispatch a single serial block;
//   the bits equal the same serial-block dispatches made in tile order
//
// the operator's shared read set is a `Send + Sync` value and each tile is
// owned by one thread at a time (`Send`), both checked at compile time.
//
// inputs (environment):
//   TILE_FLUX_ARM   production | concurrent
//   TILE_FLUX_OUT   file that receives the flux bits
//   TILE_FLUX_TILES tile count (default 64), TILE_FLUX_SWEEPS timed sweeps (default 300)
//   SYMBI_BLOCK     unset for production; an edge past the tile for concurrent
//   RAYON_NUM_THREADS the thread budget of both arms
// usage:
//  TILE_FLUX_ARM=production RAYON_NUM_THREADS=6 cargo run --release -p symbi --example concurrent_tile_flux
//  TILE_FLUX_ARM=concurrent SYMBI_BLOCK=4096 RAYON_NUM_THREADS=6 cargo run --release -p symbi --example concurrent_tile_flux
// =============================================================================

use rayon::iter::{IndexedParallelIterator, IntoParallelRefMutIterator, ParallelIterator};
use symbi::kernels::support::FaceDomain;
use symbi::regimes::substrate_kernels::{dispatch_flux, FluxSpec};
use symbi::regimes::substrate_newton::AdiabaticSubstrateKernelSet;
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

type Tile = SimState<Newtonian, 2, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>;
type Kernels = AdiabaticSubstrateKernelSet<HostMemory, f64, 2>;

/// everything the flux dispatch reads besides the tile it runs on
#[derive(Clone, Copy)]
struct FluxRead {
    gamma: f64,
    spec: FluxSpec,
}

const fn shared_across_threads<T: Send + Sync>() {}
const fn owned_by_one_thread<T: Send>() {}
const _: () = shared_across_threads::<FluxRead>();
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

/// the flux along both axes of one tile, from the shared read set
fn flux_from_read(tile: &mut Tile, read: &FluxRead) {
    for dir in 0..2 {
        let pre = tile.fields.prim.pre_field().expect("prim.pre");
        dispatch_flux(&*tile, pre, "adiabatic", dir, read.gamma, read.spec);
    }
}

/// overwrite every face flux with a quiet nan, so a value a sweep leaves alone is seen
fn poison(tiles: &[Tile]) {
    for tile in tiles {
        for dir in 0..2 {
            let face = tile.geom.interior.face_domain(dir);
            let flux = &tile.fields.flux[dir];
            let nrg = flux.nrg_field().expect("flux.nrg");
            for cc in face.iter() {
                flux.den.set(cc, f64::NAN);
                flux.mom[0].set(cc, f64::NAN);
                flux.mom[1].set(cc, f64::NAN);
                nrg.set(cc, f64::NAN);
            }
        }
    }
}

/// the bits of every face flux, tile by tile
fn bits(tiles: &[Tile]) -> Vec<u64> {
    let mut out = Vec::new();
    for tile in tiles {
        for dir in 0..2 {
            let face = tile.geom.interior.face_domain(dir);
            let flux = &tile.fields.flux[dir];
            let nrg = flux.nrg_field().expect("flux.nrg");
            for cc in face.iter() {
                for (which, value) in [*flux.den.view().at(cc), *flux.mom[0].view().at(cc), *flux.mom[1].view().at(cc), *nrg.view().at(cc)].into_iter().enumerate() {
                    assert!(value.is_finite(), "a sweep left flux component {which} along axis {dir} at {cc:?} unwritten");
                    out.push(value.to_bits());
                }
            }
        }
    }
    out
}

/// microseconds per sweep over `sweeps` timed sweeps after a warm-up: median, min, max
fn time(sweeps: usize, mut sweep: impl FnMut()) -> (f64, f64, f64) {
    for _ in 0..20 {
        sweep();
    }
    let mut each: Vec<f64> = (0..sweeps)
        .map(|_| {
            let start = std::time::Instant::now();
            sweep();
            start.elapsed().as_secs_f64() * 1e6
        })
        .collect();
    each.sort_by(f64::total_cmp);
    (each[each.len() / 2], each[0], each[each.len() - 1])
}

fn main() {
    let arm = std::env::var("TILE_FLUX_ARM").expect("TILE_FLUX_ARM is production or concurrent");
    let count: usize = std::env::var("TILE_FLUX_TILES").map_or(64, |v| v.parse().expect("a tile count"));
    let sweeps: usize = std::env::var("TILE_FLUX_SWEEPS").map_or(300, |v| v.parse().expect("a sweep count"));
    let block = std::env::var("SYMBI_BLOCK").ok();
    let bits_out = symbi::symbi_exec::policy::march_in_own_pool("flux-march", 64 * 1024 * 1024, move || {
        assert_eq!(rayon::current_thread_index(), Some(0), "the march is worker 0 of its pool");
        let threads = rayon::current_num_threads();
        let mut tiles: Vec<Tile> = (0..count).map(tile).collect();
        let kernels: Vec<Kernels> = tiles.iter().map(|tile| Kernels::new(GAMMA, 0.4, &tile.geom.allocated)).collect();
        for (tile, set) in tiles.iter().zip(&kernels) {
            set.c2p(tile);
            set.ghost_fill(tile);
        }
        let read = FluxRead { gamma: GAMMA, spec: FluxSpec { theta: kernels[0].theta, solver: kernels[0].solver, recon: kernels[0].recon, eos: symbi_discretize::EosArm::IdealGamma, flatten: kernels[0].flatten, balance: kernels[0].balance, rusanov: false } };
        assert_eq!(kernels[0].outward_only_walls, [[false; 2]; 3], "the kernel set's flux is the bare dispatch");
        match arm.as_str() {
            "production" => {
                assert!(block.is_none(), "production runs under the executor's own policy");
                poison(&tiles);
                let (median, low, high) = time(sweeps, || {
                    for (tile, set) in tiles.iter().zip(&kernels) {
                        for dir in 0..2 {
                            set.flux(tile, dir);
                        }
                    }
                });
                println!("arm=production tiles={count} threads={threads} sweep_us median={median:.1} min={low:.1} max={high:.1}");
                bits(&tiles)
            }
            "concurrent" => {
                let edge: usize = block.as_deref().and_then(|v| v.parse().ok()).expect("SYMBI_BLOCK is one edge");
                assert!(edge > NX.max(NY) + 1, "each dispatch is one serial block");
                // the same dispatches in tile order on the march thread
                poison(&tiles);
                let (median, low, high) = time(sweeps.min(40), || {
                    for tile in tiles.iter_mut() {
                        flux_from_read(tile, &read);
                    }
                });
                println!("arm=in-order-serial-kernel tiles={count} threads=1 sweep_us median={median:.1} min={low:.1} max={high:.1}");
                let in_order = bits(&tiles);
                poison(&tiles);
                let seen = std::sync::Mutex::new(std::collections::BTreeSet::new());
                tiles.par_iter_mut().with_max_len(1).for_each(|tile| {
                    seen.lock().unwrap().insert(rayon::current_thread_index());
                    flux_from_read(tile, &read);
                });
                let workers = seen.into_inner().unwrap().len();
                assert!(threads == 1 || workers > 1, "the tiles all ran on one thread of {threads}; the comparison is vacuous");
                let together = bits(&tiles);
                assert!(in_order == together, "a flux differs between the in-order and the concurrent sweep");
                let (median, low, high) = time(sweeps, || {
                    tiles.par_iter_mut().with_max_len(1).for_each(|tile| flux_from_read(tile, &read));
                });
                println!("arm=concurrent tiles={count} threads={threads} workers_seen={workers} values={} bitwise=equal sweep_us median={median:.1} min={low:.1} max={high:.1}", together.len());
                bits(&tiles)
            }
            other => panic!("unknown arm {other}"),
        }
    });
    if let Ok(path) = std::env::var("TILE_FLUX_OUT") {
        let bytes: Vec<u8> = bits_out.iter().flat_map(|b| b.to_le_bytes()).collect();
        std::fs::write(&path, bytes).expect("the bits file is written");
    }
}
