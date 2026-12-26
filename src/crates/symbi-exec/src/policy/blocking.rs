// =============================================================================
// blocking.rs
//
// selects a whole kernel or a disjoint cover for an execution window.
// device kernels launch once. host kernels use the pool width and tile task scope.
//
// usage:
//  let covered = run_policy(policy_for(&exec, is_device), run_cover);
// =============================================================================

use symbi_algebra::Domain;

use super::pool::in_tile_task;

/// the single CPU-parallelism strategy for an interior dispatch, decided at one
/// scheduling point (`policy_for`) and consumed at one site (`run_policy`).
/// `Whole` runs the kernel's own internal rayon over the whole exec window (the
/// small-domain / device / no-serial-twin fallback); `Cover` fans a serial kernel
/// out over a disjoint `BlockGrid` cover in a single fork-join (the big-domain win —
/// the parallelism moves from inside the kernel into the executor). bit-identical
/// either way: each output cell is computed once over a partition of the same window.
pub enum ExecPolicy<const D: usize> {
    Whole,
    Cover([usize; D]),
}


enum Mode {
    Auto,
    Off,
    Fixed(Vec<usize>),
}

impl Mode {
    fn parse(setting: &str) -> Self {
        match setting.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Self::Auto,
            "0" | "off" | "none" | "whole" => Self::Off,
            other => {
                let edges: Vec<usize> = other
                    .split(',')
                    .filter_map(|edge| edge.trim().parse().ok())
                    .filter(|&edge| edge > 0)
                    .collect();
                if edges.is_empty() { Self::Auto } else { Self::Fixed(edges) }
            }
        }
    }

    fn host_policy<const D: usize>(&self, shape: [usize; D]) -> ExecPolicy<D> {
        match self {
            Self::Off => ExecPolicy::Whole,
            Self::Fixed(edges) => {
                ExecPolicy::Cover(std::array::from_fn(|ii| edges[ii.min(edges.len() - 1)]))
            }
            Self::Auto => match auto_block_size(shape, rayon::current_num_threads()) {
                Some(block) => ExecPolicy::Cover(block),
                None if in_tile_task() => ExecPolicy::Cover(shape),
                None => ExecPolicy::Whole,
            },
        }
    }
}

/// device launches span the window. the host caches the SYMBI_BLOCK override on
/// first use. positive comma-separated edges repeat the final edge as needed.
pub fn policy_for<const D: usize>(exec: &Domain<D>, is_device: bool) -> ExecPolicy<D> {
    if is_device {
        return ExecPolicy::Whole;
    }
    static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    MODE.get_or_init(|| Mode::parse(&std::env::var("SYMBI_BLOCK").unwrap_or_default()))
        .host_policy(exec.shape())
}

/// consume an `ExecPolicy` — the single site that turns a chosen strategy into work.
/// `Cover(block)` runs `cover(block)`, which fans the serial kernel over the disjoint
/// cover and returns whether it actually executed (it returns `false` when the
/// `_serial` twin was left out of the build). returns `true` iff the cover handled the
/// dispatch; on `false` (or `Whole`) the caller runs its own whole-window fallback.
/// keeping the policy->cover decision here means neither call site re-derives the
/// "device? small? twin-missing?" logic — they only supply how to run the cover.
pub fn run_policy<const D: usize>(
    policy: ExecPolicy<D>,
    cover: impl FnOnce([usize; D]) -> bool,
) -> bool {
    match policy {
        ExecPolicy::Whole => false,
        ExecPolicy::Cover(block) => cover(block),
    }
}

/// auto block policy — row-elongated cache tiling. keep the whole domain (`None`)
/// only when it is small enough to already sit in cache; otherwise tile the
/// transverse axes at a small fixed edge (stencil reuse stays in cache) while the
/// contiguous axis runs the full row — the vectorized (mask-form/slp) kernel
/// bodies need long unit-stride inner trips to amortize; 8-cell trips invert
/// their win into a loss.
///
/// measured on M4 Pro (linear_wave 256^3, hlle, f64), whole step:
///   block 8^3 = 28.9 MZCS (flux 16 ns/zc) — the pre-vectorization sweet spot
///   16x8x8   = 33.3        (flux 13)
///   32x8x8   = 34.8        (flux 12)
///   64x8x8   = 35.6        (flux 11)
///   256x8x8  = 38.5        (flux 10) — monotonic to the full row
/// the transverse 8x8 cross-section keeps the stencil working set bounded; the
/// hardware prefetchers cover the streaming row. `SYMBI_BLOCK=<x,y,z>` overrides
/// per run.
///
/// the full-row block trades tile count for row length, so when the transverse
/// axes alone leave the thread pool under-fed (small or low-D grids) the row is
/// halved until the cover has ~4 tiles per thread — load balance beats row
/// length only when tiles are scarce. 1D keeps the fixed edge: axis 0 is the
/// only source of parallel tiles there.
fn auto_block_size<const D: usize>(shape: [usize; D], threads: usize) -> Option<[usize; D]> {
    // the transverse cache-tile edge (cells per axis); clamps for thin domains.
    const CACHE_EDGE: usize = 8;
    // a domain that already fits cache gains nothing from tiling (and pays the
    // per-block overhead) — keep it whole. ~ one cache tile's worth across axes.
    const WHOLE_BELOW_CELLS: usize = 32 * 1024;
    let n: usize = shape.iter().product();
    if n < WHOLE_BELOW_CELLS {
        return None;
    }
    let mut block: [usize; D] = std::array::from_fn(|a| CACHE_EDGE.min(shape[a]).max(1));
    let contig = symbi_algebra::CONTIGUOUS_AXIS;
    if D >= 2 && contig < D {
        block[contig] = shape[contig].max(1);
        let tile_count =
            |block: &[usize; D]| -> usize { (0..D).map(|a| shape[a].div_ceil(block[a])).product() };
        while block[contig] > CACHE_EDGE && tile_count(&block) < 4 * threads.max(1) {
            block[contig] = (block[contig] / 2).max(CACHE_EDGE);
        }
    }
    Some(block)
}

#[cfg(test)]
mod together_tests {
    use super::{ExecPolicy, Mode, policy_for, run_policy};
    use super::super::pool::tasks_together;
    use symbi_algebra::{Domain, Space};

    fn window(nx: isize, ny: isize) -> Domain<2> {
        Domain::new([Space { name: "x", lo: 0, hi: nx }, Space { name: "y", lo: 0, hi: ny }])
    }

    fn kind(policy: ExecPolicy<2>) -> Option<[usize; 2]> {
        match policy {
            ExecPolicy::Whole => None,
            ExecPolicy::Cover(block) => Some(block),
        }
    }

    #[test]
    fn a_panicking_tile_restores_the_workers_block_policy() {
        assert!(std::env::var("SYMBI_BLOCK").is_err());
        let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        pool.install(|| {
            let worker = std::thread::current().id();
            let small = window(128, 64);
            assert_eq!(kind(policy_for(&small, false)), None);
            let crash = std::panic::catch_unwind(|| {
                tasks_together(1, |_| {
                    assert_eq!(std::thread::current().id(), worker);
                    tasks_together(1, |_| {});
                    assert_eq!(kind(policy_for(&small, false)), Some([128, 64]));
                    panic!("injected tile panic");
                });
            })
            .unwrap_err();
            assert_eq!(crash.downcast_ref::<&str>(), Some(&"injected tile panic"));
            assert_eq!(kind(policy_for(&small, false)), None);
        });
    }

    #[test]
    fn explicit_blocks_take_precedence_over_task_scope() {
        tasks_together(1, |_| {
            for setting in ["0", " Off ", "NONE", "whole"] {
                assert_eq!(kind(Mode::parse(setting).host_policy([512, 512])), None);
            }
            assert_eq!(kind(Mode::parse("8").host_policy([4, 4])), Some([8, 8]));
            assert_eq!(kind(Mode::parse("0, bad, 4, 2, 8").host_policy([4, 4])), Some([4, 2]));
        });
        for setting in ["", "auto", "bad,0"] {
            assert_eq!(kind(Mode::parse(setting).host_policy([128, 64])), None);
        }
    }

    #[test]
    fn a_missing_serial_kernel_leaves_the_whole_window_to_dispatch() {
        assert!(!run_policy(ExecPolicy::<2>::Whole, |_| panic!("unexpected cover")));
        let mut visited = false;
        assert!(!run_policy(ExecPolicy::Cover([8, 16]), |block| {
            assert_eq!(block, [8, 16]);
            visited = true;
            false
        }));
        assert!(visited);
        assert!(run_policy(ExecPolicy::Cover([8, 16]), |_| true));
    }

    /// inside a task a host window the policy keeps whole is one serial block of the window's
    /// shape, a window it tiles keeps its tiling and a device window stays whole; outside a
    /// task, before and after, the small window is whole; every task runs once
    #[test]
    fn a_task_runs_a_whole_window_as_one_serial_block() {
        assert!(std::env::var("SYMBI_BLOCK").is_err(), "the block override is set; the gate would test nothing");
        let small = window(128, 64);
        let large = window(512, 512);
        assert_eq!(kind(policy_for(&small, false)), None);
        let tiled = kind(policy_for(&large, false));
        assert!(tiled.is_some_and(|block| block != [512, 512]), "the large window is tiled: {tiled:?}");
        let ran = std::sync::Mutex::new(Vec::new());
        tasks_together(16, |kk| {
            assert_eq!(kind(policy_for(&small, false)), Some([128, 64]));
            assert_eq!(kind(policy_for(&small, true)), None);
            assert!(kind(policy_for(&large, false)).is_some_and(|block| block != [512, 512]));
            ran.lock().unwrap().push(kk);
        });
        let mut ran = ran.into_inner().unwrap();
        ran.sort_unstable();
        assert_eq!(ran, (0..16).collect::<Vec<_>>());
        assert_eq!(kind(policy_for(&small, false)), None, "the calling thread is back outside a task");
    }
}

#[cfg(test)]
mod block_tests {
    use super::auto_block_size;

    #[test]
    fn large_3d_gets_full_contiguous_rows() {
        // 256^3 on 12 threads: transverse 8x8 alone gives 1024 tiles — plenty —
        // so the contiguous axis runs the full row.
        let b = auto_block_size([256usize, 256, 256], 12).unwrap();
        assert_eq!(b, [256, 8, 8]);
    }

    #[test]
    fn scarce_transverse_tiles_shrink_the_row() {
        // 512 x 16 x 16: transverse tiling alone gives 2*2 = 4 tiles for 12
        // threads; the row halves until ~4 tiles/thread (or the edge floor).
        let b = auto_block_size([512usize, 16, 16], 12).unwrap();
        assert!(b[0] < 512, "row must shrink: {b:?}");
        let tiles: usize = (0..3)
            .map(|a| [512usize, 16, 16][a].div_ceil(b[a]))
            .product();
        assert!(tiles >= 48 || b[0] == 8, "tiles {tiles} block {b:?}");
    }

    #[test]
    fn large_2d_gets_full_contiguous_rows() {
        // 1024^2 on 12 threads: the transverse axis alone gives 128 tiles, so
        // the contiguous axis runs the full row.
        let b = auto_block_size([1024usize, 1024], 12).unwrap();
        assert_eq!(b, [1024, 8]);
    }

    #[test]
    fn small_2d_shrinks_the_row_for_load_balance() {
        // 256^2 on 12 threads: 32 transverse tiles < 48; the row halves until
        // the cover feeds the pool.
        let b = auto_block_size([256usize, 256], 12).unwrap();
        assert!(b[0] < 256 && b[0] >= 8, "row must shrink: {b:?}");
        assert_eq!(b[1], 8);
        let tiles = 256usize.div_ceil(b[0]) * 32;
        assert!(tiles >= 48, "tiles {tiles} block {b:?}");
    }

    #[test]
    fn one_d_keeps_the_fixed_edge() {
        // 1D: axis 0 is the only tile source; a full row would serialize.
        let b = auto_block_size([1 << 20usize], 12).unwrap();
        assert_eq!(b, [8]);
    }

    #[test]
    fn cache_resident_domain_stays_whole() {
        assert!(auto_block_size([64usize, 64, 4], 12).is_none());
    }
}
