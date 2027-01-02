// =============================================================================
// compiled.rs
//
// run compiled kernels over field data.
//
// usage:
//   cargo check -p symbi-jit
// =============================================================================

use super::{CodeMemory, FieldFloat, Precision};

// =============================================================================
// stencil kernels: JIT a scalarized kernel — cell loads + `FieldLoadAt`
// stencil reads + scalars -> multi-output, mapped over a domain. the v1-kernel subset is
// `Let` bodies (no `For`/reductions yet). all buffers share one `(lo, extent)` layout.
// =============================================================================

/// a JIT-compiled stencil kernel: a per-cell `extern "C"` fn over field buffers + the metadata
/// to drive it over a domain. `Send + Sync` (a bare code pointer + counts).
pub struct CompiledKernel {
    // safety: same as `CompiledFn` — the module is kept only to keep the code mapped; the entry
    // is a stateless code pointer, sound to call concurrently for disjoint cells.
    pub(super) _module: CodeMemory,
    pub(super) cell: unsafe extern "C" fn(
        *const i64,        // coord [ndim]
        *const i64,        // lo [ndim]   (shared layout)
        *const i64,        // extent [ndim]
        *const *const f64, // input buffer bases [n_in]
        *const f64,        // scalars [n_scalar]
        *mut *mut f64,     // output buffer bases [n_out]
    ),
    pub(super) precision: Precision,
    pub(super) halo: Option<Vec<(u32, u32)>>,
    pub(super) ndim: usize,
    pub(super) n_in: usize,
    pub(super) n_out: usize,
    pub(super) n_scalar: usize,
}

// safety: the compiled module moves with its entry pointer and owns the executable allocation
// through the final call.
unsafe impl Send for CompiledKernel {}

// safety: the compiled code is immutable after finalization. each concurrent invocation supplies
// its own buffers.
unsafe impl Sync for CompiledKernel {}

/// raw input/output buffer bases shared across rayon threads in [`CompiledKernel::run_parallel`].
/// safety of the `Send + Sync` impls: inputs are read-only; each cell writes only its own (disjoint)
/// flat output index, so concurrent access through these bases is race-free by construction.
struct SharedBufs {
    in_ptrs: Vec<*const f64>,
    out_ptrs: Vec<*mut f64>,
}

// safety: the caller retains all pointed-to allocations across the joined worker tasks.
unsafe impl Send for SharedBufs {}

// safety: workers share immutable inputs and the dispatch partition assigns disjoint writable
// cells.
unsafe impl Sync for SharedBufs {}

impl CompiledKernel {
    /// check the field ABI and the output window before erasing the element type.
    #[allow(clippy::too_many_arguments)]
    fn validate_layout<Sc: FieldFloat>(
        &self,
        grid: &[u32],
        start: &[i32],
        lo: &[i32],
        extent: &[u32],
        inputs: &[&[Sc]],
        scalars: &[f64],
        outputs: &[&mut [Sc]],
    ) {
        assert_eq!(
            Sc::PRECISION,
            self.precision,
            "kernel field precision mismatch"
        );
        assert_eq!(inputs.len(), self.n_in);
        assert_eq!(outputs.len(), self.n_out);
        assert_eq!(scalars.len(), self.n_scalar);
        for length in [grid.len(), start.len(), lo.len(), extent.len()] {
            assert_eq!(length, self.ndim);
        }
        let halo = self
            .halo
            .as_deref()
            .expect("safe stencil dispatch requires bounded relative indices");
        let mut volume = 1usize;
        for dd in 0..self.ndim {
            let offset = i64::from(start[dd]) - i64::from(lo[dd]);
            let (left, right) = halo[dd];
            let end = offset + i64::from(grid[dd]);
            assert!(
                offset >= i64::from(left) && end + i64::from(right) <= i64::from(extent[dd]),
                "kernel stencil exceeds field on axis {dd}"
            );
            volume = volume
                .checked_mul(extent[dd] as usize)
                .expect("field volume overflow");
        }
        assert!(inputs.iter().all(|field| field.len() >= volume));
        assert!(outputs.iter().all(|field| field.len() >= volume));
    }

    /// map the per-cell kernel over `[dom_lo, dom_lo + grid)`, in the same order as
    /// `Cpu::run_kernel`. all input/output buffers share the `(lo, extent)` layout (v1-kernel).
    #[allow(clippy::too_many_arguments)]
    pub fn run<Sc: FieldFloat>(
        &self,
        grid_sizes: &[u32],
        dom_los: &[i32],
        lo: &[i32],
        extent: &[u32],
        in_bufs: &[&[Sc]],
        scalars: &[f64],
        out_bufs: &mut [&mut [Sc]],
    ) {
        self.validate_layout(grid_sizes, dom_los, lo, extent, in_bufs, scalars, out_bufs);
        let lo_i: Vec<i64> = lo.iter().map(|&x| x as i64).collect();
        let ext_i: Vec<i64> = extent.iter().map(|&x| x as i64).collect();
        let in_ptrs: Vec<*const f64> = in_bufs.iter().map(|b| b.as_ptr().cast()).collect();
        let mut out_ptrs: Vec<*mut f64> =
            out_bufs.iter_mut().map(|b| b.as_mut_ptr().cast()).collect();
        let ndim = self.ndim;
        let ext: Vec<usize> = grid_sizes.iter().map(|&g| g as usize).collect();
        let total: usize = ext.iter().product();
        let mut idx = vec![0usize; ndim];
        for flat in 0..total {
            // the canonical flat -> coord map, owned by `symbi_algebra::unflatten`.
            symbi_algebra::unflatten(flat, &ext, &mut idx);
            let coord: Vec<i64> = (0..ndim)
                .map(|ax| dom_los[ax] as i64 + idx[ax] as i64)
                .collect();
            // safety: the kernel reads n_in bases + n_scalar scalars and writes n_out bases at the
            // flat index of `coord` within the shared (lo, extent) layout; the asserts size them.
            unsafe {
                (self.cell)(
                    coord.as_ptr(),
                    lo_i.as_ptr(),
                    ext_i.as_ptr(),
                    in_ptrs.as_ptr(),
                    scalars.as_ptr(),
                    out_ptrs.as_mut_ptr(),
                );
            }
        }
    }

    /// the parallel twin of [`Self::run`]: maps the per-cell kernel over the domain with rayon.
    /// each flat cell index reconstructs a unique coord, and each cell writes only its own flat
    /// output index (bijective coord->index), so the writes are disjoint and the shared `*mut`
    /// output bases are race-free by construction. the result is bit-identical to [`Self::run`]:
    /// reordering independent per-cell ops changes no single cell's value. this is the production
    /// driver for the fused godunov+source kernel; `run` stays the serial oracle.
    #[allow(clippy::too_many_arguments)]
    pub fn run_parallel<Sc: FieldFloat>(
        &self,
        grid_sizes: &[u32],
        dom_los: &[i32],
        lo: &[i32],
        extent: &[u32],
        in_bufs: &[&[Sc]],
        scalars: &[f64],
        out_bufs: &mut [&mut [Sc]],
    ) {
        self.validate_layout(grid_sizes, dom_los, lo, extent, in_bufs, scalars, out_bufs);
        let in_bases: Vec<*const f64> = in_bufs.iter().map(|b| b.as_ptr().cast()).collect();
        let out_bases: Vec<*mut f64> = out_bufs.iter_mut().map(|b| b.as_mut_ptr().cast()).collect();
        // safety: `run_parallel` is given distinct (non-aliasing) input + output slices by the
        // borrow checker, so the raw bases below alias nothing. (the in-place dispatch path uses
        // `run_parallel_raw` directly, where aliasing a read+write buffer is intentional + sound.)
        unsafe {
            self.run_parallel_raw(
                grid_sizes, dom_los, lo, extent, &in_bases, scalars, &out_bases,
            );
        }
    }

    /// the raw-base parallel driver — the dispatch primitive. takes input/output buffer bases as
    /// pointers so an in-place field (one the kernel both reads and writes, e.g., `cons.den` in the
    /// fused godunov) can be bound as the same pointer in both `in_bases` and `out_bases`. that
    /// aliasing is sound: `compile_kernel` loads every input at the cell's flat index at function
    /// entry, then stores every output at the same index at exit (read-before-write per cell), and
    /// distinct cells write distinct indices on distinct threads. this mirrors how the AOT
    /// `dispatch_named` binds in-place `cons.*` once and lets the kernel read+write one pointer.
    ///
    /// # Safety
    /// every base must point to a buffer at least as large as the
    /// `(lo, extent)` layout addresses; `in_bases.len() == n_in`, `out_bases.len() == n_out`,
    /// `scalars.len() == n_scalar`; output buffers (modulo intentional in-place aliasing with their
    /// own input) must not alias each other or any read-only input.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run_parallel_raw(
        &self,
        grid_sizes: &[u32],
        dom_los: &[i32],
        lo: &[i32],
        extent: &[u32],
        in_bases: &[*const f64],
        scalars: &[f64],
        out_bases: &[*mut f64],
    ) {
        use rayon::prelude::*;
        assert_eq!(grid_sizes.len(), self.ndim);
        assert_eq!(in_bases.len(), self.n_in);
        assert_eq!(out_bases.len(), self.n_out);
        assert_eq!(scalars.len(), self.n_scalar);
        let lo_i: Vec<i64> = lo.iter().map(|&x| x as i64).collect();
        let ext_i: Vec<i64> = extent.iter().map(|&x| x as i64).collect();
        let shared = SharedBufs {
            in_ptrs: in_bases.to_vec(),
            out_ptrs: out_bases.to_vec(),
        };
        // small stack coord (ndim <= 3 in practice; 8 is ample) — no per-cell heap alloc on the
        // hot path, unlike the serial `run`'s `vec![]`.
        const MAX_NDIM: usize = 8;
        assert!(
            self.ndim <= MAX_NDIM,
            "run_parallel: ndim {} exceeds {MAX_NDIM}",
            self.ndim
        );
        let ndim = self.ndim;
        let total: usize = grid_sizes.iter().map(|&g| g as usize).product();
        // the iteration extent, hoisted; `unflatten` (symbi-algebra) owns the flat -> coord map so
        // this driver visits cells in the same order as the emitted kernels and the interpreter.
        // walking the slowest axis fastest is cell-disjoint (hence correct, hence invisible to every
        // correctness test) while striding the hot loop by extent[0]*extent[1] on every cell.
        let mut ext = [1usize; MAX_NDIM];
        for ax in 0..ndim {
            ext[ax] = grid_sizes[ax] as usize;
        }
        (0..total).into_par_iter().for_each(|flat| {
            let shared = &shared;
            let mut coord = [0i64; MAX_NDIM];
            let mut idx = [0usize; MAX_NDIM];
            symbi_algebra::unflatten(flat, &ext[..ndim], &mut idx[..ndim]);
            for ax in 0..ndim {
                coord[ax] = dom_los[ax] as i64 + idx[ax] as i64;
            }
            // safety: per the function contract — the kernel reads n_in bases + n_scalar scalars
            // and writes n_out bases at this coord's flat index; cell-disjoint write indices make
            // the shared bases sound to share across threads (in-place aliasing read-before-write).
            unsafe {
                (self.cell)(
                    coord.as_ptr(),
                    lo_i.as_ptr(),
                    ext_i.as_ptr(),
                    shared.in_ptrs.as_ptr(),
                    scalars.as_ptr(),
                    shared.out_ptrs.as_ptr() as *mut *mut f64,
                );
            }
        });
    }

    /// the cache-tiled raw-base driver: fan the kernel over a disjoint block cover of the exec
    /// window in one fork-join, walking each block serially with axis 0 innermost. this is the JIT
    /// twin of the AOT `ExecPolicy::Cover` (`symbi-exec/src/policy.rs`) — a stencil kernel re-reads
    /// each cell's neighbors across adjacent output cells, and on a full-grid sweep the reuse
    /// distance along the slow axes exceeds cache, so every neighbor read hits ram. a small block
    /// keeps that reuse L1-resident.
    ///
    /// bit-identical to [`run_parallel_raw`](Self::run_parallel_raw): the blocks partition the window, so every cell is
    /// computed exactly once by the same kernel on the same inputs; only the visit order differs.
    ///
    /// safety: the same caller contract as [`run_parallel_raw`](Self::run_parallel_raw) — blocks are cell-disjoint, so the
    /// in-place `cons.*` read-before-write aliasing stays sound across threads.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run_cover_raw(
        &self,
        grid_sizes: &[u32],
        dom_los: &[i32],
        lo: &[i32],
        extent: &[u32],
        block: &[usize],
        in_bases: &[*const f64],
        scalars: &[f64],
        out_bases: &[*mut f64],
    ) {
        use rayon::prelude::*;
        assert_eq!(grid_sizes.len(), self.ndim);
        assert_eq!(block.len(), self.ndim);
        assert_eq!(in_bases.len(), self.n_in);
        assert_eq!(out_bases.len(), self.n_out);
        assert_eq!(scalars.len(), self.n_scalar);
        const MAX_NDIM: usize = 8;
        assert!(
            self.ndim <= MAX_NDIM,
            "run_cover: ndim {} exceeds {MAX_NDIM}",
            self.ndim
        );
        let ndim = self.ndim;
        let lo_i: Vec<i64> = lo.iter().map(|&x| x as i64).collect();
        let ext_i: Vec<i64> = extent.iter().map(|&x| x as i64).collect();
        let shared = SharedBufs {
            in_ptrs: in_bases.to_vec(),
            out_ptrs: out_bases.to_vec(),
        };

        // blocks per axis (ceil-div); their product is the fork-join width.
        let mut nblk = [1usize; MAX_NDIM];
        for ax in 0..ndim {
            let g = grid_sizes[ax] as usize;
            let b = block[ax].max(1);
            nblk[ax] = g.div_ceil(b);
        }
        let total_blocks: usize = nblk[..ndim].iter().product();

        (0..total_blocks).into_par_iter().for_each(|bi| {
            let shared = &shared;
            // block coordinate, then its half-open cell bounds in window-index space (clamped to
            // the window so the last block on a non-divisible axis is short, never over-runs).
            let (mut b_lo, mut b_hi) = ([0usize; MAX_NDIM], [1usize; MAX_NDIM]);
            // block-space index -> block coordinate, through the same owner as the cell-space map.
            let mut bc = [0usize; MAX_NDIM];
            symbi_algebra::unflatten(bi, &nblk[..ndim], &mut bc[..ndim]);
            for ax in 0..ndim {
                b_lo[ax] = bc[ax] * block[ax].max(1);
                b_hi[ax] = ((bc[ax] + 1) * block[ax].max(1)).min(grid_sizes[ax] as usize);
            }
            let cells: usize = (0..ndim).map(|ax| b_hi[ax] - b_lo[ax]).product();
            if cells == 0 {
                return;
            }
            // serial odometer over the block, axis 0 innermost (stride-1 runs).
            let mut idx = [0usize; MAX_NDIM];
            let mut coord = [0i64; MAX_NDIM];
            for _ in 0..cells {
                for ax in 0..ndim {
                    coord[ax] = dom_los[ax] as i64 + (b_lo[ax] + idx[ax]) as i64;
                }
                // safety: per the function contract; blocks partition the window so writes are
                // cell-disjoint across threads (in-place aliasing is read-before-write per cell).
                unsafe {
                    (self.cell)(
                        coord.as_ptr(),
                        lo_i.as_ptr(),
                        ext_i.as_ptr(),
                        shared.in_ptrs.as_ptr(),
                        scalars.as_ptr(),
                        shared.out_ptrs.as_ptr() as *mut *mut f64,
                    );
                }
                for ax in 0..ndim {
                    idx[ax] += 1;
                    if idx[ax] < b_hi[ax] - b_lo[ax] {
                        break;
                    }
                    idx[ax] = 0;
                }
            }
        });
    }
}
