// =============================================================================
// renderer.rs
//
// render kernel operations as Rust statements.
//
// usage:
//   cargo check -p symbi-ir
// =============================================================================

use super::{
    COORD_VARS, ElementTy, KernelRenderer, ScalarExpr, ScalarStmt, cpu_tile_size, emit_expr,
    emit_stmt, render_index_expr, rust_flat_index, rust_type_name, unchecked_loads, vec_loop,
};

/// the Rust (CPU) backend: the per-language spelling for the shared kernel driver
/// (`emit_render`). produces a compilable generic `pub fn k<S: Scalar>` over `&[S]`
/// slices with pure-integer indices (one `as usize` at the slice boundary). the
/// float scalar is the type parameter `S` (`Sim<f64>`/`Sim<f32>`
/// pick it by the buffer type they pass); constants render `S::lit(..)`, math
/// resolves to the `Scalar` trait. one kernel serves every precision, with the
/// scalar type resolved statically at the call site.
///
/// rayon-parallel outer cell loop. the renderer tracks which buffer
/// indices are mutable (outputs / in-place fields) as they're emitted via
/// `buffer_param`. `cell_prelude` then emits a `rayon::IntoParallelIterator`
/// fan-out over the outermost grid axis, with each mutable buffer's pointer
/// wrapped in an unsafe-Send newtype so workers can re-borrow disjoint cell
/// ranges. inputs (`&[S]`) capture by reference. the `with_min_len(64)` floor
/// keeps small grids on the calling thread. unchanged kernels (snapshot,
/// ghost_fill) get parallelism for free.
pub struct RustRenderer {
    /// the buffer indices (in declaration order) that the emitter saw as
    /// mutable — `&mut [S]` slices that the closure body writes to. populated
    /// during `buffer_param` calls; consumed by `cell_prelude` to emit the
    /// raw-ptr Send wrappers + closure-internal re-borrows.
    pub(super) mut_buf_indices: std::cell::RefCell<Vec<u32>>,
    /// serial variant: emit a plain nested `for` loop over the exec window; the
    /// kernel runs entirely on the caller's thread. the executor owns the
    /// parallelism: it fans a disjoint cover (a BlockGrid / guillotine cover) out
    /// over rayon and calls this serial kernel per block, so the cover dispatches
    /// in one fork-join across all blocks. soundness rests on the cover being a
    /// partition (disjoint output writes) — the proven law.
    pub(super) serial: bool,
    /// whether the mask-form rewrite was applied to this kernel (set via
    /// `note_mask_form`). in a mask-formed body every bool local holds a
    /// `cmp_*` result, so its type is `<S as Scalar>::Mask`;
    /// fallback (control-flow) kernels keep native bools.
    pub(super) mask_applied: std::cell::Cell<bool>,
}

impl RustRenderer {
    pub fn new() -> Self {
        Self {
            mut_buf_indices: std::cell::RefCell::new(Vec::new()),
            serial: false,
            mask_applied: std::cell::Cell::new(false),
        }
    }
    pub fn serial() -> Self {
        Self {
            mut_buf_indices: std::cell::RefCell::new(Vec::new()),
            serial: true,
            mask_applied: std::cell::Cell::new(false),
        }
    }
}

impl Default for RustRenderer {
    fn default() -> Self {
        Self::new()
    }
}

impl KernelRenderer for RustRenderer {
    fn preamble(&self, _device_preamble: &[String]) -> String {
        // the ScalarExpr renderer parenthesizes every BinOp; allow the redundant
        // outer pair; minimal-paren code would be precedence-fragile.
        // (device_preamble is a GPU device-function concept; the CPU path ignores it.)
        "#[allow(unused_parens)]\n".to_string()
    }
    fn buffer_param(&self, idx: u32, is_output: bool) -> String {
        // per-buffer arg is one view-struct reference. `lo`, `extent`, and the
        // pre-multiplied `strides` all ride inside the struct, so a buffer's whole
        // layout travels as a single argument
        // (see `skip_scattered_buffer_layout_args` below).
        if is_output {
            self.mut_buf_indices.borrow_mut().push(idx);
            format!("    field{idx}: &mut CpuFieldMut<S>")
        } else {
            format!("    field{idx}: &CpuField<S>")
        }
    }
    fn grid_size_param(&self, axis: usize) -> String {
        format!("    grid_size_{axis}: i32")
    }
    fn int_param(&self, name: &str) -> String {
        format!("    {name}: i32")
    }
    fn scalar_param(&self, name: &str, element: ElementTy) -> String {
        format!("    {name}: {}", rust_type_name(element, true))
    }
    fn open_signature(&self, name: &str) -> String {
        // the mut-buffer ledger carries through untouched: the driver calls
        // `buffer_param` ahead of this point, and each emission constructs a fresh
        // `RustRenderer::new()`, so the state is per-emission by construction.
        // `+ Send + Sync` so rayon par_iter can capture &[S] inputs +
        // S scalar params, and so the unsafe raw-ptr Send wrapper for mut
        // buffers compiles (the bound on T inside `unsafe impl Send`).
        // `__raw` is the positional ABI core — codegen-internal. its arity changes
        // whenever a builder adds or removes an input, so hand-written positional
        // callers drift silently. host + test code calls the name-keyed `NamedKernel`
        // (symbi-aot), which binds by manifest field name. `#[doc(hidden)]`
        // keeps the slice-form wrapper + the registry working while holding `__raw`
        // out of the discoverable API surface.
        // `unused_unsafe`: with SYMBI_UNCHECKED_LOADS the per-access `unsafe`
        // blocks nest (a stencil load inlined into a store's unsafe rhs) — the
        // inner ones are redundant but correct; this is machine-generated code.
        format!(
            "#[doc(hidden)]\n#[allow(non_snake_case, unused_variables, unused_unsafe)]\npub fn {name}__raw<S: Scalar + OrderedNumeric + Send + Sync>(\n"
        )
    }
    fn params_close(&self) -> &'static str {
        ",\n) {\n" // Rust allows the trailing comma
    }
    fn cell_prelude(&self, ndim: usize, _n_buffers: u32) -> Vec<String> {
        // the kernel signature takes the view structs directly:
        // `field0: &CpuField<S>, ..., field_n: &mut CpuFieldMut<S>`. the structs
        // arrive whole, so input fields capture by ref into the closure and
        // outputs use the standard mut-ptr-rebind dance.
        //
        // body emission (cell-base, flat index, base reads, stores) all spell
        // `field{N}.lo[..]`/`.strides[..]`/`.data` directly — a single source of
        // truth (`CpuField` / `CpuFieldMut` in `symbi-aot`).
        let mut v = Vec::new();

        // serial variant: plain nested `for` over the exec window, on the caller's
        // thread. `field{N}` (incl. the `&mut CpuFieldMut` outputs) is used directly.
        // the cover executor parallelizes over many such blocks, paying one
        // fork-join total.
        if self.serial {
            // the nest order is derived from the layout: `nest_order` puts
            // `CONTIGUOUS_AXIS` innermost, so the cell index advances by one element per iteration of
            // the hot loop. nesting the contiguous axis outermost is equally correct and strides the
            // hot loop by `extent[0]*extent[1]`, a difference correctness tests are blind to.
            for aa in symbi_algebra::nest_order(ndim) {
                v.push(format!("    for _i{aa} in 0..(grid_size_{aa} as i32) {{"));
                v.push(format!(
                    "    let {}: i32 = _i{aa} + dom_lo_{aa};",
                    COORD_VARS[aa]
                ));
            }
            return v;
        }

        let mut_buf = self.mut_buf_indices.borrow();

        // for mut buffers: hoist `lo` + `strides` arrays (Copy `[i32; 4]`) so
        // the par_iter closure captures them by value; capture data ptr in
        // `__MutBufPtr`. inside the closure the CpuFieldMut is rebuilt.
        for &bi in mut_buf.iter() {
            v.push(format!("    let __field{bi}_lo: [i32; 4] = field{bi}.lo;"));
            v.push(format!(
                "    let __field{bi}_strides: [i32; 4] = field{bi}.strides;"
            ));
        }

        // --- rayon-parallel outer loop scaffold ---
        v.push("    #[allow(non_camel_case_types)]".to_string());
        v.push("    struct __MutBufPtr<T>(*mut T, usize);".to_string());
        v.push("    unsafe impl<T: Send> Send for __MutBufPtr<T> {}".to_string());
        v.push("    unsafe impl<T: Send> Sync for __MutBufPtr<T> {}".to_string());
        v.push("    impl<T> __MutBufPtr<T> {".to_string());
        v.push("        fn ptr(&self) -> *mut T { self.0 }".to_string());
        v.push("        fn len(&self) -> usize { self.1 }".to_string());
        v.push("    }".to_string());
        for &bi in mut_buf.iter() {
            v.push(format!(
                "    let __mb{bi} = __MutBufPtr(field{bi}.data.as_mut_ptr(), field{bi}.data.len());"
            ));
        }

        // the tiled loop emits a non-indexed `into_par_iter().for_each()` over the
        // tile count — IntoParallelIterator + ParallelIterator suffice, and pulling
        // in IndexedParallelIterator there would be a dead import (208 warnings
        // across the registry). the flat loop calls `.with_min_len(16)`, which lives
        // on IndexedParallelIterator, so that branch imports the trait as well.
        if cpu_tile_size() == 0 {
            v.push("    use rayon::iter::{IndexedParallelIterator, IntoParallelIterator, ParallelIterator};".to_string());
        } else {
            v.push("    use rayon::iter::{IntoParallelIterator, ParallelIterator};".to_string());
        }

        // helper: rebind each mut buffer's raw ptr to a fresh CpuFieldMut inside
        // the closure (shadows the borrowed param; the reborrow lives entirely
        // inside one worker's closure body).
        let push_rebind = |v: &mut Vec<String>| {
            for &bi in mut_buf.iter() {
                v.push(format!(
                    "        let buf{bi}: &mut [S] = unsafe {{ std::slice::from_raw_parts_mut(__mb{bi}.ptr(), __mb{bi}.len()) }};"
                ));
                v.push(format!(
                    "        let field{bi} = CpuFieldMut {{ data: buf{bi}, lo: __field{bi}_lo, strides: __field{bi}_strides }};"
                ));
            }
        };

        if vec_loop() && ndim >= 2 {
            // vectorizable row mode (SYMBI_VEC_LOOP): parallelize over the transverse axes; a
            // single countable inner loop walks `CONTIGUOUS_AXIS`. paired with the unit-stride index
            // (`emit::emit_cell_index_base`) the inner trip advances the cell offset by exactly one
            // element, which is the shape LLVM's loop-vectorizer turns into whole-vector loads.
            //
            // the inner axis is derived from the layout. it is axis 0 under `strides_from_extent`,
            // the contiguous axis under this column-major layout (C row-major would put it last):
            // pointing this loop at the last axis leaves the kernel correct and
            // strided, and the debug_assert below is what reports it.
            let inner = symbi_algebra::CONTIGUOUS_AXIS;
            // outer axes, ascending, so the one adjacent to `inner` in memory varies fastest —
            // the same nesting `nest_order` gives, minus the innermost.
            let outer: Vec<usize> = (0..ndim).filter(|&a| a != inner).collect();
            let outer_expr = outer
                .iter()
                .map(|aa| format!("(grid_size_{aa} as usize)"))
                .collect::<Vec<_>>()
                .join(" * ");
            v.push(format!("    let _orows: usize = {outer_expr};"));
            v.push("    (0.._orows).into_par_iter().for_each(|_orow| {".to_string());
            push_rebind(&mut v);
            // unflatten _orow -> outer coords, canonical order (lowest outer axis fastest).
            if outer.len() == 1 {
                v.push(format!("        let _i{}: i32 = _orow as i32;", outer[0]));
            } else {
                v.push("        let mut _orem: usize = _orow;".to_string());
                for &aa in &outer {
                    v.push(format!(
                        "        let _i{aa}: i32 = (_orem % (grid_size_{aa} as usize)) as i32;"
                    ));
                    v.push(format!("        _orem /= grid_size_{aa} as usize;"));
                }
            }
            for &aa in &outer {
                v.push(format!(
                    "        let {}: i32 = _i{aa} + dom_lo_{aa};",
                    COORD_VARS[aa]
                ));
            }
            // unit-stride precondition; debug-only, the carrier oracle gates correctness.
            v.push(format!(
                "        debug_assert!(field0.strides[{inner}] == 1, \"the vectorized inner loop must walk the contiguous axis\");"
            ));
            // countable inner loop over the contiguous axis (the vectorized dim).
            v.push(format!(
                "        for _ic in 0..(grid_size_{inner} as usize) {{"
            ));
            v.push(format!("        let _i{inner}: i32 = _ic as i32;"));
            v.push(format!(
                "        let {}: i32 = _i{inner} + dom_lo_{inner};",
                COORD_VARS[inner]
            ));
        } else if cpu_tile_size() == 0 {
            // flat (default): parallelize over the flattened interior (every
            // cell) — exposes all cells so the grid
            // scales like the 1D path (mirrors the GPU global thread index).
            let total_expr = (0..ndim)
                .map(|aa| format!("(grid_size_{aa} as usize)"))
                .collect::<Vec<_>>()
                .join(" * ");
            v.push(format!("    let _ptotal: usize = {total_expr};"));
            v.push(
                "    (0.._ptotal).into_par_iter().with_min_len(16).for_each(|_flat| {".to_string(),
            );
            push_rebind(&mut v);
            // the emitted flat -> coord map mirrors `symbi_algebra::unflatten`: CONTIGUOUS_AXIS peels
            // first because it varies fastest, and the outermost axis takes the remainder. peeling
            // the outermost axis first walks the flat index along the slowest memory axis — correct,
            // cell-disjoint, and strided by extent[0]*extent[1] on every cell.
            let peel: Vec<usize> = symbi_algebra::nest_order(ndim).rev().collect();
            if ndim == 1 {
                v.push(format!("        let _i{}: i32 = _flat as i32;", peel[0]));
            } else {
                v.push("        let mut _rem: usize = _flat;".to_string());
                for &aa in &peel[..ndim - 1] {
                    v.push(format!(
                        "        let _i{aa}: i32 = (_rem % (grid_size_{aa} as usize)) as i32;"
                    ));
                    v.push(format!("        _rem /= grid_size_{aa} as usize;"));
                }
                v.push(format!(
                    "        let _i{}: i32 = _rem as i32;",
                    peel[ndim - 1]
                ));
            }
            for aa in 0..ndim {
                v.push(format!(
                    "    let {}: i32 = _i{aa} + dom_lo_{aa};",
                    COORD_VARS[aa]
                ));
            }
        } else {
            // tiled (SYMBI_TILE_CPU=N): parallelize over cache blocks; serial
            // nested loops over each block's cells keep its stencil
            // neighborhood in cache. recovers the per-cell cache-miss penalty
            // once the grid working set exceeds cache. per-tile
            // rebind (amortized over the block's cells).
            //
            // the contiguous axis runs its full extent (ndim >= 2): the vectorized
            // (mask-form/slp) bodies need long unit-stride inner trips —
            // edge-length trips invert their win (the
            // same law as the cover executor's row-elongated blocks). 1d tiles
            // its only axis, which is what exposes the parallelism there.
            let tile = cpu_tile_size();
            let contig = symbi_algebra::CONTIGUOUS_AXIS;
            let tiled_axes: Vec<usize> =
                (0..ndim).filter(|&aa| ndim == 1 || aa != contig).collect();
            v.push(format!("    let _ts: usize = {tile};"));
            for &aa in &tiled_axes {
                v.push(format!(
                    "    let _nt_{aa}: usize = ((grid_size_{aa} as usize) + _ts - 1) / _ts;"
                ));
            }
            let ntiles_expr = tiled_axes
                .iter()
                .map(|aa| format!("_nt_{aa}"))
                .collect::<Vec<_>>()
                .join(" * ");
            v.push(format!("    let _ntiles: usize = {ntiles_expr};"));
            v.push("    (0.._ntiles).into_par_iter().for_each(|_tile| {".to_string());
            push_rebind(&mut v);
            // the tile index -> tile coord map, peeled in the same canonical order as the cell map so
            // consecutive tile indices are adjacent in memory: a rayon worker that takes a contiguous
            // slice of tile indices then sweeps adjacent rows in memory.
            let peel: Vec<usize> = symbi_algebra::nest_order(ndim)
                .rev()
                .filter(|aa| tiled_axes.contains(aa))
                .collect();
            if peel.len() == 1 {
                v.push(format!("        let _tc{}: usize = _tile;", peel[0]));
            } else {
                v.push("        let mut _trem: usize = _tile;".to_string());
                for &aa in &peel[..peel.len() - 1] {
                    v.push(format!("        let _tc{aa}: usize = _trem % _nt_{aa};"));
                    v.push(format!("        _trem /= _nt_{aa};"));
                }
                v.push(format!(
                    "        let _tc{}: usize = _trem;",
                    peel[peel.len() - 1]
                ));
            }
            // nested cell loops within the tile; declare each axis's coord right
            // after its index. `break` on the boundary handles partial tiles
            // (`_c{aa}` is monotonic in `_d{aa}`). close() emits ndim matching `}`.
            // the nest order is derived from the layout, as in the serial branch; each `break`
            // exits its own axis's loop, so partial tiles stay correct under any nesting order.
            // the untiled contiguous axis is a plain full-extent loop.
            for aa in symbi_algebra::nest_order(ndim) {
                if !tiled_axes.contains(&aa) {
                    v.push(format!(
                        "        for _i{aa} in 0..(grid_size_{aa} as i32) {{"
                    ));
                    v.push(format!(
                        "        let {}: i32 = _i{aa} + dom_lo_{aa};",
                        COORD_VARS[aa]
                    ));
                    continue;
                }
                v.push(format!("        for _d{aa} in 0.._ts {{"));
                v.push(format!(
                    "        let _c{aa}: usize = _tc{aa} * _ts + _d{aa};"
                ));
                v.push(format!(
                    "        if _c{aa} >= grid_size_{aa} as usize {{ break; }}"
                ));
                v.push(format!("        let _i{aa}: i32 = _c{aa} as i32;"));
                v.push(format!(
                    "        let {}: i32 = _i{aa} + dom_lo_{aa};",
                    COORD_VARS[aa]
                ));
            }
        }
        v
    }
    fn coord_decl(&self, axis: u8, _element: ElementTy) -> String {
        // the cell index is always i32; physical-space reals come from promoting
        // `index * dx` (the graph's usual arithmetic conversions).
        format!(
            "    let _coord_{axis}: i32 = {};",
            COORD_VARS[axis as usize]
        )
    }
    fn index_lang(&self) -> crate::emit::IndexLang {
        crate::emit::IndexLang::Rust
    }
    // branch-free cmp/select spelling (passes::mask_form). default on, made
    // safe by the pass's arm-cost gate: `select` computes both arms of every
    // conditional, so a kernel whose select arms divide or call out (the hllc
    // star-state fan: measured 31 -> 79 ns/zone mask-formed) keeps the bool/if
    // spelling, while cheap-arm bodies (the clamped-hlle flux: 18.5 -> 13.3
    // ns/zone combined with unswitching) vectorize.
    fn mask_form(&self) -> bool {
        // debug-emit-knobs gates the SYMBI_MASK_FORM=0 opt-out a/b knob;
        // feature off (default) = mask form on, cost-gated.
        #[cfg(feature = "debug-emit-knobs")]
        {
            std::env::var("SYMBI_MASK_FORM")
                .map(|v| v != "0")
                .unwrap_or(true)
        }
        #[cfg(not(feature = "debug-emit-knobs"))]
        {
            true
        }
    }
    fn note_mask_form(&self, applied: bool) {
        self.mask_applied.set(applied);
    }
    fn skip_scattered_buffer_layout_args(&self) -> bool {
        true
    }
    fn flat_index(&self, ndim: u8, buf: u32, comps: &[String]) -> String {
        rust_flat_index(ndim, buf, comps)
    }
    fn render_index_component(&self, e: &ScalarExpr, coord_vars: &[&str]) -> String {
        render_index_expr(e, coord_vars)
    }
    fn base_read(&self, key: &str, buf: u32, flat: &str) -> String {
        // single-source-of-truth: read through the field's data slice. the
        // `flat` expression comes from `emit::emit_flat_index(Rust, ...)` which
        // already references `field{buf}.strides[..]` / the precomputed base.
        if unchecked_loads() {
            format!("    let {key}: S = unsafe {{ *field{buf}.data.get_unchecked({flat}) }};")
        } else {
            format!("    let {key}: S = field{buf}.data[{flat}];")
        }
    }
    fn load_at_expr(&self, buf: u32, flat: &str) -> String {
        // every stencil load goes through the same view-struct: `field{N}.data`.
        // one indexing method, every emitter.
        if unchecked_loads() {
            format!("(unsafe {{ *field{buf}.data.get_unchecked({flat}) }})")
        } else {
            format!("field{buf}.data[{flat}]")
        }
    }
    fn render_stmt(&self, stmt: &ScalarStmt) -> String {
        let mut s = String::from("    ");
        emit_stmt(&mut s, stmt, true);
        // in a mask-formed body every bool local holds a `cmp_*` result — an
        // `S::Mask`. the shared emit_stmt spells the native
        // type; retype here so the CUDA/elemental spellings stay untouched.
        if self.mask_applied.get() {
            s = s.replace(": bool = ", ": <S as Scalar>::Mask = ");
        }
        s
    }
    fn render_output(&self, expr: &ScalarExpr) -> String {
        let mut s = String::new();
        emit_expr(&mut s, expr, true);
        s
    }
    fn store(&self, buf: u32, flat: &str, expr: &str) -> String {
        // single-source-of-truth: write through the field's data slice. inside
        // the rayon closure, `field{buf}` is a freshly-constructed CpuFieldMut
        // (see `cell_prelude`) bound to the rebound &mut [S] slice.
        if unchecked_loads() {
            format!("    unsafe {{ *field{buf}.data.get_unchecked_mut({flat}) = {expr}; }}")
        } else {
            format!("    field{buf}.data[{flat}] = {expr};")
        }
    }
    fn close(&self, ndim: usize) -> String {
        if self.serial {
            // serial: close the `ndim` nested cell-fors, then the fn body.
            let mut s = String::new();
            for _ in 0..ndim {
                s.push_str("    }\n");
            }
            s.push_str("}\n");
            return s;
        }
        if vec_loop() && ndim >= 2 {
            // vec row mode: close the single contiguous inner `for`, then the
            // for_each closure and the fn body.
            "    }\n    });\n}\n".to_string()
        } else if cpu_tile_size() == 0 {
            // flat: the parallel for_each is the whole nest, so closing it and
            // the fn body suffices.
            "    });\n}\n".to_string()
        } else {
            // tiled: close the `ndim` nested cell-fors, then the for_each closure
            // and the fn body.
            let mut s = String::new();
            for _ in 0..ndim {
                s.push_str("    }\n");
            }
            s.push_str("    });\n}\n");
            s
        }
    }
}
