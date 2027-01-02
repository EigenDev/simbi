// =============================================================================
// renderer.rs
//
// render kernel operations as Rust statements.
//
// usage:
//   cargo check -p symbi-ir
// =============================================================================

use super::{
    COORD_VARS, CPU_TILE, ElementTy, KernelRenderer, ScalarExpr, ScalarStmt, emit_expr, emit_stmt,
    render_index_expr, rust_flat_index, rust_type_name,
};

/// the Rust (CPU) backend: the per-language spelling for the shared kernel driver
/// (`emit_render`). produces a compilable generic `pub fn k<S: Scalar>` over `&[S]`
/// slices with pure-integer indices (one `as usize` at the slice boundary). the
/// float scalar is the type parameter `S` (`Sim<f64>`/`Sim<f32>`
/// pick it by the buffer type they pass); constants render `S::lit(..)`, math
/// resolves to the `Scalar` trait. one kernel serves every precision, with the
/// scalar type resolved statically at the call site.
///
/// the serial and tiled loops share the same checked output windows.
/// the contiguous axis is innermost in both loops.
pub struct RustRenderer {
    /// output slots that need a checked launch window.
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
        // `__raw` is the positional ABI core — codegen-internal. its arity changes
        // whenever a builder adds or removes an input, so hand-written positional
        // callers drift silently. host + test code calls the name-keyed `NamedKernel`
        // (symbi-aot), which binds by manifest field name. `#[doc(hidden)]`
        // keeps the slice-form wrapper + the registry working while holding `__raw`
        // out of the discoverable API surface.
        format!(
            "#[doc(hidden)]\n#[allow(non_snake_case, unused_variables)]\npub fn {name}__raw<S: Scalar + OrderedNumeric + Send + Sync>(\n"
        )
    }
    fn params_close(&self) -> &'static str {
        ",\n) {\n" // Rust allows the trailing comma
    }
    fn cell_prelude(&self, ndim: usize, _n_buffers: u32) -> Vec<String> {
        let mut v = Vec::new();
        let args = |key: &str| {
            (0..ndim)
                .map(|aa| format!("{key}_{aa}"))
                .collect::<Vec<_>>()
                .join(", ")
        };
        for &bi in self.mut_buf_indices.borrow().iter() {
            v.push(format!(
                "    let field{bi} = field{bi}.launch([{}], [{}]);",
                args("dom_lo"),
                args("grid_size"),
            ));
        }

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

        v.push("    use rayon::iter::{IntoParallelIterator, ParallelIterator};".to_string());
        // use full contiguous rows in higher dimensions and tile the line in 1D.
        let tile = CPU_TILE;
        let contig = symbi_algebra::CONTIGUOUS_AXIS;
        let tiled_axes: Vec<usize> = (0..ndim).filter(|&aa| ndim == 1 || aa != contig).collect();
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
        true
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
        if self.mut_buf_indices.borrow().contains(&buf) {
            format!("    let {key}: S = field{buf}.read({flat});")
        } else {
            format!("    let {key}: S = field{buf}.data[{flat}];")
        }
    }
    fn load_at_expr(&self, buf: u32, flat: &str) -> String {
        format!("field{buf}.gather({flat}, __idx_cell_buf{buf} as usize)")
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
        format!("    field{buf}.store({flat}, {expr});")
    }
    fn close(&self, ndim: usize) -> String {
        let mut result = "    }\n".repeat(ndim);
        if !self.serial {
            result.push_str("    });\n");
        }
        result.push_str("}\n");
        result
    }
}
