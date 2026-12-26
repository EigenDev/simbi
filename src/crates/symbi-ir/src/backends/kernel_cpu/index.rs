// =============================================================================
// index.rs
//
// render lattice offsets as Rust indices.
//
// usage:
//   cargo check -p symbi-ir
// =============================================================================

use super::{BinaryKind, ConstValue, ScalarExpr, UnaryKind};

// the Rust flat index: `(comp - buf_lo) . strides) as usize`. all i64 arithmetic
// (comps, buf_lo, ny/nz are all i64); the single `as usize` is the slice-index
// boundary. `comps` are integer expression strings (see `render_index_expr`).
/// flat buffer index = `__idx_cell_buf{N} + literal_stencil_delta`. delegates to
/// the canonical `emit::emit_flat_index` (shared with the CUDA path).
pub(super) fn rust_flat_index(ndim: u8, buf: u32, comps: &[String]) -> String {
    let refs: Vec<&str> = comps.iter().map(|s| s.as_str()).collect();
    crate::emit::emit_flat_index(crate::emit::IndexLang::Rust, ndim, buf, &refs)
}

/// emit `let field{bb} = CpuField { data: buf{bb}, lo: [..], extent: [..],
// render a coord index expression in integer space: coord vars (`_coord_N` ->
// `ii`/`jj`/`kk`), integer-valued constants as integer literals, and `+`/`-`/`*`.
// anything else (a float field value used as a gather index, division, a method
// call) panics loudly, keeping index arithmetic in integer space.
pub(super) fn render_index_expr(e: &ScalarExpr, coord_vars: &[&str]) -> String {
    use ScalarExpr::*;
    match e {
        Var(name) => match name.strip_prefix("_coord_") {
            Some(axis) => {
                let a: usize = axis
                    .parse()
                    .unwrap_or_else(|_| panic!("bad coord var '{name}'"));
                coord_vars
                    .get(a)
                    .unwrap_or_else(|| panic!("coord axis {a} out of range for index"))
                    .to_string()
            }
            None => name.clone(),
        },
        Const(ConstValue::F64(v)) => {
            assert!(
                v.fract() == 0.0,
                "non-integer constant {v} in an index expression"
            );
            format!("{}", *v as i64)
        }
        Const(ConstValue::F32(v)) => {
            assert!(
                v.fract() == 0.0,
                "non-integer constant {v} in an index expression"
            );
            format!("{}", *v as i64)
        }
        Const(ConstValue::I32(v)) => format!("{}", *v as i64),
        Const(ConstValue::U32(v)) => format!("{}", *v as i64),
        // integer arithmetic, and integer comparisons (the condition of a
        // data-independent index branch — e.g., a lattice-map `map_type == 1`).
        // division in an index is float, so `Div` falls through to the panic arm.
        BinOp(kind, a, b) if !matches!(kind, BinaryKind::Div) => {
            format!(
                "({} {} {})",
                render_index_expr(a, coord_vars),
                kind.rust_operator(),
                render_index_expr(b, coord_vars),
            )
        }
        // a data-independent integer branch: the lattice-map source coord picks a
        // periodic / reflect / outflow rule by a runtime map_type. cond, then and
        // else are all integer (or integer comparisons), so the result is integer.
        Select { cond, then, else_ } => format!(
            "(if {} {{ {} }} else {{ {} }})",
            render_index_expr(cond, coord_vars),
            render_index_expr(then, coord_vars),
            render_index_expr(else_, coord_vars),
        ),
        UnaryOp(UnaryKind::Neg, a) => format!("(-{})", render_index_expr(a, coord_vars)),
        _ => panic!(
            "emit_kernel_cpu: unsupported index expression — only integer coord arithmetic \
             (coord vars, integer offsets, +/-/*) is supported. data-dependent gather \
             indexing (a float field value used as an index) is not yet implemented for the \
             CPU backend",
        ),
    }
}
