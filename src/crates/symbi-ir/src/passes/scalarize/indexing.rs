// =============================================================================
// indexing.rs
//
// map literal dimensions and broadcast indices into row-major component order.
//
// usage:
//   use crate::passes::scalarize::scalarize;
// =============================================================================

use crate::DimExpr;

/// resolve a shape to its literal-only dimensions.
pub(super) fn resolve_literal_dims(shape: &[DimExpr]) -> Vec<usize> {
    shape
        .iter()
        .map(|d| match d {
            DimExpr::Literal(n) => *n,
        })
        .collect()
}

/// row-major flat index for `idx` against `shape`.
pub(super) fn flat_index(shape: &[usize], idx: &[usize]) -> usize {
    debug_assert_eq!(shape.len(), idx.len(), "shape and idx must match in rank");
    let mut acc = 0usize;
    for axis in 0..shape.len() {
        acc = acc * shape[axis] + idx[axis];
    }
    acc
}

/// given an input shape, the broadcast output shape, and an output
/// index, compute the flat index into the input's row-major bindings.
/// follows numpy-style broadcasting: right-align input against output,
/// and gather index 0 for any axis where the input dim is 1 or absent.
pub(super) fn flat_index_with_broadcast(
    in_shape: &[usize],
    out_shape: &[usize],
    out_idx: &[usize],
) -> usize {
    debug_assert!(
        in_shape.len() <= out_shape.len(),
        "input rank exceeds output"
    );
    debug_assert_eq!(out_shape.len(), out_idx.len(), "out_idx rank mismatch");
    let offset = out_shape.len() - in_shape.len();
    let mut in_idx = Vec::with_capacity(in_shape.len());
    for axis in 0..in_shape.len() {
        let out_axis = axis + offset;
        if in_shape[axis] == 1 {
            in_idx.push(0);
        } else {
            in_idx.push(out_idx[out_axis]);
        }
    }
    flat_index(in_shape, &in_idx)
}

/// build a scalar expression for a transcendental op. all are method
/// calls in Rust source (`x.sin()`, `y.atan2(x)`, etc.).
pub(super) fn iter_row_major(dims: &[usize]) -> Vec<Vec<usize>> {
    if dims.is_empty() {
        return vec![vec![]];
    }
    let total: usize = dims.iter().product();
    let mut out = Vec::with_capacity(total);
    let mut current = vec![0; dims.len()];
    for _ in 0..total {
        out.push(current.clone());
        // increment innermost first (row-major next-index).
        for axis in (0..dims.len()).rev() {
            current[axis] += 1;
            if current[axis] < dims[axis] {
                break;
            }
            current[axis] = 0;
        }
    }
    out
}
