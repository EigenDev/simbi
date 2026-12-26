// =============================================================================
// tests.rs
//
// shared fixtures for graph tests.
//
// usage:
//   cargo test -p symbi-ir --lib graph::tests
// =============================================================================

use super::*;
use crate::{DimExpr, error::ShapeError};
mod interning;
mod nodes;
mod operators;
mod tensors;

fn lit(n: usize) -> DimExpr {
    DimExpr::Literal(n)
}

fn vec3(g: &mut Graph) -> NodeId {
    // helper: rank-1 dim-3 Untagged param of element F64.
    let ty = TensorTy::from_shape(ElementTy::F64, vec![lit(3)]);
    g.add_param(Symbol::intern("v3"), ty, None)
}

fn scalar_f64(g: &mut Graph, name: &str) -> NodeId {
    g.add_scalar_param(name, ElementTy::F64)
}

fn vec_f64(g: &mut Graph, name: &str, dim: usize) -> NodeId {
    g.add_param(
        Symbol::intern(name),
        TensorTy::from_shape(ElementTy::F64, vec![lit(dim)]),
        None,
    )
}
