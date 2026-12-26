// =============================================================================
// tests.rs
//
// shared fixtures for scalarize tests.
//
// usage:
//   cargo test -p symbi-ir --lib scalarize::tests
// =============================================================================

use super::indexing::iter_row_major;
use super::*;
use crate::graph::{ConstValue, DimIndex};
use crate::{DimExpr, ElementTy, ElementWiseOp, ReduceOp, Symbol, TensorTy};
mod loops;
mod operators;
mod parameters;
mod tensors;

fn lit(n: usize) -> DimExpr {
    DimExpr::Literal(n)
}
