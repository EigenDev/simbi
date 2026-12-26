// =============================================================================
// tests.rs
//
// kernel builders checks.
//
// usage:
//   cargo test -p symbi-discretize --lib tests::
// =============================================================================

use super::*;

use symbi_ir::graph::{Graph, Op};

mod boundary;

mod recovery;

mod flux;

mod control_flow;

mod relativity;

mod geometry;
