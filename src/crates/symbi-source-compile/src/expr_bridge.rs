// =============================================================================
// expr_bridge.rs
//
// the bridge: interpret a `symbi-expr` DAG (a parsed user script) in the
// carrier algebra. tracing the interpretation produces a `SourceProgram`
// (traced expression + named params + outputs), structurally identical to a
// built-in `SourceSpec`'s output, so it rides the existing splice/fuse path
// unchanged: `TraceCx::splice_source` fuses it into a godunov / ghost-fill
// kernel, which then codegens (CPU + CUDA) or interprets. this collapses the
// two parallel expression engines (`symbi-expr`'s register-VM and the codegen
// substrate) into one path that codegens directly, so every cell runs
// compiled code.
//
// the leaf convention matches the source vocabulary so a user expression fuses like any
// other source: VariableX{1,2,3} -> `x_0/x_1/x_2` (the cell position, bound to the
// centroid at splice), VariableT -> `t` (time), Parameter(i) -> `p{i}` (runtime scalar).
//
// the carrier algebra enforces traceability: a user `IF_THEN_ELSE` becomes a
// mask-guided `select`, comparisons produce a mask consumed by conditionals
// and logicals, and ops outside the carrier set (`Sgn`, `Mod`) are rejected
// at bridge time, so every accepted expression compiles faithfully.
//
// usage:
//   let nodes = dag.nodes().to_vec();
//   let built = lower_dag_to_program(&nodes, &[root])?;   // -> SourceProgram
// =============================================================================

mod boundary;
use boundary::strip_and_mask;
pub use boundary::{boundary_prim_arity, BoundaryPrescription, build_boundary_dag};

mod lowering;
pub use lowering::lower_dag_to_program;

mod sources;
pub use sources::{
    build_user_source, build_user_source_with_law, configured_vocabulary, build_user_sources,
    build_user_sources_with_law,
};



use symbi_expr::dag::{Node, Payload};

use symbi_expr::op::Op;

use symbi_ir::{Gv, GvMask, SourceProgram, TraceCx};

use crate::source_effects::{AdmittedSources, SourceTarget, TypedReadSet, admit_user_contribution};

use crate::source_spec::source_params::{Read, ReadFamily};

use crate::source_spec::user_params::UserVocabulary;

/// the refusal of the cell-volume leaf in a source: a source is a per-unit-volume density
/// added to a conserved density, so weighting it by the cell measure would make the
/// deposited amount scale with the resolution. the leaf is a binned-reduction weight.
const CELL_VOLUME_REJECTION: &str = "cell volume is not a source-term input: a source is a per-unit-volume density, so \
     weighting it by the cell measure makes the deposited amount resolution-dependent. \
     it is a binned-reduction weight only";

/// a `symbi-expr` op falls outside the `symbi-ir` vocabulary, or the DAG is malformed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BridgeError {
    /// a node references a child index outside the already-defined prefix (forward ref / out of
    /// range). well-formed DAGs are topologically ordered, so this means malformed input.
    BadChild { node: usize, child: usize },
    /// payload shape disagrees with the op's arity (malformed input).
    BadPayload { node: usize, op: Op },
    /// an operand's kind disagrees with the op: arithmetic consumes scalars,
    /// logicals consume masks, and a conditional selects scalars on a mask.
    TypeMismatch { node: usize, op: Op },
}

/// a census map lowered by [`build_census_expressions`]: one program whose outputs are the
/// bin-axis coordinates followed by the accumulator values. a census is a per-cell reduction
/// and adds to no conserved slot, so it is evaluated through its own evaluator constructor.
#[derive(Clone)]
pub struct CensusProgram(SourceProgram);

impl CensusProgram {
    /// the lowered program.
    pub fn program(&self) -> &SourceProgram {
        &self.0
    }
}

impl std::ops::Deref for CensusProgram {
    type Target = SourceProgram;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::fmt::Debug for CensusProgram {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CensusProgram")
            .field("outputs", &self.0.outputs().len())
            .field("params", &self.0.params())
            .finish()
    }
}

/// lower a census's bin-axis and value expressions into one `SourceProgram`, whose outputs are
/// the axis coordinates followed by the accumulator values (the order
/// `CensusConfig::output_nodes` declares).
///
/// sharing one graph is the point: a shell census bins on `log r` and accumulates several
/// moments that each reference `r`, so hash-consing the common subexpression evaluates the
/// radius and its logarithm once per cell, shared across every registered output. cost then
/// scales with the size of the dag, independent of the accumulator count.
///
/// `dv` is a legal leaf here, where a source term refuses it: the cell measure is the natural
/// weight for an extensive quantity, and it is what keeps a sum correct on a curvilinear grid.
pub fn build_census_expressions(cfg: &symbi_expr::CensusConfig) -> Result<CensusProgram, String> {
    if cfg.values.is_empty() {
        return Err(format!("census '{}': registers no values", cfg.name));
    }
    if cfg.values.len() != cfg.value_names.len() {
        return Err(format!(
            "census '{}': {} value expressions against {} labels",
            cfg.name,
            cfg.values.len(),
            cfg.value_names.len()
        ));
    }
    let nodes = symbi_expr::nodes_from_descs(&cfg.nodes)
        .map_err(|e| format!("census '{}': dag load: {e}", cfg.name))?;
    let outputs = cfg.output_nodes();
    for &o in &outputs {
        if o >= nodes.len() {
            return Err(format!(
                "census '{}': output node {o} is past the end of a {}-node dag",
                cfg.name,
                nodes.len()
            ));
        }
    }
    // constant-power strength reduction: `r ** (-2.0)` becomes a multiply/divide chain,
    // replacing a per-cell libm pow in a kernel that runs over every leaf cell.
    let (nodes, outputs) = symbi_expr::strength_reduce(&nodes, &outputs);
    lower_dag_to_program(&nodes, &outputs)
        .map(CensusProgram)
        .map_err(|e| format!("census '{}': bridge: {e:?}", cfg.name))
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod state_law_seam_tests;
