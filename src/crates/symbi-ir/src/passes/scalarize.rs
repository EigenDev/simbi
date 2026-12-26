// =============================================================================
// scalarize.rs
//
// lower a tensor graph with literal dimensions to scalar statements,
// parameter bindings, and return expressions in row-major component order.
//
// usage:
//   let lowered = scalarize(graph, output, name);
// =============================================================================

mod arithmetic;
mod control_flow;
mod expressions;
mod indexing;
mod kernel;
mod statements;
mod tensor;
pub use expressions::{BinaryKind, ScalarExpr, UnaryKind};
pub use kernel::{KernelScalarized, scalarize_kernel};
pub use statements::{LoweredFn, LoweredParam, ScalarStmt};

use crate::TensorTy;
use crate::graph::{Graph, NodeId, Op};
use kernel::op_inputs;
use std::collections::HashMap;

// ----- the scalarizer -----

/// per-node binding produced by scalarization: a fully-expanded list of
/// scalar component expressions (the literal-dim path).
#[derive(Clone, Debug)]
enum Binding {
    /// N scalar expressions in row-major order. used for literal-dim
    /// nodes and rank-0 results.
    Concrete(Vec<ScalarExpr>),
}

/// walks a tensor IR graph in topological (insertion) order and
/// produces a LoweredFn by per-op lowering rules.
struct Scalarizer {
    bindings: HashMap<NodeId, Binding>,
    params: Vec<LoweredParam>,
    body: Vec<ScalarStmt>,
    /// counter for generated temp names (loop iters, accumulators).
    next_temp: usize,
    /// the current `IterateInline` accumulator local names (one per vector
    /// component), set while lowering a loop's `steps` cone so `Op::IterAcc(j)`
    /// resolves to `iter_acc[j]`.
    iter_acc: Option<Vec<String>>,
}

impl Scalarizer {
    fn new() -> Self {
        Self {
            bindings: HashMap::new(),
            params: Vec::new(),
            body: Vec::new(),
            next_temp: 0,
            iter_acc: None,
        }
    }

    /// compute in-degree per NodeId by walking the graph
    /// once. used by `maybe_hoist_to_let` to share ScalarExpr trees
    /// across consumers — without this, each downstream reference
    /// clones the entire binding sub-tree, producing exponential
    /// scalarized text size for graphs with shared sub-nodes (RMHD
    /// wave-speed kernels were ~100s in scalarize before this fix).
    fn compute_in_degrees(graph: &Graph) -> HashMap<NodeId, u32> {
        let mut deg: HashMap<NodeId, u32> = HashMap::new();
        for (_, node, _) in graph.iter() {
            for inp in op_inputs(&node.op) {
                *deg.entry(inp).or_insert(0) += 1;
            }
        }
        deg
    }

    /// after lowering a node, if it produced a rank-0 scalar binding
    /// that's non-trivial and has in-degree >= 2, hoist the expression
    /// to a Let with a fresh `__cse_<n>` name and replace the binding
    /// with `Var(name)`. subsequent consumers then clone a cheap Var
    /// standing in for the full sub-tree.
    fn maybe_hoist_to_let(&mut self, id: NodeId, in_degrees: &HashMap<NodeId, u32>, ty: &TensorTy) {
        if in_degrees.get(&id).copied().unwrap_or(0) < 2 {
            return;
        }
        if ty.rank != 0 {
            // rank > 0 hoisting needs per-component temp names; skipping
            // here is sound — the per-component bindings are shared
            // through the Binding::Concrete vec inside HashMap, and
            // consumers that pull individual components via Index also
            // get hoisted on this code path when they themselves have
            // in-degree >= 2.
            return;
        }
        let binding = match self.bindings.get(&id) {
            Some(Binding::Concrete(v)) if v.len() == 1 => v.clone(),
            _ => return,
        };
        let expr = &binding[0];
        // trivial leaves (Var, Const) don't benefit from a temp — they
        // already have stable identity.
        if matches!(expr, ScalarExpr::Var(_) | ScalarExpr::Const(_)) {
            return;
        }
        let temp = self.fresh("cse");
        self.body.push(ScalarStmt::Let {
            name: temp.clone(),
            element: ty.element,
            value: expr.clone(),
        });
        self.bindings
            .insert(id, Binding::Concrete(vec![ScalarExpr::Var(temp)]));
    }

    fn fresh(&mut self, prefix: &str) -> String {
        let n = self.next_temp;
        self.next_temp += 1;
        format!("__{}_{}", prefix, n)
    }

    /// concrete-shape requirement: panic with a clear message if this
    /// op's input has no binding.
    fn require_concrete<'a>(&'a self, id: NodeId, _op_name: &str) -> &'a [ScalarExpr] {
        match self.bindings.get(&id) {
            Some(Binding::Concrete(v)) => v,
            None => panic!("scalarization: missing binding for input node {:?}", id),
        }
    }

    fn lower_node(&mut self, id: NodeId, op: &Op, ty: &TensorTy, graph: &Graph) {
        let binding = match op {
            Op::Const(v) => Binding::Concrete(self.lower_const(v.clone())),
            Op::Param(sym) => self.lower_param(sym, ty),
            Op::ElementWise(ewop, inputs) => {
                Binding::Concrete(self.lower_element_wise(*ewop, inputs, ty, graph))
            }
            Op::Construct(inputs) => Binding::Concrete(self.lower_construct(inputs)),
            Op::Index(tensor, idxs) => Binding::Concrete(self.lower_index(*tensor, idxs, graph)),
            Op::Broadcast(tensor, target_shape) => {
                Binding::Concrete(self.lower_broadcast(*tensor, target_shape, graph))
            }
            Op::Reduce(rop, axes, input) => {
                Binding::Concrete(self.lower_reduce(*rop, axes, *input, ty, graph))
            }
            Op::Select(cond, then_id, else_id) => {
                Binding::Concrete(self.lower_select(*cond, *then_id, *else_id, ty, graph))
            }
            Op::LoadAt(sym, comps) => Binding::Concrete(self.lower_load_at(sym, comps)),
            // Lambda is a callable value. it's only
            // consumed by Op::Apply, which extracts the FnDef name and
            // emits a FreeCall referencing the device function. lower
            // Lambda to a placeholder zero so any accidental reads
            // surface as obvious zeros.
            Op::Lambda(_) => {
                Binding::Concrete(vec![ScalarExpr::Const(crate::ConstValue::F64(0.0))])
            }
            // Apply lowers to a `FreeCall(name, args)` on the scalar
            // side — resolve the device-function name via `graph.fn_def`.
            Op::Apply { lambda, args } => {
                let fn_name = graph.fn_def(*lambda).name.clone();
                Binding::Concrete(self.lower_opaque_call(&fn_name, args))
            }
            // Fold lowers to a `LetMut acc = init; For i in 0..count
            // { acc = body(acc, i); }; acc`. the accumulator is rank-0; a
            // rank > 0 fold would need per-component LetMut + Assign.
            // produces a Binding to the accumulator's `Var(name)`.
            Op::Fold {
                lambda,
                init,
                count,
            } => Binding::Concrete(self.lower_fold(*lambda, *init, *count, ty, graph)),
            // the loop accumulator placeholder resolves to the
            // mutable local set up by `lower_iterate_inline` (only while lowering
            // a loop's `step` cone).
            Op::IterAcc(idx) => Binding::Concrete(vec![ScalarExpr::Var(
                self.iter_acc
                    .as_ref()
                    .expect("IterAcc lowered outside an IterateInline loop body")
                    [*idx as usize]
                    .clone(),
            )]),
            // extract one component of a multi-output node (an IfElse from
            // cond_vec, bound to an N-component Concrete). the source is lowered
            // first (smaller NodeId), so its binding is available.
            Op::Proj { source, index } => Binding::Concrete(vec![
                self.require_concrete(*source, "Op::Proj source")[*index as usize].clone(),
            ]),
            // IterateInline is cone-partitioned: scalarize_kernel handles it
            // directly (skips the cone in the main pass, lowers it inside the
            // `for`), so it never reaches normal per-node dispatch.
            Op::IterateInline { .. } => {
                unreachable!("IterateInline is lowered in scalarize_kernel, not lower_node",)
            }
            // Op::Scope is body-partitioned like
            // IterateInline. scalarize_kernel collects scope-owned NodeIds,
            // skips them in the main pass, then lowers each Scope via
            // `lower_scope` which emits a ScalarStmt::Scope wrapping the
            // body Lets in braces.
            Op::Scope { .. } => {
                unreachable!("Op::Scope is lowered in scalarize_kernel, not lower_node",)
            }
            // the IfElse dual is arm-body-partitioned like Op::Scope —
            // scalarize_kernel collects each arm's owned NodeIds, skips them in
            // the main pass, and lowers via `lower_if_else`.
            Op::IfElse { .. } => {
                unreachable!("Op::IfElse is lowered in scalarize_kernel, not lower_node",)
            }
        };
        self.bindings.insert(id, binding);
    }
}

// ----- entry point -----

/// scalarize a graph into a LoweredFn.
///
/// the output node's components become the function's results. the
/// function name is the caller's choice (typically the elemental or
/// kernel function name).
///
/// every dim in every tensor type must be Literal. Generic dims trigger a
/// panic; const-generic loop support is unimplemented.
///
/// this lowers EVERY node in the graph, including nodes no output reaches, so the
/// resulting signature names every param the graph carries. `scalarize_kernel`
/// takes several outputs and keeps only the nodes they reach, which gives it a
/// shorter signature over the same graph. the difference is load-bearing rather
/// than accidental: callers of this function supply values positionally from a
/// param list gathered at trace time, which is itself unpruned, and the two agree
/// only while both stay that way.
pub fn scalarize(graph: &Graph, output: NodeId, name: &str) -> LoweredFn {
    let mut sc = Scalarizer::new();
    let in_degrees = Scalarizer::compute_in_degrees(graph);
    for (id, node, ty) in graph.iter() {
        sc.lower_node(id, &node.op, ty, graph);
        sc.maybe_hoist_to_let(id, &in_degrees, ty);
    }
    let results = match sc.bindings.get(&output) {
        Some(Binding::Concrete(v)) => v.clone(),
        None => panic!("output node {:?} not lowered", output),
    };
    let out_ty = graph.ty(output).clone();
    let mut f = LoweredFn {
        name: name.to_string(),
        params: sc.params,
        body: sc.body,
        results,
        result_element: out_ty.element,
        result_shape: out_ty.shape,
    };
    // CSE pass collapses duplicated sub-expressions to
    // __cse_<n> Lets. without this, large kernels emit single-line
    // CUDA source strings >700 KB and blow up rustc's memory during
    // string-literal lowering (40-50 GiB anon-rss on the symbi crate).
    crate::passes::cse::cse_lowered_fn(&mut f);
    f
}

// ----- tests -----

#[cfg(test)]
mod tests;
