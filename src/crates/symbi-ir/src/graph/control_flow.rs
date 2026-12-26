// =============================================================================
// control_flow.rs
//
// build scoped branches and accumulator loops.
//
// usage:
//   use crate::graph::Graph;
// =============================================================================

use super::{Graph, NodeId, Op};
use crate::error::ShapeError;
use crate::{ElementTy, TensorTy};
use proc_macro2::Span;

impl Graph {
    /// a fresh `IterAcc(idx)` placeholder (rank-0 F64) for inline
    /// loop accumulator component `idx`. each call is distinct (bypasses hash-cons)
    /// so two loops (or two components) never share a placeholder.
    pub fn iter_acc(&mut self, idx: u32, span: Option<Span>) -> NodeId {
        self.push(Op::IterAcc(idx), TensorTy::scalar(ElementTy::F64), span)
    }

    /// build an `Op::Scope` node. `body` lists
    /// the NodeIds created inside the scope's closure (in insertion order —
    /// `Gv::scope` populates this via the `(snapshot..)` range of newly-
    /// pushed NodeIds). `result` is the value the scope returns; the
    /// resulting `Op::Scope` node carries `result`'s TensorTy so downstream
    /// consumers see the right type.
    ///
    /// bypasses hash-cons (see `push()`): two scopes with identical body+
    /// result vectors stay distinct NodeIds because each represents a
    /// distinct lexical region in the user's code.
    pub fn scope_op(&mut self, body: Vec<NodeId>, result: NodeId, span: Option<Span>) -> NodeId {
        let ty = self
            .types
            .get(result.0 as usize)
            .cloned()
            .unwrap_or_else(|| TensorTy::scalar(ElementTy::F64));
        self.push(Op::Scope { body, result }, ty, span)
    }

    /// the dual of `iterate_inline`: build an `Op::IfElse` node — a real
    /// data-dependent branch. `cond` is a rank-0 Bool. `then_body`/`else_body`
    /// list the NodeIds created inside each arm's `S::cond` closure (insertion
    /// order, via the `(snapshot..)` range — same convention as `scope_op`).
    /// `then_results`/`else_results` are the per-component values each arm
    /// yields (length 1 for scalar `cond`). the node's type is taken from
    /// `then_results[0]`. bypasses hash-cons (see `push()`): each branch is a
    /// distinct lexical region.
    pub fn if_else(
        &mut self,
        cond: NodeId,
        then_body: Vec<NodeId>,
        then_results: Vec<NodeId>,
        else_body: Vec<NodeId>,
        else_results: Vec<NodeId>,
        span: Option<Span>,
    ) -> NodeId {
        if then_results.len() != else_results.len() {
            self.record_error(ShapeError::Other {
                message: format!(
                    "if_else: then/else result count mismatch ({}/{})",
                    then_results.len(),
                    else_results.len()
                ),
                span,
            });
        }
        let ty = then_results
            .first()
            .and_then(|n| self.types.get(n.0 as usize))
            .cloned()
            .unwrap_or_else(|| TensorTy::scalar(ElementTy::F64));
        self.push(
            Op::IfElse {
                cond,
                then_body,
                then_results,
                else_body,
                else_results,
            },
            ty,
            span,
        )
    }

    /// extract component `index` of a multi-output node (an `Op::IfElse` with N
    /// results). the projection's type is the source's type (all `cond_vec`
    /// outputs are rank-0 scalars). lets `cond_vec` return N distinct values
    /// from one shared branch.
    pub fn proj(&mut self, source: NodeId, index: u32, span: Option<Span>) -> NodeId {
        let ty = self
            .types
            .get(source.0 as usize)
            .cloned()
            .unwrap_or_else(|| TensorTy::scalar(ElementTy::F64));
        self.push(Op::Proj { source, index }, ty, span)
    }

    /// an inline bounded iteration over an N-component accumulator
    /// vector. `accs[j]` must be `IterAcc(j)` (referenced by the `steps`);
    /// `inits[j]`/`steps[j]` are rank-0 F64; `count` is the literal bound; the
    /// node's value is `accs[result]` post-loop. the N=1 case is a scalar Newton —
    /// see `iterate_inline_scalar`.
    pub fn iterate_inline(
        &mut self,
        accs: Vec<NodeId>,
        inits: Vec<NodeId>,
        steps: Vec<NodeId>,
        count: usize,
        result: u32,
        break_when: Option<NodeId>,
        span: Option<Span>,
    ) -> NodeId {
        if accs.len() != inits.len() || accs.len() != steps.len() {
            self.record_error(ShapeError::Other {
                message: format!(
                    "iterate_inline: accs/inits/steps length mismatch ({}/{}/{})",
                    accs.len(),
                    inits.len(),
                    steps.len()
                ),
                span,
            });
        }
        for (j, &a) in accs.iter().enumerate() {
            if !matches!(self.nodes[a.0 as usize].op, Op::IterAcc(_)) {
                self.record_error(ShapeError::Other {
                    message: format!("iterate_inline: accs[{j}] {a:?} is not an IterAcc"),
                    span,
                });
            }
        }
        let acc_ty = self
            .types
            .get(
                inits
                    .get(result as usize)
                    .map(|n| n.0 as usize)
                    .unwrap_or(0),
            )
            .cloned()
            .unwrap_or_else(|| TensorTy::scalar(ElementTy::F64));
        self.push(
            Op::IterateInline {
                accs,
                inits,
                steps,
                count,
                result,
                break_when,
            },
            acc_ty,
            span,
        )
    }

    /// the scalar (N=1) inline iteration — a fixed-bound masked Newton. wraps the
    /// vector form with one accumulator. `acc` must be `IterAcc(0)`.
    pub fn iterate_inline_scalar(
        &mut self,
        acc: NodeId,
        init: NodeId,
        step: NodeId,
        count: usize,
        break_when: Option<NodeId>,
        span: Option<Span>,
    ) -> NodeId {
        self.iterate_inline(
            vec![acc],
            vec![init],
            vec![step],
            count,
            0,
            break_when,
            span,
        )
    }
}
