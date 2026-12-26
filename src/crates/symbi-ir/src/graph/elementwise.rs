// =============================================================================
// elementwise.rs
//
// infer result types and fold identities for element-wise operations.
//
// usage:
//   use crate::graph::Graph;
// =============================================================================

use super::arithmetic::numeric_promote;
use super::{ConstValue, ElementWiseOp, FoldableArith, Graph, NodeId, Op, arith_identity_elements};
use crate::dim::broadcast_shape;
use crate::error::ShapeError;
use crate::{ElementTy, TensorTy};
use proc_macro2::Span;

impl Graph {
    // ----- builders: ElementWise + Transcendental -----

    /// element-wise op (arithmetic, comparison, classification). arity
    /// is fixed per op tag. binary ops broadcast their inputs to a
    /// common shape; unary ops preserve shape. result element follows
    /// `returns_bool()`.
    pub fn element_wise(
        &mut self,
        op: ElementWiseOp,
        inputs: Vec<NodeId>,
        span: Option<Span>,
    ) -> NodeId {
        let want_arity = op.arity();
        if inputs.len() != want_arity {
            self.record_error(ShapeError::Other {
                message: format!(
                    "ElementWise({}) requires {} input(s), got {}",
                    op.name(),
                    want_arity,
                    inputs.len()
                ),
                span,
            });
            return self.push(
                Op::ElementWise(op, inputs),
                TensorTy::scalar(if op.returns_bool() {
                    ElementTy::Bool
                } else {
                    ElementTy::F64
                }),
                span,
            );
        }

        // gather input types up front to dodge the borrow-checker for record_error.
        let mut inputs = inputs;
        let mut in_tys: Vec<TensorTy> = inputs
            .iter()
            .map(|id| self.types[id.0 as usize].clone())
            .collect();
        let in_spans: Vec<Option<Span>> = inputs
            .iter()
            .map(|id| self.nodes[id.0 as usize].span)
            .collect();

        // the usual arithmetic conversions: a binary numeric op with mixed int/float
        // operands promotes the narrower operand to the common float type via an
        // implicit `Cast` (e.g., an i32 index times an f64 grid width -> both f64).
        // a homogeneous op passes through as written, so its kernel renders
        // byte-identically. this is the one bridge from index space to physical space.
        if want_arity == 2 && op.promotes() {
            if let Some(common) = numeric_promote(in_tys[0].element, in_tys[1].element) {
                for k in 0..2 {
                    if in_tys[k].element != common {
                        let mut ty = in_tys[k].clone();
                        ty.element = common;
                        let arg = inputs[k];
                        inputs[k] = self.push(
                            Op::ElementWise(ElementWiseOp::Cast(common), vec![arg]),
                            ty,
                            span,
                        );
                    }
                }
                in_tys = inputs
                    .iter()
                    .map(|id| self.types[id.0 as usize].clone())
                    .collect();
            }
        }

        // element checks
        let first_elem = in_tys[0].element;
        for (i, t) in in_tys.iter().enumerate().skip(1) {
            if t.element != first_elem {
                self.record_error(ShapeError::ElementMismatch {
                    left: first_elem,
                    right: t.element,
                    span_a: in_spans[0],
                    span_b: in_spans[i],
                    context: format!("ElementWise({}) input {}", op.name(), i),
                });
            }
        }
        if op.requires_float() && !first_elem.is_float() {
            self.record_error(ShapeError::Other {
                message: format!(
                    "ElementWise({}) requires a float input, got {}",
                    op.name(),
                    first_elem
                ),
                span,
            });
        }
        // floor division is the index-space primitive: integer-only by design.
        // a float operand means physical-space data leaked into an index
        // expression — the float->int gather smell the lattice algebra bans.
        if matches!(op, ElementWiseOp::FloorDiv) && !first_elem.is_integer() {
            self.record_error(ShapeError::Other {
                message: format!("ElementWise(FloorDiv) requires integer inputs, got {first_elem}"),
                span,
            });
        }

        // shape broadcast
        let out_shape = if want_arity == 1 {
            in_tys[0].shape.clone()
        } else {
            match broadcast_shape(&in_tys[0].shape, &in_tys[1].shape) {
                Some(s) => s,
                None => {
                    self.record_error(ShapeError::BroadcastIncompatible {
                        left: in_tys[0].shape.clone(),
                        right: in_tys[1].shape.clone(),
                        span,
                        context: format!("ElementWise({})", op.name()),
                    });
                    in_tys[0].shape.clone()
                }
            }
        };

        // Cast(to) always produces the target element — the input type is the
        // one being cast from. for every other op the output element follows
        // the (homogeneous) input element. returns_bool ops always produce
        // Bool. this Cast case is what lets an external caller re-inserting a
        // standalone Cast (splice / import_subgraph going through
        // `dispatch_builder`) type the result as the target element and
        // hash-cons onto the existing target-typed node, keeping the graph free
        // of a duplicate that downstream promotion would double-wrap.
        let out_element = if op.returns_bool() {
            ElementTy::Bool
        } else if let ElementWiseOp::Cast(to) = op {
            to
        } else {
            first_elem
        };
        let out_ty = TensorTy {
            element: out_element,
            rank: out_shape.len() as u32,
            shape: out_shape,
        };
        // arithmetic-identity smart-constructor fold. catches the
        // patterns the IR is most prone to emit when contracting against unit
        // vectors / one-hot tensors: `x + 0`, `x * 1`, `x - 0`, `x / 1`. the fold
        // returns the surviving operand ahead of `self.push`, so these patterns
        // stay outside the graph entirely — unconsed, unlowered, unemitted.
        // the absorbing `x * 0 -> 0` pattern stays unfolded here and in the
        // ScalarExpr-level fold (see `passes/scalarize.rs::fold_arith_identity`):
        // IEEE-754 `inf * 0 = NaN`, and that NaN must propagate so the
        // dt-reduction / regression machinery sees it.
        if want_arity == 2
            && let Some(folded) = self.fold_arith_identity(op, inputs[0], inputs[1])
        {
            return folded;
        }
        self.push(Op::ElementWise(op, inputs), out_ty, span)
    }

    /// recognise rank-0 F64/F32/I32/U32 literals equal to `target` (0.0 or 1.0).
    /// floats compare under `==`; literal `0.0`/`1.0` constants from the IR are
    /// always bit-exact zero / one, so this is the safe case the smart
    /// constructor needs — bit-exact literals sidestep the signed-zero and
    /// `NaN==NaN` traps.
    fn const_eq(&self, id: NodeId, target: f64) -> bool {
        let Op::Const(c) = &self.nodes[id.0 as usize].op else {
            return false;
        };
        match c {
            ConstValue::F64(x) => *x == target,
            ConstValue::F32(x) => *x as f64 == target,
            ConstValue::I32(x) => *x as f64 == target,
            ConstValue::U32(x) => *x as f64 == target,
            ConstValue::Bool(_) => false,
        }
    }

    /// arithmetic-identity peephole used by `element_wise`. returns the folded
    /// `NodeId` if an identity matches; `None` otherwise. safe patterns only:
    ///   `x + 0` / `0 + x` -> `x`
    ///   `x - 0`           -> `x`
    ///   `x * 1` / `1 * x` -> `x`
    ///   `x / 1`           -> `x`
    /// shape-preserving and IEEE-safe across all numeric element types.
    ///
    /// the absorbing pattern `x * 0 -> 0` is deliberately absent — IEEE-754
    /// `inf * 0 = NaN` and the project's `feedback_no_silent_floors` policy
    /// requires NaN to propagate. the sibling fold in
    /// `passes/scalarize.rs::fold_arith_identity` must match this set
    /// exactly (`{ Add[0], Sub[0], Mul[1], Div[1] }`); changes to either
    /// layer require a matching change to the other.
    fn fold_arith_identity(&self, op: ElementWiseOp, a: NodeId, b: NodeId) -> Option<NodeId> {
        let (left, right) = match op {
            ElementWiseOp::Add => arith_identity_elements(FoldableArith::Add),
            ElementWiseOp::Sub => arith_identity_elements(FoldableArith::Sub),
            ElementWiseOp::Mul => arith_identity_elements(FoldableArith::Mul),
            ElementWiseOp::Div => arith_identity_elements(FoldableArith::Div),
            _ => return None,
        };
        if let Some(v) = right {
            if self.const_eq(b, v) {
                return Some(a);
            }
        }
        if let Some(v) = left {
            if self.const_eq(a, v) {
                return Some(b);
            }
        }
        None
    }
}
