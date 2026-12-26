// =============================================================================
// tensor.rs
//
// check tensor shapes and insert construction, selection, and reduction nodes.
//
// usage:
//   use crate::graph::Graph;
// =============================================================================

use super::{DimIndex, Graph, NodeId, Op, ReduceOp};
use crate::dim::{broadcast_shape, broadcasts_to};
use crate::error::ShapeError;
use crate::{DimExpr, ElementTy, Symbol, TensorTy};
use proc_macro2::Span;

impl Graph {
    // ----- builders: Construct, Index, Broadcast -----

    /// stack N tensors of rank K into one tensor of rank K+1 with a
    /// new outermost axis of length N. all inputs must agree on
    /// element and shape (mismatches record errors and produce a
    /// best-effort poison node).
    pub fn construct(&mut self, elems: Vec<NodeId>, span: Option<Span>) -> NodeId {
        if elems.is_empty() {
            self.record_error(ShapeError::Other {
                message: "Construct requires at least one input element".to_string(),
                span,
            });
            // poison: rank-0 placeholder that keeps downstream type queries well-defined.
            return self.push(Op::Construct(elems), TensorTy::scalar(ElementTy::F64), span);
        }
        let first_ty = self.types[elems[0].0 as usize].clone();

        let first_span = self.nodes[elems[0].0 as usize].span;
        for (i, id) in elems.iter().enumerate().skip(1) {
            // clone fields out before any record_error borrow, since
            // record_error needs &mut self.
            let t_element = self.types[id.0 as usize].element;
            let t_rank = self.types[id.0 as usize].rank;
            let t_shape = self.types[id.0 as usize].shape.clone();
            let t_span = self.nodes[id.0 as usize].span;

            if t_element != first_ty.element {
                self.record_error(ShapeError::ElementMismatch {
                    left: first_ty.element,
                    right: t_element,
                    span_a: first_span,
                    span_b: t_span,
                    context: format!("Construct input {}", i),
                });
            }
            if t_shape != first_ty.shape {
                self.record_error(ShapeError::RankMismatch {
                    expected: first_ty.rank,
                    found: t_rank,
                    span: t_span,
                    context: format!("Construct input {}", i),
                });
            }
        }

        // output: rank K+1 with Literal(N) prepended.
        let mut new_shape = Vec::with_capacity(first_ty.shape.len() + 1);
        new_shape.push(DimExpr::Literal(elems.len()));
        new_shape.extend(first_ty.shape.iter().cloned());
        let out_ty = TensorTy {
            element: first_ty.element,
            rank: first_ty.rank + 1,
            shape: new_shape,
        };
        self.push(Op::Construct(elems), out_ty, span)
    }

    /// extract a rank-0 element from a tensor. one DimIndex per axis;
    /// Literal indices against Literal axes are bounds-checked at build
    /// time.
    pub fn index(&mut self, tensor: NodeId, idxs: Vec<DimIndex>, span: Option<Span>) -> NodeId {
        let t = self.types[tensor.0 as usize].clone();
        if idxs.len() as u32 != t.rank {
            self.record_error(ShapeError::RankMismatch {
                expected: t.rank,
                found: idxs.len() as u32,
                span,
                context: "Index".to_string(),
            });
        } else {
            for (axis, idx) in idxs.iter().enumerate() {
                if let (DimIndex::Literal(k), DimExpr::Literal(dim)) = (idx, &t.shape[axis])
                    && *k >= *dim
                {
                    self.record_error(ShapeError::Other {
                        message: format!(
                            "Index out of bounds on axis {}: index {} >= dim {}",
                            axis, k, dim
                        ),
                        span,
                    });
                }
            }
        }
        let out_ty = TensorTy {
            element: t.element,
            rank: 0,
            shape: vec![],
        };
        self.push(Op::Index(tensor, idxs), out_ty, span)
    }

    /// explicitly broadcast a tensor to a target shape. the input's
    /// shape must broadcast to `target`.
    pub fn broadcast(
        &mut self,
        tensor: NodeId,
        target: Vec<DimExpr>,
        span: Option<Span>,
    ) -> NodeId {
        let t = self.types[tensor.0 as usize].clone();
        if !broadcasts_to(&t.shape, &target) {
            self.record_error(ShapeError::BroadcastIncompatible {
                left: t.shape.clone(),
                right: target.clone(),
                span,
                context: "Broadcast".to_string(),
            });
        }
        let out_ty = TensorTy {
            element: t.element,
            rank: target.len() as u32,
            shape: target.clone(),
        };
        self.push(Op::Broadcast(tensor, target), out_ty, span)
    }

    pub fn reduce(
        &mut self,
        op: ReduceOp,
        axes: Vec<u32>,
        input: NodeId,
        span: Option<Span>,
    ) -> NodeId {
        let t = self.types[input.0 as usize].clone();

        // validate axes: sorted, in bounds, no duplicates
        let mut prev: Option<u32> = None;
        let mut axes_ok = true;
        for a in &axes {
            if *a >= t.rank {
                self.record_error(ShapeError::Other {
                    message: format!(
                        "Reduce({}) axis {} out of bounds for rank {}",
                        op.name(),
                        a,
                        t.rank
                    ),
                    span,
                });
                axes_ok = false;
            }
            if let Some(p) = prev {
                if *a <= p {
                    self.record_error(ShapeError::Other {
                        message: format!(
                            "Reduce({}) axes must be sorted ascending without duplicates; got {:?}",
                            op.name(),
                            axes
                        ),
                        span,
                    });
                    axes_ok = false;
                    break;
                }
            }
            prev = Some(*a);
        }

        // element compatibility
        if !op.accepts_element(t.element) {
            self.record_error(ShapeError::Other {
                message: format!(
                    "Reduce({}) does not accept element type {}",
                    op.name(),
                    t.element
                ),
                span,
            });
        }

        // output shape: drop reduced axes (when axis list is valid)
        let out_shape: Vec<DimExpr> = if axes_ok {
            t.shape
                .iter()
                .enumerate()
                .filter(|(i, _)| !axes.contains(&(*i as u32)))
                .map(|(_, d)| d.clone())
                .collect()
        } else {
            t.shape.clone()
        };

        let out_ty = TensorTy {
            element: t.element,
            rank: out_shape.len() as u32,
            shape: out_shape,
        };
        self.push(Op::Reduce(op, axes, input), out_ty, span)
    }

    /// element-wise if/else. cond.element must be Bool; then/else must
    /// share element and broadcast-compatible shapes; cond participates
    /// in the broadcast too.
    pub fn select(
        &mut self,
        cond: NodeId,
        then_branch: NodeId,
        else_branch: NodeId,
        span: Option<Span>,
    ) -> NodeId {
        let c = self.types[cond.0 as usize].clone();
        let t = self.types[then_branch.0 as usize].clone();
        let e = self.types[else_branch.0 as usize].clone();
        let c_span = self.nodes[cond.0 as usize].span;
        let t_span = self.nodes[then_branch.0 as usize].span;
        let e_span = self.nodes[else_branch.0 as usize].span;

        if c.element != ElementTy::Bool {
            self.record_error(ShapeError::Other {
                message: format!("Select condition must have element Bool, got {}", c.element),
                span: c_span.or(span),
            });
        }
        if t.element != e.element {
            self.record_error(ShapeError::ElementMismatch {
                left: t.element,
                right: e.element,
                span_a: t_span,
                span_b: e_span,
                context: "Select then/else".to_string(),
            });
        }

        // broadcast cond, then, else into one shape
        let shape_te = match broadcast_shape(&t.shape, &e.shape) {
            Some(s) => s,
            None => {
                self.record_error(ShapeError::BroadcastIncompatible {
                    left: t.shape.clone(),
                    right: e.shape.clone(),
                    span,
                    context: "Select then/else".to_string(),
                });
                t.shape.clone()
            }
        };
        let out_shape = match broadcast_shape(&shape_te, &c.shape) {
            Some(s) => s,
            None => {
                self.record_error(ShapeError::BroadcastIncompatible {
                    left: shape_te.clone(),
                    right: c.shape.clone(),
                    span,
                    context: "Select cond vs then/else".to_string(),
                });
                shape_te
            }
        };

        let out_ty = TensorTy {
            element: t.element,
            rank: out_shape.len() as u32,
            shape: out_shape,
        };
        self.push(Op::Select(cond, then_branch, else_branch), out_ty, span)
    }

    /// arbitrary-coord field load. `field_key` must name a field that
    /// is also registered as an input Param (the chalkboard dispatch
    /// resolves the buffer index from the same key). `components` must
    /// be rank-0 scalars; the count is the kernel's spatial ndim.
    /// result is a rank-0 scalar of the field's element type (f64).
    pub fn load_at(
        &mut self,
        field_key: Symbol,
        components: Vec<NodeId>,
        span: Option<Span>,
    ) -> NodeId {
        if components.is_empty() {
            self.record_error(ShapeError::Other {
                message: "LoadAt requires at least one coordinate component".to_string(),
                span,
            });
        }
        for (i, c) in components.iter().enumerate() {
            let t = &self.types[c.0 as usize];
            if t.rank != 0 {
                self.record_error(ShapeError::Other {
                    message: format!("LoadAt component {} must be rank-0, got rank {}", i, t.rank),
                    span,
                });
            }
        }
        self.push(
            Op::LoadAt(field_key, components),
            TensorTy::scalar(ElementTy::F64),
            span,
        )
    }
}
