// =============================================================================
// tensor.rs
//
// lower tensor operations one component at a time.
//
// usage:
//   use crate::passes::scalarize::scalarize;
// =============================================================================

use super::arithmetic::{fold_reduce, scalar_element_wise};
use super::indexing::{
    flat_index, flat_index_with_broadcast, iter_row_major, resolve_literal_dims,
};
use super::{Binding, LoweredParam, ScalarExpr, Scalarizer};
use crate::graph::{ConstValue, DimIndex, ElementWiseOp, Graph, NodeId, ReduceOp};
use crate::{DimExpr, Symbol, TensorTy};

impl Scalarizer {
    pub(super) fn lower_opaque_call(&mut self, name: &Symbol, args: &[NodeId]) -> Vec<ScalarExpr> {
        // each arg is rank-0 by construction (Apply's scalar-function contract).
        // pull its single scalar binding and emit a FreeCall.
        let arg_exprs: Vec<ScalarExpr> = args
            .iter()
            .map(|a| self.require_concrete(*a, "Apply arg")[0].clone())
            .collect();
        vec![ScalarExpr::FreeCall {
            name: name.as_str().to_string(),
            args: arg_exprs,
        }]
    }

    pub(super) fn lower_load_at(
        &mut self,
        field_key: &Symbol,
        components: &[NodeId],
    ) -> Vec<ScalarExpr> {
        // each component is rank-0 (enforced at graph.rs::load_at). pull
        // its single scalar binding and assemble a FieldLoadAt that the
        // emit_kernel rewrite pass will turn into `buf<idx>[<flat>]`.
        let comp_exprs: Vec<ScalarExpr> = components
            .iter()
            .map(|c| self.require_concrete(*c, "LoadAt component")[0].clone())
            .collect();
        vec![ScalarExpr::FieldLoadAt {
            field_key: field_key.as_str().to_string(),
            components: comp_exprs,
        }]
    }

    pub(super) fn lower_const(&mut self, v: ConstValue) -> Vec<ScalarExpr> {
        // Const is rank-0 by construction (see graph.rs add_const).
        vec![ScalarExpr::Const(v)]
    }

    pub(super) fn lower_element_wise(
        &mut self,
        op: ElementWiseOp,
        inputs: &[NodeId],
        out_ty: &TensorTy,
        graph: &Graph,
    ) -> Vec<ScalarExpr> {
        let out_dims = resolve_literal_dims(&out_ty.shape);
        let out_indices = iter_row_major(&out_dims);
        let arity = op.arity();
        debug_assert_eq!(inputs.len(), arity, "ElementWise builder enforced arity");
        let in_shapes: Vec<Vec<usize>> = inputs
            .iter()
            .map(|id| resolve_literal_dims(&graph.ty(*id).shape))
            .collect();

        let mut out = Vec::with_capacity(out_indices.len());
        for out_idx in &out_indices {
            let mut input_exprs: Vec<ScalarExpr> = Vec::with_capacity(arity);
            for (k, in_shape) in in_shapes.iter().enumerate() {
                let flat = flat_index_with_broadcast(in_shape, &out_dims, out_idx);
                input_exprs.push(
                    self.require_concrete(inputs[k], "ElementWise/Transcendental")[flat].clone(),
                );
            }
            out.push(scalar_element_wise(op, input_exprs));
        }
        out
    }

    pub(super) fn lower_construct(&mut self, inputs: &[NodeId]) -> Vec<ScalarExpr> {
        // each input is a rank-K tensor; output is rank-(K+1) with the
        // outermost dim = inputs.len(). bindings concatenate in order.
        let mut out = Vec::new();
        for id in inputs {
            out.extend(self.require_concrete(*id, "Construct").iter().cloned());
        }
        out
    }

    pub(super) fn lower_index(
        &mut self,
        tensor: NodeId,
        idxs: &[DimIndex],
        graph: &Graph,
    ) -> Vec<ScalarExpr> {
        // only literal indices into a literal-dim tensor produce a
        // determinate flat index. Generic indices require loop emission;
        // panics.
        let in_shape = resolve_literal_dims(&graph.ty(tensor).shape);
        let mut flat = Vec::with_capacity(idxs.len());
        for d in idxs {
            match d {
                DimIndex::Literal(k) => flat.push(*k),
                DimIndex::Generic(s) => panic!(
                    "scalarization does not yet support DimIndex::Generic('{}'); \
                     loop emission lands in R.3.h",
                    s
                ),
            }
        }
        let pos = flat_index(&in_shape, &flat);
        vec![self.require_concrete(tensor, "Index")[pos].clone()]
    }

    pub(super) fn lower_broadcast(
        &mut self,
        tensor: NodeId,
        target_shape: &[DimExpr],
        graph: &Graph,
    ) -> Vec<ScalarExpr> {
        let in_shape = resolve_literal_dims(&graph.ty(tensor).shape);
        let out_shape = resolve_literal_dims(target_shape);
        let out_indices = iter_row_major(&out_shape);
        let mut out = Vec::with_capacity(out_indices.len());
        for out_idx in &out_indices {
            let flat = flat_index_with_broadcast(&in_shape, &out_shape, out_idx);
            out.push(self.require_concrete(tensor, "Broadcast")[flat].clone());
        }
        out
    }

    pub(super) fn lower_reduce(
        &mut self,
        op: ReduceOp,
        axes: &[u32],
        input: NodeId,
        out_ty: &TensorTy,
        graph: &Graph,
    ) -> Vec<ScalarExpr> {
        let in_shape = resolve_literal_dims(&graph.ty(input).shape);
        let out_shape = resolve_literal_dims(&out_ty.shape);

        // partition input axes into kept (in output) vs reduced.
        let reduced_axes: Vec<usize> = axes.iter().map(|a| *a as usize).collect();
        let kept_axes: Vec<usize> = (0..in_shape.len())
            .filter(|i| !reduced_axes.contains(i))
            .collect();
        let reduced_dims: Vec<usize> = reduced_axes.iter().map(|a| in_shape[*a]).collect();

        let out_indices = iter_row_major(&out_shape);
        let red_indices = iter_row_major(&reduced_dims);

        let mut out = Vec::with_capacity(out_indices.len());
        for out_idx in &out_indices {
            // build the full input index by interleaving kept + reduced axis positions.
            let mut vals: Vec<ScalarExpr> = Vec::with_capacity(red_indices.len());
            for red_idx in &red_indices {
                let mut full = vec![0usize; in_shape.len()];
                for (k, &axis) in kept_axes.iter().enumerate() {
                    full[axis] = out_idx[k];
                }
                for (k, &axis) in reduced_axes.iter().enumerate() {
                    full[axis] = red_idx[k];
                }
                let flat = flat_index(&in_shape, &full);
                vals.push(self.require_concrete(input, "Reduce")[flat].clone());
            }
            out.push(fold_reduce(op, vals));
        }
        out
    }

    pub(super) fn lower_select(
        &mut self,
        cond: NodeId,
        then_id: NodeId,
        else_id: NodeId,
        out_ty: &TensorTy,
        graph: &Graph,
    ) -> Vec<ScalarExpr> {
        let out_shape = resolve_literal_dims(&out_ty.shape);
        let cond_shape = resolve_literal_dims(&graph.ty(cond).shape);
        let then_shape = resolve_literal_dims(&graph.ty(then_id).shape);
        let else_shape = resolve_literal_dims(&graph.ty(else_id).shape);

        let out_indices = iter_row_major(&out_shape);
        let mut out = Vec::with_capacity(out_indices.len());
        for out_idx in &out_indices {
            let cf = flat_index_with_broadcast(&cond_shape, &out_shape, out_idx);
            let tf = flat_index_with_broadcast(&then_shape, &out_shape, out_idx);
            let ef = flat_index_with_broadcast(&else_shape, &out_shape, out_idx);
            let c = self.require_concrete(cond, "Select")[cf].clone();
            let t = self.require_concrete(then_id, "Select")[tf].clone();
            let e = self.require_concrete(else_id, "Select")[ef].clone();
            out.push(ScalarExpr::Select {
                cond: Box::new(c),
                then: Box::new(t),
                else_: Box::new(e),
            });
        }
        out
    }

    pub(super) fn lower_param(&mut self, sym: &Symbol, ty: &TensorTy) -> Binding {
        let base = sym.as_str().to_string();

        // literal-dim path (or rank-0): fan out into N scalar params.
        let dims = resolve_literal_dims(&ty.shape);
        let indices = iter_row_major(&dims);
        let mut out = Vec::with_capacity(indices.len());
        for idx in indices {
            let name = if idx.is_empty() {
                base.clone()
            } else {
                format!(
                    "{}{}",
                    base,
                    idx.iter().map(|i| format!("_{}", i)).collect::<String>()
                )
            };
            self.params
                .push(LoweredParam::scalar(name.clone(), ty.element));
            out.push(ScalarExpr::Var(name));
        }
        Binding::Concrete(out)
    }
}
