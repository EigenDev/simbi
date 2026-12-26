// =============================================================================
// control_flow.rs
//
// lower graph branches, scopes, and loops to scalar control flow.
//
// usage:
//   use crate::passes::scalarize::scalarize;
// =============================================================================

use super::{Binding, ScalarExpr, ScalarStmt, Scalarizer};
use crate::graph::{ConstValue, Graph, NodeId, Op};
use crate::{DimExpr, ElementTy, TensorTy};
use std::collections::HashMap;

impl Scalarizer {
    /// lower an Op::Fold into a `LetMut + For + Assign` sequence.
    /// returns a single-element binding holding `Var(acc_name)` so
    /// downstream consumers see the post-loop accumulator value.
    pub(super) fn lower_fold(
        &mut self,
        lambda: NodeId,
        init: NodeId,
        count: NodeId,
        out_ty: &TensorTy,
        graph: &Graph,
    ) -> Vec<ScalarExpr> {
        assert_eq!(
            out_ty.rank, 0,
            "lower_fold: rank-0 accumulator only (got rank {})",
            out_ty.rank
        );
        let acc_name = self.fresh("fold_acc");
        let iter_name = self.fresh("fold_i");
        let acc_elem = out_ty.element;

        let init_expr = self.require_concrete(init, "Fold init")[0].clone();
        let count_expr = self.require_concrete(count, "Fold count")[0].clone();

        // resolve the body lambda's FnDef.name for the FreeCall.
        let fn_name = graph.fn_def(lambda).name.as_str().to_string();
        let acc_var = ScalarExpr::Var(acc_name.clone());
        let idx_var = ScalarExpr::Var(iter_name.clone());
        let step_expr = ScalarExpr::FreeCall {
            name: fn_name,
            args: vec![acc_var.clone(), idx_var],
        };

        // top-level: LetMut + For containing one Assign.
        self.body.push(ScalarStmt::LetMut {
            name: acc_name.clone(),
            element: acc_elem,
            init: init_expr,
        });
        let loop_bound = match count_expr {
            ScalarExpr::Const(ConstValue::I32(n)) => DimExpr::Literal(n as usize),
            ScalarExpr::Const(ConstValue::U32(n)) => DimExpr::Literal(n as usize),
            // for non-literal counts the existing ScalarStmt::For's
            // DimExpr can't carry a runtime expression — that's an
            // emit-layer extension. literal counts required.
            other => panic!(
                "lower_fold: count must be a literal integer Const; got {:?}",
                other
            ),
        };
        self.body.push(ScalarStmt::For {
            iter: iter_name,
            bound: loop_bound,
            body: vec![ScalarStmt::Assign {
                name: acc_name.clone(),
                value: step_expr,
            }],
        });
        vec![acc_var]
    }

    /// lower an `Op::IterateInline` over an N-component accumulator
    /// vector to `LetMut acc_j = inits[j]; For i { <union cone> acc_j = steps[j] }`.
    /// the `cone` is the acc-dependent slice of all `steps` (id/topo order); its
    /// loop-invariant inputs are already lowered before the loop. the N assigns
    /// come after the whole cone, so the update is simultaneous (Jacobi): every
    /// `steps[j]` reads the old `acc_*`. binds the node to `Var(acc_result)`.
    /// lower an `Op::Scope` node into a
    /// `ScalarStmt::Scope` brace-block. body NodeIds are lowered in order into
    /// a fresh sub-body that becomes the scope's inner statements; `result`'s
    /// expression becomes the scope's trailing tail value.
    ///
    /// the technique mirrors `lower_iterate_inline`: mark current
    /// `self.body.len()`, lower body NodeIds (their Lets get pushed onto
    /// `self.body`), then `split_off(mark)` captures just those Lets as the
    /// inner body. the result NodeId's binding is already populated at that
    /// point — `require_concrete` reads it cleanly.
    ///
    /// the scope's NodeId itself binds to `ScalarExpr::Var("__scope_<n>")` in
    /// the outer body, so downstream consumers reference the scope's
    /// observable value through that name.
    pub(super) fn lower_scope(
        &mut self,
        scope_id: NodeId,
        body: &[NodeId],
        result: NodeId,
        result_ty: &TensorTy,
        scope_owner: &HashMap<NodeId, NodeId>,
        in_degrees: &HashMap<NodeId, u32>,
        graph: &Graph,
    ) {
        // capture the position where the scope's inner Lets will begin.
        let mark = self.body.len();
        // lower body NodeIds in order. for each:
        //   - if it belongs to a deeper scope (scope_owner maps it to !=
        //     scope_id), skip — it is lowered on recursion into that
        //     nested scope.
        //   - if it is a nested `Op::Scope`, dispatch to `lower_scope`
        //     recursively so its body lands inside its brace block.
        //   - otherwise, lower normally and the resulting Let lands in the
        //     inner body (it'll be captured by `split_off` below).
        for &bid in body {
            // skip NodeIds owned by a deeper scope. they were added to the
            // body list because they were created during the closure's
            // execution, but they're actually scope-local to a nested
            // `Op::Scope` and will be lowered there.
            if scope_owner.get(&bid) != Some(&scope_id) {
                continue;
            }
            let bnode = graph.node(bid);
            let bty = graph.ty(bid).clone();
            // dispatch nested Op::Scope before lower_node — lower_node
            // panics on Op::Scope (the unreachable arm; scopes go through
            // this specialized path).
            if let Op::Scope {
                body: inner_body,
                result: inner_result,
            } = &bnode.op
            {
                self.lower_scope(
                    bid,
                    inner_body,
                    *inner_result,
                    &bty,
                    scope_owner,
                    in_degrees,
                    graph,
                );
                continue;
            }
            let bop = bnode.op.clone();
            self.lower_node(bid, &bop, &bty, graph);
            self.maybe_hoist_to_let(bid, in_degrees, &bty);
        }
        // resolve the result's expression now — bindings are populated and
        // this expression is evaluated as the scope'S tail value
        // (i.e., inside the brace block, after all the inner Lets, before the
        // closing brace).
        let result_expr = self.require_concrete(result, "Op::Scope result")[0].clone();
        // peel off the inner body's Lets — these are the scope-local temps.
        let scope_body = self.body.split_off(mark);
        // mint a fresh outer name for the scope's observable value.
        let scope_name = self.fresh("__scope");
        // emit the ScalarStmt::Scope into the outer body.
        self.body.push(ScalarStmt::Scope {
            name: scope_name.clone(),
            element: result_ty.element,
            body: scope_body,
            result: result_expr,
        });
        // bind the Op::Scope NodeId to the outer scope-name var, so any
        // downstream consumer that references the scope sees `Var(scope_name)`.
        self.bindings.insert(
            scope_id,
            Binding::Concrete(vec![ScalarExpr::Var(scope_name)]),
        );
    }

    /// lower an `Op::IfElse` (the dual of `lower_iterate_inline`): N outer-
    /// declared result slots plus two arm sub-bodies, each ending with one
    /// `Assign { outs[j], <arm result j> }` per slot. only the taken arm runs at
    /// render time. N=1 is scalar `S::cond`; N>1 is `S::cond_vec` (the IfElse
    /// node binds to an N-component `Concrete`, consumed via `Op::Proj`). the
    /// `cond` is computed outside the branch, so it is already lowered.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_if_else(
        &mut self,
        ifelse_id: NodeId,
        cond: NodeId,
        then_body: &[NodeId],
        then_results: &[NodeId],
        else_body: &[NodeId],
        else_results: &[NodeId],
        graph: &Graph,
        branch_owner: &HashMap<NodeId, (NodeId, bool)>,
        in_degrees: &HashMap<NodeId, u32>,
    ) {
        let cond_expr = self.require_concrete(cond, "Op::IfElse cond")[0].clone();
        // one declared slot per output component, typed from each result node.
        let outs: Vec<(String, ElementTy)> = then_results
            .iter()
            .map(|&r| (self.fresh("__br"), graph.ty(r).element))
            .collect();
        let names: Vec<String> = outs.iter().map(|(n, _)| n.clone()).collect();
        let then_stmts = self.lower_branch_arm(
            ifelse_id,
            true,
            then_body,
            then_results,
            &names,
            branch_owner,
            in_degrees,
            graph,
        );
        let else_stmts = self.lower_branch_arm(
            ifelse_id,
            false,
            else_body,
            else_results,
            &names,
            branch_owner,
            in_degrees,
            graph,
        );
        self.body.push(ScalarStmt::IfElse {
            outs: outs,
            cond: cond_expr,
            then_body: then_stmts,
            else_body: else_stmts,
        });
        // the IfElse node binds to its N components; scalar consumers take [0],
        // `Op::Proj` selects component j.
        self.bindings.insert(
            ifelse_id,
            Binding::Concrete(names.into_iter().map(ScalarExpr::Var).collect()),
        );
    }

    /// lower one arm of an `Op::IfElse`. mirrors the cone body of
    /// `lower_iterate_inline` / `lower_scope`: mark the body length, lower the
    /// nodes this arm owns (skipping nodes evicted to the outer level or claimed
    /// by a nested region — those are lowered elsewhere), `split_off` the arm's
    /// Lets, and append one trailing `names[j] = <result j>` assign per output.
    #[allow(clippy::too_many_arguments)]
    fn lower_branch_arm(
        &mut self,
        ifelse_id: NodeId,
        is_then: bool,
        body: &[NodeId],
        results: &[NodeId],
        names: &[String],
        branch_owner: &HashMap<NodeId, (NodeId, bool)>,
        in_degrees: &HashMap<NodeId, u32>,
        graph: &Graph,
    ) -> Vec<ScalarStmt> {
        let mark = self.body.len();
        for &bid in body {
            // lower only the nodes this arm owns — evicted (outer-shared) nodes
            // and nodes claimed by a nested region are lowered in their own
            // place; their bindings are visible here as `Var(...)`.
            if branch_owner.get(&bid) != Some(&(ifelse_id, is_then)) {
                continue;
            }
            let bnode = graph.node(bid);
            let bty = graph.ty(bid).clone();
            // dispatch a nested IfElse recursively (lower_node panics on it).
            if let Op::IfElse {
                cond,
                then_body,
                then_results,
                else_body,
                else_results,
            } = &bnode.op
            {
                self.lower_if_else(
                    bid,
                    *cond,
                    then_body,
                    then_results,
                    else_body,
                    else_results,
                    graph,
                    branch_owner,
                    in_degrees,
                );
                continue;
            }
            let bop = bnode.op.clone();
            self.lower_node(bid, &bop, &bty, graph);
            self.maybe_hoist_to_let(bid, in_degrees, &bty);
        }
        // capture result exprs before split_off (bindings still resolve here).
        let result_exprs: Vec<ScalarExpr> = results
            .iter()
            .map(|&r| self.require_concrete(r, "Op::IfElse arm result")[0].clone())
            .collect();
        let mut arm = self.body.split_off(mark);
        for (name, value) in names.iter().zip(result_exprs) {
            arm.push(ScalarStmt::Assign {
                name: name.clone(),
                value,
            });
        }
        arm
    }

    pub(super) fn lower_iterate_inline(
        &mut self,
        iter_id: NodeId,
        inits: &[NodeId],
        steps: &[NodeId],
        count: usize,
        result: usize,
        break_when: Option<NodeId>,
        cone: &[NodeId],
        in_degrees: &HashMap<NodeId, u32>,
        graph: &Graph,
    ) {
        let iter_name = self.fresh("iter_i");
        // the mutable accumulator locals (one per component), before the loop.
        let acc_names: Vec<String> = (0..inits.len()).map(|_| self.fresh("iter_acc")).collect();
        for (j, &init) in inits.iter().enumerate() {
            let init_expr = self.require_concrete(init, "IterateInline init")[0].clone();
            self.body.push(ScalarStmt::LetMut {
                name: acc_names[j].clone(),
                element: ElementTy::F64,
                init: init_expr,
            });
        }
        // lower the union cone inside the loop (split_off captures its lets);
        // `IterAcc(j)` resolves to `acc_names[j]` via `self.iter_acc`.
        self.iter_acc = Some(acc_names.clone());
        let mark = self.body.len();
        for &cid in cone {
            let cop = graph.node(cid).op.clone();
            let cty = graph.ty(cid).clone();
            self.lower_node(cid, &cop, &cty, graph);
            self.maybe_hoist_to_let(cid, in_degrees, &cty);
        }
        // capture all step expressions while IterAcc still resolves.
        let step_exprs: Vec<ScalarExpr> = steps
            .iter()
            .map(|&s| self.require_concrete(s, "IterateInline step")[0].clone())
            .collect();
        // resolve the break predicate, if any. it's part of the cone (above) so
        // its `Let`s are already in `loop_body`; its binding is read here.
        let break_expr: Option<ScalarExpr> =
            break_when.map(|bw| self.require_concrete(bw, "IterateInline break_when")[0].clone());
        self.iter_acc = None;
        let n = step_exprs.len();
        // temp names for the simultaneous (Jacobi) update (N>1 only).
        let tmp_names: Vec<String> = if n > 1 {
            (0..n).map(|_| self.fresh("iter_next")).collect()
        } else {
            Vec::new()
        };
        let mut loop_body = self.body.split_off(mark);
        if n == 1 {
            // scalar: one accumulator, no aliasing — assign directly.
            loop_body.push(ScalarStmt::Assign {
                name: acc_names[0].clone(),
                value: step_exprs.into_iter().next().unwrap(),
            });
        } else {
            // vector: capture every step into a temp (reading the old accumulators)
            // before any assign — the update must be simultaneous (Jacobi). a
            // direct `acc_j = step_j` sequence would let a later assign read an
            // already-updated sibling accumulator (Gauss-Seidel), corrupting it.
            for (j, value) in step_exprs.into_iter().enumerate() {
                loop_body.push(ScalarStmt::Let {
                    name: tmp_names[j].clone(),
                    element: ElementTy::F64,
                    value,
                });
            }
            for j in 0..acc_names.len() {
                loop_body.push(ScalarStmt::Assign {
                    name: acc_names[j].clone(),
                    value: ScalarExpr::Var(tmp_names[j].clone()),
                });
            }
        }
        // early-out: if the break predicate is satisfied after the assigns, exit
        // the loop. the assigns already wrote the converged values (the freeze
        // pattern means step_j = select(conv, old_j, new_j) is a no-op once conv
        // fires, so the accs hold the converged answer). subsequent iterations
        // would re-compute the same body and freeze the writes again — exactly
        // the dead work this break eliminates.
        if let Some(be) = break_expr {
            loop_body.push(ScalarStmt::If {
                cond: be,
                then_body: vec![ScalarStmt::Break],
            });
        }
        self.body.push(ScalarStmt::For {
            iter: iter_name,
            bound: DimExpr::Literal(count),
            body: loop_body,
        });
        self.bindings.insert(
            iter_id,
            Binding::Concrete(vec![ScalarExpr::Var(acc_names[result].clone())]),
        );
    }
}
