// =============================================================================
// operations.rs
//
// describe node operands and graph dependencies.
//
// usage:
//   use crate::graph::Graph;
// =============================================================================

use super::{ConstValue, DimIndex, ElementWiseOp, FnId, Graph, NodeId, ReduceOp};
use crate::{DimExpr, Symbol};
use proc_macro2::Span;

/// the IR op carried by a node.
///
/// Op + dependents implement Hash + Eq so the Graph can
/// structural-hash-cons identical (Op, output-type) pairs into a single
/// NodeId at construction. equal subgraphs collapse to shared NodeIds,
/// so scalarize / emit inherit the sharing as built, which is what makes a
/// post-hoc CSE recovery pass unnecessary.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Op {
    /// rank-0 literal of the given element type.
    Const(ConstValue),
    /// typed input identified by an interned symbol.
    Param(Symbol),
    /// build a rank-(K+1) tensor by stacking N rank-K tensors along a
    /// new outermost axis of length N. all inputs must agree on
    /// element and shape.
    Construct(Vec<NodeId>),
    /// extract a rank-0 element. one DimIndex per axis of the input.
    Index(NodeId, Vec<DimIndex>),
    /// explicit broadcast to a target shape (the input's shape must
    /// broadcast to the target).
    Broadcast(NodeId, Vec<DimExpr>),
    /// element-wise op with broadcast-aware shape inference. arity is
    /// 1 or 2 depending on the op tag.
    ElementWise(ElementWiseOp, Vec<NodeId>),
    /// transcendental op (sin/cos/exp/etc.). arity 1 or 2 depending on
    /// the op tag.
    /// non-sum reduction over named axes.
    Reduce(ReduceOp, Vec<u32>, NodeId),
    /// element-wise if/else. cond must be Bool; then/else share element
    /// and broadcast to a common shape with cond.
    Select(NodeId, NodeId, NodeId),
    /// arbitrary-coord field load. the symbol names a field-input key
    /// (matching a Param key registered for the same field via
    /// add_param / intern_read_param) so the dispatch side resolves a
    /// buffer index for it. components is a rank-(ndim) coordinate of
    /// rank-0 scalar NodeIds. emitted as `buf<idx>[flat_index(components)]`
    /// on GPU; rewritten away at the emit_kernel layer.
    ///
    /// the kernel-coord field-read pattern (Param + emit_kernel prelude)
    /// is the right primitive when the read coordinate is the kernel
    /// iteration; LoadAt covers the second case (gather at a runtime
    /// source coord, e.g., ghost-fill remap).
    LoadAt(Symbol, Vec<NodeId>),
    /// a first-class function value. references a `FnDef`
    /// stored in the graph's `lambdas` table by FnId. the lambda's
    /// signature lives in FnDef.params; the body is a sub-Graph with
    /// `FnDef.output` as its result NodeId. Lambda nodes carry a
    /// placeholder tensor type (rank-0 F64) — they are callable handles,
    /// consumed by `Op::Apply`.
    Lambda(FnId),
    /// apply a Lambda value to arguments. `lambda` must be a
    /// NodeId pointing at an `Op::Lambda` in the same graph. `args`
    /// match the lambda's FnDef.params in count and type. result type
    /// equals the type of the lambda's body output.
    Apply { lambda: NodeId, args: Vec<NodeId> },
    /// bounded fold. canonical catamorphism over the natural
    /// number `count`. `lambda` must be `Op::Lambda` with FnDef of
    /// shape `(Acc, Idx) -> Acc`. semantics:
    ///
    ///   let mut acc = init;
    ///   for i in 0..count {
    ///       acc = lambda(acc, i);
    ///   }
    ///   acc
    ///
    /// the accumulator type `Acc` can be any TensorTy (rank-0 for
    /// simple sums, rank-1 for tuples like `(lo, hi)` in bisection
    /// solvers). `init.ty == Acc == lambda.params[0].ty == lambda
    /// output.ty`. `count` is rank-0 integer (literal or runtime
    /// param); `lambda.params[1]` is rank-0 integer.
    ///
    /// all iteration is statically bounded by `count`,
    /// preserving the DAG's termination-by-construction property.
    /// dynamic-termination patterns (Newton with adaptive step
    /// rejection, etc.) live at the host level outside the IR.
    Fold {
        lambda: NodeId,
        init: NodeId,
        count: NodeId,
    },
    /// component `idx` of the current accumulator vector inside an `IterateInline`
    /// loop body — a rank-0 placeholder leaf the scalarizer resolves to the loop's
    /// `idx`-th mutable accumulator local. scalar loops use a 1-component vector
    /// (`IterAcc(0)`). its meaning is scoped to the `steps` sub-DAGs of the
    /// `IterateInline` that owns it.
    IterAcc(u32),
    /// an inline bounded iteration — the loop counterpart of `iterate`'s unroll.
    /// emits the body once as a real `for` over an `N`-component
    /// accumulator vector (N = `accs.len()`; scalar Newton is N=1, a bracketed
    /// false-position root-find — KKC RMHD c2p — is N>1):
    ///
    ///   let mut acc_0 = init_0; ... let mut acc_{N-1} = init_{N-1};
    ///   for i in 0..count {
    ///       // all `steps[j]` computed from the old acc_* (simultaneous / Jacobi)
    ///       acc_0 = `steps[0]`; ...; acc_{N-1} = `steps[N-1]`;
    ///   }
    ///   acc_{result}
    ///
    /// each `steps[j]` lives in the main graph, referencing the `accs` `IterAcc(_)`
    /// placeholders plus loop-invariant nodes directly. the scalarizer lowers the
    /// union acc-dependent cone inside the `for` (invariants stay outside), emits
    /// the `N` assigns after the whole cone (so the update is simultaneous), and
    /// the node's value is `accs[result]` post-loop. `count` is a literal bound.
    IterateInline {
        accs: Vec<NodeId>,
        inits: Vec<NodeId>,
        steps: Vec<NodeId>,
        count: usize,
        result: u32,
        /// optional early-break predicate (rank-0 Bool). when `Some`, the
        /// scalarizer emits `if break_when { break; }` at the end of the loop
        /// body — after the step assigns — so the loop stops at the iteration
        /// where the freeze predicate from `iterate` / `iterate_vec` first fires.
        /// the steps' `select(conv, old, new)` already nulls the writes; the
        /// break is what drops the body's arithmetic for the remaining iterations.
        ///
        /// for the RMHD c2p (max_iter = 100, typical convergence ~8 iters),
        /// this turns ~92 dead bodies/cell into a real break — measurable.
        break_when: Option<NodeId>,
    },
    /// a bounded-pressure phase scope. `body`
    /// lists the NodeIds created inside a `Gv::scope` closure (in insertion
    /// order); they are temporaries that the lowered emit will surround
    /// with `{ ... }` braces so the codegen sees their lifetimes end at
    /// the closing brace. `result` is the value the scope returns to the
    /// enclosing context.
    ///
    /// invariants:
    /// - `body` holds at least one node (`Gv::scope` over a closure that
    ///   creates no new nodes returns the result inline, so the trace emits
    ///   a scope exactly when the closure produced nodes).
    /// - `result` is either a member of `body` or a NodeId from the
    ///   enclosing graph (in which case the scope is a "renaming" — the
    ///   body produces temps, the result is one of them or an external).
    /// - scalarize handles `Op::Scope` by emitting a `ScalarStmt::Scope`
    ///   wrapping the body's NodeIds in a brace block, with `result`
    ///   lowered as the block's tail expression.
    /// - `Op::Scope` bypasses hash-cons (see `push()`): each scope is a
    ///   distinct lexical region, even when two scopes share the
    ///   same body+result shape.
    Scope { body: Vec<NodeId>, result: NodeId },
    /// the dual of `IterateInline`: a real data-dependent branch. `cond` is a
    /// rank-0 Bool (Mask). exactly one arm executes at runtime — `then_results`
    /// when `cond` is true, `else_results` otherwise. each `*_body` lists the
    /// NodeIds created inside that arm's `S::cond` closure (insertion order);
    /// they are lowered inside the arm's brace so the codegen evaluates them
    /// on the taken path alone. this is what lets carrier-generic physics get
    /// the early-out cost (skip the whole quartic on a fast path),
    /// sparing the compute-all-paths cost of `Op::Select`.
    ///
    /// `*_results` are vectors so the vector form (`cond_vec`, the dual of
    /// `iterate_vec`) lands as a thin addition; scalar `S::cond` uses length-1
    /// vectors. the node's value is `then_results[0]` / `else_results[0]`
    /// (component-`result` for the vec form), typed from `then_results[0]`.
    ///
    /// invariants (mirror `Op::Scope`):
    /// - shared upstream values (the `cond`, any pre-branch subexpression) are
    ///   created before the closures, so they sit outside both bodies and are
    ///   computed unconditionally — exactly the cheap shared prefix.
    /// - cross-arm / leaks-outside hash-cons sharing is resolved by the
    ///   scalarizer's eviction pass (a shared NodeId is hoisted to the outer
    ///   level and computed once), identical to the `Op::Scope` body rule.
    /// - bypasses hash-cons (see `push()`): each branch is a distinct lexical
    ///   region.
    IfElse {
        cond: NodeId,
        then_body: Vec<NodeId>,
        then_results: Vec<NodeId>,
        else_body: Vec<NodeId>,
        else_results: Vec<NodeId>,
    },
    /// extract component `index` of a multi-output node (the one such node: an `Op::IfElse`
    /// with N results, from `S::cond_vec`). the scalarizer binds the multi-
    /// output node to an N-component `Concrete` binding and `Proj` selects one
    /// component — the lightweight projection that lets `cond_vec` return N
    /// distinct scalar values from a single shared branch (the arm computation
    /// is traced once; each output is one `Proj`). rank-0 scalar.
    Proj { source: NodeId, index: u32 },
}

// =============================================================================
// the single source of truth for Op's NodeId-field topology.
//
// every pass that walks operand edges (splice's remap, scalarize's cone /
// in-degree / `inputs()`, const-folder / SSA-rewrite passes) needs the same
// answer: "for a given variant, which fields are NodeIds?". that answer lives in
// exactly one place — `Op::try_map_inputs`, a fallible, in-place per-variant
// traversal of every NodeId field. the read-only `inputs()` view is derived
// from it (a noop map that collects the visited ids). adding a NodeId field to
// a variant is one match-arm edit; splitting the answer across passes risks a
// silent miscompile-class bug the moment the copies drift.
// =============================================================================
impl Op {
    /// visit every NodeId field of this op, applying `f` to each in declared
    /// order. errors short-circuit. one arm per variant — adding a variant or a
    /// NodeId field is an edit to this method alone.
    pub fn try_map_inputs<E>(
        &mut self,
        mut f: impl FnMut(NodeId) -> Result<NodeId, E>,
    ) -> Result<(), E> {
        match self {
            // leaves: payload held inline, so the visit is a no-op.
            Op::Const(_) | Op::Param(_) | Op::Lambda(_) | Op::IterAcc(_) => Ok(()),

            // single NodeId field.
            Op::Index(t, _) | Op::Broadcast(t, _) | Op::Reduce(_, _, t) => {
                *t = f(*t)?;
                Ok(())
            }

            // Vec<NodeId> field.
            Op::ElementWise(_, ins)
            | Op::Construct(ins)
            | Op::LoadAt(_, ins)
            | Op::Apply { args: ins, .. } => {
                for n in ins.iter_mut() {
                    *n = f(*n)?;
                }
                Ok(())
            }

            // three NodeId fields.
            Op::Select(c, t, e) => {
                *c = f(*c)?;
                *t = f(*t)?;
                *e = f(*e)?;
                Ok(())
            }
            Op::Fold {
                lambda,
                init,
                count,
            } => {
                *lambda = f(*lambda)?;
                *init = f(*init)?;
                *count = f(*count)?;
                Ok(())
            }

            // multiple Vec<NodeId> fields + optional NodeId.
            Op::IterateInline {
                accs,
                inits,
                steps,
                break_when,
                ..
            } => {
                for n in accs.iter_mut() {
                    *n = f(*n)?;
                }
                for n in inits.iter_mut() {
                    *n = f(*n)?;
                }
                for n in steps.iter_mut() {
                    *n = f(*n)?;
                }
                if let Some(bw) = break_when {
                    *bw = f(*bw)?;
                }
                Ok(())
            }

            // `body` is a Vec<NodeId> of scope-local
            // temps, `result` is the value the scope returns. both get remapped.
            Op::Scope { body, result } => {
                for n in body.iter_mut() {
                    *n = f(*n)?;
                }
                *result = f(*result)?;
                Ok(())
            }

            // the IfElse dual: cond + both arm bodies + both result vecs are
            // all NodeId edges. listing the bodies alongside the results keeps
            // arm-internal nodes reachable for dce — same rule as Op::Scope.
            Op::IfElse {
                cond,
                then_body,
                then_results,
                else_body,
                else_results,
            } => {
                *cond = f(*cond)?;
                for n in then_body.iter_mut() {
                    *n = f(*n)?;
                }
                for n in then_results.iter_mut() {
                    *n = f(*n)?;
                }
                for n in else_body.iter_mut() {
                    *n = f(*n)?;
                }
                for n in else_results.iter_mut() {
                    *n = f(*n)?;
                }
                Ok(())
            }

            // single NodeId field (the multi-output source).
            Op::Proj { source, .. } => {
                *source = f(*source)?;
                Ok(())
            }
        }
    }

    /// read-only view: every NodeId this op references as input, in declared
    /// order. derived from `try_map_inputs`, so the enum shape has exactly one
    /// list to stay in sync with.
    pub fn inputs(&self) -> Vec<NodeId> {
        let mut out = Vec::new();
        let mut clone = self.clone();
        // infallible visit: the closure returns `Ok` for every id.
        let _: Result<(), std::convert::Infallible> = clone.try_map_inputs(|id| {
            out.push(id);
            Ok(id)
        });
        out
    }

    /// re-insert this op (already remapped to live in `target`'s NodeId space)
    /// by calling the matching public builder on `target`. one arm per variant,
    /// dispatched in a single call (alongside `try_map_inputs` and `inputs`).
    ///
    /// caller contract: every NodeId field of `self` is already a valid
    /// id in `target` (i.e., `try_map_inputs` has been run against the splice
    /// remap). builders re-run shape inference / hash-consing on `target`.
    ///
    /// `Param` and `Lambda` carry cross-graph context, so the caller resolves them:
    ///   - `Param` needs a cross-graph symbol -> NodeId substitution table
    ///     (splice's `param_subst`, import_subgraph's `resolve_leaf`), which
    ///     lives with the caller rather than the "remap" closure.
    ///   - `Lambda(FnId)` references a `FnDef` in the source graph's `lambdas`
    ///     table; lifting it into `target` requires cloning the FnDef (and
    ///     recursively its body sub-graph), which the caller owns.
    /// both variants panic via `unreachable!`, so call sites resolve them
    /// before delegating to `dispatch_builder`.
    pub fn dispatch_builder(self, target: &mut Graph, span: Option<Span>) -> NodeId {
        match self {
            Op::Const(v) => target.add_const(v, span),
            Op::Construct(elems) => target.construct(elems, span),
            Op::Index(input, dims) => target.index(input, dims, span),
            Op::Broadcast(input, shape) => target.broadcast(input, shape, span),
            Op::ElementWise(op, inputs) => target.element_wise(op, inputs, span),
            Op::Reduce(op, axes, input) => target.reduce(op, axes, input, span),
            Op::Select(c, t, e) => target.select(c, t, e, span),
            Op::LoadAt(sym, components) => target.load_at(sym, components, span),
            Op::Apply { lambda, args } => target.apply(lambda, args, span),
            Op::Fold {
                lambda,
                init,
                count,
            } => target.fold(lambda, init, count, span),
            Op::IterAcc(idx) => target.iter_acc(idx, span),
            Op::IterateInline {
                accs,
                inits,
                steps,
                count,
                result,
                break_when,
            } => target.iterate_inline(accs, inits, steps, count, result, break_when, span),
            // Op::Scope rebuilt by direct push
            // through the `scope_op` builder (which derives ty from result
            // and bypasses hash-cons).
            Op::Scope { body, result } => target.scope_op(body, result, span),
            // the IfElse dual rebuilt through `if_else` (derives ty from
            // then_results[0], bypasses hash-cons like scope_op).
            Op::IfElse {
                cond,
                then_body,
                then_results,
                else_body,
                else_results,
            } => target.if_else(cond, then_body, then_results, else_body, else_results, span),
            Op::Proj { source, index } => target.proj(source, index, span),
            // Param / Lambda carry cross-graph context — Param needs a
            // param_subst lookup, Lambda needs FnDef cloning. callers resolve
            // these ahead of dispatch_builder.
            Op::Param(_) | Op::Lambda(_) => unreachable!(
                "dispatch_builder: Param/Lambda require cross-graph context \
                 (param_subst / FnDef clone); call sites must handle them \
                 before delegating",
            ),
        }
    }
}
