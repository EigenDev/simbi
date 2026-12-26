// =============================================================================
// graph.rs
//
// the tensor IR graph: a DAG of `Node`s, each carrying an `Op` variant
// and a `TensorTy`. nodes reference each other by `NodeId` (a u32
// newtype indexing into the graph's vector).
//
// invariants:
//   - every `NodeId` is in-bounds of `nodes` and `types`.
//   - `types[i]` is the result type of node `i`.
//   - `Const` and `Param` nodes are leaves, carrying their payload inline.
//   - all other op variants carry their input edges via NodeId.
//
// usage:
//   let graph = Graph::new();
// =============================================================================

mod arithmetic;
mod constants;
mod control_flow;
mod elementwise;
mod functions;
mod operations;
mod tensor;
pub use arithmetic::{ElementWiseOp, FoldableArith, ReduceOp, arith_identity_elements};
pub use constants::ConstValue;
pub use operations::Op;

use crate::error::ShapeError;
use crate::{ElementTy, Symbol, TensorTy};
use proc_macro2::Span;
use std::collections::HashMap;

// ----- node id -----

/// opaque index into a `Graph`'s node vector. `u32` is overkill for
/// any realistic kernel but matches the existing scalar IR's choice.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct NodeId(pub u32);

/// indexing dimension: either a compile-time literal (must be in
/// bounds against a Literal axis; against a Generic axis the bound is
/// only checkable at monomorph time) or a const-generic symbol used
/// inside generated loops during scalarization.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum DimIndex {
    Literal(usize),
    Generic(Symbol),
}

// ----- node -----

/// one IR node: its `Op` plus optional source span for diagnostics.
#[derive(Clone, Debug)]
pub struct Node {
    pub op: Op,
    pub span: Option<Span>,
}

// ----- graph -----

/// the tensor IR graph. nodes and types are kept in parallel vectors so
/// `types[i]` is always the result type of `nodes[i]`. shape errors
/// produced during construction accumulate on the side and are drained
/// at the macro boundary.
/// opaque handle into a Graph's `lambdas` table. distinguished
/// from NodeId so the type system catches accidental mixing.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct FnId(pub u32);

/// structural function definition. lives in `Graph.lambdas`,
/// referenced by `Op::Lambda(FnId)`. `body` is a sub-Graph; `output`
/// is the NodeId within that sub-Graph that yields the result.
///
/// every parameter name in `params` matches an `Op::Param(sym)` in
/// `body` — at apply time the parameter NodeId is substituted with
/// the caller's argument NodeId. the FnDef.body is not physically
/// spliced at apply time: scalarize/emit walk it once per FnId
/// and produce one device function; Apply sites emit a call.
#[derive(Clone, Debug)]
pub struct FnDef {
    pub name: Symbol,
    pub params: Vec<(Symbol, TensorTy)>,
    pub body: Graph,
    pub output: NodeId,
}

#[derive(Clone, Debug, Default)]
pub struct Graph {
    nodes: Vec<Node>,
    types: Vec<TensorTy>,
    params: Vec<(Symbol, NodeId)>,
    /// name -> param NodeId, for fast lookup during macro expansion.
    /// duplicates rejected at insertion time.
    param_index: HashMap<Symbol, NodeId>,
    output: Option<NodeId>,
    errors: Vec<ShapeError>,
    /// structural cache for hash-consing. keyed on (Op, output
    /// TensorTy); equal keys map to the same NodeId. populated by
    /// `push` after a successful insert. invariant: two semantically
    /// identical sub-graphs share a single NodeId, so downstream
    /// passes (scalarize, emit) walk shared subterms once.
    ///
    /// the cache covers every op except `Op::Param` — params dedupe
    /// through `param_index`, keyed on the symbol, which is the
    /// externally-visible identity for inputs. duplicate non-param ops
    /// with mismatched span info still collapse; the kept node uses the
    /// first span seen.
    hashcons: HashMap<(Op, TensorTy), NodeId>,
    /// first-class function definitions. addressable by FnId
    /// (the index here). `Op::Lambda(FnId)` makes a NodeId for the
    /// function value; `Op::Apply { lambda, args }` invokes it.
    lambdas: Vec<FnDef>,
    /// `FnDef.name` -> Lambda NodeId for that function. lets
    /// `get_or_register_lambda` return a stable NodeId across calls
    /// so every Apply for the same function references one Lambda.
    /// parallel to `param_index` (which serves the same role for params).
    lambda_index: HashMap<Symbol, NodeId>,
}

impl Graph {
    /// build an empty graph.
    pub fn new() -> Self {
        Self::default()
    }

    /// number of nodes in the graph.
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// is this graph empty?
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// access a node by id. panics if `id` is out of bounds — the
    /// invariant is that every `NodeId` from this graph is in-bounds.
    pub fn node(&self, id: NodeId) -> &Node {
        &self.nodes[id.0 as usize]
    }

    /// access the result type of a node.
    pub fn ty(&self, id: NodeId) -> &TensorTy {
        &self.types[id.0 as usize]
    }

    /// iterate all `(NodeId, Node, TensorTy)` triples.
    pub fn iter(&self) -> impl Iterator<Item = (NodeId, &Node, &TensorTy)> {
        self.nodes
            .iter()
            .zip(self.types.iter())
            .enumerate()
            .map(|(i, (n, t))| (NodeId(i as u32), n, t))
    }

    /// declared params, in insertion order.
    pub fn params(&self) -> &[(Symbol, NodeId)] {
        &self.params
    }

    /// the set of nodes backward-reachable from `roots`, i.e. the live subgraph that
    /// actually feeds them. `Op::inputs` is the single source of truth for topology, so
    /// walking it recursively covers every contributing node and nothing else.
    ///
    /// a graph carries whatever the trace touched, which is a superset of what its
    /// outputs consume: a builder that computes a whole conserved vector and keeps one
    /// component leaves the other components' arithmetic — and the params feeding it —
    /// in the graph. callers that publish a signature use this to keep the signature to
    /// the live set, so a kernel binds only the fields and scalars its writes depend on.
    pub fn reachable_from(&self, roots: &[NodeId]) -> std::collections::HashSet<NodeId> {
        let mut reachable = std::collections::HashSet::new();
        let mut stack: Vec<NodeId> = roots.to_vec();
        while let Some(id) = stack.pop() {
            if !reachable.insert(id) {
                continue;
            }
            for input in self.node(id).op.inputs() {
                stack.push(input);
            }
        }
        reachable
    }

    /// look up a param by its symbol.
    pub fn param(&self, name: &Symbol) -> Option<NodeId> {
        self.param_index.get(name).copied()
    }

    /// set the graph's output node. last call wins.
    pub fn set_output(&mut self, id: NodeId) {
        self.output = Some(id);
    }

    /// the output node, if set.
    pub fn output(&self) -> Option<NodeId> {
        self.output
    }

    // ----- error accumulator -----

    /// has any builder recorded a shape error so far?
    pub fn has_errors(&self) -> bool {
        !self.errors.is_empty()
    }

    /// peek at accumulated errors, leaving them in place.
    pub fn errors(&self) -> &[ShapeError] {
        &self.errors
    }

    /// drain accumulated errors. the typical macro pattern: build the
    /// whole graph, then `take_errors()`; if non-empty, emit them as
    /// `compile_error!`s and abort code generation.
    pub fn take_errors(&mut self) -> Vec<ShapeError> {
        std::mem::take(&mut self.errors)
    }

    /// record a shape error. called by the op builders on a shape-inference
    /// failure; public so test code can exercise the accumulator directly,
    /// sidestepping a real op-failure path.
    pub fn record_error(&mut self, err: ShapeError) {
        self.errors.push(err);
    }

    // ----- builders -----

    /// add a rank-0 constant. type is derived from the value's element.
    /// span is optional; pass None at non-macro construction sites.
    pub fn add_const(&mut self, value: ConstValue, span: Option<Span>) -> NodeId {
        let ty = TensorTy::scalar(value.element());
        self.push(Op::Const(value), ty, span)
    }

    /// add a typed parameter. a symbol registers once per graph;
    /// subsequent attempts return the existing NodeId and leave the
    /// graph as it stands.
    pub fn add_param(&mut self, name: Symbol, ty: TensorTy, span: Option<Span>) -> NodeId {
        if let Some(existing) = self.param_index.get(&name) {
            return *existing;
        }
        let id = self.push(Op::Param(name.clone()), ty, span);
        self.params.push((name.clone(), id));
        self.param_index.insert(name, id);
        id
    }

    /// shorthand: scalar parameter of the given element type.
    pub fn add_scalar_param(&mut self, name: &str, element: ElementTy) -> NodeId {
        let sym = Symbol::intern(name);
        self.add_param(sym, TensorTy::scalar(element), None)
    }

    // ----- cross-graph splice -----

    /// graft the pure sub-DAG rooted at `root` (living in `src`) into `self`, returning the
    /// `NodeId` in `self` that computes the same value. each source node is recreated via the
    /// structural builders, so `self`'s hash-consing + type inference run on the imported
    /// nodes (shared structure dedups against what `self` already holds — CSE across the splice
    /// boundary). a memo keyed on the source `NodeId` keeps shared subterms shared.
    ///
    /// leaf resolution: every `Param(sym)` is handed to `resolve_leaf`. return `Some(dst)` to
    /// bind the leaf to an existing node in `self` (the splice point — e.g., a field read the
    /// destination already built); return `None` to recreate it as a fresh param of the same
    /// type. constants are recreated verbatim.
    ///
    /// this is the pointwise-physics splice (the use case: a carrier-generic `Regime::wave_speeds`
    /// traced at `S = Gv` grafted into a substrate kernel that owns the geometry). it handles the
    /// pointwise op subset; iteration / lambda / opaque-call / implicit-cast
    /// nodes panic loudly — grafting a whole iterative or lambda-bearing kernel is out of scope.
    pub fn import_subgraph(
        &mut self,
        src: &Graph,
        root: NodeId,
        resolve_leaf: impl Fn(&Symbol) -> Option<NodeId>,
    ) -> NodeId {
        let mut memo: HashMap<NodeId, NodeId> = HashMap::new();
        self.import_node(src, root, &resolve_leaf, &mut memo)
    }

    fn import_node(
        &mut self,
        src: &Graph,
        src_id: NodeId,
        resolve_leaf: &impl Fn(&Symbol) -> Option<NodeId>,
        memo: &mut HashMap<NodeId, NodeId>,
    ) -> NodeId {
        if let Some(&dst) = memo.get(&src_id) {
            return dst;
        }
        // clone the op to release the `src` borrow before recursing / mutating `self`.
        let op = src.node(src_id).op.clone();
        // special cases — cross-graph semantics that `dispatch_builder` can't
        // express. everything else goes through the generic recurse-+-remap-+-
        // dispatch path below (same contract as splice).
        let dst = match op {
            // Param: bind via the caller-supplied leaf resolver; fall back to
            // cloning the param into `self` with its source type. resolve_leaf
            // is the import-side analog of splice's `param_subst`.
            Op::Param(sym) => resolve_leaf(&sym).unwrap_or_else(|| {
                let ty = src.ty(src_id).clone();
                self.add_param(sym, ty, None)
            }),
            // an implicit promotion Cast is re-inserted by the destination builders as needed;
            // importing one standalone would mis-type the result. it never appears in float-only
            // pointwise physics — reject loudly to avoid a mis-typed result.
            Op::ElementWise(ElementWiseOp::Cast(_), _) => {
                panic!("import_subgraph: implicit Cast node is not importable")
            }
            // pointwise-physics opset only — lambda / fold / iterate / apply /
            // loadat would either need cross-graph FnDef cloning or are not used
            // inside the grafted regime fragments.
            Op::Lambda(_)
            | Op::Apply { .. }
            | Op::Fold { .. }
            | Op::IterAcc(_)
            | Op::IterateInline { .. } => {
                panic!(
                    "import_subgraph: unsupported op {:?} (pointwise physics only)",
                    op
                )
            }
            // generic path: recurse on every NodeId field (populating `memo`),
            // then re-insert via `Op::dispatch_builder`. one match arm covers
            // every dispatchable variant — same contract as splice.rs.
            mut generic => {
                // first pass: populate `memo` for every child. this resolves
                // all recursive imports before mutating `generic`'s NodeId
                // fields, sidestepping the `&mut self` aliasing a per-variant
                // scatter would otherwise require.
                let mut children: Vec<NodeId> = Vec::new();
                let _: Result<(), std::convert::Infallible> =
                    generic.clone().try_map_inputs(|id| {
                        children.push(id);
                        Ok(id)
                    });
                for child in children {
                    let _ = self.import_node(src, child, resolve_leaf, memo);
                }
                // second pass: remap the cloned op's NodeId fields via `memo`,
                // then hand off to the canonical builder dispatcher.
                let _: Result<(), std::convert::Infallible> =
                    generic.try_map_inputs(|id| Ok(memo[&id]));
                generic.dispatch_builder(self, None)
            }
        };
        memo.insert(src_id, dst);
        dst
    }

    // ----- internal -----

    fn push(&mut self, op: Op, ty: TensorTy, span: Option<Span>) -> NodeId {
        // hash-cons. params bypass — they're externally keyed
        // by symbol and dedup'd in `add_param`. Lambda also
        // bypasses: each `add_lambda` allocates a new FnId; sharing
        // happens at the Apply call sites. Op::Apply still hash-conses.
        // IterAcc: each placeholder is a distinct loop accumulator — sharing two
        // would alias unrelated loops. bypass hash-cons like Param/Lambda.
        // `Op::Scope` bypasses hash-cons too. each
        // `Gv::scope` call site is a distinct lexical region; deduping two
        // scopes with identical body+result vectors would collapse them into
        // one, but they could be called from different outer contexts where
        // identity matters (e.g., two scopes inside an `Op::Fold` body would
        // each iterate, and merging them would conflate iterations).
        let bypass = matches!(
            &op,
            Op::Param(_) | Op::Lambda(_) | Op::IterAcc(_) | Op::Scope { .. } | Op::IfElse { .. }
        );
        if !bypass {
            if let Some(&existing) = self.hashcons.get(&(op.clone(), ty.clone())) {
                return existing;
            }
        }
        let id = NodeId(self.nodes.len() as u32);
        self.nodes.push(Node {
            op: op.clone(),
            span,
        });
        self.types.push(ty.clone());
        debug_assert_eq!(
            self.nodes.len(),
            self.types.len(),
            "nodes and types out of sync"
        );
        if !bypass {
            self.hashcons.insert((op, ty), id);
        }
        id
    }
}

// ----- tests -----

#[cfg(test)]
mod tests;
