// =============================================================================
// kernel.rs
//
// determine the live subgraph and lower all kernel outputs together.
//
// usage:
//   use crate::passes::scalarize::scalarize;
// =============================================================================

use super::{Binding, LoweredParam, ScalarExpr, ScalarStmt, Scalarizer};
use crate::graph::{Graph, NodeId, Op};
use std::collections::{HashMap, HashSet};

/// kernel-mode scalarization: walk the graph once and extract one
/// scalar result per element of `outputs`, sharing the let-binding
/// body across all outputs. used by the kernel emitter to
/// emit a single __global__ that performs multiple buffer writes.
///
/// every output node must be rank-0 (writes to a buffer are scalar);
/// multi-component outputs panic with a clear message.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct KernelScalarized {
    pub params: Vec<LoweredParam>,
    pub body: Vec<ScalarStmt>,
    pub outputs: Vec<ScalarExpr>,
}

pub fn scalarize_kernel(graph: &Graph, outputs: &[NodeId]) -> KernelScalarized {
    let mut sc = Scalarizer::new();
    let in_degrees = Scalarizer::compute_in_degrees(graph);
    // dce: walk backward from `outputs`, collect transitively-reachable nodes.
    // any node not reachable from an output is dead — its arithmetic contributes
    // to no buffer write. without this filter, the iso flux (which traces the
    // Newtonian regime then drops the `flux.nrg` write) still lowers the entire
    // energy U/F sub-DAG into the body as orphan `__cse_*` let-bindings; nvcc
    // DCEs the sass but pays the parse + register-pressure cost. closing the
    // dead path here removes them from the emitted CUDA source up front.
    //
    // IterateInline cone nodes (lowered inside the loop body)
    // are reached via the IterateInline node's `steps` field through `Op::inputs`
    // — so a reachable IterateInline pulls its cone in automatically.
    let reachable = reachable_from_outputs(graph, outputs);
    // an IterateInline emits its body once as a `for`. its `step`
    // sub-DAG's acc-dependent cone must be lowered inside the loop
    // — collect those nodes to skip, and the cone per iterate node.
    //
    // Op::Scope body NodeIds are similarly partitioned —
    // they belong to the Scope's lexical region and are lowered inside a
    // `ScalarStmt::Scope` brace block.
    //
    // for nested scopes (an Op::Scope inside another Op::Scope's body), a
    // single NodeId may appear in multiple scopes' body lists. `scope_owner`
    // maps each scoped NodeId to its innermost owner — built by walking the
    // graph in NodeId order (inner scopes have smaller NodeIds than the
    // outer scopes containing them, so first-claim wins is correct).
    let mut skip: HashSet<NodeId> = HashSet::new();
    let mut iter_cones: HashMap<NodeId, Vec<NodeId>> = HashMap::new();
    let mut scope_owner: HashMap<NodeId, NodeId> = HashMap::new();
    // a NodeId can appear in a scope's
    // body list yet also be referenced from outside the scope, because the
    // graph is hash-consed — a closure may compute `bn * bn` (pushed inside
    // the scope) and later outer code may produce a structurally-identical
    // `bn * bn` that hash-conses to the same NodeId. lowering it inside the
    // scope's brace breaks the outer reference. so scope-body
    // bookkeeping is collected first; a second pass evicts shared NodeIds from
    // scope_owner so the main pass lowers them at the outer level.
    let mut scope_body: HashMap<NodeId, HashSet<NodeId>> = HashMap::new();
    let mut scope_result: HashMap<NodeId, NodeId> = HashMap::new();
    // `Op::IfElse` (the dual of IterateInline): each arm body is a lexical
    // region lowered inside its `if`/`else` brace — same partition as Scope but
    // two regions per node. `branch_owner` maps each arm-owned NodeId to its
    // (ifelse_id, is_then_arm); innermost-wins via NodeId order (a nested
    // IfElse node has a smaller id than the arm containing it, so its arm nodes
    // are claimed first). `branch_body` records each arm's set for eviction.
    let mut branch_owner: HashMap<NodeId, (NodeId, bool)> = HashMap::new();
    for (id, node, _) in graph.iter() {
        if !reachable.contains(&id) {
            continue;
        }
        if let Op::IterateInline {
            accs,
            steps,
            break_when,
            ..
        } = &node.op
        {
            let cone = iterate_cone(graph, accs, steps, *break_when);
            for &c in &cone {
                skip.insert(c);
            }
            iter_cones.insert(id, cone);
        }
        if let Op::Scope { body, result } = &node.op {
            let body_set: HashSet<NodeId> = body.iter().copied().collect();
            scope_body.insert(id, body_set);
            scope_result.insert(id, *result);
            for &b in body {
                // first-seen wins -> innermost scope claims the NodeId.
                scope_owner.entry(b).or_insert(id);
            }
        }
        if let Op::IfElse {
            then_body,
            else_body,
            ..
        } = &node.op
        {
            for &b in then_body {
                branch_owner.entry(b).or_insert((id, true));
            }
            for &b in else_body {
                branch_owner.entry(b).or_insert((id, false));
            }
        }
    }
    // build the reverse `users` map for shared-claim eviction below. only
    // reachable nodes contribute; an unreachable user couldn't share anything.
    let mut users: HashMap<NodeId, Vec<NodeId>> = HashMap::new();
    for (id, node, _) in graph.iter() {
        if !reachable.contains(&id) {
            continue;
        }
        for input in node.op.inputs() {
            users.entry(input).or_default().push(id);
        }
    }
    // each kernel output is a virtual user — a sentinel NodeId past the
    // graph's range. ensures eviction catches "scope body node is also a
    // top-level kernel output" — otherwise the output's binding would be
    // a Var(...) only visible inside the scope's brace.
    let output_sentinel = NodeId(u32::MAX);
    for out in outputs {
        users.entry(*out).or_default().push(output_sentinel);
    }
    // evict scope_owner claims for NodeIds with users outside the claimed
    // scope's body. the scope's `result` NodeId is exempt — it's allowed
    // to be referenced by the Op::Scope node (which is in the outer body)
    // because that reference resolves to the scope's named output.
    //
    // a nested Op::Scope NodeId is also exempt: it's a structural child of
    // the outer scope (lowered via the recursive `lower_scope` dispatch),
    // and any "outside" use of its value lives in the outer scope's body —
    // which the recursive dispatch handles correctly. evicting nested
    // Op::Scope nodes would dump their body into the outer level, defeating
    // the bounded-pressure point.
    let mut evict: Vec<NodeId> = Vec::new();
    for (&x, &owner_scope) in scope_owner.iter() {
        if matches!(graph.node(x).op, Op::Scope { .. }) {
            continue; // nested scope: structural, handled via recursive dispatch.
        }
        let body_set = match scope_body.get(&owner_scope) {
            Some(b) => b,
            None => continue,
        };
        let user_list = match users.get(&x) {
            Some(u) => u,
            None => continue,
        };
        let is_result = scope_result.get(&owner_scope) == Some(&x);
        for &u in user_list {
            // the Op::Scope node references its result NodeId via its
            // structural `result` field — allowed only for the result.
            if u == owner_scope && is_result {
                continue;
            }
            if body_set.contains(&u) {
                continue;
            }
            // user is outside the scope's body — shared. evict so main pass
            // lowers X at the outer level (the scope body still names the
            // outer's let in its `Var(...)` references). this handles both
            // non-result body members (the `bn * bn` hash-cons case) and
            // result NodeIds that also leak outside (an inner expression
            // hash-consed with an outer expression).
            evict.push(x);
            break;
        }
    }
    for x in evict {
        scope_owner.remove(&x);
    }
    // now populate `skip` from the final scope_owner (so evicted nodes
    // remain visible to the main pass).
    for &b in scope_owner.keys() {
        skip.insert(b);
    }
    // branch-arm eviction (the IfElse dual of the scope eviction above). a
    // then/else-arm node that is used outside its arm — by the sibling arm
    // (cross-arm hash-cons share) or by outer code — is hoisted to the outer
    // level and computed once (shared work is unconditional, which is correct).
    // crucial difference from Scope: the IfElse node lists its own arm bodies as
    // inputs (for remap-safety), so it appears as a "user" of every arm node;
    // that self-reference is not an escape — exempt `u == ifelse_id` for every
    // arm node, else laziness would be destroyed (all arms hoisted out).
    // fixpoint eviction: an arm node X "escapes" if it has a real (dataflow)
    // user lying outside the arm's current membership. evicting X moves it to
    // the outer level, so any in-arm input of X must then escape too — hence
    // the iteration to a fixpoint (a single pass would miss the cascade, and
    // checking static body membership would wrongly treat an already-evicted
    // body member as still-in-arm, leaving a dangling in-arm reference). a user
    // is not an escape when it is: the owning container itself (arm output /
    // structural self-listing); still owned by the same arm; or an outer
    // container that lists X only structurally (nested arm ranges overlap).
    let mut changed = true;
    while changed {
        changed = false;
        let candidates: Vec<NodeId> = branch_owner.keys().copied().collect();
        for x in candidates {
            let (ifelse_id, is_then) = branch_owner[&x];
            // nested IfElse node: structural, lowered via recursive dispatch —
            // never evicted (mirrors the nested-Op::Scope rule).
            if matches!(graph.node(x).op, Op::IfElse { .. }) {
                continue;
            }
            let Some(user_list) = users.get(&x) else {
                continue;
            };
            let escapes = user_list.iter().any(|&u| {
                if u == ifelse_id {
                    return false;
                } // owning container
                if branch_owner.get(&u) == Some(&(ifelse_id, is_then)) {
                    return false;
                } // same arm, still
                if is_structural_container_use(graph, u, x) {
                    return false;
                } // outer structural listing
                true
            });
            if escapes {
                branch_owner.remove(&x);
                changed = true;
            }
        }
    }
    // mixed scope/branch nesting (a Scope inside a cond arm, or vice versa) is
    // not supported — both containers would try to lower the
    // shared node. assert disjointness so it fails loudly, never silently
    // miscompiles. (the cubic-resolvent cond chain uses no scopes.)
    debug_assert!(
        scope_owner.keys().all(|k| !branch_owner.contains_key(k)),
        "scalarize: a NodeId is owned by BOTH a Scope and an IfElse arm — \
         mixed scope/branch nesting is not yet supported",
    );
    for &b in branch_owner.keys() {
        skip.insert(b);
    }
    for (id, node, ty) in graph.iter() {
        if !reachable.contains(&id) {
            continue; // unreachable from any output — dce
        }
        if skip.contains(&id) {
            continue; // a loop cone or scope body node — lowered inside its container
        }
        if let Op::IterateInline {
            inits,
            steps,
            count,
            result,
            break_when,
            ..
        } = &node.op
        {
            sc.lower_iterate_inline(
                id,
                inits,
                steps,
                *count,
                *result as usize,
                *break_when,
                &iter_cones[&id],
                &in_degrees,
                graph,
            );
            continue;
        }
        if let Op::Scope { body, result } = &node.op {
            sc.lower_scope(id, body, *result, ty, &scope_owner, &in_degrees, graph);
            continue;
        }
        if let Op::IfElse {
            cond,
            then_body,
            then_results,
            else_body,
            else_results,
        } = &node.op
        {
            sc.lower_if_else(
                id,
                *cond,
                then_body,
                then_results,
                else_body,
                else_results,
                graph,
                &branch_owner,
                &in_degrees,
            );
            continue;
        }
        sc.lower_node(id, &node.op, ty, graph);
        sc.maybe_hoist_to_let(id, &in_degrees, ty);
    }
    let lowered_outputs: Vec<ScalarExpr> = outputs
        .iter()
        .map(|out| match sc.bindings.get(out) {
            Some(Binding::Concrete(v)) if v.len() == 1 => v[0].clone(),
            Some(Binding::Concrete(v)) => panic!(
                "scalarize_kernel: output node {:?} has {} scalar components; \
                 kernel writes must be rank-0 scalars",
                out,
                v.len()
            ),
            None => panic!("scalarize_kernel: output node {:?} not lowered", out),
        })
        .collect();
    let mut k = KernelScalarized {
        params: sc.params,
        body: sc.body,
        outputs: lowered_outputs,
    };
    // CSE pass. see comment in `scalarize`.
    crate::passes::cse::cse_kernel(&mut k);
    k
}

// ----- helpers -----

// `op_inputs` has been replaced by `Op::inputs()` — see `graph.rs`. the rule
// "which fields of this variant are NodeIds" lives in `Op::try_map_inputs`
// (single source of truth). callers invoke `node.op.inputs()`
// directly; this stub is kept only as a documentation anchor.
pub(super) fn op_inputs(op: &Op) -> Vec<NodeId> {
    op.inputs()
}

/// transitive backward reachability from a set of output nodes. used by
/// `scalarize_kernel` to skip lowering of dead nodes — arithmetic that
/// contributes to no buffer write should never enter the emitted body.
///
/// `Op::inputs` enumerates a node's NodeId children (single source of truth
/// for graph topology, see `Op::try_map_inputs` in `graph.rs`), so walking
/// `inputs()` recursively from each output covers the entire live subgraph.
fn reachable_from_outputs(graph: &Graph, outputs: &[NodeId]) -> HashSet<NodeId> {
    graph.reachable_from(outputs)
}

/// the acc-dependent cone of an `IterateInline` — the nodes that
/// must be recomputed each iteration. = the union backward-reachable set of all
/// `steps` whose `dep` flag is true, where `dep[n] = accs.contains(n) ||
/// any(dep[input])`. returned in increasing-id (topological) order. loop-invariant
/// nodes (dep == false) stay in the main pass as kernel locals computed once.
/// is `user`'s reference to `x` purely structural — i.e., `user` is a container
/// (IfElse / Scope) that lists `x` in its body for remap-safety/dce but does
/// not consume `x` as dataflow (cond / result)? such a reference must not count
/// as a "use outside the arm" in the branch-eviction pass, otherwise nested
/// cond arms (whose body ranges overlap their outer containers) get flattened.
fn is_structural_container_use(graph: &Graph, user: NodeId, x: NodeId) -> bool {
    match &graph.node(user).op {
        Op::IfElse {
            cond,
            then_results,
            else_results,
            ..
        } => *cond != x && !then_results.contains(&x) && !else_results.contains(&x),
        Op::Scope { result, .. } => *result != x,
        _ => false,
    }
}

fn iterate_cone(
    graph: &Graph,
    accs: &[NodeId],
    steps: &[NodeId],
    break_when: Option<NodeId>,
) -> Vec<NodeId> {
    // union backward-reachable set from all `steps` (transitive inputs). also
    // seed from `break_when` so its acc-dependent expression is part of the
    // cone (lowered inside the for-loop; hoisting it as a loop invariant
    // would constant-fold `0.5 < initial_done` into a dead `false`).
    let mut back: HashSet<NodeId> = HashSet::new();
    let mut stack: Vec<NodeId> = steps.to_vec();
    if let Some(bw) = break_when {
        stack.push(bw);
    }
    while let Some(n) = stack.pop() {
        if !back.insert(n) {
            continue;
        }
        for inp in op_inputs(&graph.node(n).op) {
            stack.push(inp);
        }
    }
    // `dep` bottom-up over id order (inputs precede consumers in the arena).
    let mut dep: HashMap<NodeId, bool> = HashMap::new();
    let mut cone = Vec::new();
    for (id, node, _) in graph.iter() {
        if !back.contains(&id) {
            continue;
        }
        let d = accs.contains(&id)
            || op_inputs(&node.op)
                .iter()
                .any(|i| *dep.get(i).unwrap_or(&false));
        dep.insert(id, d);
        if d {
            cone.push(id);
        }
    }
    cone
}
