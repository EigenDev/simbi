// =============================================================================
// fusion.rs
//
// compose graph inputs and coordinate references.
//
// usage:
//   cargo check -p symbi-ir
// =============================================================================

use super::{
    ElementTy, FieldBind, FusionError, Graph, GvKernel, GvTrace, HashMap, HashSet, InputKey,
    KernelProgram, KernelWrite, KernelWrites, LaunchGrade, NodeId, NumericalPolicy, ScalarParam,
    Symbol, TileSpec,
};

impl GvKernel {
    /// Explicit compiler view of the graph representation. Physics builders
    /// should use the carrier API; lowering, validation, and backends use this.
    pub fn graph(&self) -> &Graph {
        &self.graph
    }
    pub fn field_inputs(&self) -> &[(InputKey, FieldBind)] {
        &self.field_inputs
    }
    pub fn scalar_params(&self) -> &[ScalarParam] {
        &self.scalar_params
    }
    pub fn coord_components(&self) -> &[u8] {
        &self.coord_components
    }
    pub fn grade(&self) -> &LaunchGrade {
        &self.grade
    }
    pub fn numerical_policy(&self) -> NumericalPolicy {
        self.numerical_policy
    }
    pub fn tile_spec(&self) -> Option<&TileSpec> {
        self.tile_spec.as_ref()
    }
    pub fn output_support(&self) -> Option<&crate::support::Support> {
        self.output_support.as_ref()
    }
    #[cfg(test)]
    pub(crate) fn node_supports(&self) -> &HashMap<NodeId, crate::support_infer::SupportBall> {
        &self.node_supports
    }

    pub fn with_numerical_policy(mut self, policy: NumericalPolicy) -> Self {
        self.numerical_policy = policy;
        self
    }
    /// infer this kernel's shared-memory tile intent. an explicit
    /// `tile_spec` overrides; otherwise a stencil kernel (non-empty
    /// `coord_components` — it does shifted `load_at` reads, so it has a halo and
    /// reusable neighbor data) gets a `TileSpec`, and a pointwise kernel (empty)
    /// gets `None` (its reads are single-use, so gmem serves).
    ///
    /// the CPU emit cache-tiles every kernel regardless (a runtime knob); this
    /// drives the GPU smem path alone.
    ///
    /// **policy:** opt-in. tiling applies to kernels that declare a `tile_spec`
    /// via `with_tile_spec` — the builder holds the stencil structure (which
    /// axis reconstructs, how wide) and declares the matching per-axis slab. a
    /// blanket halo-2 cube over-loads smem ~7.5x for a reconstruction along one
    /// direction and reads transverse ghost cells outside the physics stencil,
    /// which makes the explicit declaration the safe default. deriving the
    /// per-axis slab from the graph's `LoadAt` offsets is future work.
    pub fn infer_tile_spec(&self) -> Option<TileSpec> {
        self.tile_spec.clone()
    }

    /// the field-input keys this kernel reads at a shifted coord — the
    /// `Op::LoadAt` field symbols, in first-seen order, restricted to keys that
    /// are actual `field_inputs` (a LoadAt always names a registered field, so
    /// the restriction is a safety net). this is the smem-tile
    /// candidate set: stencil-read fields carry reusable neighbor data worth
    /// prefetching; a field read pointwise stays on gmem.
    pub fn stencil_read_field_keys(&self) -> Vec<InputKey> {
        let manifest: std::collections::HashSet<&str> =
            self.field_inputs.iter().map(|(k, _)| k.as_str()).collect();
        let mut seen = std::collections::HashSet::new();
        let mut keys = Vec::new();
        for (_, node, _) in self.graph.iter() {
            if let crate::graph::Op::LoadAt(sym, _) = &node.op {
                let k = sym.as_str();
                if manifest.contains(k) && seen.insert(InputKey::new(k)) {
                    keys.push(InputKey::new(k));
                }
            }
        }
        keys
    }

    /// the empty graph at the given grade — no reads, no arithmetic. paired with
    /// empty writes by [`KernelProgram::noop`], it is the identity element of the
    /// fusion monoid: `try_fuse(KernelProgram::noop(g), k) == k` for any tagged
    /// `k` with `k.grade == g`.
    pub fn noop(grade: LaunchGrade) -> GvKernel {
        GvKernel {
            graph: Graph::new(),
            field_inputs: Vec::new(),
            scalar_params: Vec::new(),
            coord_components: Vec::new(),
            grade,
            numerical_policy: NumericalPolicy::StrictIeee,
            tile_spec: None,
            output_support: None,
            node_supports: std::collections::HashMap::new(),
        }
    }

    /// builder-style: attach a smem tile spec. validates that every tiled key
    /// is present in this kernel's `field_inputs` manifest — the dispatch binds
    /// a buffer to a tiled slot through its manifest entry. panics on mismatch
    /// (the caller is the GvKernel builder, which owns the manifest, so a
    /// mismatch is a build-side bug).
    pub fn with_tile_spec(mut self, spec: TileSpec) -> Self {
        let manifest: std::collections::HashSet<&str> =
            self.field_inputs.iter().map(|(k, _)| k.as_str()).collect();
        for key in &spec.tiled_field_keys {
            assert!(
                manifest.contains(key.as_str()),
                "with_tile_spec: tiled field `{key}` is not in this kernel's field_inputs manifest",
            );
        }
        assert!(
            spec.halo.iter().any(|&h| h > 0),
            "with_tile_spec: at least one axis halo must be > 0 (use `None` for no tiling)",
        );
        self.tile_spec = Some(spec);
        self
    }

    /// declare the support of this kernel's outputs: exactly zero outside the
    /// region, for every field input value (validated by sampling the compiled
    /// kernel — the support-validation gates). a ball's center/radius are
    /// expressions over this kernel's scalar params; every referenced param is
    /// in the manifest, which is what lets dispatch evaluate the geometry.
    pub fn with_output_support(mut self, support: crate::support::Support) -> Self {
        if let crate::support::Support::Ball { center, radius } = &support {
            let manifest: std::collections::HashSet<&str> =
                self.scalar_params.iter().map(|s| s.as_str()).collect();
            let check = |e: &crate::support::ParamExpr| {
                collect_support_params(e, &mut |name| {
                    assert!(
                        manifest.contains(name),
                        "with_output_support: param `{name}` is not in this kernel's scalar manifest",
                    );
                });
            };
            for c in center {
                check(c);
            }
            check(radius);
        }
        self.output_support = Some(support);
        self
    }

    /// derive the output support from the trace's tagged mask nodes by
    /// propagation over the graph (`support_infer`), then declare it. a broken
    /// mask chain or an untagged trace derives Everywhere — fail-safe wide, so
    /// the declared region always contains the true support. ball params are
    /// manifest-validated exactly as a hand declaration would be.
    pub fn with_derived_support(self, writes: &[KernelWrite]) -> Self {
        let support = crate::support_infer::derive_output_support(
            &self.graph,
            &self.node_supports,
            &self.field_inputs,
            writes,
        );
        match support {
            crate::support::Support::Everywhere => self,
            s => self.with_output_support(s),
        }
    }
}

/// walk a support param expression calling `f` on every referenced param name.
fn collect_support_params(e: &crate::support::ParamExpr, f: &mut impl FnMut(&str)) {
    use crate::support::ParamExpr::*;
    match e {
        Param(name) => f(name),
        Const(_) => {}
        Add(a, b) | Mul(a, b) => {
            collect_support_params(a, f);
            collect_support_params(b, f);
        }
        Min(items) => items.iter().for_each(|i| collect_support_params(i, f)),
    }
}

/// the fusion primitive. attempts to merge two gv-kernels into one launched
/// over the same grade, returning the merged kernel + the concatenated writes
/// manifest. fails if any of the three structural preconditions are violated:
///
/// - grade equality: both `index_space` match, and both are tagged. fusing
///   different domains would launch at least one half over the wrong index
///   set.
///
/// - disjoint writes: each runtime_path appears in at most one writes list.
///   shared writes would race.
///
/// - independence: each runtime_path one kernel writes is absent from the
///   other's reads. (a kernel reading its own writes is intra-kernel and
///   stays fine.) inter-dep violates the sequential
///    semantics: in the two-launch baseline the second launch sees the first
///    launch's updates globally; in a fused launch a stencil read in the
///    second body would see the first body's writes at one thread index
///    alone.
///
/// returns `Ok((fused_kernel, fused_writes))` on success. the fused writes
/// preserve the original ordering: all of a's writes (with NodeIds unchanged,
/// since the fused graph starts as a clone of a's graph), then all of b's
/// writes with NodeIds remapped through the splice.
pub fn try_fuse(a: KernelProgram, b: KernelProgram) -> Result<KernelProgram, FusionError> {
    use crate::passes::splice::splice_graph;

    // project the read/write conflict queries from each program's authoritative
    // effect set, then open each owner's private fields for the structural merge;
    // the fused pair is re-sealed into one program at the end.
    let a_fx = a.effects();
    let b_fx = b.effects();
    // a field one kernel holds in place and the other reads: the reader's measured reach
    // decides the pair, so both programs are kept for that measurement
    let shares_in_place = a_fx.dependences_into(&b_fx).iter().any(|dep| match dep {
        crate::effects::Dependence::Raw { resource } => a_fx.in_place().any(|held| held == resource),
        crate::effects::Dependence::War { resource } => b_fx.in_place().any(|held| held == resource),
        crate::effects::Dependence::Waw { .. } => false,
    });
    let measured = shares_in_place.then(|| (a.clone(), b.clone()));
    let KernelProgram {
        kernel: a,
        writes: a_writes,
    } = a;
    let KernelProgram {
        kernel: b,
        writes: b_writes,
    } = b;

    // law: grade-equality + tagged-only.
    if !a.grade.is_tagged() || !b.grade.is_tagged() {
        return Err(FusionError::UntaggedKernel);
    }
    if a.grade != b.grade {
        return Err(FusionError::GradeMismatch {
            a: a.grade,
            b: b.grade,
        });
    }
    if a.numerical_policy != b.numerical_policy {
        return Err(FusionError::NumericalPolicyMismatch {
            a: a.numerical_policy,
            b: b.numerical_policy,
        });
    }

    // law: tile-spec equality. a fused launch carries one block layout + smem
    // prelude, so both halves declare the same spec: identical halos and
    // identical tiled-field sets, tiled or untiled together. callers align
    // before fusing.
    if a.tile_spec != b.tile_spec {
        return Err(FusionError::TileSpecMismatch {
            a: a.tile_spec.clone(),
            b: b.tile_spec.clone(),
        });
    }

    // law: one binding per input name. the fused graph holds one parameter per name, so a name
    // the two kernels bind to different fields has no single meaning in it.
    for (key, bind_b) in b.field_inputs.iter() {
        if let Some((_, bind_a)) = a.field_inputs.iter().find(|(key_a, _)| key_a == key) {
            if bind_a != bind_b {
                return Err(FusionError::BindingConflict {
                    key: key.as_str().to_string(),
                    a: bind_a.name(),
                    b: bind_b.name(),
                });
            }
        }
    }

    // the data dependences from a into b, named per shared resource.
    let deps = a_fx.dependences_into(&b_fx);

    // law: disjoint writes. a resource both kernels write (a write-write hazard)
    // would race in a fused launch; render a name only for diagnostics.
    if let Some(resource) = deps.iter().find_map(|d| match d {
        crate::effects::Dependence::Waw { resource } => Some(resource),
        _ => None,
    }) {
        return Err(FusionError::WriteConflict {
            runtime_path: resource.name(),
        });
    }

    // independence: a field one kernel writes and the other reads is a pipeline hazard, where the
    // reader wants the writer's fresh output. the exception is a field the writer holds in place
    // (it both reads and writes it): that field is a shared pre-state — both kernels read the same
    // old value as a leaf, and the fused dataflow writes the new value as a root (the read is
    // pointwise, so the in-place write is hazard-free). the curvilinear gas geometric source reads
    // cell-B (bc_k) for the magnetic pressure while the cell-B predictor flux-evolves that same
    // bc_k in place, both off the timestep's pre-state; excluding the writer's in-place fields
    // lets that pair fuse safely. fusion joins same-stage kernels, so the reader always wants the
    // pre-state. the disjoint-writes law above still holds, keeping every fused output
    // single-writer. resource identity is the born-typed `FieldBind`, so aliases classified to the
    // same `FieldRef` cannot evade dependency detection.
    let a_inplace: HashSet<&crate::effects::Resource> = a_fx.in_place().collect();
    let b_inplace: HashSet<&crate::effects::Resource> = b_fx.in_place().collect();
    // the shared pre-state holds for a reader at the cell center: the fused cell reads its own
    // old value ahead of its own write. a reader of a neighboring cell shares storage with that
    // cell's write, and which version it sees is left to the launch's schedule.
    let reads_center_alone = |reader: &crate::effects::Effects, resource: &crate::effects::Resource| {
        use crate::effects::ReadFootprint;
        use crate::passes::stencil_reach::AxisReach;
        reader.reads().filter(|(read, _)| {
            crate::effects::shared_resource(read, resource).is_some()
        }).all(|(_, footprint)| match footprint {
            ReadFootprint::Point => true,
            ReadFootprint::Bounded(reach) => reach.0.iter().all(|axis| *axis == AxisReach::Bounded(0)),
            ReadFootprint::Unbounded => false,
        })
    };
    // each program's reads with their measured reach; the manifest's own effects, whose reads
    // are all unbounded, where no in-place field is shared and the reach decides nothing
    let (a_reach, b_reach) = match measured {
        Some((a, b)) => (
            crate::effects::AnalyzedKernelProgram::analyze(a).effects().clone(),
            crate::effects::AnalyzedKernelProgram::analyze(b).effects().clone(),
        ),
        None => (a_fx.clone(), b_fx.clone()),
    };
    // a writes X, b reads X: a read-after-write hazard unless a holds X in place.
    for dep in &deps {
        if let crate::effects::Dependence::Raw { resource } = dep {
            if !a_inplace.contains(&resource) {
                return Err(FusionError::InterDep {
                    written: resource.name(),
                    read: resource.name(),
                });
            }
            if !reads_center_alone(&b_reach, resource) {
                return Err(FusionError::InPlaceNeighborRead { field: resource.name() });
            }
        }
    }
    // b writes X, a reads X: the symmetric hazard unless b holds X in place.
    for dep in &deps {
        if let crate::effects::Dependence::War { resource } = dep {
            if !b_inplace.contains(&resource) {
                return Err(FusionError::InterDep {
                    written: resource.name(),
                    read: resource.name(),
                });
            }
            if !reads_center_alone(&a_reach, resource) {
                return Err(FusionError::InPlaceNeighborRead { field: resource.name() });
            }
        }
    }

    // structural merge: clone a's graph as the target. a's writes carry
    // their NodeIds verbatim (clone preserves node order). splice b in,
    // remapping b's write roots through the splice.
    let mut target = a.graph.clone();

    // build param_subst for b's params by re-adding each via target.add_param.
    // add_param dedupes by Symbol, so b's params that share a Symbol with one
    // of a's params (same field_key / scalar_name) map to a's NodeId; new
    // ones get fresh NodeIds appended to target.
    let mut subst: HashMap<Symbol, NodeId> = HashMap::new();
    for (sym, b_param_id) in b.graph.params().iter() {
        let ty = b.graph.ty(*b_param_id).clone();
        let target_id = target.add_param(sym.clone(), ty, None);
        subst.insert(sym.clone(), target_id);
    }

    // splice b's full subgraph reachable from each write root.
    let b_roots: Vec<NodeId> = b_writes.iter().map(|write| write.value).collect();
    let remapped_b_roots = splice_graph(&mut target, &b.graph, &b_roots, &subst)
        .map_err(|e| FusionError::Splice(format!("{}", e)))?;

    // manifest merge: deterministic first-seen order, a first, b appended.
    let mut field_inputs = a.field_inputs.clone();
    let a_field_keys: HashSet<InputKey> = a.field_inputs.iter().map(|(k, _)| k.clone()).collect();
    for (k, p) in b.field_inputs.iter() {
        if !a_field_keys.contains(k) {
            field_inputs.push((k.clone(), p.clone()));
        }
    }
    let mut scalar_params = a.scalar_params.clone();
    let a_scalar_set: HashSet<ScalarParam> = a.scalar_params.iter().cloned().collect();
    for s in b.scalar_params.iter() {
        if !a_scalar_set.contains(s) {
            scalar_params.push(s.clone());
        }
    }
    let mut coord_components = a.coord_components.clone();
    for c in b.coord_components.iter() {
        if !coord_components.contains(c) {
            coord_components.push(*c);
        }
    }

    // the fused outputs' support is the union of both sides'. representable
    // when both declare the same region; any mismatch (or an undeclared side)
    // widens to Everywhere, which is sound for any pair of declarations.
    let output_support = match (&a.output_support, &b.output_support) {
        (Some(sa), Some(sb)) if sa == sb => a.output_support.clone(),
        _ => None,
    };
    let fused = GvKernel {
        graph: target,
        field_inputs,
        scalar_params,
        coord_components,
        grade: a.grade,
        numerical_policy: a.numerical_policy,
        // tile_spec is preserved across fusion: the pre-check guaranteed
        // a.tile_spec == b.tile_spec, so either side's value serves.
        tile_spec: a.tile_spec,
        output_support,
        // node tags stay at build time: derivation runs before fusing, and the
        // fused kernel carries the declared union above.
        node_supports: HashMap::new(),
    };

    // writes: a's preserved verbatim (target started as a's graph clone),
    // b's remapped to the spliced NodeIds.
    let mut fused_writes: KernelWrites = a_writes;
    for (write, new_root) in b_writes.into_iter().zip(remapped_b_roots) {
        fused_writes.push(KernelWrite {
            value: new_root,
            ..write
        });
    }

    Ok(KernelProgram::new(fused, fused_writes))
}

/// intern (or reuse) the synthetic `_coord_N` I32 param for spatial axis `ax`, recording
/// the axis in the manifest. a cell coordinate
/// is an i32, so stencil shifts (`_coord + off`) and buffer indices are pure integer
/// arithmetic, computed in the graph's I32 domain beside the f64 Gv carrier.
pub(super) fn coord_node(t: &mut GvTrace, ax: u8) -> NodeId {
    if let Some(&id) = t.coord_nodes.get(&ax) {
        return id;
    }
    let id = t
        .graph
        .add_scalar_param(&format!("_coord_{ax}"), ElementTy::I32);
    t.coord_nodes.insert(ax, id);
    t.coord_components.push(ax);
    id
}
