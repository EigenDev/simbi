// =============================================================================
// evaluator.rs
//
// evaluate census programs against bound fields.
//
// usage:
//   cargo check -p symbi-sim
// =============================================================================

use super::CensusSpec;

/// a registered census with its expressions lowered and compiled — the runtime artifact.
///
/// the bin-axis coordinates and the accumulator values share one compiled graph, so a
/// subexpression both use (a radius, its logarithm) is evaluated once per cell. cost scales
/// with the size of that graph, independent of how many accumulators are registered.
pub struct CensusEvaluator {
    pub(super) spec: CensusSpec,
    pub(super) eval: symbi_source_compile::SourceEvaluator,
    /// the registration, retained so a compiled path can lower the same expressions the
    /// interpreter walks. the config is held in place of the lowered `SourceProgram`, which carries
    /// a `proc_macro2::Span` and so lacks `Sync`; a store holding one would be unshareable with
    /// the rayon closures every parallel pass takes over it. lowering from the config on demand
    /// keeps both paths sourced from one registration and the store `Sync`.
    pub(super) cfg: symbi_source_compile::CensusConfig,
    /// the config's tunable parameter values, indexed by `PARAMETER` node index.
    pub(super) params: Vec<f64>,
    pub(super) n_nodes: usize,
}

/// the compiled-expression kernel key. a census lowers to a single graph, so one entry.
pub(super) const CENSUS_FIELD: &str = "census";

// the report is the registration's shape, the compiled kernels being opaque: what it
// bins on, how many buckets that makes, what it accumulates, and how big the per-cell
// graph is — the numbers worth seeing before a job is submitted.
impl std::fmt::Debug for CensusEvaluator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CensusEvaluator")
            .field("name", &self.spec.name())
            .field(
                "axes",
                &self
                    .spec
                    .axes()
                    .iter()
                    .map(|a| (a.name(), a.n_bins()))
                    .collect::<Vec<_>>(),
            )
            .field("segments", &self.spec.n_segments())
            .field("values", &self.spec.value_names())
            .field("op", &self.spec.op())
            .field("nodes", &self.n_nodes)
            .finish()
    }
}

impl CensusEvaluator {
    /// lower and compile a serialized census.
    pub fn new(cfg: &symbi_source_compile::CensusConfig) -> Result<Self, String> {
        let spec = CensusSpec::from_config(cfg)?;
        let built = symbi_source_compile::expr_bridge::build_census_expressions(cfg)?;
        let n_nodes = built.graph().len();
        let eval = symbi_source_compile::SourceEvaluator::from_census(CENSUS_FIELD, &built);
        Ok(CensusEvaluator {
            spec,
            eval,
            cfg: cfg.clone(),
            params: cfg.params.clone(),
            n_nodes,
        })
    }

    pub fn spec(&self) -> &CensusSpec {
        &self.spec
    }

    /// the compiled node count. a bin axis that recomputes a square root and a logarithm per
    /// cell is not free, and this is the number that says so before a job is submitted.
    pub fn node_count(&self) -> usize {
        self.n_nodes
    }

    /// the declared per-cell parameter names, in the order the compiled kernel expects them.
    /// a content hash of the registration: two evaluators share it iff they describe the same
    /// census, whatever they are named.
    ///
    /// the name is not a usable identity for a cached artifact. names are unique within a run —
    /// the registration refuses a duplicate — but a process may run several sims, and a parameter
    /// sweep naturally reuses one name for censuses whose graphs differ. keying a compiled kernel
    /// on the name hands the second run the first one's kernel, which is a shape mismatch at best
    /// and silently wrong numbers at worst.
    pub fn content_key(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        // the debug rendering rather than a serializer: `CensusConfig` derives `Debug`, the
        // rendering is total over its fields, and this is an in-process cache key — it never
        // crosses a process or a version boundary, so stability across builds is not required of
        // it, only that two distinct registrations render differently.
        let mut h = std::collections::hash_map::DefaultHasher::new();
        format!("{:?}", self.cfg).hash(&mut h);
        h.finish()
    }

    /// lower the registration again, for a caller tracing the same expressions into a kernel.
    /// the same `CensusConfig` the interpreter was built from, so the two cannot describe
    /// different censuses.
    pub fn lower(&self) -> Result<symbi_source_compile::CensusProgram, String> {
        symbi_source_compile::expr_bridge::build_census_expressions(&self.cfg)
    }

    /// the registration's tunable parameter values, indexed by `PARAMETER` node index.
    pub fn params(&self) -> &[f64] {
        &self.params
    }

    /// whether every bin-axis expression depends only on geometry and fixed parameters.
    ///
    /// Such an axis has the same bucket assignment until the mesh geometry changes, so the
    /// per-level segment field can be cached while the state-dependent accumulator values are
    /// refreshed. This is deliberately a dependency proof over the registered DAG: an axis that
    /// reads time or any primitive is never guessed static from its name or current values.
    pub fn axes_are_geometry_only(&self) -> bool {
        let mut dynamic = vec![false; self.cfg.nodes.len()];
        for (i, node) in self.cfg.nodes.iter().enumerate() {
            let leaf_is_dynamic = matches!(
                node.op.as_str(),
                "VARIABLE_T"
                    | "VARIABLE_RHO"
                    | "VARIABLE_VEL1"
                    | "VARIABLE_VEL2"
                    | "VARIABLE_VEL3"
                    | "VARIABLE_PRESSURE"
            );
            let dependency_is_dynamic = [
                node.left,
                node.right,
                node.condition,
                node.true_case,
                node.false_case,
            ]
            .into_iter()
            .flatten()
            .any(|j| dynamic.get(j).copied().unwrap_or(true));
            dynamic[i] = leaf_is_dynamic || dependency_is_dynamic;
        }
        self.cfg
            .axes
            .iter()
            .all(|axis| !dynamic.get(axis.expr).copied().unwrap_or(true))
    }

    pub fn params_for(&self) -> &[String] {
        self.eval
            .params_for(CENSUS_FIELD)
            .expect("a census lowers to exactly one compiled field")
    }

    /// does any expression read the per-cell pressure? an isothermal regime carries no
    /// pressure field, so such a census must be refused rather than silently fed a zero.
    pub fn reads_pressure(&self) -> bool {
        self.params_for().iter().any(|p| p == "pre")
    }
}

/// resolve one census parameter name at a cell. the vocabulary is the source path's
/// (`x_k`, `t`, `rho`, `vel_k`, `pre`, `p{i}`) plus `dv`, the cell's lab-frame volume
/// measure — the weight that makes an extensive sum correct on a curvilinear grid.
#[allow(clippy::too_many_arguments)]
pub(super) fn resolve_census_param<const D: usize>(
    name: &str,
    rho: f64,
    vel: &[f64],
    pre: f64,
    dv: f64,
    x: &[f64; D],
    t: f64,
    params: &[f64],
) -> f64 {
    match name {
        "rho" => return rho,
        "pre" => return pre,
        "dv" => return dv,
        "t" => return t,
        _ => {}
    }
    if let Some(k) = name.strip_prefix("vel_") {
        let k: usize = k.parse().expect("vel_ index");
        // an out-of-plane component the regime does not carry reads zero rather than
        // panicking: a 2.5D grid has a third velocity, a 2D one does not.
        return vel.get(k).copied().unwrap_or(0.0);
    }
    if let Some(k) = name.strip_prefix("x_") {
        let k: usize = k.parse().expect("x_ index");
        return x.get(k).copied().unwrap_or(0.0);
    }
    if let Some(i) = name.strip_prefix('p')
        && let Ok(i) = i.parse::<usize>()
    {
        return *params
            .get(i)
            .unwrap_or_else(|| panic!("census: param p{i} not provided"));
    }
    panic!("census: unresolved cell param '{name}' (rho | vel_k | pre | dv | x_k | t | p{{i}})")
}
