// =============================================================================
// source_spec.rs
//
// `SourceSpec` — additive RHS contributions as data. mirrors `LawSpec` but for
// the `+ sum S(U)` half of the conservation form `partial_t U = -div(F(U)) + sum S(U)`.
//
// **the discipline (5 strictness clauses):**
//   - carrier-uniform — every source is an `algebra::Op` graph, so the whole
//      computation lives inside the IR. the totality lint gates this.
//   - typed `target_field` — a source can only contribute to a field the
//      parent regime declares in `RegimeSpec.fields`. the runtime cross-checks.
//   - branchless conditionals — region-localized sources use `S::select` /
//      `S::branch` on a carrier-generic mask. the type system compile-enforces
//      this because `Numeric` and `OrderedNumeric` are distinct bounds.
//   - provenance preserved through composition — each `SourceSpec` carries a
//      `NodeAnnotation`; the homomorphism (A7) requires every target preserve
//      it in the audit render mode.
//   - geometric sources are derived from the metric — `Spherical` produces its
//      momentum source automatically from its scale factors / Christoffels;
//      every regime carries its centrifugal term by construction.
//
// **spherical source scope:** SourceSpec types + spherical
// 1D / 2D momentum source builders, cross-validated against the existing
// `Spherical::momentum_source` trait method at f64. cartesian remains
// empty (the canary that proves the discipline: a source list exists exactly
// where the metric produces one).
// 3D, cylindrical, and the metric-trace path live elsewhere.
//
// usage (runtime composition):
//   let intrinsic = NEWTONIAN_SPEC.laws;
//   let geometric = spherical_geometric_sources(d);
//   let total_rhs = compose(intrinsic, geometric);  // additive at A1
// =============================================================================

mod configured;
pub use configured::{
    user_params, user_defined_source, user_force_momentum_source, user_force_energy_source,
    user_rotating_frame_momentum_source, user_rotating_frame_energy_source, user_cooling_source,
};

mod forcing;
pub use forcing::{
    velocity_relaxation_momentum_source, velocity_relaxation_energy_source,
    user_inject_slot_source,
};
pub(crate) use forcing::user_sponge_sources;

mod geometry;
#[cfg(test)]
use geometry::{spherical_1d_momentum_source, spherical_2d_momentum_source};
#[cfg(test)]
use gravity::uniform_acceleration_momentum_source;
pub use geometry::{
    source_params, spherical_geometric_sources, cylindrical_geometric_sources,
    cartesian_geometric_sources,
};

mod gravity;
pub use gravity::{gravity_params, uniform_acceleration_sources, point_mass_gravity_sources};

mod immersed;
pub use immersed::{ib_params, rigid_body_penalty_sources};


use symbi_ir::{Gv, TraceCx};

// the opaque program artifact lives with the compiler; re-exported here so
// `source_spec::SourceProgram` stays the domain-facing path.
pub use symbi_ir::SourceProgram;

use crate::simulation_laws::CompositionError;

use crate::source_effects::{
    SourceParameter, SourceSignature, SourceTarget, TypedParameterSet, TypedReadSet,
};


use symbi_hydro::regime_spec::{RegimeSpec, law_params};

use symbi_hydro::source_term::{PointMassGravity, UniformAccel};

/// the origin of a source — drives diagnostics, audit-mode comments, and
/// composability rules. callers extend this enum as new overlays land
/// (gravity, immersed-body, user-formulated, ...).
///
/// the kind fixes the source's signature: the framework kinds derive theirs
/// from their parameter modules (`gravity_params`, `ib_params`), and a
/// user-formulated source carries its own closed declaration in the variant.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum SourceKind {
    /// curvilinear-coordinate source: centrifugal, coriolis, suppressed-
    /// dimension pressure. **the metric is its sole author.**
    Geometric,
    /// external gravitational potential or N-body acceleration.
    Gravity,
    /// immersed-body forcing (penalty, sink, rigid).
    ImmersedBody,
    /// user-formulated source term (e.g., heating, radiation cooling), with
    /// the reads and parameters it declares.
    UserDefined(user_params::UserVocabulary),
}

/// the axis index of a `<prefix><k>` name, for a well-formed integer `k`.
fn axis_suffix(name: &str, prefix: &str) -> Option<source_params::Axis> {
    name.strip_prefix(prefix)?
        .parse()
        .ok()
        .map(source_params::Axis)
}

// the built form of one `SourceSpec` at a chosen dimension is the opaque
// `symbi_ir::SourceProgram` (re-exported at this crate's root): a traced
// expression, its scalar param names in first-seen order, and one output per
// component of the target field. builders construct one with
// `SourceProgram::trace` and compose programs inside a later trace via
// `TraceCx::splice_source`; the graph representation stays with the compiler.

/// declarative description of one additive RHS contribution. analogous to
/// `LawSpec` but for the source half of the evolution equation.
///
/// **identity by physics**: two sources
/// are equal iff they declare the same `(kind, target_field)` pair —
/// matching `LawSpec`'s identity discipline. the build_source fn pointer
/// is implementation detail and excluded from the equality check.
#[derive(Clone, Debug)]
pub struct SourceSpec {
    /// the source's origin / category. drives `Audit` provenance and the
    /// runtime overlay composition order (geometric first, then gravity,
    /// then IB, then user).
    pub kind: SourceKind,
    /// the conserved field this source contributes to. must match a
    /// `FieldSpec.name` in the parent regime's `fields` array; the runtime
    /// rejects mismatches at simulation construction time (clause 2).
    pub target_field: &'static str,
    /// build the source expression at runtime dimension `D`. param naming
    /// follows the `law_params` convention extended with `x_<k>` for
    /// position components — the source reads coordinates; the flux is a
    /// function of state alone.
    pub build_source: fn(d: usize) -> SourceProgram,
}

impl PartialEq for SourceSpec {
    fn eq(&self, other: &Self) -> bool {
        self.kind == other.kind && self.target_field == other.target_field
    }
}

impl Eq for SourceSpec {}

impl std::hash::Hash for SourceSpec {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.kind.hash(state);
        self.target_field.hash(state);
    }
}

/// the reads a metric-derived source observes: the primitive state and the
/// position the scale factors depend on.
const METRIC_READS: &[source_params::ReadFamily] = &[
    source_params::ReadFamily::Rho,
    source_params::ReadFamily::Vel,
    source_params::ReadFamily::Pre,
    source_params::ReadFamily::X,
];

/// the reads a body-force source observes: density for the force, velocity
/// for the work it does, position for the field it samples.
const FORCE_READS: &[source_params::ReadFamily] = &[
    source_params::ReadFamily::Rho,
    source_params::ReadFamily::Vel,
    source_params::ReadFamily::X,
];

fn reads_at(families: &[source_params::ReadFamily], d: usize) -> TypedReadSet {
    families.iter().flat_map(|family| family.reads(d)).collect()
}

impl SourceSpec {
    /// the signature this source is held to at dimension `d` on `regime`: the
    /// typed target it adds to and the reads and parameters it may observe.
    /// a framework kind derives its signature from the physics of the kind
    /// and its parameter module — a metric source observes the primitive
    /// state and position and owns no scalar; gravity and immersed-body
    /// sources observe density, velocity and position and own the scalars
    /// their `*_params` module names. a user source expands the vocabulary it
    /// declared at construction.
    pub fn signature(
        &self,
        regime: &RegimeSpec,
        d: usize,
    ) -> Result<SourceSignature, CompositionError> {
        let target = SourceTarget::resolve(self.kind.clone(), self.target_field, regime, d)?;
        let (reads, parameters): (TypedReadSet, TypedParameterSet) = match &self.kind {
            SourceKind::Geometric => (reads_at(METRIC_READS, d), TypedParameterSet::default()),
            SourceKind::Gravity => (
                reads_at(FORCE_READS, d),
                gravity_params::Param::declared(d)
                    .map(SourceParameter::Gravity)
                    .collect(),
            ),
            SourceKind::ImmersedBody => (
                reads_at(FORCE_READS, d),
                ib_params::Param::declared(d)
                    .map(SourceParameter::ImmersedBody)
                    .collect(),
            ),
            SourceKind::UserDefined(vocabulary) => {
                return SourceSignature::of_user(self.target_field, vocabulary, regime, d);
            }
        };
        Ok(SourceSignature {
            target,
            reads,
            parameters,
        })
    }
}

// =============================================================================
// tests — cross-validation against the existing Metric trait methods.
// =============================================================================

#[cfg(test)]
mod tests;
