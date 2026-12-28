// =============================================================================
// errors.rs
//
// report incompatible law compositions.
//
// usage:
//   cargo check -p symbi-source-compile
// =============================================================================

use super::{Read, SourceKind, SourceParameter, SourceTarget};

/// failure modes the validator and the checked fold catch. each variant carries
/// the diagnostic context an audit log needs (regime + the offending source's
/// kind/target, and the offending leaf or target where one exists).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CompositionError {
    /// a single fused kernel requires exactly one family.
    MultipleFusedFamilies { count: usize },
    /// the regime's own laws table references a field not in
    /// `RegimeSpec.fields`. surfaces internal inconsistency in the spec.
    UnknownLawField {
        regime: &'static str,
        field: &'static str,
    },
    /// an overlay source targets a field outside the regime's declaration.
    /// catches typos + cross-regime composition errors (e.g., attaching
    /// rmhd-targeted overlays to newtonian).
    UnknownTargetField {
        kind: SourceKind,
        target: &'static str,
        regime: &'static str,
    },
    /// an overlay source targets `nrg` on an isothermal regime. iso evolves
    /// mass and momentum alone, so the source has no slot to land in. the
    /// fix is to drop the energy overlay or switch to an adiabatic regime.
    EnergyOverlayOnIsothermal {
        kind: SourceKind,
        regime: &'static str,
    },
    /// the target is a regime field with no conserved-slot `FieldRef` a
    /// source can add to.
    UntypedTarget {
        kind: SourceKind,
        target: &'static str,
    },
    /// the built contribution emits a different output count than its typed
    /// target has components.
    ComponentArity {
        kind: SourceKind,
        target: &'static str,
        expected: usize,
        got: usize,
    },
    /// the contribution observes a state or coordinate read outside its
    /// signature: an axis the grid lacks, or a primitive its provenance
    /// declares no use of.
    UndeclaredRead {
        kind: SourceKind,
        target: &'static str,
        read: Read,
    },
    /// a user source's declaration claims a read the regime cannot supply at
    /// this dimension: the pressure on an isothermal regime, or a velocity or
    /// coordinate axis the grid lacks. the declaration is bounded by the
    /// regime's capabilities ahead of any comparison with the built program.
    ReadOutsideRegime {
        kind: SourceKind,
        target: &'static str,
        read: Read,
        regime: &'static str,
    },
    /// a user source's declaration claims a scalar name a framework family
    /// owns (`gm`, `body_radius`, ...). the leaf's identity is the framework's,
    /// so a user source can neither declare nor observe it.
    ReservedParameter {
        kind: SourceKind,
        target: &'static str,
        parameter: SourceParameter,
    },
    /// the contribution observes a scalar parameter outside its signature.
    /// the parameter carries the family that owns the name, so a user leaf
    /// spelled with a framework name reports as that framework's parameter.
    UndeclaredParameter {
        kind: SourceKind,
        target: &'static str,
        parameter: SourceParameter,
    },
    /// the contribution's graph carries an effect ahead of the fold: a
    /// buffer binding, a gather, or a sealed graph output. `witness` names it.
    EarlyMaterialization {
        kind: SourceKind,
        target: &'static str,
        witness: String,
    },
    /// two contributions in one fold add to different typed targets.
    MixedTargets {
        first: SourceTarget,
        other: SourceTarget,
    },
}
