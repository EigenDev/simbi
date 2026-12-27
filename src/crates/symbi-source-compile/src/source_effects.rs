// =============================================================================
// source_effects.rs
//
// the typed signature an additive source contribution is held to, the effects
// read off its built `SourceProgram`, and the fold law the additive overlay
// composition obeys.
//
// a contribution is a pure value: it observes state and coordinate reads and
// its own scalar parameters, and it adds to one typed target. the composed
// program sums the contributions first and materializes the sum once, so the
// fold is lawful whenever every contribution
// - adds to the same typed target, emitting one output per target component;
// - observes reads and parameters inside the signature its provenance fixes;
// - binds no buffer of its own (every graph leaf is a scalar the fold
//   substitutes at splice time).
//
// leaf identity follows the source vocabulary in order: `rho`, `pre`,
// `vel_<k>`, `x_<k>` and `t` are reads; the `gravity_params` and `ib_params`
// names are those kinds' parameters; every other leaf is a user parameter
// named by its payload.
//
// a user source reaches the fold through one door, `admit_user_contribution`,
// whichever surface constructed it: a rust `SourceSpec` carrying its
// vocabulary in `SourceKind::UserDefined`, or a config whose vocabulary
// `expr_bridge` types from the declaration ahead of lowering. the door holds
// two inclusions: the declaration inside the regime's capabilities (the reads
// the regime can bind at this dimension, and scalar names no framework family
// owns), and the built program's observed leaves inside the declaration. the
// door's output is the set of admitted `(target, program)` pairs,
// `AdmittedSources`, the only value the runtime evaluator, the substrate
// attach and the fused-kernel producers accept.
//
// usage:
//   let effects = admit_user_contribution("nrg", &built, &vocabulary, regime, d)?;
//   let target = common_target(&[effects_a, effects_b])?;
//   let admitted = AdmittedSources::admit_specs(&specs, regime, d)?;
// =============================================================================

mod admission;
mod collection;
pub use admission::{
    SourceContributionEffects, admit_user_contribution, AdmittedSources, common_target,
    early_materialization,
};
use admission::component_count;

use std::collections::{BTreeSet, HashSet};

use symbi_hydro::regime_spec::{FieldKind, RegimeSpec};

use symbi_ir::{FieldRef, Op, SourceProgram};

use crate::simulation_laws::CompositionError;

use crate::source_spec::source_params::Read;

use crate::source_spec::user_params::UserVocabulary;

use crate::source_spec::{SourceKind, SourceSpec, gravity_params, ib_params};

/// the typed target a contribution adds to: the conserved-slot `FieldRef` of
/// every component of one regime field, in component order. nonempty by
/// construction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceTarget(Vec<FieldRef>);

impl SourceTarget {
    /// the target a source name adds to, with `components` slots for a
    /// vector field. `None` for a name outside the conserved vocabulary a
    /// source can add to, and for a target with no component.
    pub fn of_field(name: &str, components: usize) -> Option<Self> {
        if components == 0 {
            return None;
        }
        let per_axis = |mint: fn(u8) -> FieldRef| (0..components as u8).map(mint).collect();
        let slots = match name {
            "den" => vec![FieldRef::cons_den()],
            "nrg" => vec![FieldRef::cons_nrg()],
            "chi" => vec![FieldRef::cons_chi()],
            "mom" => per_axis(FieldRef::cons_mom),
            "mag" => per_axis(FieldRef::ConsMag),
            _ => return None,
        };
        Some(Self(slots))
    }

    /// the target `target_name` denotes on `regime` at dimension `d`, for a
    /// source of `kind`: the field is one the regime carries and its
    /// component count comes from the regime's field kind.
    pub fn resolve(
        kind: SourceKind,
        target_name: &'static str,
        regime: &RegimeSpec,
        d: usize,
    ) -> Result<Self, CompositionError> {
        let components = regime
            .fields
            .iter()
            .find(|f| f.name == target_name)
            .map(|f| component_count(f.kind, d))
            .ok_or_else(|| CompositionError::UnknownTargetField {
                kind: kind.clone(),
                target: target_name,
                regime: regime.name,
            })?;
        Self::of_field(target_name, components).ok_or(CompositionError::UntypedTarget {
            kind,
            target: target_name,
        })
    }

    /// the canonical spelling of a conserved-slot name a source can add to,
    /// for a name arriving as runtime text (a config's target). `None` outside
    /// the conserved vocabulary.
    pub fn slot_name(name: &str) -> Option<&'static str> {
        match name {
            "den" => Some("den"),
            "nrg" => Some("nrg"),
            "chi" => Some("chi"),
            "mom" => Some("mom"),
            "mag" => Some("mag"),
            _ => None,
        }
    }

    /// the conserved slots, one per component.
    pub fn components(&self) -> &[FieldRef] {
        &self.0
    }

    /// true for the energy slot — the target an isothermal regime has no
    /// equation for.
    pub fn is_energy(&self) -> bool {
        self.0 == [FieldRef::cons_nrg()]
    }
}

/// true when `name` is the energy slot.
pub fn is_energy_target(name: &str) -> bool {
    SourceTarget::of_field(name, 1).is_some_and(|target| target.is_energy())
}

/// the reads a signature admits.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct TypedReadSet(BTreeSet<Read>);

impl TypedReadSet {
    pub fn contains(&self, read: Read) -> bool {
        self.0.contains(&read)
    }
    pub fn iter(&self) -> impl Iterator<Item = Read> + '_ {
        self.0.iter().copied()
    }
    pub fn len(&self) -> usize {
        self.0.len()
    }
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl FromIterator<Read> for TypedReadSet {
    fn from_iter<I: IntoIterator<Item = Read>>(reads: I) -> Self {
        Self(reads.into_iter().collect())
    }
}

/// a scalar parameter a contribution observes, identified by the family that
/// owns it. the framework families are typed references into their
/// parameter modules; a user parameter is named by its payload once every
/// framework family has declined the name.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum SourceParameter {
    Gravity(gravity_params::Param),
    ImmersedBody(ib_params::Param),
    User(String),
}

impl SourceParameter {
    /// the parameter a scalar leaf name denotes, for a leaf outside the read
    /// vocabulary.
    pub fn parse(name: &str) -> Self {
        gravity_params::Param::parse(name)
            .map(Self::Gravity)
            .or_else(|| ib_params::Param::parse(name).map(Self::ImmersedBody))
            .unwrap_or_else(|| Self::User(name.to_string()))
    }

    /// the scalar leaf name this parameter is declared under.
    pub fn name(&self) -> String {
        match self {
            Self::Gravity(parameter) => parameter.name(),
            Self::ImmersedBody(parameter) => parameter.name(),
            Self::User(name) => name.clone(),
        }
    }
}

/// the parameters a signature admits.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TypedParameterSet(BTreeSet<SourceParameter>);

impl TypedParameterSet {
    pub fn contains(&self, parameter: &SourceParameter) -> bool {
        self.0.contains(parameter)
    }
    pub fn iter(&self) -> impl Iterator<Item = &SourceParameter> + '_ {
        self.0.iter()
    }
    pub fn len(&self) -> usize {
        self.0.len()
    }
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl FromIterator<SourceParameter> for TypedParameterSet {
    fn from_iter<I: IntoIterator<Item = SourceParameter>>(parameters: I) -> Self {
        Self(parameters.into_iter().collect())
    }
}

/// the signature a contribution is held to: the typed target it adds to and
/// the reads and parameters its program may observe. built by
/// `SourceSpec::signature` from the source's provenance.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceSignature {
    pub target: SourceTarget,
    pub reads: TypedReadSet,
    pub parameters: TypedParameterSet,
}

/// the reads `regime` can bind for a user source at dimension `d`: the
/// density, the pressure when the regime carries energy, the velocity and
/// coordinate at each grid axis, and the time. every user declaration is
/// held inside this set.
pub fn regime_reads(regime: &RegimeSpec, d: usize) -> TypedReadSet {
    use crate::source_spec::source_params::ReadFamily;
    let families: &[ReadFamily] = if regime.has_energy {
        &[
            ReadFamily::Rho,
            ReadFamily::Pre,
            ReadFamily::Vel,
            ReadFamily::X,
            ReadFamily::T,
        ]
    } else {
        &[
            ReadFamily::Rho,
            ReadFamily::Vel,
            ReadFamily::X,
            ReadFamily::T,
        ]
    };
    families.iter().flat_map(|family| family.reads(d)).collect()
}

impl SourceSignature {
    /// the signature a user source's closed declaration expands to at
    /// dimension `d` on `regime`: the typed target `target_field` denotes,
    /// the declared reads at the grid's axes, and the declared parameter
    /// names as user scalars. the declaration is held inside the regime's
    /// capabilities here: a declared read outside [`regime_reads`] and a
    /// declared scalar spelled with a framework family's name are refused
    /// ahead of any program.
    pub fn of_user(
        target_field: &'static str,
        vocabulary: &UserVocabulary,
        regime: &RegimeSpec,
        d: usize,
    ) -> Result<Self, CompositionError> {
        let kind = SourceKind::UserDefined(vocabulary.clone());
        let target = SourceTarget::resolve(kind.clone(), target_field, regime, d)?;
        let capabilities = regime_reads(regime, d);
        let reads = vocabulary.reads(d);
        if let Some(read) = reads.iter().find(|read| !capabilities.contains(*read)) {
            return Err(CompositionError::ReadOutsideRegime {
                kind,
                target: target_field,
                read,
                regime: regime.name,
            });
        }
        let mut parameters = TypedParameterSet::default();
        for name in vocabulary.parameter_names(d) {
            match SourceParameter::parse(&name) {
                SourceParameter::User(name) => {
                    parameters.0.insert(SourceParameter::User(name));
                }
                reserved => {
                    return Err(CompositionError::ReservedParameter {
                        kind,
                        target: target_field,
                        parameter: reserved,
                    });
                }
            }
        }
        Ok(Self {
            target,
            reads,
            parameters,
        })
    }

    /// hold a built contribution to this signature: the output count equals
    /// the target's component count, the graph binds nothing outside its
    /// scalar leaves, and every leaf is a read or a parameter the signature
    /// admits. returns the observed effects with the leaves in the program's
    /// first-mention order; `kind` and `target_name` label the evidence of a
    /// rejection.
    pub fn admit(
        &self,
        kind: SourceKind,
        target_name: &'static str,
        built: &SourceProgram,
    ) -> Result<SourceContributionEffects, CompositionError> {
        let expected = self.target.components().len();
        if built.outputs().len() != expected {
            return Err(CompositionError::ComponentArity {
                kind,
                target: target_name,
                expected,
                got: built.outputs().len(),
            });
        }
        if let Some(witness) = early_materialization(built) {
            return Err(CompositionError::EarlyMaterialization {
                kind,
                target: target_name,
                witness,
            });
        }

        let mut reads = Vec::new();
        let mut parameters = Vec::new();
        for name in built.params() {
            if let Some(read) = Read::parse(name) {
                if !self.reads.contains(read) {
                    return Err(CompositionError::UndeclaredRead {
                        kind,
                        target: target_name,
                        read,
                    });
                }
                reads.push(read);
                continue;
            }
            let parameter = SourceParameter::parse(name);
            if !self.parameters.contains(&parameter) {
                return Err(CompositionError::UndeclaredParameter {
                    kind,
                    target: target_name,
                    parameter,
                });
            }
            parameters.push(parameter);
        }
        Ok(SourceContributionEffects {
            target: self.target.clone(),
            reads,
            parameters,
        })
    }
}

#[cfg(test)]
mod tests;

// =============================================================================
// the contribution door: the required failures, from both construction
// surfaces. a config source is lowered by `expr_bridge` and held to the
// declaration its frontend context granted; a rust source is held to the
// vocabulary it carries. both reach `admit_user_contribution`, which holds the
// declaration inside the regime and the program inside the declaration.
// =============================================================================

#[cfg(test)]
mod contribution_door;
