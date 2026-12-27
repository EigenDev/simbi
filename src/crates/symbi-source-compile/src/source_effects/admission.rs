// =============================================================================
// admission.rs
//
// check declared field effects against source contributions.
//
// usage:
//   cargo check -p symbi-source-compile
// =============================================================================

use super::{
    CompositionError, FieldKind, HashSet, Op, Read, RegimeSpec, SourceKind, SourceParameter,
    SourceProgram, SourceSignature, SourceSpec, SourceTarget, UserVocabulary,
};

/// the effects observed on one admitted contribution. `target` is the intent
/// the contribution adds to; `reads` and `parameters` list the scalar leaves
/// the built program observes, in the program's first-mention order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceContributionEffects {
    pub target: SourceTarget,
    pub reads: Vec<Read>,
    pub parameters: Vec<SourceParameter>,
}

impl SourceContributionEffects {
    /// read the effects off a built contribution under the signature its spec
    /// derives on `regime` at dimension `d`. a user source goes through
    /// [`admit_user_contribution`]; a framework kind is held to the signature
    /// its parameter module fixes.
    pub fn derive(
        spec: &SourceSpec,
        built: &SourceProgram,
        regime: &RegimeSpec,
        d: usize,
    ) -> Result<Self, CompositionError> {
        match &spec.kind {
            SourceKind::UserDefined(vocabulary) => {
                admit_user_contribution(spec.target_field, built, vocabulary, regime, d)
            }
            kind => spec
                .signature(regime, d)?
                .admit(kind.clone(), spec.target_field, built),
        }
    }
}

/// the checked contribution door for a user source. holds `vocabulary` inside
/// the regime's capabilities and `built` inside `vocabulary`, for
/// `target_field` on `regime` at dimension `d`: the target resolves on the
/// regime, the declaration claims reads the regime binds and scalar names no
/// framework family owns, the output count equals the target's component
/// count, the graph binds nothing ahead of the fold, and every observed leaf
/// is a read or a parameter the declaration admits. returns the observed
/// effects; the composed program is untouched.
pub fn admit_user_contribution(
    target_field: &'static str,
    built: &SourceProgram,
    vocabulary: &UserVocabulary,
    regime: &RegimeSpec,
    d: usize,
) -> Result<SourceContributionEffects, CompositionError> {
    SourceSignature::of_user(target_field, vocabulary, regime, d)?.admit(
        SourceKind::UserDefined(vocabulary.clone()),
        target_field,
        built,
    )
}

/// source contributions that passed the contribution door, paired with the
/// conserved slot each adds to, in lowering order: a user source held to its
/// declaration through [`admit_user_contribution`], a framework kind held to
/// the signature its parameter module fixes. the runtime evaluator, the
/// substrate attach and the fused-kernel producers accept this value alone,
/// so a contribution reaches a kernel only after its signature held. built by
/// the crate's doors; a bare `(target, program)` list has no way in.
#[derive(Clone)]
pub struct AdmittedSources(Vec<(String, SourceProgram)>);

impl AdmittedSources {
    pub(crate) fn new(pairs: Vec<(String, SourceProgram)>) -> Self {
        Self(pairs)
    }

    /// the empty witness: a kernel with no source contribution to fuse.
    pub fn none() -> Self {
        Self(Vec::new())
    }

    /// check all contributions of one law on the same regime. each target
    /// has its own vocabulary. repeated targets add in declaration order
    /// and reach the evaluator as one program per field.
    pub fn admit_user_programs(
        programs: impl IntoIterator<Item = (&'static str, SourceProgram, UserVocabulary)>,
        regime: &RegimeSpec,
        d: usize,
    ) -> Result<Self, CompositionError> {
        let mut pairs = Vec::new();
        for (target, program, vocabulary) in programs {
            admit_user_contribution(target, &program, &vocabulary, regime, d)?;
            pairs.push((target.to_owned(), program));
        }
        Ok(Self::sum_targets(pairs)
            .expect("each admitted target has the component count fixed by this regime and dimension"))
    }

    /// admit declarative specs at dimension `d` on `regime`: each is built at
    /// `d` and held to the signature its kind derives. the bake-time door for
    /// the fused-kernel producers, which fold the built programs into the
    /// stage.
    pub fn admit_specs(
        specs: &[&SourceSpec],
        regime: &RegimeSpec,
        d: usize,
    ) -> Result<Self, CompositionError> {
        let mut pairs = Vec::with_capacity(specs.len());
        for spec in specs {
            let built = (spec.build_source)(d);
            SourceContributionEffects::derive(spec, &built, regime, d)?;
            pairs.push((spec.target_field.to_string(), built));
        }
        Ok(Self(pairs))
    }

    /// the admitted `(target, program)` pairs.
    pub fn pairs(&self) -> &[(String, SourceProgram)] {
        &self.0
    }

    /// the pairs in the borrowed shape the discretize attach consumes.
    pub fn refs(&self) -> Vec<(&str, &SourceProgram)> {
        self.0.iter().map(|(t, b)| (t.as_str(), b)).collect()
    }

    /// the admitted pairs by value, for a holder that stores them.
    pub fn into_pairs(self) -> Vec<(String, SourceProgram)> {
        self.0
    }
}

impl std::ops::Deref for AdmittedSources {
    type Target = [(String, SourceProgram)];
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<'a> IntoIterator for &'a AdmittedSources {
    type Item = &'a (String, SourceProgram);
    type IntoIter = std::slice::Iter<'a, (String, SourceProgram)>;
    fn into_iter(self) -> Self::IntoIter {
        self.0.iter()
    }
}

impl std::fmt::Debug for AdmittedSources {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list()
            .entries(
                self.0
                    .iter()
                    .map(|(target, built)| (target.as_str(), built.outputs().len())),
            )
            .finish()
    }
}

/// the fold law on targets: every contribution in an additive fold adds to one
/// typed target. returns that target; a fold whose contributions disagree is
/// rejected with both targets named.
pub fn common_target(
    contributions: &[SourceContributionEffects],
) -> Result<SourceTarget, CompositionError> {
    let (first, rest) = contributions
        .split_first()
        .expect("common_target: a fold holds at least one contribution");
    for other in rest {
        if other.target != first.target {
            return Err(CompositionError::MixedTargets {
                first: first.target.clone(),
                other: other.target.clone(),
            });
        }
    }
    Ok(first.target.clone())
}

/// a contribution's graph carries an effect the fold cannot substitute: a leaf
/// outside its scalar parameter list (a field buffer binding or a bare param), a
/// coordinate gather, or a sealed graph output. returns the witness, or `None`
/// for a pure contribution.
pub fn early_materialization(program: &SourceProgram) -> Option<String> {
    let scalars: HashSet<&str> = program.params().iter().map(String::as_str).collect();
    for (_, node, _) in program.graph().iter() {
        match &node.op {
            Op::Param(sym) if !scalars.contains(sym.as_str()) => {
                return Some(format!("buffer binding `{}`", sym.as_str()));
            }
            Op::LoadAt(sym, _) => return Some(format!("gather from `{}`", sym.as_str())),
            _ => {}
        }
    }
    if program.graph().output().is_some() {
        return Some("sealed graph output".to_string());
    }
    None
}

pub(super) fn component_count(kind: FieldKind, d: usize) -> usize {
    match kind {
        FieldKind::Scalar => 1,
        FieldKind::DimVector => d,
        FieldKind::FixedVector { components } => components as usize,
    }
}
