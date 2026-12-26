// =============================================================================
// simulation_laws.rs
//
// `SimulationLaws` — the runtime composition layer for the spec table. bundles
// a `RegimeSpec` (the intrinsic conservation laws) with the per-kind overlay
// source lists (geometric / gravity / IB / user). validates the composition
// against the 5 strictness clauses + provides the additive iterator that the
// substrate kernel emitter consumes.
//
// the additive RHS:
//
//   partial_t U = -div(F_intrinsic(U))
//           + sum_geometric S_g(U)
//           + sum_gravity S_grav(U)
//           + sum_ib S_ib(U)
//           + sum_user S_user(U)
//
// composition is **purely additive** (A1's commutative + associative `Add`),
// so the order of overlay kinds is documentation only. but the
// runtime exposes a stable iteration order — geometric, gravity, IB, user —
// so audit-mode source-map entries are deterministic.
//
// **the layer's scope:**
//   - a structural validator + a runtime-ready additive iterator. proves
//     that the spec-as-data tables compose correctly under the 5 clauses.
//   - the *contract* the substrate kernel emitter consumes; that separate
//     layer walks `sources_for(field)` to build the per-field flux + source
//     kernel.
//
// usage:
//   use symbi_hydro::{NEWTONIAN_SPEC, spherical_geometric_sources,
//                     point_mass_gravity_sources, SimulationLaws};
//
//   let sim = SimulationLaws::new(&NEWTONIAN_SPEC)
//       .with_geometric(spherical_geometric_sources(3))
//       .with_gravity(point_mass_gravity_sources(3, true));
//   sim.validate()?;                          // clause-2 cross-check
//   for s in sim.sources_for("mom") { ... }   // additive accumulator
// =============================================================================

mod errors;
pub use errors::CompositionError;

use std::collections::HashSet;

use symbi_ir::SourceProgram;

use crate::source_effects::{
    SourceContributionEffects, SourceParameter, SourceTarget, common_target, early_materialization,
    is_energy_target,
};

use crate::source_spec::source_params::Read;

use crate::source_spec::{SourceKind, SourceSpec};

use symbi_hydro::regime_spec::RegimeSpec;

/// **fused-source family**: a runtime declaration of a
/// family of `SourceSpec` overlays that has a single corresponding AOT-baked
/// fused godunov kernel (see `symbi-aot/build.rs::gen_godunov_euler_fused`).
/// the family knows three things: which AOT slug it maps to (`source_id`),
/// the parameter values for the family's runtime scalars (`g_ext_k`, `gm`,
/// `xm_k`, ...), and a `SourceSpec` list it expands to for the additive
/// composition layer's validation pass.
///
/// the canonical conversion is `into_binding_pair(d)`, which returns the
/// `(source_id, scalar_pairs)` tuple the substrate's `FusedSourceBinding`
/// constructor accepts. when SimulationLaws holds zero fused families the
/// derivation yields `None` and the substrate routes to the unfused kernel.
/// a fused-source family captures the physics identity of an
/// overlay (uniform external acceleration, point-mass gravity, ...), leaving
/// regime-specific concerns to the regime. `has_energy` is determined by the
/// regime the family composes with (`SimulationLaws::with_fused_family` reads
/// it off `self.regime.has_energy`), so the same `UniformAcceleration` family
/// composes correctly with iso (mom-only) and with adiabatic / rhd / rmhd
/// (mom + nrg) — one declaration, every regime.
#[derive(Clone, Debug)]
pub enum FusedSourceFamily {
    /// **uniform external acceleration** family. AOT slug: `"uniform_accel"`.
    /// declares per-axis `g_ext_k` scalars (k = 0..D).
    UniformAcceleration { g_ext: Vec<f64> },
    /// **point-mass gravity** family — the canonical accretion-disk gravity
    /// from a single Plummer-softened point mass at fixed position `xm`. AOT slug:
    /// `"point_mass_grav"`. declares `gm` + per-axis `xm_k` + the softening length
    /// `eps` scalars; the spec's `x_k` Params bind to the in-kernel cell centroid
    /// `eps = 0` recovers the bare `1/r^3` point particle.
    PointMassGravity { gm: f64, xm: Vec<f64>, eps: f64 },
}

impl FusedSourceFamily {
    /// the AOT-kernel slug this family corresponds to. must match the suffix
    /// `symbi-aot/build.rs::gen_godunov_euler_fused` emits for the family.
    pub fn source_id(&self) -> &'static str {
        match self {
            Self::UniformAcceleration { .. } => "uniform_accel",
            Self::PointMassGravity { .. } => "point_mass_grav",
        }
    }

    /// the `(scalar_name, value)` pairs the AOT kernel expects, in the spec's
    /// declared param order. caller decides how to consume them — typically
    /// they pass into `FusedSourceBinding::new(source_id, &pairs[..])`.
    pub fn scalar_pairs(&self) -> Vec<(String, f64)> {
        match self {
            Self::UniformAcceleration { g_ext, .. } => g_ext
                .iter()
                .enumerate()
                .map(|(k, g)| (format!("g_ext_{k}"), *g))
                .collect(),
            Self::PointMassGravity { gm, xm, eps } => {
                let mut pairs: Vec<(String, f64)> = xm
                    .iter()
                    .enumerate()
                    .map(|(k, x)| (format!("xm_{k}"), *x))
                    .collect();
                pairs.push(("gm".to_string(), *gm));
                pairs.push(("eps".to_string(), *eps));
                pairs
            }
        }
    }

    /// the canonical (source_id, scalar_pairs) bundle the substrate
    /// `FusedSourceBinding::new(source_id, &pairs)` consumes. one-call
    /// derivation of "what AOT kernel + what scalar values" from a runtime
    /// family declaration.
    pub fn into_binding_pair(&self) -> (&'static str, Vec<(String, f64)>) {
        (self.source_id(), self.scalar_pairs())
    }

    /// the `SourceSpec` list this family expands to — feeds the additive
    /// composition validator + the AOT build-time codegen. `d` = grid
    /// dimension (each `build_source` is dimension-generic). `has_energy`
    /// comes from the parent regime; the family declaration leaves it unset — the same
    /// `UniformAcceleration` declaration composes with iso (mom-only) and
    /// adiabatic / rhd / rmhd (mom + nrg) by varying just this flag.
    pub fn to_source_specs(&self, d: usize, has_energy: bool) -> Vec<SourceSpec> {
        match self {
            Self::UniformAcceleration { .. } => {
                crate::source_spec::uniform_acceleration_sources(d, has_energy)
            }
            Self::PointMassGravity { .. } => {
                crate::source_spec::point_mass_gravity_sources(d, has_energy)
            }
        }
    }
}

// =============================================================================
// Overlay — the readable composition surface over the source monoid
// =============================================================================

/// the user-facing **source overlay**: a value in the additive source monoid
/// (A1's commutative `Add`, identity `Overlay::none()`). carries two payloads:
///
///   - `fused`: physics families with an AOT-baked fused godunov kernel
///     (`point_mass`, `uniform_accel`). the substrate prefers these — proven
///     bit-for-bit equivalent to the additive pass (see
///     `godunov_with_fused_source::fused_stage_equals_plain_plus_additive_pass`).
///   - `specs`: non-fused additive sources, run through the per-stage
///     `source_apply` pass. (none ship as built-ins; the channel exists
///     for the general path + user-defined expression sources.)
///
/// `a + b` concatenates both payloads — purely additive, so the source set is
/// order-independent. caveat: the substrate consumes the first fused family
/// (`derive_fused_binding`); composing two fused families needs either a
/// composite AOT slug or the additive pass for the 2nd+ — until then, the order
/// of two fused families is observable. one fused family + N additive specs is
/// fully general.
#[derive(Clone, Debug, Default)]
pub struct Overlay {
    pub fused: Vec<FusedSourceFamily>,
    pub specs: Vec<SourceSpec>,
}

impl Overlay {
    /// the monoid identity — an empty overlay. `x + Overlay::none() == x`.
    pub fn none() -> Self {
        Self::default()
    }
}

impl std::ops::Add for Overlay {
    type Output = Overlay;
    /// the monoid operation: concatenate both payloads.
    fn add(mut self, mut rhs: Overlay) -> Overlay {
        self.fused.append(&mut rhs.fused);
        self.specs.append(&mut rhs.specs);
        self
    }
}

/// **point-mass gravity** overlay — Plummer-softened gravity from a single mass `gm` at fixed
/// position `xm`, softening length `eps` (pass `eps = 0` for the bare point particle). fused
/// (AOT slug `point_mass_grav`).
pub fn point_mass(gm: f64, xm: Vec<f64>, eps: f64) -> Overlay {
    Overlay {
        fused: vec![FusedSourceFamily::PointMassGravity { gm, xm, eps }],
        specs: Vec::new(),
    }
}

/// **uniform external acceleration** overlay — a constant per-axis body force
/// `g_ext`. fused (AOT slug `uniform_accel`).
pub fn uniform_accel(g_ext: Vec<f64>) -> Overlay {
    Overlay {
        fused: vec![FusedSourceFamily::UniformAcceleration { g_ext }],
        specs: Vec::new(),
    }
}

/// the runtime composition of intrinsic laws + overlay sources for one
/// simulation. construction is fluent: start with `SimulationLaws::new(regime)`
/// and add overlays via the `with_*` builders. validation runs separately
/// so the structural composition can be inspected before the cross-checks.
///
/// `fused_families` declares which AOT-baked fused
/// kernel families this simulation wants the substrate to use. each family
/// resolves to a `FusedSourceBinding` via `derive_fused_binding(d)`.
#[derive(Clone, Debug)]
pub struct SimulationLaws<'a> {
    pub regime: &'a RegimeSpec,
    pub geometric: Vec<SourceSpec>,
    pub gravity: Vec<SourceSpec>,
    pub ib: Vec<SourceSpec>,
    pub user: Vec<SourceSpec>,
    /// the AOT-fused source families bound for this
    /// simulation. typically one family (e.g., uniform_accel) — but the
    /// derivation accepts more for composite slugs (e.g.
    /// `"uniform_accel_pointmass"`). the substrate consumes the first
    /// family via `derive_fused_binding(d)`.
    pub fused_families: Vec<FusedSourceFamily>,
}

impl<'a> SimulationLaws<'a> {
    /// start a new composition rooted at the given regime. all overlay lists
    /// are empty; add them via the `with_*` builders below.
    pub fn new(regime: &'a RegimeSpec) -> Self {
        Self {
            regime,
            geometric: Vec::new(),
            gravity: Vec::new(),
            ib: Vec::new(),
            user: Vec::new(),
            fused_families: Vec::new(),
        }
    }

    pub fn with_geometric(mut self, sources: Vec<SourceSpec>) -> Self {
        self.geometric = sources;
        self
    }
    pub fn with_gravity(mut self, sources: Vec<SourceSpec>) -> Self {
        self.gravity = sources;
        self
    }
    pub fn with_ib(mut self, sources: Vec<SourceSpec>) -> Self {
        self.ib = sources;
        self
    }
    pub fn with_user(mut self, sources: Vec<SourceSpec>) -> Self {
        self.user = sources;
        self
    }

    /// append a fused-source family to this simulation's
    /// runtime declaration. `has_energy` is taken from `self.regime.has_energy` —
    /// the family is a regime-independent physics declaration, the regime
    /// determines whether the energy-side overlay applies. the substrate picks
    /// this up via `derive_fused_binding()` and routes the godunov kernel
    /// through the AOT-baked fused variant. also appends the family's expanded
    /// `SourceSpec` list to the appropriate overlay bucket so the additive
    /// composition validator sees them — one declaration, every layer consistent.
    pub fn with_fused_family(mut self, family: FusedSourceFamily, d: usize) -> Self {
        let specs = family.to_source_specs(d, self.regime.has_energy);
        match &family {
            // uniform_accel is conceptually a user-defined external force,
            // bucketed under the `user` overlay list for validation.
            FusedSourceFamily::UniformAcceleration { .. } => {
                self.user.extend(specs);
            }
            // point-mass gravity is the gravity overlay bucket.
            FusedSourceFamily::PointMassGravity { .. } => {
                self.gravity.extend(specs);
            }
        }
        self.fused_families.push(family);
        self
    }

    /// **the composition surface** — fold an `Overlay` (a value in the source
    /// monoid) into these laws. subsumes the `with_*` family setters: each
    /// fused family routes through `with_fused_family` (bucketing + AOT
    /// derivation), each non-fused spec is bucketed by its own `SourceKind`.
    /// `d` = grid dimension (the fused families expand their specs at `d`).
    ///
    ///   let laws = SimulationLaws::new(&SPEC)
    ///       .with(point_mass(gm, xm) + uniform_accel(g), d);
    pub fn with(mut self, overlay: Overlay, d: usize) -> Self {
        for family in overlay.fused {
            self = self.with_fused_family(family, d);
        }
        for spec in overlay.specs {
            match &spec.kind {
                SourceKind::Geometric => self.geometric.push(spec),
                SourceKind::Gravity => self.gravity.push(spec),
                SourceKind::ImmersedBody => self.ib.push(spec),
                SourceKind::UserDefined(_) => self.user.push(spec),
            }
        }
        self
    }

    /// derive the canonical (source_id, scalar_pairs)
    /// bundle the substrate's `FusedSourceBinding::new(source_id, &pairs)`
    /// consumes — or `None` when no family is configured (the substrate
    /// then routes through the unfused godunov, the prior default).
    ///
    /// this picks the first family in `fused_families`; multi-family
    /// composite slugs (e.g., `"uniform_accel_pointmass"`) require a larger
    /// AOT bake-matrix. a SimulationLaws with two families trips a
    /// `debug_assert`, so a dropped family is reported.
    pub fn derive_fused_binding(&self) -> Option<(&'static str, Vec<(String, f64)>)> {
        debug_assert!(
            self.fused_families.len() <= 1,
            "SimulationLaws::derive_fused_binding: only the first of {} fused families is used \
             until the AOT layer grows composite-family slugs",
            self.fused_families.len(),
        );
        self.fused_families.first().map(|f| f.into_binding_pair())
    }

    /// iterate all overlay sources in additive-composition order (geometric,
    /// gravity, IB, user). the substrate emitter walks this to build the
    /// per-field source accumulator.
    pub fn overlays(&self) -> impl Iterator<Item = &SourceSpec> {
        self.geometric
            .iter()
            .chain(self.gravity.iter())
            .chain(self.ib.iter())
            .chain(self.user.iter())
    }

    /// iterate every overlay source whose `target_field` matches `field`.
    /// the substrate emitter uses this to build the additive contribution
    /// to that conserved field's RHS.
    pub fn sources_for<'b>(&'b self, field: &'b str) -> impl Iterator<Item = &'b SourceSpec> + 'b {
        self.overlays().filter(move |s| s.target_field == field)
    }

    /// the set of conserved field names any overlay contributes to. used by
    /// the emitter to decide which fields need source-term computation
    /// kernels at all (vs. fields whose RHS is pure divergence).
    pub fn fields_with_overlays(&self) -> HashSet<&'static str> {
        self.overlays().map(|s| s.target_field).collect()
    }

    /// build one combined source graph for `field` — the additive sum of
    /// every overlay's contribution. returns `None` when no overlay targets
    /// the field (the substrate emitter skips source-term computation for
    /// that field's RHS).
    ///
    /// **the additive composition contract** (A1's commutative + associative
    /// `Add` made structural):
    ///   - each source builder is invoked at dimension `d` to produce its
    ///     standalone `SourceProgram`;
    ///   - every overlay is spliced into one shared trace, with params bound
    ///     to same-named scalar leaves (so two overlays declaring `rho` share
    ///     one leaf, and the param ordering in the returned manifest is
    ///     "order of first mention");
    ///   - corresponding-component outputs are summed across sources;
    ///   - the result's `outputs.len()` equals the field-component count
    ///     of the first overlay (every overlay targeting one field must
    ///     emit the same component count — the validator enforces this).
    ///
    /// the splice supports the algebraic Op subset the source builders emit
    /// (constants, params, elementwise arithmetic, transcendentals, select);
    /// the source layer lowers through that subset alone, and a source
    /// reaching beyond it would need the splice extended to match.
    ///
    /// the infallible door over [`Self::compose_source`]: panics on a fold that
    /// breaks the contribution law (mixed targets, an undeclared leaf, an
    /// early materialization, a component-count mismatch).
    pub fn build_total_source(&self, field: &str, d: usize) -> Option<SourceProgram> {
        self.compose_source(field, d)
            .unwrap_or_else(|e| panic!("build_total_source: field '{field}': {e:?}"))
    }

    /// the checked additive fold for `field`. every overlay is built at `d` and
    /// held to the signature its provenance derives (`SourceSpec::signature`),
    /// yielding its observed effects ([`SourceContributionEffects`]): the fold
    /// is rejected when the contributions disagree on the typed target, when
    /// one observes a read or parameter outside its signature, or when one
    /// binds a buffer of its own ahead of the fold. the composed program is
    /// the unchecked sum, byte for byte: the overlays are spliced in overlay
    /// order and its param manifest is the first-mention order across them.
    pub fn compose_source(
        &self,
        field: &str,
        d: usize,
    ) -> Result<Option<SourceProgram>, CompositionError> {
        let sources: Vec<&SourceSpec> = self.sources_for(field).collect();
        if sources.is_empty() {
            return Ok(None);
        }
        let built: Vec<SourceProgram> = sources
            .iter()
            .map(|source| (source.build_source)(d))
            .collect();
        let contributions = sources
            .iter()
            .zip(&built)
            .map(|(source, program)| {
                SourceContributionEffects::derive(source, program, self.regime, d)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let target = common_target(&contributions)?;

        let program = fold_additive(field, &built);
        // the fold materializes once: one output root per target component,
        // every leaf a scalar the consumer binds.
        assert_eq!(
            program.outputs().len(),
            target.components().len(),
            "compose_source: field '{field}' folds to {} roots for a {}-component target",
            program.outputs().len(),
            target.components().len(),
        );
        assert!(
            early_materialization(&program).is_none(),
            "compose_source: field '{field}' folded program binds outside its scalar leaves",
        );
        Ok(Some(program))
    }
}

/// the additive fold: splice every built overlay into one trace as scalar
/// leaves (shared names dedup onto one leaf, first mention fixes the manifest
/// order) and sum corresponding components in overlay order.
fn fold_additive(field: &str, built: &[SourceProgram]) -> SourceProgram {
    SourceProgram::trace(|cx| {
        let mut acc: Option<Vec<_>> = None;
        for program in built {
            let outs = cx.splice_source_as_scalars(program);
            acc = Some(match acc {
                None => outs,
                Some(prev) => {
                    assert_eq!(
                        prev.len(),
                        outs.len(),
                        "build_total_source: overlays for field '{field}' must \
                         emit the same component count (got {} vs {})",
                        prev.len(),
                        outs.len(),
                    );
                    prev.into_iter().zip(outs).map(|(a, b)| a + b).collect()
                }
            });
        }
        acc.expect("non-empty sources guaranteed above")
    })
}

impl<'a> SimulationLaws<'a> {
    /// validate the composition against the 5 strictness clauses (those
    /// checkable at the structural layer; clauses 1 & 3 are
    /// compile-enforced and graph-witnessed by the source builders).
    ///
    /// returns `Err(CompositionError)` if:
    ///   - a source targets a field not in the regime's `fields` array
    ///     (clause 2 — typed `target_field`);
    ///   - a source targets `nrg` on an isothermal regime (clause 2's iso
    ///     special case — `has_energy=false` must drop nrg overlays);
    ///   - the regime's own laws table targets a field not in `fields`
    ///     (regime-internal consistency).
    pub fn validate(&self) -> Result<(), CompositionError> {
        let known_fields: HashSet<&'static str> =
            self.regime.fields.iter().map(|f| f.name).collect();

        // every regime law targets a field declared in regime.fields.
        for law in self.regime.laws {
            if !known_fields.contains(law.field) {
                return Err(CompositionError::UnknownLawField {
                    regime: self.regime.name,
                    field: law.field,
                });
            }
        }

        // every overlay source targets a known field — and isothermal
        // regimes reject nrg-targeted overlays specifically. the iso check
        // fires first so the diagnostic is the more specific
        // `EnergyOverlayOnIsothermal`; the generic
        // `UnknownTargetField` is preempted (iso's `nrg` is "unknown" by structure but
        // the user-facing reason is "iso has no energy equation").
        for source in self.overlays() {
            if !self.regime.has_energy && is_energy_target(source.target_field) {
                return Err(CompositionError::EnergyOverlayOnIsothermal {
                    kind: source.kind.clone(),
                    regime: self.regime.name,
                });
            }
            if !known_fields.contains(source.target_field) {
                return Err(CompositionError::UnknownTargetField {
                    kind: source.kind.clone(),
                    target: source.target_field,
                    regime: self.regime.name,
                });
            }
        }

        Ok(())
    }
}

// =============================================================================
// tests — composition + validation discipline.
// =============================================================================

#[cfg(test)]
mod tests;
