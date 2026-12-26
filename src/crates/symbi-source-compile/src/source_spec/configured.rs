// =============================================================================
// configured.rs
//
// translate configured forces and cooling into source specifications.
//
// usage:
//   cargo check -p symbi-source-compile
// =============================================================================

use super::{Gv, SourceKind, SourceProgram, SourceSpec, law_params};

// =============================================================================
// section 5 — user-defined sources.
//
// **the openness proof.** the abstraction is genuinely open along the
// SourceKind axis: a user can add their own source physics by providing
// nothing more than an `fn(d) -> SourceProgram` builder, and the 5 strictness
// clauses are the complete set of constraints the framework imposes:
//
//   clause 1 (carrier-uniform) — compile-enforced. the builder can only
//             use `algebra::Op` primitives because that's what the Graph
//             builder API exposes.
//   clause 2 (typed target_field) — `SimulationLaws::validate` enforces
//             this against the regime's fields array.
//   clause 3 (branchless conditionals) — compile-enforced (the distinct
//             Numeric / OrderedNumeric bounds).
//   clause 4 (provenance) — preserved via `NodeAnnotation`.
//   clause 5 (geometric sources derived from the metric) — scoped to the
//             metric-derived overlays; user sources are external physics by
//             definition.
//
// any user source obeying the algebra::Op vocabulary slots into the
// framework as it stands. the abstraction is extensible to gravity,
// immersed bodies, and user-formulated source terms while staying
// strict in the carrier-uniform program.
//
// the example below — uniform external acceleration — covers the
// canonical "user wants constant gravity" case. it doubles as the test
// vehicle: a known-analytical source where the data form is unambiguous.
// =============================================================================

/// user-source parameter naming and the closed declaration a user source
/// carries. a leaf's identity comes from the framework vocabulary first —
/// `rho`, `vel_<k>`, `pre`, `x_<k>` are reads and the `gravity_params` /
/// `ib_params` names are those kinds' scalars — so a user parameter spelled
/// with a framework name resolves to the framework's parameter and fails the
/// user signature instead of aliasing the framework's leaf in a fold.
pub mod user_params {
    use super::super::source_params::ReadFamily;
    use crate::source_effects::TypedReadSet;

    /// the family name of the uniform external acceleration components.
    const G_EXT_FAMILY: &str = "g_ext";

    /// the uniform external acceleration vector, one scalar per axis.
    pub const G_EXT: UserParam = UserParam::PerAxis(G_EXT_FAMILY);

    /// uniform external acceleration vector component `g_ext_<k>`.
    pub fn g_ext(k: usize) -> String {
        format!("{G_EXT_FAMILY}_{k}")
    }

    /// one scalar parameter family a user source owns.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum UserParam {
        /// a single scalar leaf with this name.
        Scalar(&'static str),
        /// one leaf per grid axis, `<name>_<k>` for `k < d`.
        PerAxis(&'static str),
    }

    impl UserParam {
        /// the leaf names this family holds at dimension `d`.
        pub fn names(self, d: usize) -> Vec<String> {
            match self {
                UserParam::Scalar(name) => vec![name.to_string()],
                UserParam::PerAxis(family) => (0..d).map(|k| format!("{family}_{k}")).collect(),
            }
        }
    }

    /// the prefix of a configured source's numbered scalar leaves: the
    /// serialized dag's `PARAMETER` node `param_idx = k` lowers to `p{k}`.
    pub const NUMBERED_PREFIX: &str = "p";

    /// the numbered scalar leaf a configured source's parameter `idx` lowers
    /// to, inside a collection whose parameter numbering starts this source at
    /// `first`.
    pub fn numbered(first: usize, idx: usize) -> String {
        format!("{NUMBERED_PREFIX}{}", first + idx)
    }

    /// the closed declaration a user source carries, in the two forms a
    /// declaration takes. the built program is held to exactly this
    /// vocabulary, and the vocabulary itself is held inside the reads the
    /// regime can supply.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub enum UserVocabulary {
        /// a source written in rust: the read families it observes and the
        /// scalar families it owns, dimension-generic, expanded at the grid's
        /// axes when the signature is taken.
        Families {
            reads: &'static [ReadFamily],
            parameters: &'static [UserParam],
        },
        /// a source loaded from a config: the typed reads its frontend context
        /// granted, at their concrete axes, and the parameter indices it
        /// granted, which lower to `p{first + idx}`. `first` is the source's
        /// offset inside a collection whose parameter indices are global.
        Granted {
            reads: TypedReadSet,
            first: usize,
            parameters: Vec<usize>,
        },
    }

    impl UserVocabulary {
        /// the vocabulary of a source that observes nothing and owns no
        /// scalar (a constant source).
        pub const EMPTY: Self = Self::Families {
            reads: &[],
            parameters: &[],
        };

        /// the reads this declaration holds at dimension `d`.
        pub fn reads(&self, d: usize) -> TypedReadSet {
            match self {
                Self::Families { reads, .. } => {
                    reads.iter().flat_map(|family| family.reads(d)).collect()
                }
                Self::Granted { reads, .. } => reads.clone(),
            }
        }

        /// the scalar leaf names this declaration owns at dimension `d`.
        pub fn parameter_names(&self, d: usize) -> Vec<String> {
            match self {
                Self::Families { parameters, .. } => parameters
                    .iter()
                    .flat_map(|family| family.names(d))
                    .collect(),
                Self::Granted {
                    first, parameters, ..
                } => parameters
                    .iter()
                    .map(|&idx| numbered(*first, idx))
                    .collect(),
            }
        }
    }
}

/// the universal user-source constructor — wrap any
/// `fn(d) -> SourceProgram` builder into a `SourceSpec` together with the
/// closed vocabulary its program is held to. the composition layer checks the
/// built program against the vocabulary at every dimension and rejects an
/// undeclared read or parameter with the offending leaf named.
///
/// usage:
///   ```ignore
///   fn my_cooling_source(d: usize) -> SourceProgram { ... }
///   const COOLING: UserVocabulary = UserVocabulary::Families {
///       reads: &[ReadFamily::Rho, ReadFamily::Pre],
///       parameters: &[UserParam::Scalar("lambda_0")],
///   };
///   let cooling = user_defined_source("nrg", COOLING, my_cooling_source);
///   let sim = SimulationLaws::new(&NEWTONIAN_SPEC).with_user(vec![cooling]);
///   sim.validate()?;
///   ```
pub fn user_defined_source(
    target_field: &'static str,
    vocabulary: user_params::UserVocabulary,
    builder: fn(usize) -> SourceProgram,
) -> SourceSpec {
    SourceSpec {
        kind: SourceKind::UserDefined(vocabulary),
        target_field,
        build_source: builder,
    }
}

// =============================================================================
// axiomatic user sources — the field/law split (the surface that admits only consistent sources).
//
// `user_defined_source` lets a user write raw conservative components into a target field —
// flexible, and it leaves the momentum-energy consistency to the user: raw components can
// deposit energy that no force did work to supply. these constructors close that: the user
// supplies a free field as a lowered `SourceProgram` — an acceleration `a(x,t)` or a cooling
// rate `Lambda(x,t)`, bridged from a serialized DAG via `expr_bridge` — and the framework wraps
// it in the conservation law. the framework alone writes S_mom / S_nrg, so the work-energy
// coupling `S_nrg = rho*(a.v)` is correct by construction; the consistent source is the only
// expressible one.
//
// the wrapping is the carrier-generic conservation lift (`source_term::force_*` / `cooling` /
// `relax_*`), traced at S=Gv here. this is the elegance: the lift is written once over
// `S: Scalar` and shared by the built-in sources (`UniformAccel`, `PointMassGravity`, which
// supply `a` in Rust) and these user sources (which supply `a` as the spliced DAG). so the
// law is f64==Gv by construction — the single lift is the sole author of the graph, so the
// traced expression is the f64 reference, closing the bug class where a hand-built `Op` graph
// computes something else. a force contributes to two fields, built as two `SourceProgram`s
// (momentum + energy) tracing the same lift over the same field `a` — the structural reason the
// energy source stays in step with the momentum source.
// =============================================================================

// standalone source construction is `SourceProgram::trace` (the closure runs
// inside a fresh isolated trace, so a builder works both at config time and
// partway through the godunov trace); a spliced user field enters the active
// trace through `cx.splice_source_as_scalars`, which binds each of the
// field's params to a same-named scalar leaf — a param shared with the lift
// (e.g., the field also reads `rho`) dedups onto the lift's leaf, the same
// runtime scalar.

/// the axiomatic force-momentum source: `S_mom_k = rho * a_k`, where `a` is the user's
/// D-output acceleration field. target field `"mom"` (D outputs). pair with
/// [`user_force_energy_source`] for the energy half — both trace the same lift over the same
/// `a`, so the work-energy coupling holds identically.
pub fn user_force_momentum_source(accel: &SourceProgram, d: usize) -> SourceProgram {
    assert_eq!(
        accel.outputs().len(),
        d,
        "user_force_momentum_source: acceleration field must have D = {d} outputs, got {}",
        accel.outputs().len(),
    );
    SourceProgram::trace(|cx| {
        let rho = cx.scalar(law_params::RHO);
        let a = cx.splice_source_as_scalars(accel);
        symbi_hydro::source_term::force_momentum(rho, &a)
    })
}

/// the axiomatic force-energy source: `S_nrg = rho * (a . v)` — the work the force does,
/// derived from the same acceleration field `a` the momentum source uses. target field
/// `"nrg"` (1 output). energy regimes only — an iso regime carries momentum alone, so the
/// momentum source stands by itself there.
pub fn user_force_energy_source(accel: &SourceProgram, d: usize) -> SourceProgram {
    assert_eq!(
        accel.outputs().len(),
        d,
        "user_force_energy_source: acceleration field must have D = {d} outputs, got {}",
        accel.outputs().len(),
    );
    SourceProgram::trace(|cx| {
        let rho = cx.scalar(law_params::RHO);
        let vel: Vec<Gv> = (0..d).map(|k| cx.scalar(&law_params::vel(k))).collect();
        let a = cx.splice_source_as_scalars(accel);
        vec![symbi_hydro::source_term::force_energy(rho, &vel, &a)]
    })
}

/// rotating-frame momentum source for constant rotation about the z axis. the
/// field is `[omega, origin_x, origin_y]`; position and velocity come from the
/// evolving cell state, so this source composes with independent buffer sponges.
pub fn user_rotating_frame_momentum_source(field: &SourceProgram, d: usize) -> SourceProgram {
    assert_eq!(field.outputs().len(), 3);
    SourceProgram::trace(|cx| {
        let rho = cx.scalar(law_params::RHO);
        let position: Vec<Gv> = (0..d).map(|kk| cx.scalar(&format!("x_{kk}"))).collect();
        let vel: Vec<Gv> = (0..d).map(|kk| cx.scalar(&law_params::vel(kk))).collect();
        let values = cx.splice_source_as_scalars(field);
        let accel = symbi_hydro::source_term::rotating_frame_acceleration(
            &position, &vel, values[0], values[1], values[2],
        );
        symbi_hydro::source_term::force_momentum(rho, &accel)
    })
}

/// rotating-frame work term derived from the same acceleration as the momentum
/// source, so energy and momentum stay in step.
pub fn user_rotating_frame_energy_source(field: &SourceProgram, d: usize) -> SourceProgram {
    assert_eq!(field.outputs().len(), 3);
    SourceProgram::trace(|cx| {
        let rho = cx.scalar(law_params::RHO);
        let position: Vec<Gv> = (0..d).map(|kk| cx.scalar(&format!("x_{kk}"))).collect();
        let vel: Vec<Gv> = (0..d).map(|kk| cx.scalar(&law_params::vel(kk))).collect();
        let values = cx.splice_source_as_scalars(field);
        let accel = symbi_hydro::source_term::rotating_frame_acceleration(
            &position, &vel, values[0], values[1], values[2],
        );
        vec![symbi_hydro::source_term::force_energy(rho, &vel, &accel)]
    })
}

/// the axiomatic cooling source: `S_nrg = -Lambda`, where `Lambda` is the user's 1-output
/// rate field — an energy sink; momentum and mass pass through unchanged. target field `"nrg"`.
pub fn user_cooling_source(rate: &SourceProgram, _d: usize) -> SourceProgram {
    assert_eq!(
        rate.outputs().len(),
        1,
        "user_cooling_source: cooling rate field must have 1 output, got {}",
        rate.outputs().len(),
    );
    SourceProgram::trace(|cx| {
        let lambda = cx.splice_source_as_scalars(rate);
        vec![symbi_hydro::source_term::cooling(lambda[0])]
    })
}
