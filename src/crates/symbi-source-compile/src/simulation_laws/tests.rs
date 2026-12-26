// =============================================================================
// tests.rs
//
// simulation laws checks.
//
// usage:
//   cargo test -p symbi-source-compile --lib tests::
// =============================================================================

use super::*;

use crate::source_spec::source_params::{Axis, ReadFamily};

use crate::source_spec::user_params::{UserParam, UserVocabulary};

use crate::source_spec::{
    gravity_params, point_mass_gravity_sources, rigid_body_penalty_sources,
    spherical_geometric_sources,
};

use symbi_hydro::regime_spec::{ISO_NEWTONIAN_SPEC, NEWTONIAN_SPEC};

use symbi_ir::FieldRef;

// a no-op builder satisfying the SourceSpec type for the rejection tests;
// validate() catches the error ahead of any build_source call.
fn bogus_builder(_d: usize) -> crate::source_spec::SourceProgram {
    crate::source_spec::SourceProgram::trace(|_cx| Vec::new())
}

// ----- composability across regimes ------------------------------------

// ----- build_total_source: splice + additive composition --------------

/// helper: evaluate one output of a SourceProgram at f64 against a list
/// of (param_name, value) pairs.
fn eval_built(built: &SourceProgram, output: symbi_ir::NodeId, values: &[(&str, f64)]) -> f64 {
    use symbi_ir::backends::interp::{Backend, Cpu};

    use symbi_ir::passes::scalarize::scalarize;
    let lowered = scalarize(&built.graph(), output, "total_source");
    let inputs: Vec<f64> = built
        .params()
        .iter()
        .map(|pname| {
            values
                .iter()
                .find(|(n, _)| *n == pname.as_str())
                .map(|(_, v)| *v)
                .unwrap_or_else(|| panic!("eval_built: missing param '{pname}'"))
        })
        .collect();
    Cpu.eval_elemental(&lowered, &inputs)[0]
}

// ----- the contribution law: what the checked fold rejects ------------

/// a gravity-kind builder that reads a velocity component the 2D grid lacks.
fn reads_off_grid_axis(_d: usize) -> SourceProgram {
    SourceProgram::trace(|cx| {
        let rho = cx.scalar("rho");
        let stray = cx.scalar("vel_5");
        vec![rho * stray, rho]
    })
}

/// a geometric-kind builder that reaches for gravity's mass parameter.
fn metric_source_declaring_gm(_d: usize) -> SourceProgram {
    SourceProgram::trace(|cx| {
        let pre = cx.scalar("pre");
        let gm = cx.scalar("gm");
        vec![pre * gm, pre]
    })
}

/// a user builder whose own parameter is spelled with gravity's reserved name.
fn user_source_aliasing_gm(_d: usize) -> SourceProgram {
    SourceProgram::trace(|cx| {
        let rho = cx.scalar("rho");
        let gm = cx.scalar("gm");
        vec![rho * gm, rho * gm]
    })
}

/// the vocabulary that builder declares: it believes `gm` is its own scalar.
const ALIASING_GM: UserVocabulary = UserVocabulary::Families {
    reads: &[ReadFamily::Rho],
    parameters: &[UserParam::Scalar("gm")],
};

/// the vocabulary of a builder that reads density alone.
const READS_RHO: UserVocabulary = UserVocabulary::Families {
    reads: &[ReadFamily::Rho],
    parameters: &[],
};

/// a builder that binds the conserved density buffer directly instead of
/// reading the `rho` scalar the fold substitutes.
fn binds_a_buffer(_d: usize) -> SourceProgram {
    SourceProgram::trace(|cx| {
        let den = cx.field("den", FieldRef::cons_den());
        vec![den, den]
    })
}

/// a builder that seals its own graph output ahead of the fold.
fn seals_its_output(_d: usize) -> SourceProgram {
    SourceProgram::trace(|cx| {
        let rho = cx.scalar("rho");
        let out = rho * cx.lit(2.0);
        let node = out.node();
        cx.with_trace(|t| t.graph().set_output(node));
        vec![out, out]
    })
}

fn spec(
    kind: SourceKind,
    target_field: &'static str,
    build: fn(usize) -> SourceProgram,
) -> SourceSpec {
    SourceSpec {
        kind,
        target_field,
        build_source: build,
    }
}

mod builders;

mod composition;

mod parameters;
