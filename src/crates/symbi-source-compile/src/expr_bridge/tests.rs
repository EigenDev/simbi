// =============================================================================
// tests.rs
//
// expr bridge checks.
//
// usage:
//   cargo test -p symbi-source-compile --lib tests::
// =============================================================================

use super::*;

use symbi_expr::dag::Dag;

use symbi_hydro::regime_spec::{ISO_NEWTONIAN_SPEC, NEWTONIAN_SPEC, RHD_SPEC, RMHD_SPEC};

use symbi_ir::NodeId;

use symbi_ir::backends::interp::{Backend, Cpu};

use symbi_ir::passes::scalarize::scalarize;

// ---- the axiomatic validation gate (build_user_source vs RegimeSpec) -------------------
// each ill-posed config must fail here (pre-attach), driven entirely by the regime's spec,
// ahead of any evolve step.

fn cfg_from(json: &str) -> symbi_expr::SourceConfig {
    symbi_expr::SourceConfig::from_json(json).expect("parse")
}

// extract the error message (SourceProgram lacks Debug, so this stands in for `unwrap_err`).
/// the ideal-gas law the fixtures below lower against. a sponge relaxes toward a
/// reference state expressed in primitives, so lowering one needs the conversion its
/// regime uses; every other source kind ignores the law and lowers identically with it.
fn fixture_law() -> symbi_hydro::state_law::StateLaw {
    symbi_hydro::state_law::StateLaw::newtonian(1.4)
}

/// the law matching `spec`'s regime. lowering rejects a law and a spec that disagree
/// about relativity, so a fixture that means to exercise some other rejection has to
/// hand over the law belonging to the regime it names.
fn law_for(spec: &symbi_hydro::regime_spec::RegimeSpec) -> symbi_hydro::state_law::StateLaw {
    if spec.is_relativistic {
        symbi_hydro::state_law::StateLaw::relativistic(
            1.4,
            symbi_hydro::state_law::Background::Minkowski,
        )
    } else {
        fixture_law()
    }
}

fn lower(
    cfg: &symbi_expr::SourceConfig,
    spec: &symbi_hydro::regime_spec::RegimeSpec,
) -> Result<AdmittedSources, String> {
    build_user_source_with_law(cfg, spec, Some(&law_for(spec)))
}

fn expect_err(
    cfg: &symbi_expr::SourceConfig,
    spec: &symbi_hydro::regime_spec::RegimeSpec,
) -> String {
    match lower(cfg, spec) {
        Err(e) => e,
        Ok(_) => panic!("expected the config to be rejected"),
    }
}

// ---- driven boundaries -----------------------------------------------

fn expect_boundary_err(
    cfg: &symbi_expr::SourceConfig,
    spec: &symbi_hydro::regime_spec::RegimeSpec,
) -> String {
    match build_boundary_dag(cfg, spec) {
        Err(e) => e,
        Ok(_) => panic!("expected build_boundary_dag to reject the config"),
    }
}

/// evaluate one output of a lowered SourceProgram on the CPU interpreter, binding params
/// by the declared (name -> value) map in manifest order.
fn eval_lowered(built: &SourceProgram, output: NodeId, values: &[(&str, f64)]) -> f64 {
    let lowered = scalarize(&built.graph(), output, "expr_bridge");
    let inputs: Vec<f64> = built
        .params()
        .iter()
        .map(|p| {
            values
                .iter()
                .find(|(n, _)| *n == p.as_str())
                .map(|(_, v)| *v)
                .unwrap_or_else(|| panic!("eval_lowered: missing param '{p}'"))
        })
        .collect();
    Cpu.eval_elemental(&lowered, &inputs)[0]
}

fn x3_unused() -> f64 {
    0.0
}

mod sources;

mod relaxation;

mod geometry;

mod boundary;
