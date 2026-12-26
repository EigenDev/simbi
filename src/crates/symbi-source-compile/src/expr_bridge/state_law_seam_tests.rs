// =============================================================================
// state_law_seam_tests.rs
//
// state law seam tests checks for expr bridge.
//
// usage:
//   cargo test -p symbi-source-compile --lib state_law_seam_tests::
// =============================================================================

use super::*;
use symbi_hydro::state_law::{Background, StateLaw};

fn force_cfg() -> symbi_expr::SourceConfig {
    symbi_expr::SourceConfig::from_json(
        r#"{"kind":"force","dim":1,"outputs":[0],"params":[0.0],
            "vocabulary":{"reads":[],"params":[0]},
            "nodes":[{"op":"PARAMETER","param_idx":0}]}"#,
    )
    .expect("parse")
}

#[test]
fn a_law_disagreeing_with_the_regime_is_refused_at_build_time() {
    // the two describe the same regime from opposite ends. a relativistic law on a
    // newtonian regime would have a source relax toward `rho h W^2 v` while the
    // evolution stores `rho v` — a wrong answer no output reveals, so it is caught
    // where the mismatch is made rather than carried into the graph.
    let law = StateLaw::relativistic(4.0 / 3.0, Background::Minkowski);
    let err = match build_user_source_with_law(
        &force_cfg(),
        &symbi_hydro::NEWTONIAN_SPEC,
        Some(&law),
    ) {
        Err(e) => e,
        Ok(_) => panic!("a relativistic law on a newtonian regime must be refused"),
    };
    assert!(err.contains("relativistic"), "unhelpful message: {err}");
    assert!(err.contains("newtonian"), "unhelpful message: {err}");
}

#[test]
fn a_matching_law_lowers_exactly_as_no_law_does() {
    // threading the law changes nothing for the kinds that do not read it, so every
    // existing source keeps its graph. the sponge is what will consume it.
    let law = StateLaw::newtonian(5.0 / 3.0);
    let with =
        build_user_source_with_law(&force_cfg(), &symbi_hydro::NEWTONIAN_SPEC, Some(&law))
            .expect("lowers with a law");
    let without = build_user_source(&force_cfg(), &symbi_hydro::NEWTONIAN_SPEC)
        .expect("lowers without one");
    assert_eq!(with.len(), without.len());
    for ((ta, a), (tb, b)) in with.iter().zip(&without) {
        assert_eq!(ta, tb, "target moved");
        assert_eq!(
            a.outputs().len(),
            b.outputs().len(),
            "output count moved for {ta}"
        );
    }
}
