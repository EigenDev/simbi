// =============================================================================
// sources.rs
//
// sources checks for expr bridge.
//
// usage:
//   cargo test -p symbi-source-compile --lib tests::sources
// =============================================================================

use super::*;

#[test]
fn cell_volume_is_rejected_as_a_source_input() {
    // a source term is a per-unit-volume density added to a conserved density. weighting
    // it by the cell measure would make the deposited amount scale with the resolution,
    // so the leaf is refused at build time; the per-cell source param resolver binds no
    // `dv`, so this check converts a mid-evolve panic into a build-time error.
    let cfg = cfg_from(
        r#"{ "kind":"raw", "dim":1, "outputs":[1], "params":[], "vocabulary":{"reads":["dv"],"params":[]}, "target":"den",
             "nodes":[ {"op":"VARIABLE_DV"},
                       {"op":"MULTIPLY","left":0,"right":0} ] }"#,
    );
    let err = expect_err(&cfg, &NEWTONIAN_SPEC);
    assert!(
        err.contains("cell volume is not a source-term input"),
        "expected the cell-volume rejection, got: {err}"
    );
}

#[test]
fn source_collection_isolates_params_and_sums_shared_targets() {
    let first = cfg_from(
        r#"{ "kind":"raw", "dim":1, "outputs":[0], "params":[2.0], "vocabulary":{"reads":[],"params":[0]}, "target":"nrg",
             "nodes":[ {"op":"PARAMETER","param_idx":0} ] }"#,
    );
    let second = cfg_from(
        r#"{ "kind":"raw", "dim":1, "outputs":[0], "params":[5.0], "vocabulary":{"reads":[],"params":[0]}, "target":"nrg",
             "nodes":[ {"op":"PARAMETER","param_idx":0} ] }"#,
    );

    let (built, params) =
        build_user_sources(&[first, second], &NEWTONIAN_SPEC).expect("compose sources");
    assert_eq!(params, [2.0, 5.0]);
    assert_eq!(built.len(), 1);
    assert_eq!(built[0].0, "nrg");
    let evaluator = crate::SourceEvaluator::from_built(&built);
    let value = evaluator
        .eval("nrg", &[("p0", params[0]), ("p1", params[1])])
        .expect("energy source");
    assert_eq!(value, [7.0]);
}

#[test]
fn python_serialize_source_json_loads_and_lowers() {
    // pins the cross-language wire: this is the exact json the python
    // CompiledExpr.serialize_source('force', 2) emits for a = (0, -1) gravity.
    // if the python adapter and this loader ever drift, this fails.
    let cfg = cfg_from(
        r#"{"kind": "force", "dim": 2, "outputs": [0, 1], "params": [],
            "vocabulary":{"reads":[],"params":[]},
            "nodes": [{"op": "CONSTANT", "value": 0.0},
                      {"op": "CONSTANT", "value": -1.0}]}"#,
    );
    assert_eq!(cfg.kind, "force");
    assert_eq!(cfg.dim, 2);
    assert_eq!(cfg.outputs, vec![0, 1]);
    let built = lower(&cfg, &NEWTONIAN_SPEC).expect("python force config lowers");
    assert_eq!(
        built.iter().map(|(t, _)| t.as_str()).collect::<Vec<_>>(),
        ["mom", "nrg"]
    );
}

#[test]
fn python_tabulated_field_lowers_and_interpolates_in_the_rust_evaluator() {
    let cfg = cfg_from(
        r#"{"kind":"raw","dim":1,"outputs":[23],"params":[], "vocabulary":{"reads":["x_0"],"params":[]},"target":"nrg","nodes":[
            {"op":"VARIABLE_X1"},{"op":"CONSTANT","value":1.0},
            {"op":"CONSTANT","value":10.0},{"op":"CONSTANT","value":10.0},
            {"op":"SUBTRACT","left":0,"right":1},
            {"op":"MULTIPLY","left":3,"right":4},{"op":"ADD","left":2,"right":5},
            {"op":"CONSTANT","value":2.0},{"op":"CONSTANT","value":20.0},
            {"op":"CONSTANT","value":-10.0},{"op":"SUBTRACT","left":0,"right":7},
            {"op":"MULTIPLY","left":9,"right":10},{"op":"ADD","left":8,"right":11},
            {"op":"CONSTANT","value":2.0},{"op":"LT","left":0,"right":13},
            {"op":"IF_THEN_ELSE","condition":14,"true_case":6,"false_case":12},
            {"op":"CONSTANT","value":10.0},{"op":"CONSTANT","value":0.0},
            {"op":"CONSTANT","value":1.0},{"op":"LT","left":0,"right":18},
            {"op":"CONSTANT","value":4.0},{"op":"GT","left":0,"right":20},
            {"op":"IF_THEN_ELSE","condition":21,"true_case":17,"false_case":15},
            {"op":"IF_THEN_ELSE","condition":19,"true_case":16,"false_case":22}
        ]}"#,
    );
    let built = lower(&cfg, &NEWTONIAN_SPEC).expect("lower table");
    let evaluator = crate::SourceEvaluator::from_built(&built);
    assert_eq!(
        evaluator.eval("nrg", &[("x_0", 1.5)]).expect("interior"),
        [15.0],
    );
    assert_eq!(
        evaluator
            .eval("nrg", &[("x_0", -1.0)])
            .expect("lower clamp"),
        [10.0],
    );
    assert_eq!(
        evaluator.eval("nrg", &[("x_0", 9.0)]).expect("upper clamp"),
        [0.0],
    );
}

#[test]
fn rotating_frame_lowers_to_momentum_and_energy_and_rejects_relativity() {
    let cfg = cfg_from(
        r#"{"kind": "rotating_frame", "dim": 2, "outputs": [0, 1, 2], "params": [],
            "vocabulary":{"reads":[],"params":[]},
            "nodes": [{"op": "CONSTANT", "value": 2.0},
                      {"op": "CONSTANT", "value": 0.0},
                      {"op": "CONSTANT", "value": 0.0}]}"#,
    );
    let built = lower(&cfg, &NEWTONIAN_SPEC).expect("rotating frame config lowers");
    assert_eq!(
        built
            .iter()
            .map(|(target, _)| target.as_str())
            .collect::<Vec<_>>(),
        ["mom", "nrg"],
    );
    assert!(expect_err(&cfg, &RHD_SPEC).contains("invalid for the relativistic regime"));
}

#[test]
fn rotating_frame_composes_with_sponge_in_one_momentum_plan() {
    let rotating = cfg_from(
        r#"{"kind": "rotating_frame", "dim": 2, "outputs": [0, 1, 2], "params": [],
            "vocabulary":{"reads":[],"params":[]},
            "nodes": [{"op": "CONSTANT", "value": 2.0},
                      {"op": "CONSTANT", "value": 0.0},
                      {"op": "CONSTANT", "value": 0.0}]}"#,
    );
    let sponge = cfg_from(
        r#"{"kind": "sponge", "dim": 2, "outputs": [0, 1, 2, 3], "params": [],
            "vocabulary":{"reads":[],"params":[]},
            "nodes": [{"op": "CONSTANT", "value": 1.0},
                      {"op": "CONSTANT", "value": 1.0},
                      {"op": "CONSTANT", "value": 0.0},
                      {"op": "CONSTANT", "value": 0.0}]}"#,
    );
    let (built, params) = build_user_sources_with_law(
        &[rotating, sponge],
        &ISO_NEWTONIAN_SPEC,
        Some(&fixture_law()),
    )
    .expect("compose");
    assert!(params.is_empty());
    assert_eq!(
        built.iter().filter(|(target, _)| target == "mom").count(),
        1
    );

    let evaluator = crate::SourceEvaluator::from_built(&built);
    let momentum = evaluator
        .eval(
            "mom",
            &[
                ("rho", 1.0),
                ("vel_0", 1.0),
                ("vel_1", 0.0),
                ("x_0", 1.0),
                ("x_1", 0.0),
            ],
        )
        .expect("momentum source");
    assert_eq!(momentum, [3.0, -4.0]);
}

#[test]
fn rotating_frame_centrifugal_force_balances_a_harmonic_force() {
    let rotating = cfg_from(
        r#"{"kind": "rotating_frame", "dim": 2, "outputs": [0, 1, 2], "params": [],
            "vocabulary":{"reads":[],"params":[]},
            "nodes": [{"op": "CONSTANT", "value": 2.0},
                      {"op": "CONSTANT", "value": 0.0},
                      {"op": "CONSTANT", "value": 0.0}]}"#,
    );
    let restoring = cfg_from(
        r#"{"kind": "force", "dim": 2, "outputs": [3, 4], "params": [],
            "vocabulary":{"reads":["x_0","x_1"],"params":[]},
            "nodes": [{"op": "VARIABLE_X1"}, {"op": "VARIABLE_X2"},
                      {"op": "CONSTANT", "value": -4.0},
                      {"op": "MULTIPLY", "left": 0, "right": 2},
                      {"op": "MULTIPLY", "left": 1, "right": 2}]}"#,
    );
    let (built, _) =
        build_user_sources(&[rotating, restoring], &ISO_NEWTONIAN_SPEC).expect("compose");
    let evaluator = crate::SourceEvaluator::from_built(&built);
    let momentum = evaluator
        .eval(
            "mom",
            &[
                ("rho", 1.0),
                ("vel_0", 0.0),
                ("vel_1", 0.0),
                ("x_0", 3.0),
                ("x_1", -2.0),
            ],
        )
        .expect("balanced momentum source");
    assert_eq!(momentum, [0.0, 0.0]);
}

#[test]
fn python_sponge_json_loads_and_lowers() {
    // the exact json python's serialize_source(SourceKind.sponge, dim=3) emits.
    // outputs = [kappa, rho_ref, vel_ref_0..2, pre_ref] mapped to node indices; here
    // kappa=2, rho_ref=1, vel_ref=(x_0,x_1,x_2) (reads position), pre_ref=10. the wire
    // carries PRIMITIVES, so the regime's own conversion supplies the conserved
    // reference and the adiabatic index never crosses the language boundary.
    let cfg = cfg_from(
        r#"{"kind": "sponge", "dim": 3, "outputs": [3, 4, 0, 1, 2, 5], "params": [],
            "vocabulary":{"reads":["x_0","x_1","x_2"],"params":[]},
            "nodes": [{"op": "VARIABLE_X1"}, {"op": "VARIABLE_X2"}, {"op": "VARIABLE_X3"},
                      {"op": "CONSTANT", "value": 2.0}, {"op": "CONSTANT", "value": 1.0},
                      {"op": "CONSTANT", "value": 10.0}]}"#,
    );
    let built = lower(&cfg, &NEWTONIAN_SPEC).expect("python sponge config lowers");
    assert_eq!(
        built.iter().map(|(t, _)| t.as_str()).collect::<Vec<_>>(),
        ["den", "mom", "nrg"]
    );
    // at x=(1,0,0) the reference is rho=1, v=(1,0,0), p=10; the state is rho=1.5,
    // v=(3,0,0), p=2, under gamma = 1.4.
    let state: &[(&str, f64)] = &[
        ("rho", 1.5),
        ("vel_0", 3.0),
        ("vel_1", 0.0),
        ("vel_2", 0.0),
        ("pre", 2.0),
        ("x_0", 1.0),
        ("x_1", 0.0),
        ("x_2", 0.0),
    ];
    // S_den = kappa*(rho_ref - rho) = 2*(1 - 1.5) = -1.
    let (_, den) = &built[0];
    let s_den = eval_lowered(den, den.outputs()[0], state);
    assert!(
        (s_den - (-1.0)).abs() < 1e-12,
        "python sponge den wrong: {s_den}"
    );
    // S_mom_0 = kappa*(rho_ref vel_ref_0 - rho vel_0) = 2*(1 - 4.5) = -7.
    let (_, mom) = &built[1];
    let s_mom0 = eval_lowered(mom, mom.outputs()[0], state);
    assert!(
        (s_mom0 - (-7.0)).abs() < 1e-12,
        "python sponge mom_0 wrong: {s_mom0}"
    );
    // the energy slot is where the conversion earns its keep: both sides are built by
    // the regime, so the reference kinetic term rho_ref |v_ref|^2/2 is carried rather
    // than dropped. S_nrg = 2*((10/0.4 + 0.5) - (2/0.4 + 6.75)) = 2*(25.5 - 11.75) = 27.5.
    let (_, nrg) = &built[2];
    let s_nrg = eval_lowered(nrg, nrg.outputs()[0], state);
    assert!(
        (s_nrg - 27.5).abs() < 1e-12,
        "python sponge nrg wrong: {s_nrg}"
    );
}

#[test]
fn force_on_newtonian_is_accepted() {
    // mom + nrg overlays (newtonian has energy).
    let cfg = cfg_from(
        r#"{ "kind":"force", "dim":2, "outputs":[0,1], "params":[0.5],
             "vocabulary":{"reads":[],"params":[0]},
             "nodes":[ {"op":"PARAMETER","param_idx":0}, {"op":"CONSTANT","value":0.0} ] }"#,
    );
    let built = lower(&cfg, &NEWTONIAN_SPEC).expect("force ok on newtonian");
    assert_eq!(
        built.iter().map(|(t, _)| t.as_str()).collect::<Vec<_>>(),
        ["mom", "nrg"]
    );
}

#[test]
fn force_on_iso_drops_energy_overlay() {
    // iso has no energy: the mom overlay is the whole emission.
    let cfg = cfg_from(
        r#"{ "kind":"force", "dim":2, "outputs":[0,1], "params":[0.5],
             "vocabulary":{"reads":[],"params":[0]},
             "nodes":[ {"op":"PARAMETER","param_idx":0}, {"op":"CONSTANT","value":0.0} ] }"#,
    );
    let built = lower(&cfg, &ISO_NEWTONIAN_SPEC).expect("force ok on iso");
    assert_eq!(
        built.iter().map(|(t, _)| t.as_str()).collect::<Vec<_>>(),
        ["mom"]
    );
}

#[test]
fn force_on_relativistic_is_rejected() {
    // RHD momentum is rho*h*W^2*v — the newtonian force law is wrong; reject.
    let cfg = cfg_from(
        r#"{ "kind":"force", "dim":1, "outputs":[0], "params":[0.5],
             "vocabulary":{"reads":[],"params":[0]},
             "nodes":[ {"op":"PARAMETER","param_idx":0} ] }"#,
    );
    let err = expect_err(&cfg, &RHD_SPEC);
    assert!(
        err.contains("relativistic"),
        "expected relativistic rejection, got: {err}"
    );
}

#[test]
fn inject_on_newtonian_writes_all_conserved_slots() {
    // one config depositing mass+momentum+energy: outputs = [S_den, S_mom_0, S_mom_1, S_nrg]
    // = [1, 2, 3, 4], each written identity to its conserved slot (like raw, spanning every
    // slot at once). the multi-channel deposition single-slot raw reaches one slot at a time.
    let cfg = cfg_from(
        r#"{ "kind":"inject", "dim":2, "outputs":[0,1,2,3], "params":[],
             "vocabulary":{"reads":[],"params":[]},
             "nodes":[ {"op":"CONSTANT","value":1.0}, {"op":"CONSTANT","value":2.0},
                       {"op":"CONSTANT","value":3.0}, {"op":"CONSTANT","value":4.0} ] }"#,
    );
    let built = lower(&cfg, &NEWTONIAN_SPEC).expect("inject ok on newtonian");
    assert_eq!(
        built.iter().map(|(t, _)| t.as_str()).collect::<Vec<_>>(),
        ["den", "mom", "nrg"]
    );
    // den: single output = 1.
    let (_, den) = &built[0];
    assert_eq!(den.outputs().len(), 1);
    assert!((eval_lowered(den, den.outputs()[0], &[]) - 1.0).abs() < 1e-12);
    // mom: D=2 outputs = [2, 3], in order.
    let (_, mom) = &built[1];
    assert_eq!(mom.outputs().len(), 2);
    assert!((eval_lowered(mom, mom.outputs()[0], &[]) - 2.0).abs() < 1e-12);
    assert!((eval_lowered(mom, mom.outputs()[1], &[]) - 3.0).abs() < 1e-12);
    // nrg: single output = 4.
    let (_, nrg) = &built[2];
    assert_eq!(nrg.outputs().len(), 1);
    assert!((eval_lowered(nrg, nrg.outputs()[0], &[]) - 4.0).abs() < 1e-12);
}

#[test]
fn inject_on_iso_drops_energy_channel() {
    // iso has no energy: outputs = [S_den, S_mom_0, S_mom_1] (1+dim); den + mom are the
    // whole emission.
    let cfg = cfg_from(
        r#"{ "kind":"inject", "dim":2, "outputs":[0,1,2], "params":[],
             "vocabulary":{"reads":[],"params":[]},
             "nodes":[ {"op":"CONSTANT","value":1.0}, {"op":"CONSTANT","value":2.0},
                       {"op":"CONSTANT","value":3.0} ] }"#,
    );
    let built = lower(&cfg, &ISO_NEWTONIAN_SPEC).expect("inject ok on iso");
    assert_eq!(
        built.iter().map(|(t, _)| t.as_str()).collect::<Vec<_>>(),
        ["den", "mom"]
    );
}

#[test]
fn inject_on_relativistic_is_accepted() {
    // inject supplies conserved components directly (like raw, with the law wrap left off), so
    // it is valid on a relativistic regime where force/cooling/relax are rejected. rhd has energy:
    // [D_dot, S_dot_0, tau_dot] at dim=1 -> 3 outputs.
    let cfg = cfg_from(
        r#"{ "kind":"inject", "dim":1, "outputs":[0,1,2], "params":[],
             "vocabulary":{"reads":[],"params":[]},
             "nodes":[ {"op":"CONSTANT","value":1.0}, {"op":"CONSTANT","value":2.0},
                       {"op":"CONSTANT","value":3.0} ] }"#,
    );
    let built = build_user_source(&cfg, &RHD_SPEC).expect("inject ok on rhd (raw-like)");
    assert_eq!(
        built.iter().map(|(t, _)| t.as_str()).collect::<Vec<_>>(),
        ["den", "mom", "nrg"]
    );
}

#[test]
fn source_output_and_region_indices_must_address_the_authored_graph() {
    let source = cfg_from(
        r#"{"kind":"cooling","dim":1,"outputs":[0],"params":[],
            "vocabulary":{"reads":[],"params":[]},"nodes":[{"op":"CONSTANT","value":2.0}]}"#,
    );
    let mut bad = source.clone();
    bad.outputs[0] = 1;
    assert!(expect_err(&bad, &NEWTONIAN_SPEC).contains("output node 1"));
    bad = source.clone();
    bad.region = Some(3);
    assert!(expect_err(&bad, &NEWTONIAN_SPEC).contains("output node 3"));
    assert!(build_user_source(&source, &NEWTONIAN_SPEC).is_ok());
}
