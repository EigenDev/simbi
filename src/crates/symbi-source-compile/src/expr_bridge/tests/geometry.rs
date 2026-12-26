// =============================================================================
// geometry.rs
//
// geometry checks for expr bridge.
//
// usage:
//   cargo test -p symbi-source-compile --lib tests::geometry
// =============================================================================

use super::*;

#[test]
fn a_massless_curved_sponge_matches_the_flat_one() {
    // the curved law multiplies the conserved state by sqrt(det gamma), which is unity
    // exactly when the hole has no mass. running the same reference and state through
    // both arms at M = 0 therefore has to agree to roundoff, which pins the
    // densitization to the metric rather than to a constant the arm carries.
    let cfg = cfg_from(
        r#"{ "kind":"sponge", "dim":2, "outputs":[0,1,2,2,3], "params":[],
             "vocabulary":{"reads":[],"params":[]},
             "nodes":[ {"op":"CONSTANT","value":1.0}, {"op":"CONSTANT","value":2.0},
                       {"op":"CONSTANT","value":0.0}, {"op":"CONSTANT","value":1.0} ] }"#,
    );
    let state: &[(&str, f64)] = &[
        ("rho", 1.0),
        ("vel_0", 0.6),
        ("vel_1", 0.0),
        ("pre", 0.1),
        ("x_0", 3.0),
        ("x_1", 4.0),
        ("x_2", 0.0),
    ];
    let mut channels = Vec::new();
    for background in [
        symbi_hydro::state_law::Background::Minkowski,
        symbi_hydro::state_law::Background::SchwarzschildKsCartesian { mass: 0.0 },
    ] {
        let law = symbi_hydro::state_law::StateLaw::relativistic(4.0 / 3.0, background);
        let built = build_user_source_with_law(&cfg, &RHD_SPEC, Some(&law))
            .expect("sponge lowers on both backgrounds");
        channels.push(
            built
                .iter()
                .map(|(target, source)| {
                    let values: Vec<f64> = source
                        .outputs()
                        .iter()
                        .map(|out| eval_lowered(source, *out, state))
                        .collect();
                    (target.clone(), values)
                })
                .collect::<Vec<_>>(),
        );
    }
    assert_eq!(
        channels[0].len(),
        channels[1].len(),
        "channel counts differ"
    );
    for ((target, flat), (_, curved)) in channels[0].iter().zip(channels[1].iter()) {
        for (ii, (a, b)) in flat.iter().zip(curved.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-14,
                "massless curved sponge differs from flat on {target}[{ii}]: {a} vs {b}"
            );
        }
    }
    // and the massless case is not vacuously zero: the flat arm carries real values.
    assert!(
        channels[0]
            .iter()
            .any(|(_, v)| v.iter().any(|x| x.abs() > 1e-9)),
        "both arms emitted nothing, so the agreement tests nothing"
    );
    // giving the hole mass has to move the answer, or the agreement above would hold
    // for a curved arm that never reached the metric at all. at r = 5 the spatial
    // volume element is sqrt(1 + 2M/r) = 1.183 for M = 1.
    let massive = symbi_hydro::state_law::StateLaw::relativistic(
        4.0 / 3.0,
        symbi_hydro::state_law::Background::SchwarzschildKsCartesian { mass: 1.0 },
    );
    let built = build_user_source_with_law(&cfg, &RHD_SPEC, Some(&massive))
        .expect("sponge lowers on a massive hole");
    let (_, den) = &built[0];
    let s_den = eval_lowered(den, den.outputs()[0], state);
    let (_, flat_den) = &channels[0][0];
    assert!(
        (s_den - flat_den[0]).abs() > 1e-3,
        "the mass left the conserved state untouched: {s_den} against the flat {}",
        flat_den[0]
    );
}

#[test]
fn sponge_wrong_arity_is_rejected() {
    // an energy regime needs 3+D outputs (kappa, rho_ref, D vel_ref, pre_ref); a short
    // list fails before anything is lowered, since a missing slot would otherwise be
    // read from whichever output happened to sit at that index.
    let cfg = cfg_from(
        r#"{ "kind":"sponge", "dim":2, "outputs":[0,1,2], "params":[2.5],
             "vocabulary":{"reads":[],"params":[]},
             "nodes":[ {"op":"CONSTANT","value":1.0}, {"op":"CONSTANT","value":1.0},
                       {"op":"CONSTANT","value":0.0} ] }"#,
    );
    let err = expect_err(&cfg, &NEWTONIAN_SPEC);
    assert!(
        err.contains("pre_ref"),
        "expected sponge arity rejection, got: {err}"
    );
}

// ---- state variables: density + pressure in user source expressions -------------------

#[test]
fn raw_source_reads_density_and_pressure() {
    // a radiative-cooling-style rate S_nrg = -(C * rho * pre): the user expression reads the
    // per-cell state (density + pressure) — the capability that lets adiabatic cooling
    // Lambda(rho, T), T = pre/rho, be user-defined. nodes: 0=param C, 1=VARIABLE_RHO,
    // 2=VARIABLE_PRESSURE, 3=mul(C,rho), 4=mul(3,pre), 5=neg(4). outputs=[5], target=nrg.
    let cfg = cfg_from(
        r#"{ "kind":"raw", "dim":1, "outputs":[5], "params":[0.25], "vocabulary":{"reads":["pre","rho"],"params":[0]}, "target":"nrg",
             "nodes":[ {"op":"PARAMETER","param_idx":0}, {"op":"VARIABLE_RHO"},
                       {"op":"VARIABLE_PRESSURE"}, {"op":"MULTIPLY","left":0,"right":1},
                       {"op":"MULTIPLY","left":3,"right":2}, {"op":"NEG","left":4} ] }"#,
    );
    let built = lower(&cfg, &NEWTONIAN_SPEC).expect("raw pressure-reading cooling");
    let (tgt, nrg) = &built[0];
    assert_eq!(tgt, "nrg");
    // S_nrg = -(C * rho * pre); C=0.25, rho=2, pre=3 -> -(0.25*2*3) = -1.5.
    let s = eval_lowered(
        nrg,
        nrg.outputs()[0],
        &[("p0", 0.25), ("rho", 2.0), ("pre", 3.0)],
    );
    assert!(
        (s - (-1.5)).abs() < 1e-12,
        "cooling rate must read rho*pre: got {s}"
    );
    // it genuinely depends on pressure: doubling pre doubles the rate.
    let s2 = eval_lowered(
        nrg,
        nrg.outputs()[0],
        &[("p0", 0.25), ("rho", 2.0), ("pre", 6.0)],
    );
    assert!(
        (s2 - (-3.0)).abs() < 1e-12,
        "rate must scale with pressure: got {s2}"
    );
}

#[test]
fn raw_source_targets_density_slot() {
    // a density-only injection (pure mass loading) — a baryon source rate S_den = p0 * rho
    // written straight to the `den` slot. the single-slot path for mass loading, where
    // `inject` carries the full conserved vector.
    let cfg = cfg_from(
        r#"{ "kind":"raw", "dim":1, "outputs":[2], "params":[0.5], "vocabulary":{"reads":["rho"],"params":[0]}, "target":"den",
             "nodes":[ {"op":"PARAMETER","param_idx":0}, {"op":"VARIABLE_RHO"},
                       {"op":"MULTIPLY","left":0,"right":1} ] }"#,
    );
    let built = lower(&cfg, &NEWTONIAN_SPEC).expect("raw den ok");
    assert_eq!(
        built.iter().map(|(t, _)| t.as_str()).collect::<Vec<_>>(),
        ["den"]
    );
    let (tgt, den) = &built[0];
    assert_eq!(tgt, "den");
    // S_den = p0 * rho; p0=0.5, rho=2 -> 1.
    let s = eval_lowered(den, den.outputs()[0], &[("p0", 0.5), ("rho", 2.0)]);
    assert!(
        (s - 1.0).abs() < 1e-12,
        "raw den rate must be p0*rho: got {s}"
    );
}

#[test]
fn relax_on_iso_drops_energy_overlay() {
    // iso has no energy: relax yields the momentum drag alone.
    let cfg = cfg_from(
        r#"{ "kind":"relax", "dim":1, "outputs":[0,1], "params":[1.0, 0.0],
             "vocabulary":{"reads":[],"params":[0,1]},
             "nodes":[ {"op":"PARAMETER","param_idx":0}, {"op":"PARAMETER","param_idx":1} ] }"#,
    );
    let built = lower(&cfg, &ISO_NEWTONIAN_SPEC).expect("relax iso");
    assert_eq!(
        built.iter().map(|(t, _)| t.as_str()).collect::<Vec<_>>(),
        ["mom"]
    );
}

#[test]
fn relax_on_relativistic_is_rejected() {
    let cfg = cfg_from(
        r#"{ "kind":"relax", "dim":1, "outputs":[0,1], "params":[1.0, 0.0],
             "vocabulary":{"reads":[],"params":[0,1]},
             "nodes":[ {"op":"PARAMETER","param_idx":0}, {"op":"PARAMETER","param_idx":1} ] }"#,
    );
    let err = expect_err(&cfg, &RHD_SPEC);
    assert!(
        err.contains("relativistic"),
        "expected relativistic rejection, got: {err}"
    );
}

#[test]
fn relax_wrong_arity_is_rejected() {
    // relax needs [kappa, v_ref_0..v_ref_{dim-1}] = 1 + dim outputs.
    let cfg = cfg_from(
        r#"{ "kind":"relax", "dim":2, "outputs":[0,1], "params":[1.0, 0.0],
             "vocabulary":{"reads":[],"params":[0,1]},
             "nodes":[ {"op":"PARAMETER","param_idx":0}, {"op":"PARAMETER","param_idx":1} ] }"#,
    );
    let err = expect_err(&cfg, &NEWTONIAN_SPEC);
    assert!(
        err.contains("v_ref"),
        "expected relax arity rejection, got: {err}"
    );
}
