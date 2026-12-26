// =============================================================================
// relaxation.rs
//
// relaxation checks for expr bridge.
//
// usage:
//   cargo test -p symbi-source-compile --lib tests::relaxation
// =============================================================================

use super::*;

#[test]
fn inject_relativistic_2d_engine_channels() {
    // the Duffell & MacFadyen 2015 collimated engine on SRHD (dim=2): one nozzle power
    // S_0 drives three coupled conserved-rate channels — S_den = S_0/eta_0, S_mom_r =
    // S_0*sqrt(1-1/gamma_0^2), S_mom_theta = 0 (purely radial), S_nrg = S_0. here S_0=10,
    // eta_0=100 (node divide -> 0.1), S_mom_r=9.998, mirroring the axis_jet source shape.
    let cfg = cfg_from(
        r#"{ "kind":"inject", "dim":2, "outputs":[2,3,4,0], "params":[],
             "vocabulary":{"reads":[],"params":[]},
             "nodes":[ {"op":"CONSTANT","value":10.0}, {"op":"CONSTANT","value":100.0},
                       {"op":"DIVIDE","left":0,"right":1}, {"op":"CONSTANT","value":9.998},
                       {"op":"CONSTANT","value":0.0} ] }"#,
    );
    let built = build_user_source(&cfg, &RHD_SPEC).expect("2d engine inject ok on rhd");
    assert_eq!(
        built.iter().map(|(t, _)| t.as_str()).collect::<Vec<_>>(),
        ["den", "mom", "nrg"]
    );
    // S_den = S_0/eta_0 = 10/100 = 0.1 (the divide channel).
    let (_, den) = &built[0];
    assert_eq!(den.outputs().len(), 1);
    assert!((eval_lowered(den, den.outputs()[0], &[]) - 0.1).abs() < 1e-12);
    // S_mom = [S_mom_r, S_mom_theta] = [9.998, 0]; the theta channel is exactly zero.
    let (_, mom) = &built[1];
    assert_eq!(mom.outputs().len(), 2);
    assert!((eval_lowered(mom, mom.outputs()[0], &[]) - 9.998).abs() < 1e-12);
    assert!(eval_lowered(mom, mom.outputs()[1], &[]).abs() < 1e-12);
    // S_nrg = S_0 = 10.
    let (_, nrg) = &built[2];
    assert!((eval_lowered(nrg, nrg.outputs()[0], &[]) - 10.0).abs() < 1e-12);
}

#[test]
fn inject_relativistic_3d_engine_channels() {
    // the 3d (r, theta, phi) SRHD engine: 5 outputs [S_den, S_mom_r, S_mom_theta, S_mom_phi,
    // S_nrg]. the radial nozzle leaves both transverse momentum channels zero, so the mom slot
    // carries 3 components [S_mom_r, 0, 0]. mirrors the blade / threed_jet source shape.
    let cfg = cfg_from(
        r#"{ "kind":"inject", "dim":3, "outputs":[2,3,4,5,0], "params":[],
             "vocabulary":{"reads":[],"params":[]},
             "nodes":[ {"op":"CONSTANT","value":10.0}, {"op":"CONSTANT","value":100.0},
                       {"op":"DIVIDE","left":0,"right":1}, {"op":"CONSTANT","value":9.998},
                       {"op":"CONSTANT","value":0.0}, {"op":"CONSTANT","value":0.0} ] }"#,
    );
    let built = build_user_source(&cfg, &RHD_SPEC).expect("3d engine inject ok on rhd");
    assert_eq!(
        built.iter().map(|(t, _)| t.as_str()).collect::<Vec<_>>(),
        ["den", "mom", "nrg"]
    );
    let (_, den) = &built[0];
    assert!((eval_lowered(den, den.outputs()[0], &[]) - 0.1).abs() < 1e-12);
    // mom carries all three spatial components; only the radial one is nonzero.
    let (_, mom) = &built[1];
    assert_eq!(mom.outputs().len(), 3);
    assert!((eval_lowered(mom, mom.outputs()[0], &[]) - 9.998).abs() < 1e-12);
    assert!(eval_lowered(mom, mom.outputs()[1], &[]).abs() < 1e-12);
    assert!(eval_lowered(mom, mom.outputs()[2], &[]).abs() < 1e-12);
    let (_, nrg) = &built[2];
    assert!((eval_lowered(nrg, nrg.outputs()[0], &[]) - 10.0).abs() < 1e-12);
}

#[test]
fn inject_wrong_arity_is_rejected() {
    // energy regime at dim=2 needs [den, mom_0, mom_1, nrg] = 4 outputs; supplying 3 is
    // rejected pre-attach, ahead of any evolve step.
    let cfg = cfg_from(
        r#"{ "kind":"inject", "dim":2, "outputs":[0,1,2], "params":[],
             "vocabulary":{"reads":[],"params":[]},
             "nodes":[ {"op":"CONSTANT","value":1.0}, {"op":"CONSTANT","value":2.0},
                       {"op":"CONSTANT","value":3.0} ] }"#,
    );
    let err = expect_err(&cfg, &NEWTONIAN_SPEC);
    assert!(
        err.contains("inject"),
        "expected inject arity rejection, got: {err}"
    );
}

#[test]
fn cooling_on_iso_is_rejected() {
    // cooling targets nrg, which iso lacks -> reject up front.
    let cfg = cfg_from(
        r#"{ "kind":"cooling", "dim":1, "outputs":[0], "params":[1.0],
             "vocabulary":{"reads":[],"params":[0]},
             "nodes":[ {"op":"PARAMETER","param_idx":0} ] }"#,
    );
    let err = expect_err(&cfg, &ISO_NEWTONIAN_SPEC);
    assert!(
        err.contains("energy"),
        "expected energy-required rejection, got: {err}"
    );
}

#[test]
fn force_wrong_arity_is_rejected() {
    // force declares one accel component per dim: outputs.len() must == dim.
    let cfg = cfg_from(
        r#"{ "kind":"force", "dim":2, "outputs":[0], "params":[0.5],
             "vocabulary":{"reads":[],"params":[0]},
             "nodes":[ {"op":"PARAMETER","param_idx":0} ] }"#,
    );
    let err = expect_err(&cfg, &NEWTONIAN_SPEC);
    assert!(
        err.contains("per dim"),
        "expected arity rejection, got: {err}"
    );
}

#[test]
fn raw_bad_target_is_rejected() {
    let cfg = cfg_from(
        r#"{ "kind":"raw", "dim":1, "outputs":[0], "params":[1.0], "vocabulary":{"reads":[],"params":[0]}, "target":"pressure",
             "nodes":[ {"op":"PARAMETER","param_idx":0} ] }"#,
    );
    let err = expect_err(&cfg, &NEWTONIAN_SPEC);
    assert!(
        err.contains("conserved slot"),
        "expected target rejection, got: {err}"
    );
}

#[test]
fn raw_nrg_on_iso_is_rejected() {
    let cfg = cfg_from(
        r#"{ "kind":"raw", "dim":1, "outputs":[0], "params":[1.0], "vocabulary":{"reads":[],"params":[0]}, "target":"nrg",
             "nodes":[ {"op":"PARAMETER","param_idx":0} ] }"#,
    );
    let err = expect_err(&cfg, &ISO_NEWTONIAN_SPEC);
    assert!(
        err.contains("energy"),
        "expected nrg-needs-energy rejection, got: {err}"
    );
}

// ---- region axis ----------------------------------------------

#[test]
fn region_masks_the_contribution() {
    // force a = [p0, 0], region chi = x_0 (a linear ramp). the lift is linear, so the masked
    // momentum source is S_mom_0 = rho * (chi * a_0) = rho * x_0 * p0.
    // nodes: 0=param p0, 1=const 0, 2=VARIABLE_X1 (chi). outputs=[0,1], region=2.
    let cfg = cfg_from(
        r#"{ "kind":"force", "dim":2, "outputs":[0,1], "region":2, "params":[0.5],
             "vocabulary":{"reads":["x_0"],"params":[0]},
             "nodes":[ {"op":"PARAMETER","param_idx":0}, {"op":"CONSTANT","value":0.0},
                       {"op":"VARIABLE_X1"} ] }"#,
    );
    let built = lower(&cfg, &NEWTONIAN_SPEC).expect("force+region");
    let (tgt, mom) = &built[0];
    assert_eq!(tgt, "mom");
    let s_at = |x0: f64| {
        eval_lowered(
            mom,
            mom.outputs()[0],
            &[("rho", 2.0), ("p0", 0.5), ("x_0", x0)],
        )
    };
    assert!(
        s_at(0.0).abs() < 1e-12,
        "region masks to zero where chi = 0: got {}",
        s_at(0.0)
    );
    assert!(
        (s_at(1.0) - 1.0).abs() < 1e-12,
        "full contribution where chi = 1: got {}",
        s_at(1.0)
    );
    assert!(
        (s_at(0.5) - 0.5).abs() < 1e-12,
        "linear in chi: got {}",
        s_at(0.5)
    );
}

// ---- relax combine --------------------------------------------

#[test]
fn relax_damps_toward_reference_velocity() {
    // relax: outputs = [kappa, v_ref_0, v_ref_1]. kappa=p0, v_ref=[p1, 0].
    // S_mom_0 = max(kappa,0) * rho * (v_ref_0 - vel_0).
    let cfg = cfg_from(
        r#"{ "kind":"relax", "dim":2, "outputs":[0,1,2], "params":[2.0, 0.0],
             "vocabulary":{"reads":[],"params":[0,1]},
             "nodes":[ {"op":"PARAMETER","param_idx":0}, {"op":"PARAMETER","param_idx":1},
                       {"op":"CONSTANT","value":0.0} ] }"#,
    );
    let built = lower(&cfg, &NEWTONIAN_SPEC).expect("relax newtonian");
    assert_eq!(
        built.iter().map(|(t, _)| t.as_str()).collect::<Vec<_>>(),
        ["mom", "nrg"]
    );
    let (_, mom) = &built[0];
    // kappa=2, rho=1, v_ref_0=0, vel_0=3 -> 2*1*(0-3) = -6: the drag opposes the velocity.
    let s_mom0 = eval_lowered(
        mom,
        mom.outputs()[0],
        &[
            ("rho", 1.0),
            ("vel_0", 3.0),
            ("vel_1", 0.0),
            ("p0", 2.0),
            ("p1", 0.0),
        ],
    );
    assert!(
        (s_mom0 - (-6.0)).abs() < 1e-12,
        "relax drag wrong: {s_mom0}"
    );
    // the energy overlay = work = sum vel_k * S_mom_k = 3*(-6) + 0 = -18 < 0: KE is removed.
    let (_, nrg) = &built[1];
    let s_nrg = eval_lowered(
        nrg,
        nrg.outputs()[0],
        &[
            ("rho", 1.0),
            ("vel_0", 3.0),
            ("vel_1", 0.0),
            ("p0", 2.0),
            ("p1", 0.0),
        ],
    );
    assert!(
        s_nrg < 0.0,
        "relaxation must remove kinetic energy, got S_nrg = {s_nrg}"
    );
}

#[test]
fn relax_clamps_negative_rate_to_zero() {
    // the stability invariant: a negative kappa (anti-damping) is clamped to 0 -> no-op, so the
    // flow keeps its energy. the energy-injecting mode is unexpressible by construction.
    let cfg = cfg_from(
        r#"{ "kind":"relax", "dim":1, "outputs":[0,1], "params":[-5.0, 0.0],
             "vocabulary":{"reads":[],"params":[0,1]},
             "nodes":[ {"op":"PARAMETER","param_idx":0}, {"op":"PARAMETER","param_idx":1} ] }"#,
    );
    let built = lower(&cfg, &NEWTONIAN_SPEC).expect("relax");
    let (_, mom) = &built[0];
    // kappa = -5 -> clamped to 0 -> S_mom_0 = 0 regardless of the velocity overshoot.
    let s = eval_lowered(
        mom,
        mom.outputs()[0],
        &[("rho", 1.0), ("vel_0", 7.0), ("p0", -5.0), ("p1", 0.0)],
    );
    assert!(
        s.abs() < 1e-12,
        "negative kappa must clamp to a no-op, got {s}"
    );
}

// ---- sponge: full conserved-state relaxation (the buffer zone) -----------------

#[test]
fn sponge_relaxes_full_state_toward_reference() {
    // outputs = [kappa, rho_ref, vel_ref_0, vel_ref_1, pre_ref] as constant nodes. the
    // reference is primitive and the regime converts it, so the conserved target is
    //   den = rho_ref = 1, mom = rho_ref vel_ref = [0.5, 0],
    //   nrg = pre_ref/(gamma-1) + rho_ref |vel_ref|^2 / 2 = 3.95*2.5 + 0.125 = 10,
    // which is the same conserved reference this test asserted against when the wire
    // carried it directly. the expected sources below are therefore unchanged: the
    // meaning of the wire moved, the physics did not.
    //   kappa=2, rho_ref=1, vel_ref=[0.5,0], pre_ref=3.95, gamma=1.4.
    let cfg = cfg_from(
        r#"{ "kind":"sponge", "dim":2, "outputs":[0,1,2,3,4], "params":[],
             "vocabulary":{"reads":[],"params":[]},
             "nodes":[ {"op":"CONSTANT","value":2.0}, {"op":"CONSTANT","value":1.0},
                       {"op":"CONSTANT","value":0.5}, {"op":"CONSTANT","value":0.0},
                       {"op":"CONSTANT","value":3.95} ] }"#,
    );
    let law = symbi_hydro::state_law::StateLaw::newtonian(1.4);
    let built = build_user_source_with_law(&cfg, &NEWTONIAN_SPEC, Some(&law))
        .expect("sponge newtonian");
    assert_eq!(
        built.iter().map(|(t, _)| t.as_str()).collect::<Vec<_>>(),
        ["den", "mom", "nrg"]
    );

    // state: rho=1.5, vel=[3,0], pre=2 (each channel reads only what it needs from this).
    let state = [("rho", 1.5), ("vel_0", 3.0), ("vel_1", 0.0), ("pre", 2.0)];
    // S_den = kappa*(rho_ref - rho) = 2*(1 - 1.5) = -1.0 (density relaxes down toward the ref).
    let (_, den) = &built[0];
    let s_den = eval_lowered(den, den.outputs()[0], &state);
    assert!(
        (s_den - (-1.0)).abs() < 1e-12,
        "sponge density wrong: {s_den}"
    );
    // S_mom_0 = kappa*(rho_ref vel_ref_0 - rho vel_0) = 2*(0.5 - 4.5) = -8.0 (opposes it).
    let (_, mom) = &built[1];
    let s_mom0 = eval_lowered(mom, mom.outputs()[0], &state);
    assert!(
        (s_mom0 - (-8.0)).abs() < 1e-12,
        "sponge mom_0 wrong: {s_mom0}"
    );
    // S_nrg = kappa*(E_ref - E), E = pre/(gamma-1) + 0.5*rho*|v|^2 = 2*2.5 + 0.5*1.5*9 = 11.75;
    //   -> 2*(10 - 11.75) = -3.5 (total energy relaxes down toward the ref).
    let (_, nrg) = &built[2];
    let s_nrg = eval_lowered(nrg, nrg.outputs()[0], &state);
    assert!((s_nrg - (-3.5)).abs() < 1e-12, "sponge nrg wrong: {s_nrg}");
}

#[test]
fn sponge_on_iso_drops_energy_channel() {
    // iso has no energy: the reference is [kappa, rho_ref, vel_ref_0] (2+D), and the den +
    // mom channels are the whole emission — the list stops before pre_ref. the mass and
    // momentum a cold gas carries are the newtonian ones, so the law converts them the
    // same way and only the energy slot, which iso does not evolve, is dropped.
    //
    // this arm also exercises the one-dimensional door: the curved charts start at two
    // spatial dimensions, so a dimension-generic conversion admitting them would take
    // this flat 1d sponge with them.
    let cfg = cfg_from(
        r#"{ "kind":"sponge", "dim":1, "outputs":[0,1,2], "params":[],
             "vocabulary":{"reads":[],"params":[]},
             "nodes":[ {"op":"CONSTANT","value":1.0}, {"op":"CONSTANT","value":2.0},
                       {"op":"CONSTANT","value":0.0} ] }"#,
    );
    let law = symbi_hydro::state_law::StateLaw::newtonian(5.0 / 3.0);
    let built =
        build_user_source_with_law(&cfg, &ISO_NEWTONIAN_SPEC, Some(&law)).expect("sponge iso");
    assert_eq!(
        built.iter().map(|(t, _)| t.as_str()).collect::<Vec<_>>(),
        ["den", "mom"]
    );
    // S_den = 1*(2 - rho); rho=0.5 -> 1.5 (density relaxes up toward the ref).
    // the conversion evaluates the whole conserved vector, so the velocity is in the
    // signature of every channel built from it; a large value here proves the density
    // channel emits the mass relaxation alone, with no momentum leaking into it.
    let (_, den) = &built[0];
    let s_den = eval_lowered(den, den.outputs()[0], &[("rho", 0.5), ("vel_0", 37.0)]);
    assert!(
        (s_den - 1.5).abs() < 1e-12,
        "iso sponge density wrong: {s_den}"
    );
}

#[test]
fn sponge_relaxes_a_relativistic_state_through_the_relativistic_law() {
    // the seam the primitive wire exists for: the same six outputs a newtonian gas
    // sends, converted by the relativistic law instead. the density a relativistic
    // evolution stores is D = rho W, so a reference at rest and a moving state differ
    // by the lorentz factor -- a newtonian conversion would report the rest densities
    // and relax toward a state the evolution does not store.
    let cfg = cfg_from(
        r#"{ "kind":"sponge", "dim":2, "outputs":[0,1,2,2,3], "params":[],
             "vocabulary":{"reads":[],"params":[]},
             "nodes":[ {"op":"CONSTANT","value":1.0}, {"op":"CONSTANT","value":2.0},
                       {"op":"CONSTANT","value":0.0}, {"op":"CONSTANT","value":1.0} ] }"#,
    );
    let law = symbi_hydro::state_law::StateLaw::relativistic(
        4.0 / 3.0,
        symbi_hydro::state_law::Background::Minkowski,
    );
    let built = build_user_source_with_law(&cfg, &RHD_SPEC, Some(&law))
        .expect("relativistic sponge lowers");
    // v = 0.6 gives W = 1.25, so D = 1.25 against a reference D_ref = 2 at rest.
    // S_den = kappa (D_ref - D) = 1*(2 - 1.25) = 0.75.
    let (_, den) = &built[0];
    let s_den = eval_lowered(
        den,
        den.outputs()[0],
        &[("rho", 1.0), ("vel_0", 0.6), ("vel_1", 0.0), ("pre", 0.1)],
    );
    assert!(
        (s_den - 0.75).abs() < 1e-12,
        "relativistic sponge density wrong: {s_den}; a newtonian conversion reports 1.0"
    );
}
