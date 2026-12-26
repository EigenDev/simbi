// =============================================================================
// boundary.rs
//
// boundary checks for expr bridge.
//
// usage:
//   cargo test -p symbi-source-compile --lib tests::boundary
// =============================================================================

use super::*;

#[test]
fn boundary_dirichlet_splits_into_prim_slots() {
    // newtonian 2D prescribes [rho, vel_0, vel_1, pre] -> slots den(1), mom(2 = the vel vector),
    // nrg(1). the structural-slot names map to prim.rho / prim.vel_k / prim.pre at assign.
    let cfg = cfg_from(
        r#"{ "kind":"dirichlet", "dim":2, "outputs":[0,1,2,3], "params":[],
             "nodes":[ {"op":"CONSTANT","value":1.0}, {"op":"CONSTANT","value":0.5},
                       {"op":"CONSTANT","value":0.0}, {"op":"CONSTANT","value":2.0} ] }"#,
    );
    let built = build_boundary_dag(&cfg, &NEWTONIAN_SPEC).expect("driven boundary");
    let slots: Vec<(&str, usize)> = built
        .iter()
        .map(|(s, b)| (s.as_str(), b.outputs().len()))
        .collect();
    assert_eq!(slots, vec![("den", 1), ("mom", 2), ("nrg", 1)]);
}

#[test]
fn boundary_on_iso_drops_pressure() {
    // iso has no energy: the prim state is exactly [rho, vel].
    let cfg = cfg_from(
        r#"{ "kind":"dirichlet", "dim":1, "outputs":[0,1], "params":[],
             "nodes":[ {"op":"CONSTANT","value":1.0}, {"op":"CONSTANT","value":0.5} ] }"#,
    );
    let built = build_boundary_dag(&cfg, &ISO_NEWTONIAN_SPEC).expect("iso driven boundary");
    let slots: Vec<&str> = built.iter().map(|(s, _)| s.as_str()).collect();
    assert_eq!(slots, vec!["den", "mom"]);
}

#[test]
fn boundary_on_rhd_is_allowed() {
    // a prim prescription is regime-agnostic across hydro, so rhd (relativistic) is accepted,
    // where force/cooling are rejected because their newtonian conservation law is wrong for rhd.
    let cfg = cfg_from(
        r#"{ "kind":"dirichlet", "dim":1, "outputs":[0,1,2], "params":[],
             "nodes":[ {"op":"CONSTANT","value":1.0}, {"op":"CONSTANT","value":0.1},
                       {"op":"CONSTANT","value":1.0} ] }"#,
    );
    assert!(build_boundary_dag(&cfg, &RHD_SPEC).is_ok());
}

#[test]
fn boundary_on_mhd_prescribes_cell_b() {
    // RMHD 2.5D (dim=3 vector components): a driven boundary prescribes the full prim
    // [rho, v_0..v_2, pre, B_0..B_2] -> slots den(1), mom(3), nrg(1), bcell(3). a purely
    // toroidal injection sets B_0=B_1=0 (in-plane), B_2=B_phi (out-of-plane, the safe case).
    let cfg = cfg_from(
        r#"{ "kind":"dirichlet", "dim":3,
             "outputs":[0,1,2,3,4,5,6,7], "params":[],
             "nodes":[ {"op":"CONSTANT","value":1.0},
                       {"op":"CONSTANT","value":0.1}, {"op":"CONSTANT","value":0.0},
                       {"op":"CONSTANT","value":0.0}, {"op":"CONSTANT","value":1.0},
                       {"op":"CONSTANT","value":0.0}, {"op":"CONSTANT","value":0.0},
                       {"op":"CONSTANT","value":0.5} ] }"#,
    );
    let built = build_boundary_dag(&cfg, &RMHD_SPEC).expect("toroidal driven boundary");
    let slots: Vec<(&str, usize)> = built
        .iter()
        .map(|(s, b)| (s.as_str(), b.outputs().len()))
        .collect();
    assert_eq!(
        slots,
        vec![("den", 1), ("mom", 3), ("nrg", 1), ("bcell", 3)]
    );
}

#[test]
fn boundary_mhd_wrong_arity_is_rejected() {
    // RMHD dim=3 needs 8 prim outputs (rho + 3 vel + pre + 3 B); give 5 (the hydro count).
    let cfg = cfg_from(
        r#"{ "kind":"dirichlet", "dim":3, "outputs":[0,1,2,3,4], "params":[],
             "nodes":[ {"op":"CONSTANT","value":1.0}, {"op":"CONSTANT","value":0.1},
                       {"op":"CONSTANT","value":0.0}, {"op":"CONSTANT","value":0.0},
                       {"op":"CONSTANT","value":1.0} ] }"#,
    );
    let err = expect_boundary_err(&cfg, &RMHD_SPEC);
    assert!(err.contains("full prim state"), "got: {err}");
}

#[test]
fn boundary_wrong_arity_is_rejected() {
    // newtonian 2D needs 4 prim outputs (rho + 2 vel + pre); give 3.
    let cfg = cfg_from(
        r#"{ "kind":"dirichlet", "dim":2, "outputs":[0,1,2], "params":[],
             "nodes":[ {"op":"CONSTANT","value":1.0}, {"op":"CONSTANT","value":0.5},
                       {"op":"CONSTANT","value":0.0} ] }"#,
    );
    let err = expect_boundary_err(&cfg, &NEWTONIAN_SPEC);
    assert!(err.contains("full prim state"), "got: {err}");
}

/// the load-bearing bridge proof: a mixed user expression, lowered to the symbi-ir
/// Graph, evaluates identically to `symbi-expr`'s own register-VM interpreter — proving
/// the two engines unify on one IR. exercises arithmetic, a transcendental, a parameter,
/// variables, time, a comparison, and the IF_THEN_ELSE -> Select lowering.
#[test]
fn lowered_graph_matches_symbi_expr_vm() {
    // f = if x1 > p0 then sin(x1)*2 + x2 else exp(-t)
    let mut dag = Dag::new();
    let x1 = dag.var_x1();
    let x2 = dag.var_x2();
    let t = dag.var_t();
    let p0 = dag.param(0);
    let two = dag.constant(2.0);
    let cond = dag.gt(x1, p0);
    let sinx = dag.sin(x1);
    let term = dag.mul(sinx, two);
    let then_ = dag.add(term, x2);
    let negt = dag.neg(t);
    let else_ = dag.exp(negt);
    let root = dag.if_then_else(cond, then_, else_);

    let nodes = dag.nodes().to_vec();
    let built = lower_dag_to_program(&nodes, &[root]).expect("bridge lowers");

    let mut expr = dag.compile(&[root]);

    // two states: one taking the `then` branch (x1 > p0), one taking `else`.
    for (x1v, x2v, tv, p0v) in [(1.0, 0.7, 0.3, 0.5), (0.2, -0.4, 1.1, 0.5)] {
        expr.set_params(&[p0v]);
        let want = expr.eval(x1v, x2v, x3_unused(), tv)[0];
        let got = eval_lowered(
            &built,
            built.outputs()[0],
            &[("x_0", x1v), ("x_1", x2v), ("t", tv), ("p0", p0v)],
        );
        assert!(
            (want - got).abs() < 1e-12,
            "bridge != VM at (x1={x1v}, x2={x2v}, t={tv}, p0={p0v}): VM={want}, IR={got}",
        );
    }
}

/// equality lowers to the exact compare the VM evaluates: at equality, at the two zeros, one ulp
/// apart, just inside and just outside the window the VM once tolerated, and at NaN
#[test]
fn equality_lowers_as_the_vm_evaluates_it() {
    let mut dag = Dag::new();
    let x1 = dag.var_x1();
    let x2 = dag.var_x2();
    let eq = dag.binary(Op::Eq, x1, x2);
    let (one, zero) = (dag.constant(1.0), dag.constant(0.0));
    let root = dag.if_then_else(eq, one, zero);
    let nodes = dag.nodes().to_vec();
    let built = lower_dag_to_program(&nodes, &[root]).expect("equality lowers");
    let expr = dag.compile(&[root]);
    let one_ulp = f64::from_bits(1.0f64.to_bits() + 1);
    for (a, b) in [(1.0, 1.0), (0.0, -0.0), (1.0, one_ulp), (0.0, 5.0e-15), (0.0, 2.0e-14), (f64::NAN, f64::NAN)] {
        let want = expr.eval(a, b, x3_unused(), 0.0)[0];
        let got = eval_lowered(&built, built.outputs()[0], &[("x_0", a), ("x_1", b)]);
        assert_eq!(got.to_bits(), want.to_bits(), "at ({a}, {b}): VM {want} IR {got}");
    }
}

/// `Sgn` and `Mod` lower to the IR and evaluate as the VM does, bit for bit: the sign at
/// both zeros and at NaN, and the truncated remainder of either sign and of a zero divisor
#[test]
fn sign_and_remainder_lower_as_the_vm_evaluates_them() {
    let mut dag = Dag::new();
    let x1 = dag.var_x1();
    let x2 = dag.var_x2();
    let sgn = dag.unary(Op::Sgn, x1);
    let rem = dag.binary(Op::Mod, x1, x2);
    let nodes = dag.nodes().to_vec();
    let built = lower_dag_to_program(&nodes, &[sgn, rem]).expect("sgn and mod lower");
    let expr = dag.compile(&[sgn, rem]);
    let cases = [
        (2.5, 0.75),
        (-2.5, 0.75),
        (2.5, -0.75),
        (-7.25, -2.0),
        (0.0, 3.0),
        (-0.0, 3.0),
        (1.0e300, 3.0),
        (5.0, 0.0),
        (f64::NAN, 1.0),
        (f64::INFINITY, 2.0),
        (3.0, f64::INFINITY),
    ];
    for (a, b) in cases {
        let want = expr.eval(a, b, x3_unused(), 0.0);
        for (k, &out) in built.outputs().iter().enumerate() {
            let got = eval_lowered(&built, out, &[("x_0", a), ("x_1", b)]);
            assert_eq!(got.to_bits(), want[k].to_bits(), "output {k} at ({a}, {b}): VM {} IR {got}", want[k]);
        }
    }
}
