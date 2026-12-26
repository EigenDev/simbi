// =============================================================================
// recovery.rs
//
// recovery checks for kernel builders.
//
// usage:
//   cargo test -p symbi-discretize --lib tests::recovery
// =============================================================================

use super::*;

#[test]
fn iso_c2p_traces_the_real_physics_to_a_kernel() {
    // symbi-hydro's locally-isothermal recovery (`Cons::to_primitive` + Isothermal eos,
    // consuming the prescribed cs^2 field) at S = Gv: rho = den, vel = mom/den, pre = cs2*rho.
    // cs2 is a per-cell field (the prescribed temperature), which is what makes the run
    // locally isothermal (cs varies per cell). a global run supplies a uniform cs2.
    let program = iso_c2p_gv::<1>();
    let k = program.kernel();
    let writes = program.writes();
    assert_eq!(
        k.field_inputs()
            .iter()
            .map(|(k, b)| (k.as_str().to_string(), b.name()))
            .collect::<Vec<_>>(),
        vec![
            ("cons_den".to_string(), FieldRef::cons_den().name()),
            ("cons_mom_0".to_string(), "cons.mom_0".to_string()),
            ("cs2".to_string(), "cs2".to_string()),
        ]
    );
    assert!(
        k.scalar_params().is_empty(),
        "cs2 is a field, not a scalar: {:?}",
        k.scalar_params()
    );
    let write_paths: Vec<String> = writes
        .iter()
        .map(|write| write.destination.name())
        .collect();
    // the recovered primitives plus the c2p status channel ("scratch"): the
    // accept/reject fact materializes alongside the candidate in one kernel.
    assert_eq!(
        write_paths,
        vec!["prim.rho", "prim.vel[0]", "prim.pre", "scratch"]
    );
    assert!(
        !k.graph().has_errors(),
        "graph errors: {:?}",
        k.graph().errors()
    );

    // pre = recover_pressure = cs2 * rho (the per-cell sound-speed-squared times density).
    let pre_id = writes
        .iter()
        .find(|write| write.destination.name() == "prim.pre")
        .unwrap()
        .value;
    assert!(
        matches!(
            &k.graph().node(pre_id).op,
            Op::ElementWise(ElementWiseOp::Mul, _)
        ),
        "expected pre = Mul(cs2, rho), got {:?}",
        k.graph().node(pre_id).op
    );
}

#[test]
fn rhd_c2p_traces_the_real_iterative_physics_to_a_kernel() {
    // the iterative payoff: symbi-hydro's branch-free `rhd_recover` (a carrier-generic
    // newton on the pressure root) run at S=Gv yields a dispatchable kernel whose pressure
    // is a single Op::IterateInline (body traced once), so the deep newton stays folded
    // instead of unfolding into an exponential tree. the manifest + writes match the retired
    // `rhd_c2p` Expr builder.
    let program = rhd_c2p_gv::<1>(20, EosArm::IdealGamma);
    let k = program.kernel();
    let writes = program.writes();
    assert_eq!(
        k.field_inputs()
            .iter()
            .map(|(k, b)| (k.as_str().to_string(), b.name()))
            .collect::<Vec<_>>(),
        vec![
            ("cons_den".to_string(), FieldRef::cons_den().name()),
            ("cons_mom_0".to_string(), "cons.mom_0".to_string()),
            ("cons_nrg".to_string(), FieldRef::cons_nrg().name()),
        ]
    );
    assert_eq!(k.scalar_params(), vec!["gamma".to_string()]);
    let write_paths: Vec<String> = writes
        .iter()
        .map(|write| write.destination.name())
        .collect();
    // the recovered primitives plus the c2p status channel ("scratch"): the
    // accept/reject fact materializes alongside the candidate in one kernel.
    assert_eq!(
        write_paths,
        vec!["prim.rho", "prim.vel[0]", "prim.pre", "scratch"]
    );
    assert!(
        !k.graph().has_errors(),
        "graph errors: {:?}",
        k.graph().errors()
    );

    // the recovered pressure is the wu-2017 cone select over the fixed-count inline newton
    // loop: `pre = select(q(U)/D > 0, newton_p, cone_fail_sentinel)`. the select's then-branch
    // is the single Op::IterateInline (the deep newton stays folded); the else-branch is the
    // shared out-of-cone sentinel, which is non-positive (see c2p_result).
    let pre_id = writes
        .iter()
        .find(|write| write.destination.name() == "prim.pre")
        .unwrap()
        .value;
    let newton_id = match &k.graph().node(pre_id).op {
        Op::Select(_, then_branch, _) => *then_branch,
        other => panic!("expected prim.pre = Select(cone, newton, sentinel), got {other:?}"),
    };
    assert!(
        matches!(
            &k.graph().node(newton_id).op,
            Op::IterateInline { count: 20, .. }
        ),
        "expected the cone select's then-branch = IterateInline(count=20), got {:?}",
        k.graph().node(newton_id).op
    );
}

#[test]
fn rmhd_c2p_traces_the_real_bracketed_physics_to_a_kernel() {
    // the last + hardest c2p: symbi-hydro's `rmhd_recover` (KKC false-position) at
    // S=Gv yields a dispatchable kernel — 8 conserved reads + gamma, the 4 prim writes,
    // and the bracketed solve as a multi-accumulator IterateInline (the false-position's
    // 6-state bracket). proves iterate_vec carries the carrier-generic RMHD c2p.
    let program = rmhd_c2p_gv(100);
    let k = program.kernel();
    let writes = program.writes();
    assert_eq!(
        k.field_inputs()
            .iter()
            .map(|(k, b)| (k.as_str().to_string(), b.name()))
            .collect::<Vec<_>>(),
        vec![
            ("cons_den".to_string(), FieldRef::cons_den().name()),
            ("cons_mom_0".to_string(), "cons.mom_0".to_string()),
            ("cons_mom_1".to_string(), "cons.mom_1".to_string()),
            ("cons_mom_2".to_string(), "cons.mom_2".to_string()),
            ("cons_nrg".to_string(), FieldRef::cons_nrg().name()),
            ("cons_mag_0".to_string(), "cons.mag_0".to_string()),
            ("cons_mag_1".to_string(), "cons.mag_1".to_string()),
            ("cons_mag_2".to_string(), "cons.mag_2".to_string()),
        ]
    );
    assert_eq!(k.scalar_params(), vec!["gamma".to_string()]);
    let write_paths: Vec<String> = writes
        .iter()
        .map(|write| write.destination.name())
        .collect();
    // the recovered primitives plus the c2p status channel ("scratch").
    assert_eq!(
        write_paths,
        vec![
            "prim.rho",
            "prim.vel[0]",
            "prim.vel[1]",
            "prim.vel[2]",
            "prim.pre",
            "scratch"
        ]
    );
    assert!(
        !k.graph().has_errors(),
        "graph errors: {:?}",
        k.graph().errors()
    );

    // the false-position is a 6-accumulator IterateInline (count=100).
    let has_multi_iter = (0..k.graph().len()).any(|i| {
        matches!(&k.graph().node(NodeId(i as u32)).op,
            Op::IterateInline { accs, count: 100, .. } if accs.len() == 6)
    });
    assert!(
        has_multi_iter,
        "expected a 6-accumulator IterateInline(count=100) for the false-position"
    );
}
