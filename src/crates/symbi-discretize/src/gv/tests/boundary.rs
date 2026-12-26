// =============================================================================
// boundary.rs
//
// boundary checks for kernel builders.
//
// usage:
//   cargo test -p symbi-discretize --lib tests::boundary
// =============================================================================

use super::*;

#[test]
fn infer_tile_spec_stencil_vs_pointwise() {
    // the rmhd flux builder declares an explicit per-axis slab tile
    // (halo on the reconstruction axis `dir`, 0 transverse). a pointwise
    // kernel (same-cell reads only) leaves the spec absent -> infers None.
    let program = rmhd_flux_gv(1, 0, 0);
    let flux = program.kernel();
    assert!(
        !flux.coord_components().is_empty(),
        "flux must be a stencil kernel"
    );
    let ts = flux.infer_tile_spec().expect("rmhd flux -> Some(TileSpec)");
    assert_eq!(
        ts.halo,
        vec![2],
        "PLM reconstruction radius on the single (dir=0) axis"
    );
    assert!(!ts.tiled_field_keys.is_empty(), "tiled fields populated");

    let program = rmhd_c2p_gv(100);
    let c2p = program.kernel();
    assert!(
        c2p.coord_components().is_empty(),
        "c2p must be pointwise (same-cell)"
    );
    assert!(
        c2p.infer_tile_spec().is_none(),
        "pointwise c2p -> no smem tile"
    );
}

#[test]
fn adiabatic_c2p_traces_the_real_physics_to_a_kernel() {
    // the payoff: symbi-hydro's adiabatic c2p, run at S=Gv, yields a dispatchable
    // kernel — the right ABI manifest + the right writes — entirely from the traced physics.
    let program = adiabatic_c2p_gv::<1>();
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
}

#[test]
fn boundary_fill_is_the_coord_assign_instance() {
    // the same operator (apply_dag_core_gv) as the source pass, at the
    // (Coord, Assign) coordinate. proves the abstraction is general — two instances, one builder.
    // a prim prescription: rho=2, vel=0.5, pre=1 (consts; a real boundary reads x/t, same path).
    // the prescription enters through the boundary door, from the wire a driven face
    // serializes: the complete prim state [rho, vel_0, pre] as constants.
    let prescription = symbi_source_compile::expr_bridge::build_boundary_dag(
        &symbi_source_compile::SourceConfig::from_json(
            r#"{"kind":"dirichlet","dim":1,"outputs":[0,1,2],"params":[],
                "nodes":[{"op":"CONSTANT","value":2.0},{"op":"CONSTANT","value":0.5},
                         {"op":"CONSTANT","value":1.0}]}"#,
        )
        .expect("parse"),
        &symbi_hydro::regime_spec::NEWTONIAN_SPEC,
    )
    .expect("a full prim prescription");
    let program = boundary_fill_from_prescription_gv(
        Coords::Cartesian,
        &[Spacing::Uniform],
        &[0],
        1,
        1,
        true,
        &prescription,
    );
    let k = program.kernel();
    let writes = program.writes();
    assert!(
        !k.graph().has_errors(),
        "graph errors: {:?}",
        k.graph().errors()
    );
    // Assign writes the prim state, one DAG per slot.
    let paths: Vec<String> = writes
        .iter()
        .map(|write| write.destination.name())
        .collect();
    assert_eq!(paths, vec!["prim.rho", "prim.vel[0]", "prim.pre"]);
    // Assign is a prescription, so it carries a bare value with no `dt` weight.
    assert!(
        !k.scalar_params().iter().any(|param| param.as_str() == "dt"),
        "Assign carries no dt weight"
    );
    // Coord binds position alone, so the kernel's inputs are free of `u_stage.*` / `cons.*`
    // (a pure coordinate prescription). the const prims read nothing at all here.
    assert!(
        !k.field_inputs()
            .iter()
            .any(|(_, p)| p.name().starts_with("u_stage") || p.name().starts_with("cons")),
        "Coord/Assign reads no interior state, got inputs {:?}",
        k.field_inputs(),
    );
}

#[test]
fn boundary_fill_prescribes_cell_b_for_mhd() {
    // the toroidal driven boundary: an MHD prescription (ncomp=3) with a `bcell` slot must
    // emit prim.mag[k] writes alongside rho/vel/pre. a purely toroidal injection sets the
    // in-plane B (mag[0],mag[1]) to 0 and the out-of-plane B_phi (mag[2]) to a value.
    // the wire a driven MHD face serializes: `dim` is the vector component count (3 on
    // the 2.5D grid) and the outputs are [rho, vel_0..2, pre, B_0..2]; B_r=0, B_theta=0,
    // B_phi=0.5 (purely toroidal).
    let prescription = symbi_source_compile::expr_bridge::build_boundary_dag(
        &symbi_source_compile::SourceConfig::from_json(
            r#"{"kind":"dirichlet","dim":3,"outputs":[0,1,2,3,4,5,6,7],"params":[],
                "nodes":[{"op":"CONSTANT","value":1.0},{"op":"CONSTANT","value":0.1},
                         {"op":"CONSTANT","value":0.0},{"op":"CONSTANT","value":0.0},
                         {"op":"CONSTANT","value":1.0},{"op":"CONSTANT","value":0.0},
                         {"op":"CONSTANT","value":0.0},{"op":"CONSTANT","value":0.5}]}"#,
        )
        .expect("parse"),
        &symbi_hydro::regime_spec::NEWTONIAN_MHD_SPEC,
    )
    .expect("a full MHD prim prescription");
    let program = boundary_fill_from_prescription_gv(
        Coords::Spherical,
        &[Spacing::Log, Spacing::Uniform],
        &[0, 1],
        2,
        3,
        true,
        &prescription,
    );
    let k = program.kernel();
    let writes = program.writes();
    assert!(
        !k.graph().has_errors(),
        "graph errors: {:?}",
        k.graph().errors()
    );
    let paths: Vec<String> = writes
        .iter()
        .map(|write| write.destination.name())
        .collect();
    assert_eq!(
        paths,
        vec![
            "prim.rho",
            "prim.vel[0]",
            "prim.vel[1]",
            "prim.vel[2]",
            "prim.pre",
            "prim.mag[0]",
            "prim.mag[1]",
            "prim.mag[2]",
        ],
    );
}

#[test]
fn traces_axpy_to_elementwise_ir() {
    let (k, root) = trace(|cx| {
        let a = cx.param("a");
        let b = cx.param("b");
        let c = cx.param("c");
        let r = a * b + c;
        r.node()
    });
    let g = k.graph();
    // root is Add over [Mul(a, b), c].
    match &g.node(root).op {
        Op::ElementWise(ElementWiseOp::Add, ins) => {
            assert_eq!(ins.len(), 2);
            assert!(matches!(
                &g.node(ins[0]).op,
                Op::ElementWise(ElementWiseOp::Mul, _)
            ));
        }
        other => panic!("expected Add, got {other:?}"),
    }
}

#[test]
fn const_literal_materializes_to_const_node_on_use() {
    let (k, root) = trace(|cx| {
        let two = Gv::from_f64(2.0);
        let x = cx.param("x");
        let r = two * x; // the 2.0 literal materializes to a Const node here
        r.node()
    });
    let g = k.graph();
    match &g.node(root).op {
        Op::ElementWise(ElementWiseOp::Mul, ins) => {
            let has_two = ins
                .iter()
                .any(|&i| matches!(&g.node(i).op, Op::Const(ConstValue::F64(v)) if *v == 2.0));
            assert!(has_two, "the 2.0 literal should be a Const(F64(2.0)) node");
        }
        other => panic!("expected Mul, got {other:?}"),
    }
}

#[test]
fn field_reads_build_the_kernel_abi_manifest() {
    // the input binding (1): the cons fields a c2p reads become field-read nodes
    // whose (ir_key, runtime_path) land — first-seen, deduped — in the manifest the
    // dispatch binds buffers by; declared scalars (gamma) land in the signature.
    let (k, ()) = trace(|cx| {
        let _den = cx.field("cons_den", FieldRef::cons_den());
        let _mx = cx.field("cons_mom_0", FieldRef::cons_mom(0));
        let _nrg = cx.field("cons_nrg", FieldRef::cons_nrg());
        let _g = cx.scalar("gamma");
        let _reread = cx.field("cons_den", FieldRef::cons_den()); // a re-read dedups
    });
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
}
