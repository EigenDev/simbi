// =============================================================================
// fusion_laws.rs
//
// fusion laws checks for gv.
//
// usage:
//   cargo test -p symbi-ir --lib fusion_laws::
// =============================================================================

use super::*;
use symbi_algebra::{Space, domain};

// shared interior fixture: a 4-cell axis. tests that need two distinct
// grades use `edge_grade()` for an axis-shifted half-extent domain.
fn interior_grade() -> LaunchGrade {
    LaunchGrade::from_domain(&domain([Space {
        name: "i",
        lo: 0,
        hi: 4,
    }]))
}

// distinct grade: same axis name, different extent. structural equality
// separates these from `interior_grade()`.
fn edge_grade() -> LaunchGrade {
    LaunchGrade::from_domain(&domain([Space {
        name: "i",
        lo: 0,
        hi: 5,
    }]))
}

#[test]
fn numerical_policy_is_a_permission_lattice() {
    assert!(NumericalPolicy::StrictIeee.permits(RewriteClass::BitExact));
    assert!(!NumericalPolicy::StrictIeee.permits(RewriteClass::FiniteOnly));
    assert!(NumericalPolicy::FiniteOnly.permits(RewriteClass::FiniteOnly));
    assert!(!NumericalPolicy::FiniteOnly.permits(RewriteClass::FastMath));
    assert!(NumericalPolicy::FastMath.permits(RewriteClass::FastMath));
}

#[test]
fn fusion_rejects_mixed_numerical_theories() {
    let grade = interior_grade();
    let a = GvKernel::noop(grade.clone());
    let b = GvKernel::noop(grade).with_numerical_policy(NumericalPolicy::FiniteOnly);
    assert!(matches!(
        try_fuse(
            KernelProgram::new(a, Vec::new()),
            KernelProgram::new(b, Vec::new())
        ),
        Err(FusionError::NumericalPolicyMismatch { .. })
    ));
}

// build a single-output kernel that reads `in_key`@`in_path`, doubles it,
// declares its root as `out_key`@`out_path`. used as a uniform fixture.
fn doubler(
    in_key: &str,
    in_path: &str,
    out_key: &str,
    out_path: &str,
    grade: LaunchGrade,
) -> (GvKernel, KernelWrites) {
    let (kern, root) = trace_with(grade, |cx: TraceCx| {
        let x = cx.field(in_key, in_path);
        let y = x * cx.lit(2.0);
        y.node()
    });
    let writes = vec![KernelWrite::new(out_key, out_path, root)];
    (kern, writes)
}

// one local input name bound to two fields: each kernel's output reads its own field, so the
// pair is refused with both bindings named, where a merge by name would read one field twice
#[test]
fn fusion_refuses_one_input_name_bound_to_two_fields() {
    let g = interior_grade();
    let (ka, wa) = doubler("u", "p.density", "out1", "p.out1", g.clone());
    let (kb, wb) = doubler("u", "p.pressure", "out2", "p.out2", g.clone());
    match try_fuse(KernelProgram::new(ka, wa), KernelProgram::new(kb, wb)) {
        Err(FusionError::BindingConflict { key, a, b }) => {
            assert_eq!((key.as_str(), a.as_str(), b.as_str()), ("u", "p.density", "p.pressure"));
        }
        other => panic!("expected a binding conflict, got {:?}", other.map(|p| p.kernel().field_inputs().to_vec())),
    }
    // the same pair under distinct local names keeps both bindings and both roots
    let (ka, wa) = doubler("u", "p.density", "out1", "p.out1", g.clone());
    let (kb, wb) = doubler("v", "p.pressure", "out2", "p.out2", g.clone());
    let fused = try_fuse(KernelProgram::new(ka, wa), KernelProgram::new(kb, wb)).expect("distinct names fuse");
    let bound: Vec<String> = fused.kernel().field_inputs().iter().map(|(_, b)| b.name()).collect();
    assert_eq!(bound, vec!["p.density".to_string(), "p.pressure".to_string()]);
    assert_ne!(fused.writes()[0].value, fused.writes()[1].value);
    // one name bound to one field in both kernels is one shared input
    let (ka, wa) = doubler("u", "p.density", "out1", "p.out1", g.clone());
    let (kb, wb) = doubler("u", "p.density", "out2", "p.out2", g);
    let fused = try_fuse(KernelProgram::new(ka, wa), KernelProgram::new(kb, wb)).expect("a shared input fuses");
    assert_eq!(fused.kernel().field_inputs().len(), 1);
}

// a field one kernel updates in place is a shared pre-state for a reader at the cell center
// alone. a reader of a neighboring cell of that field is refused in either order: in one
// launch over shared storage the neighbor's cell may already hold its updated value
#[test]
fn fusion_refuses_a_neighbor_read_of_a_field_updated_in_place() {
    let g = interior_grade();
    let writer = || {
        let (k, root) = trace_with(interior_grade(), |cx: TraceCx| (cx.field("x", "p.x") + cx.lit(1.0)).node());
        KernelProgram::new(k, vec![KernelWrite::new("out_x", "p.x", root)])
    };
    let reader = |offset: i32| {
        let (k, root) = trace_with(g.clone(), |cx: TraceCx| (cx.field_shifted("x", "p.x", 1, 0, offset) * cx.lit(2.0)).node());
        KernelProgram::new(k, vec![KernelWrite::new("out_y", "p.y", root)])
    };
    assert!(writer().effects().in_place().count() == 1, "the writer holds its field in place");
    assert!(
        crate::effects::AnalyzedKernelProgram::analyze(reader(1)).effects().reads().any(|(_, footprint)| matches!(footprint, crate::effects::ReadFootprint::Bounded(_))),
        "the reader reaches a neighboring cell"
    );
    for offset in [1, -1] {
        assert!(matches!(try_fuse(writer(), reader(offset)), Err(FusionError::InPlaceNeighborRead { ref field }) if field == "p.x"));
        assert!(matches!(try_fuse(reader(offset), writer()), Err(FusionError::InPlaceNeighborRead { ref field }) if field == "p.x"));
    }
    // the center read of the same field shares the pre-state and fuses, in either order
    assert!(crate::effects::AnalyzedKernelProgram::analyze(reader(0)).effects().reads().all(|(_, footprint)| *footprint == crate::effects::ReadFootprint::Point));
    assert!(try_fuse(writer(), reader(0)).is_ok());
    assert!(try_fuse(reader(0), writer()).is_ok());
}

// structural-equality helper: two manifests are "the same" iff their
// field-input sets, scalar-param sets, and write-path sets coincide. node
// counts may differ across orderings (CSE inside splice can collapse
// duplicates), so the comparison is over semantic sets.
fn manifest_sets(
    k: &GvKernel,
    w: &KernelWrites,
) -> (
    HashSet<(InputKey, String)>,
    HashSet<ScalarParam>,
    HashSet<String>,
) {
    let inputs: HashSet<_> = k
        .field_inputs
        .iter()
        .map(|(k, b)| (k.clone(), b.name()))
        .collect();
    let scalars: HashSet<_> = k.scalar_params.iter().cloned().collect();
    let writes: HashSet<_> = w.iter().map(|write| write.destination.name()).collect();
    (inputs, scalars, writes)
}

// identity. fusing with `noop(g)` is a no-op on the manifest sets.
#[test]
fn law_identity_left_and_right() {
    let g = interior_grade();
    let (k, w) = doubler("a_in", "p.a_in", "a_out", "p.a_out", g.clone());
    let baseline = manifest_sets(&k, &w);

    // left identity: fuse(noop(g), k) == k
    let left = try_fuse(
        KernelProgram::noop(g.clone()),
        KernelProgram::new(k.clone(), w.clone()),
    )
    .expect("fuse(noop, k) must succeed");
    assert_eq!(
        baseline,
        manifest_sets(left.kernel(), left.writes()),
        "left-identity violated: fuse(noop(g), k) changed the manifest"
    );

    // right identity: fuse(k, noop(g)) == k
    let right = try_fuse(
        KernelProgram::new(k.clone(), w.clone()),
        KernelProgram::noop(g),
    )
    .expect("fuse(k, noop) must succeed");
    assert_eq!(
        baseline,
        manifest_sets(right.kernel(), right.writes()),
        "right-identity violated: fuse(k, noop(g)) changed the manifest"
    );
}

// associativity. fuse(fuse(a,b),c) and fuse(a,fuse(b,c)) produce
// the same manifest sets. nodes may differ because of CSE order, but the
// observable ABI is the same.
#[test]
fn law_associativity() {
    let g = interior_grade();
    let (a, aw) = doubler("a_in", "p.a_in", "a_out", "p.a_out", g.clone());
    let (b, bw) = doubler("b_in", "p.b_in", "b_out", "p.b_out", g.clone());
    let (c, cw) = doubler("c_in", "p.c_in", "c_out", "p.c_out", g);

    let ab = try_fuse(
        KernelProgram::new(a.clone(), aw.clone()),
        KernelProgram::new(b.clone(), bw.clone()),
    )
    .expect("fuse(a, b)");
    let ab_c = try_fuse(ab, KernelProgram::new(c.clone(), cw.clone()))
        .expect("fuse(fuse(a, b), c)");

    let bc = try_fuse(KernelProgram::new(b, bw), KernelProgram::new(c, cw)).expect("fuse(b, c)");
    let a_bc = try_fuse(KernelProgram::new(a, aw), bc).expect("fuse(a, fuse(b, c))");

    assert_eq!(
        manifest_sets(ab_c.kernel(), ab_c.writes()),
        manifest_sets(a_bc.kernel(), a_bc.writes()),
        "associativity violated",
    );
}

// commutativity-mod-disjoint. when writes are disjoint and there is
// no inter-dep, fuse(a,b) and fuse(b,a) have the same manifest sets.
// first-seen ordering of the input list differs while the set is invariant.
#[test]
fn law_commutativity_mod_disjoint() {
    let g = interior_grade();
    let (a, aw) = doubler("a_in", "p.a_in", "a_out", "p.a_out", g.clone());
    let (b, bw) = doubler("b_in", "p.b_in", "b_out", "p.b_out", g);

    let ab = try_fuse(
        KernelProgram::new(a.clone(), aw.clone()),
        KernelProgram::new(b.clone(), bw.clone()),
    )
    .expect("fuse(a, b)");
    let ba = try_fuse(KernelProgram::new(b, bw), KernelProgram::new(a, aw)).expect("fuse(b, a)");

    assert_eq!(
        manifest_sets(ab.kernel(), ab.writes()),
        manifest_sets(ba.kernel(), ba.writes()),
        "commutativity (mod-disjoint) violated"
    );
}

// equivalence. fusing a + b preserves a's write roots verbatim
// (the target graph started as a clone of a's graph), and produces valid
// node ids in the fused graph for b's writes (so b's roots survived the
// splice and are addressable). this is the structural surrogate for "the
// fused kernel computes the same outputs as the sequence".
#[test]
fn law_equivalence_structural() {
    let g = interior_grade();
    let (a, aw) = doubler("a_in", "p.a_in", "a_out", "p.a_out", g.clone());
    let (b, bw) = doubler("b_in", "p.b_in", "b_out", "p.b_out", g);
    let a_roots: Vec<NodeId> = aw.iter().map(|write| write.value).collect();

    let fused = try_fuse(KernelProgram::new(a, aw), KernelProgram::new(b, bw)).expect("fuse(a, b)");

    // a's writes preserved verbatim at the head of the writes manifest.
    for (i, &a_root) in a_roots.iter().enumerate() {
        assert_eq!(
            fused.writes()[i].value,
            a_root,
            "a-write root #{i} was renumbered; equivalence broken"
        );
    }

    // every fused write root is a valid node in the fused graph.
    let n_nodes = fused.kernel().graph().len();
    for write in fused.writes() {
        assert!(
            (write.value.0 as usize) < n_nodes,
            "fused write {}@{} has dangling NodeId {:?}",
            write.key,
            write.destination.name(),
            write.value
        );
    }
}

// grade rejection. fusion admits equal grades; a mismatched pair is rejected.
#[test]
fn law_grade_rejection() {
    let (a, aw) = doubler("a_in", "p.a_in", "a_out", "p.a_out", interior_grade());
    let (b, bw) = doubler("b_in", "p.b_in", "b_out", "p.b_out", edge_grade());

    match try_fuse(KernelProgram::new(a, aw), KernelProgram::new(b, bw)) {
        Err(FusionError::GradeMismatch { .. }) => {}
        other => panic!("expected GradeMismatch, got {other:?}"),
    }
}

// an untagged kernel stands outside fusion, even against another untagged
// kernel. tagging is opt-in — the algebra requires an explicit grade.
#[test]
fn law_untagged_rejection() {
    let (a, aw) = doubler(
        "a_in",
        "p.a_in",
        "a_out",
        "p.a_out",
        LaunchGrade::untagged(),
    );
    let (b, bw) = doubler("b_in", "p.b_in", "b_out", "p.b_out", interior_grade());

    match try_fuse(KernelProgram::new(a.clone(), aw.clone()), KernelProgram::new(b.clone(), bw.clone())) {
        Err(FusionError::UntaggedKernel) => {}
        other => panic!("expected UntaggedKernel, got {other:?}"),
    }
    match try_fuse(KernelProgram::new(b, bw), KernelProgram::new(a, aw)) {
        Err(FusionError::UntaggedKernel) => {}
        other => panic!("expected UntaggedKernel (symmetric), got {other:?}"),
    }
}

// write-conflict rejection. two kernels writing the same runtime
// path race in a fused launch. reject syntactically.
#[test]
fn law_write_conflict_rejection() {
    let g = interior_grade();
    let (a, aw) = doubler("a_in", "p.a_in", "shared_out", "p.shared", g.clone());
    let (b, bw) = doubler("b_in", "p.b_in", "shared_out", "p.shared", g);

    match try_fuse(KernelProgram::new(a, aw), KernelProgram::new(b, bw)) {
        Err(FusionError::WriteConflict { runtime_path }) => {
            assert_eq!(runtime_path, "p.shared");
        }
        other => panic!("expected WriteConflict, got {other:?}"),
    }
}

// inter-dep rejection. a writes X, b reads X — fusing would let
// b's stencil reads observe a's just-written values at non-local
// neighbor indices, which would demand a grid-wide barrier. reject.
#[test]
fn law_inter_dep_rejection_forward() {
    let g = interior_grade();
    // a: reads p.src, writes p.shared
    let (a, aw) = doubler("a_in", "p.src", "shared_out", "p.shared", g.clone());
    // b: reads p.shared (what a just wrote), writes p.b_out
    let (b, bw) = doubler("b_in", "p.shared", "b_out", "p.b_out", g);

    match try_fuse(KernelProgram::new(a, aw), KernelProgram::new(b, bw)) {
        Err(FusionError::InterDep { written, .. }) => {
            assert_eq!(written, "p.shared");
        }
        other => panic!("expected InterDep, got {other:?}"),
    }
}

// inter-dep rejection is symmetric. b writes Y, a reads Y — same
// hazard with arguments reversed.
#[test]
fn law_inter_dep_rejection_reverse() {
    let g = interior_grade();
    // a: reads p.shared, writes p.a_out
    let (a, aw) = doubler("a_in", "p.shared", "a_out", "p.a_out", g.clone());
    // b: writes p.shared (what a is reading from)
    let (b, bw) = doubler("b_in", "p.src", "shared_out", "p.shared", g);

    match try_fuse(KernelProgram::new(a, aw), KernelProgram::new(b, bw)) {
        Err(FusionError::InterDep { written, .. }) => {
            assert_eq!(written, "p.shared");
        }
        other => panic!("expected InterDep (reverse), got {other:?}"),
    }
}

// grade derives from Domain<R>. two grades built from the same
// Domain (same R, same Space[s]) compare equal even when the Domain
// values were constructed by separate calls — the algebra compares by
// structure, while DomainId is identity-based and differs across
// constructions.
#[test]
fn law_grade_is_structural_over_domain() {
    let d1 = domain([Space {
        name: "i",
        lo: 0,
        hi: 4,
    }]);
    let d2 = domain([Space {
        name: "i",
        lo: 0,
        hi: 4,
    }]);
    assert_ne!(
        d1.id, d2.id,
        "DomainId is identity-based — independent constructions differ"
    );
    assert_eq!(
        LaunchGrade::from_domain(&d1),
        LaunchGrade::from_domain(&d2),
        "LaunchGrade must be structural, not identity-based",
    );

    // grades over different ranks are distinct.
    let d3 = domain([
        Space {
            name: "i",
            lo: 0,
            hi: 4,
        },
        Space {
            name: "j",
            lo: 0,
            hi: 4,
        },
    ]);
    assert_ne!(
        LaunchGrade::from_domain(&d1),
        LaunchGrade::from_domain(&d3),
        "grades over different ranks must differ",
    );
}

// ----- tile-spec laws -----

/// fusion preserves the tile_spec when both sides match. directly sets
/// `tile_spec` on each kernel (bypassing the `with_tile_spec` builder's
/// manifest check, which is tested separately) so a single shared spec sits
/// on both halves regardless of their disjoint inputs.
#[test]
fn law_tile_spec_preserved_when_both_match() {
    let g = interior_grade();
    let (mut a, aw) = doubler("a_in", "p.a_in", "a_out", "p.a_out", g.clone());
    let (mut b, bw) = doubler("b_in", "p.b_in", "b_out", "p.b_out", g);
    let spec = TileSpec {
        halo: vec![2],
        tiled_field_keys: vec!["shared".into()],
    };
    a.tile_spec = Some(spec.clone());
    b.tile_spec = Some(spec.clone());
    let fused = try_fuse(KernelProgram::new(a, aw), KernelProgram::new(b, bw))
        .expect("matched tile specs must fuse");
    assert_eq!(
        fused.kernel().tile_spec,
        Some(spec),
        "fused kernel must carry the shared spec"
    );
}

/// fuse(tiled, untiled) fails with TileSpecMismatch — a launch carries one
/// smem layout, so both halves declare the same one.
#[test]
fn law_tile_spec_mismatch_rejected() {
    let g = interior_grade();
    let (mut a, aw) = doubler("a_in", "p.a_in", "a_out", "p.a_out", g.clone());
    let (b, bw) = doubler("b_in", "p.b_in", "b_out", "p.b_out", g);
    a.tile_spec = Some(TileSpec {
        halo: vec![2],
        tiled_field_keys: vec!["a_in".into()],
    });
    match try_fuse(KernelProgram::new(a, aw), KernelProgram::new(b, bw)) {
        Err(FusionError::TileSpecMismatch { a, b }) => {
            assert!(
                a.is_some() && b.is_none(),
                "expected a=tiled, b=untiled in the mismatch report"
            );
        }
        other => panic!("expected TileSpecMismatch, got {other:?}"),
    }
}

/// two tiled kernels with different halo widths also fail — a single smem
/// prelude carries one halo.
#[test]
fn law_tile_spec_different_halo_rejected() {
    let g = interior_grade();
    let (mut a, aw) = doubler("a_in", "p.a_in", "a_out", "p.a_out", g.clone());
    let (mut b, bw) = doubler("b_in", "p.b_in", "b_out", "p.b_out", g);
    a.tile_spec = Some(TileSpec {
        halo: vec![2],
        tiled_field_keys: vec!["a_in".into()],
    });
    b.tile_spec = Some(TileSpec {
        halo: vec![3],
        tiled_field_keys: vec!["b_in".into()],
    });
    match try_fuse(KernelProgram::new(a, aw), KernelProgram::new(b, bw)) {
        Err(FusionError::TileSpecMismatch { .. }) => {}
        other => panic!("expected TileSpecMismatch, got {other:?}"),
    }
}

/// `with_tile_spec` rejects keys absent from the kernel's manifest — the
/// dispatch binds the tiled slot's buffer through its manifest entry.
#[test]
#[should_panic(expected = "not in this kernel's field_inputs manifest")]
fn with_tile_spec_rejects_unknown_field() {
    let g = interior_grade();
    let (a, _aw) = doubler("a_in", "p.a_in", "a_out", "p.a_out", g);
    let _ = a.with_tile_spec(TileSpec {
        halo: vec![2],
        tiled_field_keys: vec!["not_in_manifest".into()],
    });
}

/// an all-zero halo leaves the block unextended, so smem would repeat gmem.
/// the builder rejects it.
#[test]
#[should_panic(expected = "at least one axis halo must be > 0")]
fn with_tile_spec_rejects_zero_halo() {
    let g = interior_grade();
    let (a, _aw) = doubler("a_in", "p.a_in", "a_out", "p.a_out", g);
    let _ = a.with_tile_spec(TileSpec {
        halo: vec![0, 0, 0],
        tiled_field_keys: vec!["a_in".into()],
    });
}

/// the smem-footprint helper is the load-bearing piece for the
/// dispatch-side smem allocation. small canonical cases:
///   - cube halo=[2,2,2], block (16, 8, 4), 1 field, f64 (8 bytes):
///       tile = (16+4) * (8+4) * (4+4) = 20*12*8 = 1920 cells
///       bytes = 1920 * 8 * 1 = 15,360
///   - slab halo=[2,0,0] (reconstruct along axis 0 alone), block (32, 8, 1),
///     8 fields, f64: tile = (32+4) * 8 * 1 = 288 cells
///       bytes = 288 * 8 * 8 = 18,432 — vs the 51,840 a fat cube would cost.
#[test]
fn tile_spec_smem_footprint_math() {
    let spec_cube = TileSpec {
        halo: vec![2, 2, 2],
        tiled_field_keys: vec!["x".into()],
    };
    assert_eq!(spec_cube.smem_bytes_per_block(&[16, 8, 4], 8), 1920 * 8);

    let keys: Vec<InputKey> = (0..8).map(|k| InputKey::new(format!("f{k}"))).collect();
    let spec_slab = TileSpec {
        halo: vec![2, 0, 0],
        tiled_field_keys: keys,
    };
    assert_eq!(spec_slab.smem_bytes_per_block(&[32, 8, 1], 8), 288 * 8 * 8);
}

/// the fusion laws hold when both kernels declare `None` for `tile_spec`
/// (the untiled path): identity, grade-mismatch, and untagged all flow
/// through `try_fuse` unchanged.
#[test]
fn untiled_kernels_still_fuse_as_before() {
    let g = interior_grade();
    let (a, aw) = doubler("a_in", "p.a_in", "a_out", "p.a_out", g.clone());
    let (b, bw) = doubler("b_in", "p.b_in", "b_out", "p.b_out", g);
    let fused = try_fuse(KernelProgram::new(a, aw), KernelProgram::new(b, bw))
        .expect("legacy untiled fusion must still work");
    assert!(
        fused.kernel().tile_spec.is_none(),
        "untiled+untiled -> untiled"
    );
}

#[test]
fn in_place_flux_fusion_checks_the_active_sweeps_neighbor_reads() {
    use symbi_abi::FieldRef;
    let indexed = FieldRef::MassFlux(0);
    let active = FieldRef::flux_den();
    let writer = || {
        let (kernel, root) = trace_with(interior_grade(), |cx: TraceCx| {
            (cx.field("stored", indexed) + cx.lit(1.0)).node()
        });
        KernelProgram::new(kernel, vec![KernelWrite::new("new", indexed, root)])
    };
    let reader = |offset| {
        let (kernel, root) = trace_with(interior_grade(), |cx: TraceCx| {
            cx.field_shifted("active", active, 1, 0, offset).node()
        });
        KernelProgram::new(kernel, vec![KernelWrite::new("density", FieldRef::cons_den(), root)])
    };
    assert_eq!(writer().effects().in_place().count(), 1);
    for offset in [-1, 1] {
        for result in [try_fuse(writer(), reader(offset)), try_fuse(reader(offset), writer())] {
            assert!(matches!(result, Err(FusionError::InPlaceNeighborRead { field }) if field == indexed.name()));
        }
    }
}

#[test]
fn independent_writes_with_a_shared_output_key_decline_fusion() {
    let g = interior_grade();
    let (ka, wa) = doubler("u", "p.density", "out", "p.mass", g.clone());
    let (kb, wb) = doubler("v", "p.pressure", "out", "p.energy", g);
    let result = try_fuse(KernelProgram::new(ka, wa), KernelProgram::new(kb, wb));
    assert!(matches!(result, Err(FusionError::OutputKeyConflict { key }) if key == "out"));
}

#[test]
fn a_shared_name_cannot_be_a_field_and_a_scalar_in_one_launch() {
    let g = interior_grade();
    let (ka, wa) = doubler("shared", "p.density", "mass", "p.mass", g.clone());
    let (kb, root) = trace_with(g, |cx: TraceCx| cx.scalar("shared").node());
    let field = KernelProgram::new(ka, wa);
    let scalar = KernelProgram::new(kb, vec![KernelWrite::new("work", "p.work", root)]);
    for result in [try_fuse(field.clone(), scalar.clone()), try_fuse(scalar, field)] {
        assert!(matches!(result, Err(FusionError::ParameterConflict { key }) if key == "shared"));
    }
}

#[test]
fn shared_scalar_parameters_keep_their_element_type() {
    let g = interior_grade();
    let (ka, root_a) = trace_with(g.clone(), |cx: TraceCx| cx.scalar("rate").node());
    let (kb, root_b) = trace_with(g, |cx: TraceCx| cx.with_trace(|trace| trace.scalar_int("rate")));
    let a = KernelProgram::new(ka, vec![KernelWrite::new("a", "p.a", root_a)]);
    let b = KernelProgram::new(kb, vec![KernelWrite::new("b", "p.b", root_b)]);
    assert!(matches!(try_fuse(a, b), Err(FusionError::ParameterConflict { key }) if key == "rate"));
}
