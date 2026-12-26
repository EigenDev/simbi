// =============================================================================
// tests.rs
//
// census checks.
//
// usage:
//   cargo test -p symbi-sim --lib tests::
// =============================================================================

use super::*;

/// a NaN partial absorbs the other under every op, in either merge order and against the
/// identity of an empty part, matching the grid reducer
#[test]
fn a_nan_partial_absorbs_every_merge_in_either_order() {
    for op in [ReductionOp::Add, ReductionOp::Mul, ReductionOp::Min, ReductionOp::Max] {
        let identity = match CensusPartial::identity(op, 1, false) {
            CensusPartial::Values { values, .. } => values[0],
            _ => unreachable!("a device-form identity carries values"),
        };
        for other in [2.5, -7.0, identity] {
            assert!(combine(op, f64::NAN, other).is_nan(), "{op:?}: NaN merged with {other} lost the NaN");
            assert!(combine(op, other, f64::NAN).is_nan(), "{op:?}: {other} merged with NaN lost the NaN");
        }
    }
    let host = [f64::NAN, 3.0];
    let mut a = CensusPartial::Values { values: vec![host[0]], dropped: 0 };
    a.merge(&CensusPartial::Values { values: vec![host[1]], dropped: 0 }, ReductionOp::Max);
    let mut b = CensusPartial::Values { values: vec![host[1]], dropped: 0 };
    b.merge(&CensusPartial::Values { values: vec![host[0]], dropped: 0 }, ReductionOp::Max);
    assert!(a.round().0[0].is_nan() && b.round().0[0].is_nan(), "a merged maximum dropped the NaN partial");
}

/// a part holding none of the level contributes its identity partial: merged into a holder's
/// partial of every op it changes no accumulator and no dropped count, and it travels under the
/// holder's tag
#[test]
fn an_identity_partial_merges_as_nothing_in_the_holders_form() {
    let held = [0.5, -2.0, 3.25];
    for op in [ReductionOp::Add, ReductionOp::Mul, ReductionOp::Min, ReductionOp::Max] {
        for host_readable in [true, false] {
            let holder = if sums_exactly(op, host_readable) {
                let sums = held.iter().map(|&v| { let mut s = symbi_algebra::ExactSum::new(); s.add(v); s }).collect();
                CensusPartial::Sums { values: sums, dropped: 4 }
            } else {
                CensusPartial::Values { values: held.to_vec(), dropped: 4 }
            };
            let identity = CensusPartial::identity(op, held.len(), host_readable);
            assert_eq!(identity.tag(), holder.tag(), "{op:?} host_readable={host_readable}: the identity travels under another tag");
            let mut merged = holder.clone();
            merged.merge(&identity, op);
            assert_eq!(merged.round(), holder.round(), "{op:?} host_readable={host_readable}: the identity changed the merge");
        }
    }
}

fn axis(edges: &[f64]) -> BinAxis {
    BinAxis::new("a", edges.to_vec()).expect("valid edges")
}

#[test]
fn geometry_only_axes_are_cacheable_but_state_and_time_axes_are_not() {
    let evaluator = |axis_node: &str| {
        let cfg = symbi_source_compile::CensusConfig::from_json(&format!(
            r#"{{
                "name":"cacheability", "op":"add",
                "axes":[{{"name":"a", "expr":0, "edges":[0.0,1.0]}}],
                "values":[2], "value_names":["mass"], "params":[],
                "nodes":[
                    {{"op":"{axis_node}"}},
                    {{"op":"VARIABLE_RHO"}},
                    {{"op":"VARIABLE_DV"}}
                ]
            }}"#
        ))
        .unwrap();
        CensusEvaluator::new(&cfg).unwrap()
    };

    assert!(evaluator("VARIABLE_X1").axes_are_geometry_only());
    assert!(evaluator("VARIABLE_DV").axes_are_geometry_only());
    assert!(!evaluator("VARIABLE_RHO").axes_are_geometry_only());
    assert!(!evaluator("VARIABLE_T").axes_are_geometry_only());
}

#[test]
fn edges_must_strictly_increase() {
    // a repeated edge makes a bin no value can land in, and a decreasing one makes the
    // search return the wrong bin. both must be refused at registration, not produce a
    // census that quietly bins nothing.
    assert!(BinAxis::new("a", vec![0.0]).is_err(), "one edge is no bin");
    assert!(BinAxis::new("a", vec![]).is_err());
    let repeated = BinAxis::new("a", vec![0.0, 1.0, 1.0, 2.0]).unwrap_err();
    assert!(repeated.contains("strictly increase"), "{repeated}");
    let backwards = BinAxis::new("a", vec![0.0, 2.0, 1.0]).unwrap_err();
    assert!(backwards.contains("strictly increase"), "{backwards}");
    assert!(BinAxis::new("a", vec![0.0, f64::INFINITY]).is_err());
}

#[test]
fn bins_are_half_open_with_a_closed_outer_edge() {
    let a = axis(&[0.0, 1.0, 2.0, 3.0]);
    assert_eq!(a.n_bins(), 3);
    // a value on a bin's lower edge belongs to that bin.
    assert_eq!(a.bin(0.0), Some(0));
    assert_eq!(a.bin(1.0), Some(1));
    assert_eq!(a.bin(2.0), Some(2));
    assert_eq!(a.bin(0.5), Some(0));
    assert_eq!(a.bin(2.999), Some(2));
    // the outermost edge is closed, so a value sitting exactly on the domain boundary
    // is counted rather than silently dropped.
    assert_eq!(a.bin(3.0), Some(2));
    // outside, on either side.
    assert_eq!(a.bin(-1.0e-9), None);
    assert_eq!(a.bin(3.000001), None);
    // NaN compares false in both directions, so it belongs to no bin.
    assert_eq!(a.bin(f64::NAN), None);
}

#[test]
fn no_axes_is_a_single_bucket_global_reduction() {
    // total mass and energy are a census with no bins. if the mechanism cannot express
    // that, it is not a generalization of the whole-field reduction.
    let spec = CensusSpec::new(
        "conservation",
        vec![],
        vec!["mass".into(), "energy".into()],
        ReductionOp::Add,
    )
    .expect("valid");
    assert_eq!(spec.n_segments(), 1);
    assert_eq!(spec.segment(&[]), Some(0));
    assert_eq!(spec.segment_marker(&[]), 0);
}

#[test]
fn axes_take_an_outer_product_with_the_last_varying_fastest() {
    // two axes give the histogram per shell. the flat index must be row-major over the
    // axes in registration order, so a reader reshaping to [n_0, n_1] recovers them.
    let spec = CensusSpec::new(
        "phase",
        vec![
            BinAxis::new("r", vec![0.0, 1.0, 2.0]).unwrap(),
            BinAxis::new("xi", vec![0.0, 10.0, 20.0, 30.0]).unwrap(),
        ],
        vec!["m".into()],
        ReductionOp::Add,
    )
    .expect("valid");
    assert_eq!(spec.n_segments(), 6);
    assert_eq!(spec.segment(&[0.5, 5.0]), Some(0));
    assert_eq!(spec.segment(&[0.5, 15.0]), Some(1));
    assert_eq!(spec.segment(&[0.5, 25.0]), Some(2));
    assert_eq!(spec.segment(&[1.5, 5.0]), Some(3));
    assert_eq!(spec.segment(&[1.5, 25.0]), Some(5));
}

#[test]
fn a_cell_outside_any_axis_falls_outside_the_binning() {
    // the bucket is a point in the outer product, so a cell inside the radial edges but
    // outside the angular ones has no bucket. binning it on the axes that did match
    // would silently attribute it to the wrong shell.
    let spec = CensusSpec::new(
        "phase",
        vec![
            BinAxis::new("r", vec![0.0, 1.0, 2.0]).unwrap(),
            BinAxis::new("xi", vec![0.0, 10.0]).unwrap(),
        ],
        vec!["m".into()],
        ReductionOp::Add,
    )
    .expect("valid");
    assert_eq!(spec.segment(&[0.5, 5.0]), Some(0));
    assert_eq!(spec.segment(&[0.5, 50.0]), None);
    assert_eq!(spec.segment(&[9.0, 5.0]), None);
    // the marker handed to the reduction is past the last bucket, so the cell is
    // counted as outside the binning rather than folded into bucket zero.
    assert_eq!(spec.segment_marker(&[0.5, 50.0]), 2);
    assert!(spec.segment_marker(&[0.5, 50.0]) >= spec.n_segments() as u32);
    // and it is not the excluded marker, which sits strictly further out: this cell was
    // meant to be reduced and simply fell outside the edges, which is a shortfall to report
    // rather than a cell that was never part of the reduction.
    assert!(
        spec.segment_marker(&[0.5, 50.0]) < spec.n_segments() as u32 + SEGMENT_EXCLUDED_OFFSET
    );
}

#[test]
fn a_product_reduction_is_refused_at_registration() {
    let err = CensusSpec::new("bad", vec![], vec!["m".into()], ReductionOp::Mul).unwrap_err();
    assert!(err.contains("not a meaningful reduction"), "{err}");
}

#[test]
fn a_census_must_register_at_least_one_value() {
    let err = CensusSpec::new("bad", vec![], vec![], ReductionOp::Add).unwrap_err();
    assert!(err.contains("registers no values"), "{err}");
}

#[test]
fn duplicate_axis_names_are_refused() {
    // the axis name labels the edges in the output, so two axes sharing one is an
    // unreadable result rather than a harmless collision.
    let err = CensusSpec::new(
        "bad",
        vec![
            BinAxis::new("r", vec![0.0, 1.0]).unwrap(),
            BinAxis::new("r", vec![0.0, 1.0]).unwrap(),
        ],
        vec!["m".into()],
        ReductionOp::Add,
    )
    .unwrap_err();
    assert!(err.contains("both named 'r'"), "{err}");
}

#[test]
fn log_spaced_edges_bin_a_decade_per_bin() {
    // shells are cut in log radius, so the edges are not uniform. explicit edges mean
    // that needs no spacing rule — the axis bins whatever is handed to it.
    let edges: Vec<f64> = (0..=4).map(|k| 10.0_f64.powi(k)).collect();
    let a = BinAxis::new("r", edges).unwrap();
    assert_eq!(a.n_bins(), 4);
    assert_eq!(a.bin(1.0), Some(0));
    assert_eq!(a.bin(9.99), Some(0));
    assert_eq!(a.bin(10.0), Some(1));
    assert_eq!(a.bin(1000.0), Some(3));
    assert_eq!(a.bin(10000.0), Some(3));
    assert_eq!(a.bin(0.5), None);
}
