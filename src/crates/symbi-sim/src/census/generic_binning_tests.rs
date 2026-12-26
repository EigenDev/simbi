// =============================================================================
// generic_binning_tests.rs
//
// generic binning tests checks for census.
//
// usage:
//   cargo test -p symbi-sim --lib generic_binning_tests::
// =============================================================================

use super::*;

fn spec(axes: Vec<BinAxis>) -> CensusSpec {
    CensusSpec::new("t", axes, vec!["v".to_string()], ReductionOp::Add).expect("spec")
}

/// the carrier-generic binning must agree exactly with the independent partition-point
/// implementation, on every coordinate a cell can present.
///
/// compared against `segment` — the `edges.partition_point` search — and not against
/// `segment_marker`, which now delegates to the generic form and would compare the function
/// to itself. two genuinely different searches (a binary partition versus a linear count of
/// edges at or below x) agreeing on the whole edge-case sweep is the evidence; the delegation
/// is then what keeps host and device from drifting apart afterwards.
#[test]
fn the_generic_marker_matches_the_host_marker_everywhere() {
    let cases: Vec<Vec<BinAxis>> = vec![
        vec![BinAxis::new("a", vec![0.0, 1.0, 2.0, 3.0]).unwrap()],
        vec![BinAxis::new("a", vec![-2.0, -0.5, 0.5, 4.0, 9.0]).unwrap()],
        vec![
            BinAxis::new("a", vec![0.0, 1.0, 2.0]).unwrap(),
            BinAxis::new("b", vec![10.0, 20.0, 30.0, 40.0]).unwrap(),
        ],
    ];
    for axes in cases {
        let sp = spec(axes.clone());
        let n_seg = sp.n_segments();
        // a sweep that lands on every edge, just inside and just outside each, between
        // edges, far outside both ends, and NaN — the coordinates where a binning rule
        // differs from a neighboring one.
        let mut probes: Vec<f64> = vec![f64::NAN, -1.0e300, 1.0e300];
        for axis in &axes {
            for &e in axis.edges() {
                probes.extend([e, e - 1.0e-12, e + 1.0e-12, e - 0.5, e + 0.5]);
            }
        }
        for &x in &probes {
            for &y in &probes {
                let coords: Vec<f64> = if axes.len() == 1 { vec![x] } else { vec![x, y] };
                let want = sp.segment(&coords).map_or(n_seg, |b| b);
                let got = segment_marker_generic::<f64>(&axes, &coords, n_seg);
                assert_eq!(
                    got, want as f64,
                    "binning disagrees at {coords:?}: counting search {got} vs partition \
                     point {want}"
                );
                if axes.len() == 1 {
                    break;
                }
            }
        }
    }
}

/// the outer edge is in the last bin, not one past it: a value sitting exactly on the
/// domain's outer boundary is real data, and dropping it would quietly under-count the
/// outermost shell of every profile.
#[test]
fn a_value_on_the_outer_edge_lands_in_the_last_bin() {
    let axes = vec![BinAxis::new("a", vec![0.0, 1.0, 2.0]).unwrap()];
    let sp = spec(axes.clone());
    assert_eq!(
        segment_marker_generic::<f64>(&axes, &[2.0], sp.n_segments()),
        1.0
    );
    // and just past it is dropped, not folded back in.
    assert_eq!(
        segment_marker_generic::<f64>(&axes, &[2.0 + 1.0e-9], sp.n_segments()),
        sp.n_segments() as f64
    );
}
