// =============================================================================
// tests.rs
//
// compare batched forecast nodes with independent scalar lifts on host storage.
//
// usage:
//   cargo test -p symbi --lib coupled::projection
// =============================================================================
use super::*;
use crate::sim::evolve::coupled::{
    fan::state,
    geometry::{recover, waves},
};
use symbi_hydro::{EnergySlot, Regime, rmhd::Rmhd};

fn row(ii: usize) -> (Conserved, Pair) {
    let x = ii as f64 / 1024.;
    let primitive = [
        1. + x,
        0.7 - 0.1 * x,
        -0.25 + 0.03 * x,
        0.15,
        0.1,
        0.3,
        -0.25,
        0.4 + 0.15 * x,
    ];
    let gas = Rmhd.to_conserved(&EOS, &state(primitive).unwrap());
    (
        [
            gas.den(),
            gas.nrg().value(),
            gas.mom()[0],
            gas.mom()[1],
            gas.mom()[2],
            gas.mag()[2],
        ],
        [primitive[5], primitive[6]],
    )
}

#[test]
fn both_sweeps_match_the_scalar_lifts_through_a_partial_packet() {
    let batch = Projection::<f64, HostMemory>::new(3).unwrap();
    let mut checked = 0;
    for count in [3, 1, 2] {
        let mut cells = vec![[0.; 8]; count];
        batch
            .recover(count, |ii| row(ii + checked), |ii, q| cells[ii] = q)
            .unwrap();
        let mut points: Vec<_> = cells
            .iter()
            .map(|&q| Point {
                q,
                ..Default::default()
            })
            .collect();
        batch.speeds(&mut points);
        for (ii, point) in points.iter().enumerate() {
            let (gas, magnetic) = row(ii + checked);
            let reference = recover(gas, magnetic).unwrap();
            assert_eq!(point.q.map(f64::to_bits), reference.map(f64::to_bits));
            assert_ne!(waves(reference, 0), waves(reference, 1));
            for dd in 0..2 {
                assert_eq!(
                    point.w[dd].map(f64::to_bits),
                    waves(reference, dd).map(f64::to_bits)
                );
            }
        }
        checked += count;
    }
    assert_eq!(checked, 6);
}

#[test]
fn failed_recovery_preserves_the_fallback_and_the_next_batch() {
    let batch = Projection::<f64, HostMemory>::new(4).unwrap();
    for (slot, value) in [
        (0, -1.),
        (0, 0.),
        (0, f64::NAN),
        (1, -4.),
        (1, f64::INFINITY),
        (5, f64::NAN),
    ] {
        let invalid = |ii| {
            let (mut gas, b) = row(ii);
            if ii == 2 {
                gas[slot] = value;
                assert!(recover(gas, b).is_none());
            }
            (gas, b)
        };
        assert!(batch.recover(4, invalid, |_, _| ()).is_none());
        let mut ok = 0;
        batch.recover(4, row, |_, _| ok += 1).unwrap();
        assert_eq!(ok, 4);
    }
}

#[test]
fn unavailable_ghost_keeps_invalid_characteristics() {
    let batch = Projection::<f64, HostMemory>::new(2).unwrap();
    let mut a = Point::default();
    let (cons, b) = row(0);
    a.q = recover(cons, b).unwrap();
    let mut points = [a, Point::default(), a];
    batch.speeds(&mut points);
    assert!(points[1].w.iter().flatten().all(|x| x.is_nan()));
    assert_eq!(points[0].w, points[2].w);
    assert!(points[0].w[0][0] < 0.);
}
