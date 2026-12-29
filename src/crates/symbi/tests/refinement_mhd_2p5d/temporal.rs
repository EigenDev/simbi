// =============================================================================
// temporal.rs
//
// compare fine-grid energy at the same physical time with the spatial
// operator held fixed. measure the interface and interior separately.
//
// usage:
//  cargo test -p symbi --test refinement_mhd_2p5d temporal
// =============================================================================

use super::*;

const END: f64 = 1.0 / 128.0;

fn energy_bands(scheme: Timestepping, steps: usize) -> [Vec<f64>; 2] {
    // piecewise constant reconstruction and a one-sided fan keep the
    // spatial stencil smooth even when characteristic speed bounds cross.
    let k = std::f64::consts::TAU;
    let mut hier = periodic_hierarchy(Solver::Hlle, CtMethod::Contact, scheme, 0.0, |[x, y]| {
        [
            0.66 + 0.015 * (k * y).sin(),
            0.66 + 0.015 * (k * x).cos(),
            0.0,
        ]
    });
    let initial = totals(&hier);
    let dt = END / steps as f64;
    for ii in 1..=steps {
        hier.step_root_with_dt(dt);
        for grid in &hier.levels {
            let state = &grid.state;
            assert_eq!(state.time, ii as f64 * dt);
            assert!(max_div_b(state) < 1e-12);
            let field = state.fields.mhd.as_ref().unwrap();
            for cell in state.geom.interior.iter() {
                assert_eq!(*state.workspace.fofc_flag.at(cell), 0.0);
                for axis in 0..2 {
                    assert!(
                        *field.wave_speed_l[axis].at(cell) > 0.0,
                        "two-sided fan at {cell:?}"
                    );
                }
            }
        }
        for (slot, (start, end)) in initial.into_iter().zip(totals(&hier)).enumerate() {
            assert!(
                (end - start).abs() < 1e-12,
                "{scheme:?} step {ii} slot {slot}: {start} -> {end}"
            );
        }
    }
    let fine = &hier.levels[1].state;
    assert_eq!(fine.time, END);
    let domain = &fine.geom.interior;
    assert_eq!(domain.shape(), [N; 2]);
    let origin = domain.iter().next().unwrap();
    let energy = fine.fields.cons.nrg_field().unwrap();
    let mut bands = [Vec::new(), Vec::new()];
    for cell in domain.iter() {
        let inset = cell
            .into_iter()
            .zip(origin)
            .map(|(index, low)| (index - low).min(low + N as isize - 1 - index))
            .min()
            .unwrap();
        match inset {
            0..=1 => bands[0].push(*energy.at(cell)),
            7.. => bands[1].push(*energy.at(cell)),
            _ => {}
        }
    }
    assert_eq!(bands[0].len(), N * N - (N - 4).pow(2));
    assert_eq!(bands[1].len(), (N - 14).pow(2));
    bands
}

#[test]
fn subcycled_energy_converges_in_the_bulk_and_at_the_interface() {
    for (scheme, bulk_order) in [
        (Timestepping::Euler, 1.0),
        (Timestepping::Rk2, 2.0),
        (Timestepping::Rk3, 3.0),
    ] {
        let runs = [2, 4, 8, 16, 32].map(|steps| energy_bands(scheme, steps));
        // the provisional parent feeds fine ghosts ahead of reflux.
        // the outer two layers can carry a first-order time residual.
        for (band, order) in [1.0, bulk_order].into_iter().enumerate() {
            let differences: Vec<_> = runs
                .windows(2)
                .map(|pair| {
                    let coarse = &pair[0][band];
                    let fine = &pair[1][band];
                    coarse
                        .iter()
                        .zip(fine)
                        .map(|(a, b)| (a - b).abs())
                        .sum::<f64>()
                        / coarse.len() as f64
                })
                .collect();
            assert!(differences.iter().all(|d| d.is_finite() && *d > 0.0));
            // allow a tenth of an order for finite-step effects. the
            // largest observed shortfall on this ladder was 0.010.
            for pair in differences.windows(2) {
                let observed = (pair[0] / pair[1]).log2();
                assert!(
                    observed > order - 0.1,
                    "{scheme:?} band {band}: {observed}, {differences:?}"
                );
            }
        }
    }
}
