// =============================================================================
// contact.rs
//
// a moving density contrast isolates the extrapolated coarse input.
// the two half steps on the live fields supply a matched reference.
//
// usage:
//   cargo test -p symbi --test refinement_mhd_2p5d moving_contact
// =============================================================================
use super::*;

const SPEED: f64 = 0.415;
const RHO: f64 = 0.125;
const JUMP: f64 = 4.0 - RHO;

pub(super) fn seed(parent: [isize; 2]) -> Rel {
    let hier = periodic_seed(
        Solver::Hlle,
        CtMethod::Contact,
        Timestepping::Rk3,
        0.,
        RHO,
        1e-6,
        |_| [SPEED, SPEED, 0.],
        |_| [1e-4, 2e-4, 1e-4],
    );
    let fine = &hier.levels[1];
    let corner = parent.map(|x| 2 * x + 1);
    let w = lorentz();
    let fields = fine.state.fields.cons.exchange_fields();
    assert_eq!(fields.len(), 5);
    // at fixed pressure, velocity and B the enthalpy density gains
    // exactly the rest density increment.
    let momentum = w * w * SPEED;
    for (field, delta) in fields.iter().zip([w, momentum, momentum, 0., w * (w - 1.)]) {
        field.set(corner, *field.at(corner) + JUMP * delta);
    }
    fine.kernels.c2p(&fine.state);
    assert_eq!(fine.kernels.recovery_status(&fine.state), 0);
    assert!((*fine.state.fields.prim.rho.at(corner) - 4.0).abs() < 1e-12);
    hier.sync_fine_to_coarse(0);
    hier.prolong_cf(1, 1.0);
    hier.fill_physical_ghosts(1);
    hier
}

fn lorentz() -> f64 {
    (1. - SPEED * SPEED - SPEED * SPEED).sqrt().recip()
}

pub(super) fn constant_field_exchange(coarse: &Store, fine: &Store, cov: &Domain<2>) {
    // a contact with uniform B and velocity has a constant electric field.
    // each coincident face and edge must carry the prescribed fine transport.
    share_interface(coarse, fine, cov);
    let coarse_e = &coarse.fields.mhd.as_ref().unwrap().efield[0];
    let fine_e = &fine.fields.mhd.as_ref().unwrap().efield[0];
    let far = cov.spaces.each_ref().map(|axis| axis.hi);
    assert_eq!(*coarse_e.at(far), *fine_e.at(far.map(|v| 2 * v)));
    for dd in 0..2 {
        let parent = fluxes(coarse, dd);
        let child = fluxes(fine, dd);
        interface(cov, dd, |face, lo, hi| {
            assert_eq!(*coarse_e.at(face), *fine_e.at(lo));
            for (c, f) in parent.iter().zip(&child) {
                assert_eq!(*c.at(face), 0.5 * (f.at(lo) + f.at(hi)));
            }
        });
    }
}

pub(super) fn snapshot(hier: &Rel) -> Vec<u64> {
    let mut data = Vec::new();
    let bits = |value: f64| {
        assert!(value.is_finite());
        value.to_bits()
    };
    for grid in &hier.levels {
        let store = &grid.state;
        let m = store.fields.mhd.as_ref().unwrap();
        let mut cell = store.fields.cons.exchange_fields();
        cell.extend(store.fields.prim.exchange_fields());
        cell.extend(m.bcell.b.iter());
        for field in cell {
            data.extend(store.geom.interior.iter().map(|p| bits(*field.at(p))));
        }
        for dd in 0..2 {
            data.extend(
                store
                    .geom
                    .interior
                    .extend(dd, 0, 1)
                    .iter()
                    .map(|p| bits(*m.bface[dd].at(p))),
            );
        }
    }
    data
}

#[test]
fn moving_contact_switches_to_direct_solves_on_a_negative_projected_density() {
    for parent in [[16, 16], [8, 16], [23, 16], [16, 23]] {
        for fraction in [0.32, 0.67, 0.69] {
            let mut paired = seed(parent);
            let mut direct = seed(parent);
            let dt = fraction * paired.levels[0].state.geom.dx[0];
            let initial = totals(&paired);
            let expected = lorentz() * (RHO + JUMP / 4. * (1. - 4. * SPEED * fraction));
            // the high corner child loses excess mass through both outer faces.
            let entry = *paired.levels[0].state.fields.cons.den.at(parent);
            assert!((entry - lorentz() * (RHO + JUMP / 4.)).abs() < 1e-12);
            assert_eq!(expected < 0., fraction == 0.69);
            assert!(expected.is_finite() && expected != 0.);
            for (ll, grid) in paired.levels.iter().enumerate() {
                assert!(dt / (1 << ll) as f64 <= grid.kernels.cfl(&grid.state));
            }
            for _ in 0..2 {
                advance(
                    &mut direct,
                    0.5 * dt,
                    Schedule::IntegratedRk3(PpmIntegral::Events),
                    None,
                    constant_field_exchange,
                );
            }
            for grid in &direct.levels {
                assert_eq!((grid.state.time, grid.state.iteration), (dt, 2));
            }
            let (_, fans) = paired_stages(&mut paired, dt, constant_field_exchange);
            if expected < 0. {
                fans.check_refusal(1);
                assert!(
                    snapshot(&paired) == snapshot(&direct),
                    "live replay differs at {parent:?}"
                );
            } else {
                fans.check();
            }
            assert_transfer_invariants(
                &paired.levels[0].state,
                &paired.levels[1].state,
                paired.levels[0].coverage.as_ref().unwrap(),
                "moving contact",
            );
            for (ll, grid) in paired.levels.iter().enumerate() {
                assert_eq!(grid.state.time, dt);
                assert_eq!(grid.state.iteration, 1 << ll);
            }
            for (a, b) in initial.into_iter().zip(totals(&paired)) {
                assert!((a - b).abs() < 1e-12);
            }
        }
    }
}
