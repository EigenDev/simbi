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
                    verify_shared_fluxes,
                );
            }
            for grid in &direct.levels {
                assert_eq!((grid.state.time, grid.state.iteration), (dt, 2));
            }
            let (_, fans) = paired_stages(&mut paired, dt, verify_shared_fluxes);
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
