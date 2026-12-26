// =============================================================================
// solver_matrix_tests.rs
//
// solver matrix tests checks for substrate seam.
//
// usage:
//   cargo test -p symbi-sim --lib solver_matrix_tests::
// =============================================================================

use super::{RegimeKind, Solver};

// the (solver, regime) validity matrix is what a config is checked against, so it must admit
// exactly the pairs that have a baked face-flux kernel — no more. a pair it admits without one
// panics at the first dispatch, after the queue slot is spent;
// `every_solver_the_matrix_accepts_has_its_face_flux_baked` is the other half of this contract.
// on a curved spacetime the relativistic gas carries the HLLE flux alone; every other
// solver is refused in the words a configuration uses for it and for the spacetime
#[test]
fn the_curved_gas_flux_is_hlle_and_every_other_solver_is_refused_by_name() {
    assert_eq!(Solver::Hlle.curved_gas_refusal("schwarzschild_ks"), None);
    for solver in [Solver::Hllc, Solver::HllcPlus, Solver::Hlld] {
        let refusal = solver.curved_gas_refusal("kerr_ks").expect("a refusal");
        assert!(
            refusal.contains(&format!("solver '{}'", solver.config_name()))
                && refusal.contains("has no flux on the curved spacetime 'kerr_ks'")
                && refusal.contains("use solver = 'hlle'"),
            "{refusal}"
        );
    }
    let names: Vec<&str> = Solver::ALL.iter().map(|s| s.config_name()).collect();
    assert_eq!(names, ["hlle", "hllc", "hllc_plus", "hlld"]);
}

// on a curved spacetime the magnetized relativistic gas carries the HLLE and HLLD fluxes;
// the contact-resolving solvers are refused in the words of the request
#[test]
fn the_curved_magnetized_flux_is_hlle_or_hlld_and_the_contact_solvers_are_refused_by_name() {
    for solver in [Solver::Hlle, Solver::Hlld] {
        assert_eq!(solver.curved_magnetized_refusal("schwarzschild_ks"), None);
    }
    for solver in [Solver::Hllc, Solver::HllcPlus] {
        let refusal = solver.curved_magnetized_refusal("kerr_ks").expect("a refusal");
        assert!(
            refusal.contains(&format!("solver '{}'", solver.config_name()))
                && refusal.contains("has no flux on the curved spacetime 'kerr_ks'")
                && refusal.contains("use solver = 'hlle' or 'hlld'"),
            "{refusal}"
        );
    }
}

#[test]
fn valid_for_matrix() {
    // HLLE is universal: two waves, every regime has them.
    for r in [
        RegimeKind::Newtonian,
        RegimeKind::IsoNewtonian,
        RegimeKind::Rhd,
        RegimeKind::Rmhd,
        RegimeKind::NewtonianMhd,
        RegimeKind::IsoMhd,
    ] {
        assert!(Solver::Hlle.valid_for(r), "hlle universal: {r:?}");
    }

    // HLLD is the five-wave MHD solver.
    for r in [
        RegimeKind::Rmhd,
        RegimeKind::NewtonianMhd,
        RegimeKind::IsoMhd,
    ] {
        assert!(Solver::Hlld.valid_for(r), "hlld valid for MHD: {r:?}");
    }
    for r in [
        RegimeKind::Newtonian,
        RegimeKind::IsoNewtonian,
        RegimeKind::Rhd,
    ] {
        assert!(!Solver::Hlld.valid_for(r), "hlld is MHD-only: {r:?}");
    }

    // HLLC resolves a contact wave, so it needs one to exist. an isothermal closure
    // `p = c^2 rho` leaves no independent thermodynamic degree of freedom and hence no entropy
    // wave — the characteristic families are `u +/- c` alone and HLLC degenerates to HLL. that
    // is a property of the closure, not of the magnetic field, so it rules out isothermal hydro
    // exactly as it rules out isothermal MHD; no HLLC kernel is baked for either.
    for r in [
        RegimeKind::Newtonian,
        RegimeKind::Rhd,
        RegimeKind::NewtonianMhd,
        RegimeKind::Rmhd,
    ] {
        assert!(Solver::Hllc.valid_for(r), "hllc valid for {r:?}");
    }
    for r in [RegimeKind::IsoNewtonian, RegimeKind::IsoMhd] {
        assert!(
            !Solver::Hllc.valid_for(r),
            "hllc must be refused for {r:?}: an isothermal closure carries no contact wave, and \
             no isothermal HLLC flux kernel is baked, so admitting it panics at dispatch"
        );
    }

    // HLLC+ is HLLC plus two additive dissipation rescalings, each derived from the
    // newtonian `rho c du` impedance, so it is admissible on the newtonian gas contact and
    // refused everywhere the derivation does not reach: the relativistic inertia carries the
    // lorentz factor and the specific enthalpy, the MHD star states carry the null vs
    // non-null normal-field branches, and an isothermal closure has no contact wave at all.
    assert!(Solver::HllcPlus.valid_for(RegimeKind::Newtonian));
    assert!(
        Solver::Hllc.valid_for(RegimeKind::Newtonian),
        "HLLC+ cannot be admissible where plain hllc is not"
    );
    assert!(Solver::HllcPlus.valid_for(RegimeKind::Rhd));
    for r in [
        RegimeKind::IsoNewtonian,
        RegimeKind::IsoMhd,
        RegimeKind::NewtonianMhd,
        RegimeKind::Rmhd,
    ] {
        assert!(
            !Solver::HllcPlus.valid_for(r),
            "HLLC+ must be refused for {r:?}"
        );
    }
}
