// =============================================================================
// magnetic.rs
//
// magnetic checks for HLLC.
//
// usage:
//   cargo test -p symbi-hydro --lib tests::magnetic
// =============================================================================

use super::*;

#[test]
fn hllc_rmhd_takes_the_hll_flux_at_a_face_with_a_residual_normal_field() {
    let (l, r) = rm_captured(RM_CAPTURED_NORMAL);
    // the fixture reaches the defect: the normal field passes the null-field test and the
    // intermediate state runs at several times the speed of light
    let invg2 = rm_invg2(&l, &r, RM_GAMMA);
    assert!(
        invg2 < -40.0,
        "the captured face no longer has a superluminal intermediate state: 1 - v^2 = {invg2}"
    );
    assert_eq!(rm_branch(&l, &r, RM_GAMMA), RmhdHllcBranch::Hll);
    let (flux, hll) = (rm_hllc(&l, &r, RM_GAMMA), rm_hlle(&l, &r, RM_GAMMA));
    assert_eq!(rm_slots(&flux), rm_slots(&hll));
    // the transverse momentum flux stays between the two side fluxes; the three-wave
    // expressions on the superluminal state return +6.2e-13 for side fluxes of -1.3e-14
    let eos = IdealGas { gamma: RM_GAMMA };
    let nhat: Normalized<Physical<f64, 3>> = Normalized::axis(0);
    let sides = [
        Rmhd.to_flux(&l, &nhat, &eos).mom[1],
        Rmhd.to_flux(&r, &nhat, &eos).mom[1],
    ];
    let reach = rm_diffusion(&l, &r, RM_GAMMA);
    assert!(
        (flux.mom[1] - sides[0]).abs() <= reach && (flux.mom[1] - sides[1]).abs() <= reach,
        "transverse momentum flux {:e} against side fluxes {sides:?} and diffusion {reach:e}",
        flux.mom[1]
    );
    // with the same states and an exactly zero normal field the null-field construction
    // applies and the flux is finite
    let (l, r) = rm_captured(0.0);
    assert_eq!(rm_branch(&l, &r, RM_GAMMA), RmhdHllcBranch::NullField);
    assert!(rm_slots(&rm_hllc(&l, &r, RM_GAMMA)).iter().all(|f| f.is_finite()));
}

#[test]
fn hllc_rmhd_stays_within_the_hll_diffusion_as_the_normal_field_passes_zero() {
    // gas at rest in a tangential field of 1.2 along the second axis, with a field of
    // +0.05 and -0.05 along the third on the two sides: for a normal field b the
    // intermediate transverse velocity is about 0.04 / |b|, directed across the field of 1.2
    let pair = |bn: f64| {
        (
            rm_prim(1.0, [0.0; 3], 0.5, [bn, 1.2, 0.05]),
            rm_prim(1.0, [0.0; 3], 0.5, [bn, 1.2, -0.05]),
        )
    };
    let (mut null, mut hll, mut three) = (0, 0, 0);
    for bn in rm_normal_fields() {
        let (l, r) = pair(bn);
        let flux = rm_hllc(&l, &r, RM_GAMMA);
        assert!(rm_slots(&flux).iter().all(|f| f.is_finite()), "bn = {bn:e}");
        let apart = rm_apart(&flux, &rm_hlle(&l, &r, RM_GAMMA));
        let reach = rm_diffusion(&l, &r, RM_GAMMA);
        assert!(
            apart <= reach,
            "bn = {bn:e}: the flux departs from the hll flux by {apart:e}, beyond the hll diffusion {reach:e}"
        );
        let invg2 = rm_invg2(&l, &r, RM_GAMMA);
        match rm_branch(&l, &r, RM_GAMMA) {
            RmhdHllcBranch::NullField => {
                assert!(bn.abs() <= 1.0e-15, "bn = {bn:e} took the null-field flux");
                null += 1;
            }
            RmhdHllcBranch::Hll => {
                assert!(invg2 <= 0.0, "bn = {bn:e}: 1 - v^2 = {invg2}");
                assert_eq!(apart, 0.0, "bn = {bn:e}");
                hll += 1;
            }
            RmhdHllcBranch::NormalField => {
                assert!(invg2 > 0.0 && invg2 <= 1.0, "bn = {bn:e}: 1 - v^2 = {invg2}");
                // the three-wave flux is in use: it removes diffusion the hll flux carries
                assert!(apart > 1.0e-3, "bn = {bn:e}: departure {apart:e}");
                three += 1;
            }
            RmhdHllcBranch::Upwind => panic!("bn = {bn:e}: gas at rest sits inside the fan"),
        }
        // the mirrored normal field mirrors the two transverse momentum fluxes and leaves
        // the mass, normal momentum, energy and transverse field fluxes
        let (ml, mr) = pair(-bn);
        let (a, b) = (rm_slots(&flux), rm_slots(&rm_hllc(&ml, &mr, RM_GAMMA)));
        for qq in [0, 1, 4, 6, 7] {
            assert!((a[qq] - b[qq]).abs() <= 1.0e-15, "bn = {bn:e} slot {qq}: {} vs {}", a[qq], b[qq]);
        }
        for qq in [2, 3] {
            assert!((a[qq] + b[qq]).abs() <= 1.0e-15, "bn = {bn:e} slot {qq}: {} vs {}", a[qq], b[qq]);
        }
    }
    // the sweep reaches all three constructions: zero and its two rounding neighbors on
    // each side, the residual range, and normal fields of 0.1 and 1
    assert_eq!((null, hll, three), (7, 18, 4));
}

#[test]
fn hllc_rmhd_returns_the_physical_flux_of_equal_states_at_every_normal_field() {
    let eos = IdealGas { gamma: RM_GAMMA };
    let nhat: Normalized<Physical<f64, 3>> = Normalized::axis(0);
    for bn in rm_normal_fields() {
        for v in [[0.0; 3], [0.3, 0.2, -0.1], [-0.3, -0.5, 0.4]] {
            let prim = rm_prim(1.0, v, 0.5, [bn, 1.2, 0.4]);
            let (flux, exact) = (rm_hllc(&prim, &prim, RM_GAMMA), Rmhd.to_flux(&prim, &nhat, &eos));
            let apart = rm_apart(&flux, &exact);
            assert!(apart <= 4.0e-15, "bn = {bn:e}, v = {v:?}: {apart:e}");
        }
    }
}

#[test]
fn hllc_rmhd_holds_a_contact_at_rest_with_and_without_a_normal_field() {
    for (bn, branch) in [(0.5, RmhdHllcBranch::NormalField), (0.0, RmhdHllcBranch::NullField)] {
        let l = rm_prim(1.0, [0.0; 3], 0.5, [bn, 1.2, 0.0]);
        let r = rm_prim(0.25, [0.0; 3], 0.5, [bn, 1.2, 0.0]);
        assert_eq!(rm_branch(&l, &r, RM_GAMMA), branch);
        let (flux, hll) = (rm_hllc(&l, &r, RM_GAMMA), rm_hlle(&l, &r, RM_GAMMA));
        assert!(flux.den.abs() <= 1.0e-15, "bn = {bn}: mass flux {:e}", flux.den);
        assert!(hll.den > 0.3, "bn = {bn}: the hll flux diffuses the contact at {:e}", hll.den);
    }
}

#[test]
fn hllc_newtonian_uniform_is_physical_flux() {
    let eos = IdealGas { gamma: 5.0 / 3.0 };
    let nhat = Normalized::axis(0);
    let cases = [
        nm_prim(1.0, [0.0, 0.0, 0.0], 1.0, [0.5, 1.0, 0.0]),
        nm_prim(0.7, [0.3, -0.2, 0.1], 0.9, [0.4, 0.2, -0.6]),
        nm_prim(1.2, [-0.4, 0.0, 0.3], 1.5, [0.0, 0.8, -0.3]), // Bn = 0
    ];
    for (ii, prim) in cases.iter().enumerate() {
        let flux = hllc_newtonian(&eos, prim, prim, &nhat, 0.0, ShockwaveLimiter::Standard);
        let exact = NewtonianMhd.to_flux(prim, &nhat, &eos);
        assert_mhd_flux_eq(&flux, &exact, &format!("uniform case {ii}"));
    }
}

#[test]
fn hllc_newtonian_b_zero_matches_hydro_flux() {
    let eos = IdealGas { gamma: 1.4 };
    let nhat = Normalized::axis(0);
    let prim = nm_prim(1.3, [0.4, -0.2, 0.1], 0.7, [0.0, 0.0, 0.0]);
    let flux = hllc_newtonian(&eos, &prim, &prim, &nhat, 0.0, ShockwaveLimiter::Standard);
    let exact = NewtonianMhd.to_flux(&prim, &nhat, &eos);
    assert_mhd_flux_eq(&flux, &exact, "b=0 uniform");
}

#[test]
fn hllc_newtonian_supersonic_upwinds() {
    let eos = IdealGas { gamma: 5.0 / 3.0 };
    let nhat = Normalized::axis(0);
    let pl = nm_prim(1.0, [5.0, 0.2, 0.0], 1.0, [0.3, 0.5, 0.0]);
    let pr = nm_prim(0.5, [5.0, -0.1, 0.2], 0.4, [0.3, -0.4, 0.1]);
    let f = hllc_newtonian(&eos, &pl, &pr, &nhat, 0.0, ShockwaveLimiter::Standard);
    assert_mhd_flux_eq(
        &f,
        &NewtonianMhd.to_flux(&pl, &nhat, &eos),
        "supersonic-right",
    );
    // mirror: supersonic-left
    let pl2 = nm_prim(1.0, [-5.0, 0.2, 0.0], 1.0, [0.3, 0.5, 0.0]);
    let pr2 = nm_prim(0.5, [-5.0, -0.1, 0.2], 0.4, [0.3, -0.4, 0.1]);
    let f2 = hllc_newtonian(&eos, &pl2, &pr2, &nhat, 0.0, ShockwaveLimiter::Standard);
    assert_mhd_flux_eq(
        &f2,
        &NewtonianMhd.to_flux(&pr2, &nhat, &eos),
        "supersonic-left",
    );
}

#[test]
fn hllc_newtonian_brio_wu_finite_and_divb_clean() {
    let eos = IdealGas { gamma: 2.0 };
    let nhat = Normalized::axis(0);
    let pl = nm_prim(1.0, [0.0, 0.0, 0.0], 1.0, [0.75, 1.0, 0.0]);
    let pr = nm_prim(0.125, [0.0, 0.0, 0.0], 0.1, [0.75, -1.0, 0.0]);
    let f = hllc_newtonian(&eos, &pl, &pr, &nhat, 0.0, ShockwaveLimiter::Standard);
    assert!(f.den.is_finite() && f.nrg.is_finite(), "finite");
    assert!(
        f.mag[0].abs() < 1e-12,
        "normal-B flux must vanish: {}",
        f.mag[0]
    );
}
