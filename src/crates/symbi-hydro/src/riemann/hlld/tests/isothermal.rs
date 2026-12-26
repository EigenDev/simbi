// =============================================================================
// isothermal.rs
//
// isothermal checks for HLLD.
//
// usage:
//   cargo test -p symbi-hydro --lib tests::isothermal
// =============================================================================

use super::*;

#[test]
fn hlld_isothermal_uniform_is_physical_flux() {
    // consistency: F(U, U) == F(U). all star factors collapse (u* = u_n, fac_v = 0,
    // fac_b = 1), so the star state is U and the sampled flux is the exact physical flux.
    let eos = Isothermal { cs: 0.7 };
    let nhat = Normalized::axis(0);
    let cases = [
        im_prim(1.0, [0.0, 0.0, 0.0], [0.3, 1.0, 0.0]), // static, weak normal B (off resonance)
        im_prim(0.8, [0.2, -0.1, 0.15], [0.2, 0.4, -0.5]), // moving, full 3D B
        im_prim(1.2, [-0.3, 0.0, 0.2], [0.0, 0.8, -0.3]), // Bn = 0 (perpendicular)
    ];
    for (ii, prim) in cases.iter().enumerate() {
        let flux = hlld_isothermal(&eos, prim, prim, &nhat, 0.0);
        let exact = IsothermalMhd.to_flux(prim, &nhat, &eos);
        assert_iso_flux_eq(&flux, &exact, &format!("iso uniform case {ii}"));
    }
}

#[test]
fn hlld_isothermal_supersonic_upwinds() {
    // |v_n| >> fast speed -> the whole fan is one-sided, so the vface=0 flux is the
    // upwind physical flux. both directions.
    let eos = Isothermal { cs: 0.5 };
    let nhat = Normalized::axis(0);
    let pl = im_prim(1.0, [5.0, 0.2, 0.0], [0.3, 0.5, 0.0]);
    let pr = im_prim(0.5, [5.0, -0.1, 0.2], [0.3, -0.4, 0.1]);
    let flux_r = hlld_isothermal(&eos, &pl, &pr, &nhat, 0.0);
    assert_iso_flux_eq(
        &flux_r,
        &IsothermalMhd.to_flux(&pl, &nhat, &eos),
        "iso supersonic-right",
    );

    let ql = im_prim(1.0, [-5.0, 0.2, 0.0], [0.3, 0.5, 0.0]);
    let qr = im_prim(0.5, [-5.0, -0.1, 0.2], [0.3, -0.4, 0.1]);
    let flux_l = hlld_isothermal(&eos, &ql, &qr, &nhat, 0.0);
    assert_iso_flux_eq(
        &flux_l,
        &IsothermalMhd.to_flux(&qr, &nhat, &eos),
        "iso supersonic-left",
    );
}

#[test]
fn hlld_isothermal_normal_b_flux_vanishes() {
    // Bn made single-valued across the fan -> induction F(Bn) = 0 exactly.
    let eos = Isothermal { cs: 0.6 };
    let nhat = Normalized::axis(0);
    let pl = im_prim(1.0, [0.1, 0.2, 0.0], [0.5, 0.6, 0.0]);
    let pr = im_prim(0.7, [-0.2, 0.1, 0.1], [0.5, -0.3, 0.2]);
    let flux = hlld_isothermal(&eos, &pl, &pr, &nhat, 0.0);
    assert!(
        flux.mag[0].abs() < 1e-12,
        "normal-B flux must vanish: {}",
        flux.mag[0]
    );
}

#[test]
fn hlld_isothermal_alfven_resonance_stays_bounded() {
    // a strong normal field (cax^2 = Bn^2/rho = 1.0 > cs^2 = 0.25) drives the fast speed
    // toward the Alfven speed near a vanishing tangential field, where the transverse-star
    // denominator den = (S_k - u*)^2 - cax^2 is smallest and the relative guard engages.
    // sweep By across that band on an asymmetric shock (u* != u_n) and require the flux to
    // stay finite and O(1). the isothermal degeneracy is empirically benign: the fast speed
    // brackets the Alfven speed so den >= 0 with the zero removable (0/0), and the
    // HLL-average density stays positive; the newtonian solver by contrast carries an
    // energy-bearing star state that goes singular -> negative pressure at the Orszag-Tang
    // resonance. the guard here regularizes that removable 0/0 to the physically-correct
    // no-rotation limit and matches the newtonian guard over the identical den structure,
    // and these assertions pin the resulting finite, O(1) behavior.
    let eos = Isothermal { cs: 0.5 };
    let nhat = Normalized::axis(0);
    for k in 0..12 {
        let by = 0.5 * 0.5_f64.powi(k); // 0.5, 0.25, ... ~1.2e-4 (crosses the guard band)
        let pl = im_prim(1.0, [0.3, 0.1, 0.0], [1.0, by, 0.0]);
        let pr = im_prim(0.6, [-0.2, -0.15, 0.0], [1.0, by, 0.0]);
        let flux = hlld_isothermal(&eos, &pl, &pr, &nhat, 0.0);
        assert!(
            flux.den.is_finite(),
            "den flux non-finite at By={by}: {}",
            flux.den
        );
        for dd in 0..3 {
            assert!(
                flux.mom[dd].is_finite() && flux.mag[dd].is_finite(),
                "comp {dd} non-finite at By={by}: mom {} mag {}",
                flux.mom[dd],
                flux.mag[dd],
            );
            assert!(
                flux.mom[dd].abs() < 50.0,
                "mom[{dd}] unbounded at By={by}: {}",
                flux.mom[dd]
            );
            assert!(
                flux.mag[dd].abs() < 50.0,
                "mag[{dd}] unbounded at By={by}: {}",
                flux.mag[dd]
            );
        }
    }
}
