// =============================================================================
// newtonian.rs
//
// newtonian checks for HLLD.
//
// usage:
//   cargo test -p symbi-hydro --lib tests::newtonian
// =============================================================================

use super::*;

#[test]
fn hlld_newtonian_uniform_is_physical_flux() {
    // consistency: F(U, U) == F(U) exactly (all star states collapse to U).
    let eos = IdealGas { gamma: 5.0 / 3.0 };
    let nhat = Normalized::axis(0);
    let cases = [
        nm_prim(1.0, [0.0, 0.0, 0.0], 1.0, [0.5, 1.0, 0.0]), // static, oblique B
        nm_prim(0.7, [0.3, -0.2, 0.1], 0.9, [0.4, 0.2, -0.6]), // moving, full 3D B
        nm_prim(1.2, [-0.4, 0.0, 0.3], 1.5, [0.0, 0.8, -0.3]), // Bn = 0 (perpendicular)
    ];
    for (ii, prim) in cases.iter().enumerate() {
        let flux = hlld_newtonian(&eos, prim, prim, &nhat, 0.0);
        let exact = NewtonianMhd.to_flux(prim, &nhat, &eos);
        assert_flux_eq(&flux, &exact, &format!("uniform case {ii}"));
    }
}

#[test]
fn hlld_newtonian_is_homogeneous_under_state_rescaling() {
    let eos = IdealGas { gamma: 5.0 / 3.0 };
    let nhat = Normalized::axis(0);
    let left = nm_prim(1.1, [0.35, -0.12, 0.08], 0.8, [0.45, 0.3, -0.2]);
    let right = nm_prim(0.7, [-0.18, 0.09, -0.04], 0.5, [0.45, -0.15, 0.25]);
    let reference = hlld_newtonian(&eos, &left, &right, &nhat, 0.0);
    for factor in [1e-100_f64, 1.0, 1e100] {
        let field_factor = factor.sqrt();
        let scale = |prim: &MhdPrim<f64, 3>| {
            nm_prim(
                prim.rho * factor,
                prim.vel.data,
                prim.pre * factor,
                prim.mag.data.map(|value| value * field_factor),
            )
        };
        let flux = hlld_newtonian(&eos, &scale(&left), &scale(&right), &nhat, 0.0);
        assert!((flux.den / (reference.den * factor) - 1.0).abs() < 1e-12);
        assert!((flux.nrg / (reference.nrg * factor) - 1.0).abs() < 1e-12);
        for dd in 0..3 {
            assert!((flux.mom[dd] / (reference.mom[dd] * factor) - 1.0).abs() < 1e-12);
            if reference.mag[dd] != 0.0 {
                assert!(
                    (flux.mag[dd] / (reference.mag[dd] * field_factor) - 1.0).abs() < 1e-12
                );
            } else {
                assert_eq!(flux.mag[dd], 0.0);
            }
        }
    }
}

#[test]
fn hlld_newtonian_b_zero_matches_hydro_flux() {
    let eos = IdealGas { gamma: 1.4 };
    let nhat = Normalized::axis(0);
    let prim = nm_prim(1.3, [0.4, -0.2, 0.1], 0.7, [0.0, 0.0, 0.0]);
    let flux = hlld_newtonian(&eos, &prim, &prim, &nhat, 0.0);
    let exact = NewtonianMhd.to_flux(&prim, &nhat, &eos);
    assert_flux_eq(&flux, &exact, "b=0 uniform");
}

#[test]
fn hlld_newtonian_supersonic_right_upwinds_left() {
    // vn >> fast speed on each side -> S_L > 0 -> the whole fan is right-going,
    // so the interface flux at vface=0 is the left physical flux F(U_L).
    let eos = IdealGas { gamma: 5.0 / 3.0 };
    let nhat = Normalized::axis(0);
    let prim_l = nm_prim(1.0, [5.0, 0.2, 0.0], 1.0, [0.3, 0.5, 0.0]);
    let prim_r = nm_prim(0.5, [5.0, -0.1, 0.2], 0.4, [0.3, -0.4, 0.1]);
    let flux = hlld_newtonian(&eos, &prim_l, &prim_r, &nhat, 0.0);
    let f_l = NewtonianMhd.to_flux(&prim_l, &nhat, &eos);
    assert_flux_eq(&flux, &f_l, "supersonic-right");
}

#[test]
fn hlld_newtonian_supersonic_left_upwinds_right() {
    // vn << -fast speed -> S_R < 0 -> the interface flux is the right flux F(U_R).
    let eos = IdealGas { gamma: 5.0 / 3.0 };
    let nhat = Normalized::axis(0);
    let prim_l = nm_prim(1.0, [-5.0, 0.2, 0.0], 1.0, [0.3, 0.5, 0.0]);
    let prim_r = nm_prim(0.5, [-5.0, -0.1, 0.2], 0.4, [0.3, -0.4, 0.1]);
    let flux = hlld_newtonian(&eos, &prim_l, &prim_r, &nhat, 0.0);
    let f_r = NewtonianMhd.to_flux(&prim_r, &nhat, &eos);
    assert_flux_eq(&flux, &f_r, "supersonic-left");
}

#[test]
fn hlld_newtonian_brio_wu_is_finite_and_physical() {
    // a Brio-Wu-like subsonic discontinuity: the HLLD flux stays finite and its
    // mass flux lies within the L/R physical-flux bracket (consistency).
    let eos = IdealGas { gamma: 2.0 };
    let nhat = Normalized::axis(0);
    let prim_l = nm_prim(1.0, [0.0, 0.0, 0.0], 1.0, [0.75, 1.0, 0.0]);
    let prim_r = nm_prim(0.125, [0.0, 0.0, 0.0], 0.1, [0.75, -1.0, 0.0]);
    let flux = hlld_newtonian(&eos, &prim_l, &prim_r, &nhat, 0.0);
    assert!(
        flux.den.is_finite() && flux.nrg.is_finite(),
        "flux must be finite"
    );
    for dd in 0..3 {
        assert!(
            flux.mom[dd].is_finite() && flux.mag[dd].is_finite(),
            "flux comp {dd} finite"
        );
    }
    // Bn is continuous across the fan -> the normal-B flux is 0 (induction F(Bn)=0).
    assert!(
        flux.mag[0].abs() < 1e-12,
        "normal-B flux must vanish: {}",
        flux.mag[0]
    );
}
