// =============================================================================
// metric.rs
//
// metric checks for GRHD source.
//
// usage:
//   cargo test -p symbi-geometry --lib tests::metric
// =============================================================================

use super::*;

#[test]
fn cartesian_ks_covariant_source_is_x_y_symmetric() {
    // the cartesian kerr-schild metric is exactly symmetric under the x <-> y coordinate +
    // index swap, so the geodesic source must satisfy S_x(x, y) = S_y(y, x) (and S_tau
    // symmetric). a resolution-independent x <-> y asymmetry in a cartesian GR run would show
    // up here if the D-generic contraction dropped an axis.
    use crate::metric::SchwarzschildKSCartesian;
    let m = SchwarzschildKSCartesian {
        mass: Dual::constant(1.0_f64),
    };
    let (px, py, e, p) = (3.0_f64, 5.0, 1.5, 0.1);
    let (s1, tau1) = grhd_covariant_source(
        &m,
        Tensor::new([px, py, 0.0]),
        e,
        Tensor::new([0.1, 0.2, 0.0]),
        p,
    );
    let (s2, tau2) = grhd_covariant_source(
        &m,
        Tensor::new([py, px, 0.0]),
        e,
        Tensor::new([0.2, 0.1, 0.0]),
        p,
    );
    assert!(
        (s1[0] - s2[1]).abs() < 1e-12,
        "S_x(x,y) = {} != S_y(y,x) = {}",
        s1[0],
        s2[1]
    );
    assert!(
        (s1[1] - s2[0]).abs() < 1e-12,
        "S_y(x,y) = {} != S_x(y,x) = {}",
        s1[1],
        s2[0]
    );
    assert!(
        s1[2].abs() < 1e-12 && s2[2].abs() < 1e-12,
        "z-momentum source nonzero on the slice"
    );
    assert!(
        (tau1 - tau2).abs() < 1e-12,
        "S_tau asymmetric: {tau1} vs {tau2}"
    );
}

#[test]
fn generic_source_matches_schwarzschild_closed_form() {
    let m = 1.0;
    let (e, big_v, p) = (2.3, -0.4, 0.05);
    for &r in &[8.0, 3.0, 2.5] {
        let (a, br, grr, d) = schwarzschild_adm(r, m);
        let (s_mom, s_tau) = grhd_radial_geodesic_source(
            r,
            a,
            br,
            grr,
            d.d_lapse,
            d.d_shift_r,
            d.d_gamma_rr,
            e,
            big_v,
            p,
        );
        let f = 1.0 - 2.0 * m / r;
        // schwarzschild closed forms: gravity part only for momentum.
        let s_mom_cf = -m * e * (1.0 + big_v * big_v) / (r * r * f);
        let s_tau_cf = -a * e * big_v * m / (r * r * f);
        assert!(approx(s_mom, s_mom_cf), "S_Sr r={r}: {s_mom} != {s_mom_cf}");
        assert!(
            approx(s_tau, s_tau_cf),
            "S_tau r={r}: {s_tau} != {s_tau_cf}"
        );
    }
}

// the covariant contraction at the metric's full D = 3, radial flow: the radial momentum
// source must equal the (t, r)-block source plus the angular pressure blocks
// (1/2)(T^{theta theta} d_r g_{theta theta} + T^{phi phi} d_r g_{phi phi}) = 2p/r; the
// polar source is the pressure term p cot(theta); the azimuthal source vanishes
// (axisymmetry); the energy source equals the (t, r)-block source (which carries the angular
// Gamma^t blocks already).
#[test]
fn covariant_source_radial_flow_matches_oracle_plus_angular_blocks() {
    use crate::metric::SchwarzschildKS;
    let m = 1.0;
    let (e, big_v, p) = (2.3_f64, -0.4_f64, 0.05_f64);
    let theta = 1.1_f64;
    for &r in &[8.0_f64, 3.0, 2.5] {
        {
            let (a, br, grr, d) = schwarzschild_ks_adm(r, m);
            let (mom_cf, tau_cf) = grhd_radial_geodesic_source(
                r,
                a,
                br,
                grr,
                d.d_lapse,
                d.d_shift_r,
                d.d_gamma_rr,
                e,
                big_v,
                p,
            );
            let vr = big_v / grr.sqrt(); // contravariant v^r from the orthonormal V
            let x = Tensor::new([r, theta, 0.0]);
            let v = Tensor::new([vr, 0.0, 0.0]);
            let g = SchwarzschildKS {
                mass: Dual::constant(m),
            };
            let (s, s_tau) = grhd_covariant_source(&g, x, e, v, p);
            assert!(
                approx(s[0], mom_cf + 2.0 * p / r),
                "S_r r={r}: {} != {}",
                s[0],
                mom_cf + 2.0 * p / r
            );
            assert!(
                approx(s[1], p * theta.cos() / theta.sin()),
                "S_theta r={r}: {}",
                s[1]
            );
            assert!(
                s[2].abs() < 1e-14,
                "S_phi must vanish (axisymmetry): {}",
                s[2]
            );
            assert!(approx(s_tau, tau_cf), "S_tau r={r}: {s_tau} != {tau_cf}");
        }
    }
}

// rotating (swirl) flow off the equator. the momentum closed forms follow from the diagonal
// spatial metric — S_theta = (E (v^phi)^2 + p g^{phi phi}) r^2 sin(theta) cos(theta), S_r gains
// the azimuthal centrifugal block E (v^phi)^2 r sin^2(theta), and S_phi vanishes by axisymmetry.
//
// the energy source needs one term beyond the (t, r)-block specialization. that form carries
// the angular blocks at isotropic pressure alone, so the fluid's angular kinetic blocks are
// absent from `T^{mu nu} Gamma^t_{mu nu}`. on this chart
//
//     Gamma^t_{kk} = -(1/2) g^{tr} d_r g_{kk},        g^{tr} = beta^r / alpha^2
//
// (every other term of Gamma^t_{kk} carries a time or azimuthal derivative of a static,
// axisymmetric metric), so each angular slot contributes `-alpha E (v^k)^2 Gamma^t_{kk}`:
//
//     dS_tau = (beta^r / alpha) E [ (v^theta)^2 r + (v^phi)^2 r sin^2(theta) ]
//
// which vanishes identically when beta^r does. that is why a static chart's energy source reads
// off the radial block alone, while a horizon-penetrating one carries the angular blocks too —
// the shift is exactly the coupling.
#[test]
fn covariant_source_swirl_closed_form_including_the_shifted_energy_coupling() {
    use crate::metric::SchwarzschildKS;
    let m = 1.0;
    let (e, p) = (2.3_f64, 0.05_f64);
    let (r, theta) = (6.0_f64, 1.1_f64);
    let (vr, vphi) = (-0.1_f64, 0.02_f64);
    let (st, ct) = (theta.sin(), theta.cos());

    let g = SchwarzschildKS {
        mass: Dual::constant(m),
    };
    let (s, s_tau) = grhd_covariant_source(
        &g,
        Tensor::new([r, theta, 0.0]),
        e,
        Tensor::new([vr, 0.0, vphi]),
        p,
    );

    let (a, br, grr, d) = schwarzschild_ks_adm(r, m);
    let big_v = vr * grr.sqrt();
    let (mom_cf, tau_cf) = grhd_radial_geodesic_source(
        r,
        a,
        br,
        grr,
        d.d_lapse,
        d.d_shift_r,
        d.d_gamma_rr,
        e,
        big_v,
        p,
    );
    let s_r_cf = mom_cf + 2.0 * p / r + e * vphi * vphi * r * st * st;
    let s_th_cf = (e * vphi * vphi + p / (r * r * st * st)) * r * r * st * ct;
    assert!(approx(s[0], s_r_cf), "S_r: {} != {s_r_cf}", s[0]);
    assert!(approx(s[1], s_th_cf), "S_theta: {} != {s_th_cf}", s[1]);
    assert!(s[2].abs() < 1e-14, "S_phi must vanish: {}", s[2]);
    // the shift-coupled angular kinetic block, derived above. v^theta = 0 here, so only the
    // azimuthal slot contributes.
    let beta_r = br;
    let tau_swirl = tau_cf + (beta_r / a) * e * vphi * vphi * r * st * st;
    assert!(
        approx(s_tau, tau_swirl),
        "S_tau: {s_tau} != {tau_swirl} (radial block {tau_cf} + azimuthal coupling {})",
        tau_swirl - tau_cf
    );
}

// the same coupling with both angular slots carrying fluid motion, so each term of
// `dS_tau = (beta^r/alpha) E [ (v^theta)^2 r + (v^phi)^2 r sin^2(theta) ]` stands exposed.
// asserts the energy source alone: a nonzero v^theta also moves S_r and S_theta, whose closed
// forms the swirl test above already pins at v^theta = 0.
#[test]
fn shifted_chart_energy_source_carries_both_angular_kinetic_blocks() {
    use crate::metric::SchwarzschildKS;
    let m = 1.0;
    let (e, p) = (2.3_f64, 0.05_f64);
    let (r, theta) = (6.0_f64, 1.1_f64);
    let (vr, vth, vphi) = (-0.1_f64, 0.04_f64, 0.02_f64);
    let st = theta.sin();

    let g = SchwarzschildKS {
        mass: Dual::constant(m),
    };
    let (_, s_tau) = grhd_covariant_source(
        &g,
        Tensor::new([r, theta, 0.0]),
        e,
        Tensor::new([vr, vth, vphi]),
        p,
    );

    let (a, br, grr, d) = schwarzschild_ks_adm(r, m);
    let (_, tau_cf) = grhd_radial_geodesic_source(
        r,
        a,
        br,
        grr,
        d.d_lapse,
        d.d_shift_r,
        d.d_gamma_rr,
        e,
        vr * grr.sqrt(),
        p,
    );
    let want = tau_cf + (br / a) * e * (vth * vth * r + vphi * vphi * r * st * st);
    assert!(
        approx(s_tau, want),
        "S_tau with both angular slots moving: {s_tau} != {want}"
    );
    // the premise: the coupling stands well clear of the radial block's roundoff here.
    assert!(
        (want - tau_cf).abs() > 1e-6 * tau_cf.abs().max(1.0),
        "the angular kinetic coupling is negligible at these parameters ({}); the gate would \
         pass with the term omitted",
        want - tau_cf
    );
}

// the M = 0 limit is flat spherical: the contraction reproduces the covariant curvilinear
// inertial + pressure source, with gravity and the energy source both identically zero.
#[test]
fn covariant_source_flat_limit_is_curvilinear_inertial() {
    use crate::metric::SchwarzschildKS;
    let (e, p) = (2.3_f64, 0.05_f64);
    let (r, theta) = (6.0_f64, 1.1_f64);
    let (vr, vth, vphi) = (-0.1_f64, 0.03_f64, 0.02_f64);
    let (st, ct) = (theta.sin(), theta.cos());

    let g = SchwarzschildKS {
        mass: Dual::constant(0.0),
    };
    let (s, s_tau) = grhd_covariant_source(
        &g,
        Tensor::new([r, theta, 0.0]),
        e,
        Tensor::new([vr, vth, vphi]),
        p,
    );

    let s_r_cf = e * (vth * vth * r + vphi * vphi * r * st * st) + 2.0 * p / r;
    let s_th_cf = (e * vphi * vphi + p / (r * r * st * st)) * r * r * st * ct;
    assert!(approx(s[0], s_r_cf), "flat S_r: {} != {s_r_cf}", s[0]);
    assert!(approx(s[1], s_th_cf), "flat S_theta: {} != {s_th_cf}", s[1]);
    assert!(
        s[2].abs() < 1e-14 && s_tau.abs() < 1e-14,
        "flat gravity must vanish"
    );
}
