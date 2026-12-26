// =============================================================================
// feedback.rs
//
// feedback checks for penalize.
//
// usage:
//   cargo test -p symbi-ib --lib tests::feedback
// =============================================================================

use super::*;

// the torque-free dial books the analytic accretion
// torque about the sink center on a spherical mask (normal = radial),
//   tau_z = |r| rho (1 - f_rho^{1-xi}) (n_hat x du_t) * (vol / dt),
// the radial-relative momentum contributing zero moment. xi = 0 recovers the
// standard sink (full angular momentum), xi = 1 is exactly torque-free.
#[test]
fn torque_free_dial_books_the_analytic_torque_in_2d() {
    type Cons2 = ConsG<f64, 2, Adiabatic>;
    let r = Tensor::new([1.5, 0.0]); // gas-cell offset from the sink center
    let n = Tensor::new([1.0, 0.0]); // spherical-mask normal = r_hat
    let u = Tensor::new([0.3, 0.8]); // mixed radial + azimuthal flow
    let den = 3.0;
    let e_int = 1.1;
    let cons: Cons2 = Cons2::adiabatic(
        Density(den),
        u.scale(den),
        EnergyDensity(den * (e_int + 0.5 * u.dot(&u))),
    );
    let (inv_tau, dt, vol, chi) = (5.0, 0.02, 2.0, 1.0);
    // u_solid = 0, so du = u; du_t is the component perpendicular to n.
    let du_t = u - n.scale(u.dot(&n));
    let f_rho = (-(chi * inv_tau * dt)).exp();
    let kin0 = BodyKin::<f64, 2> {
        u_solid: Tensor::zeros(),
        omega: Tensor::zeros(),
        e_wall: 0.0,
    };

    for &xi in &[0.0, 0.5, 1.0] {
        let mut acc = PenalizationRelaxation::none();
        Property::TorqueFreeAccretor { inv_tau, xi }.contribute(chi, &kin0, &mut acc);
        let (_out, delta) = penalize_cell(&cons, &acc, n, dt, vol, 0);
        let coeff = 1.0 - f_rho.powf(1.0 - xi); // retained-tangential complement
        let expect =
            (r[0] * (den * coeff * du_t[1]) - r[1] * (den * coeff * du_t[0])) * (vol / dt);
        let got = moment(&r, &delta.force_delta)[2];
        assert!((got - expect).abs() < 1e-11, "xi={xi}: {got} vs {expect}");
    }

    // the torque-free endpoint is exactly zero for this orbiting cell.
    let mut acc = PenalizationRelaxation::none();
    Property::TorqueFreeAccretor { inv_tau, xi: 1.0 }.contribute(chi, &kin0, &mut acc);
    let (_o, d) = penalize_cell(&cons, &acc, n, dt, vol, 0);
    assert!(moment(&r, &d.force_delta)[2].abs() < 1e-12);
}

// the raw (uncapped) coupling, which is what the retention floor exists to
// bound. built by hand so the tangential growth cap is infinity (the
// Property sets a finite cap). two regimes:
//   (1) strong-but-finite drain: tangential momentum retained (bounded) while
//       the primitive velocity u'_t = du_t / f_rho diverges.
//   (2) full evacuation (f_rho underflows to 0): `0 * inf = NaN` — the
//       conserved momentum itself goes non-finite. the cliff the floor averts.
#[test]
fn torque_free_raw_coupling_is_ill_posed_at_evacuation() {
    type Cons2 = ConsG<f64, 2, Adiabatic>;
    let n = Tensor::new([1.0, 0.0]);
    let u = Tensor::new([0.3, 0.7]); // radial 0.3 (drains) + azimuthal 0.7 (retained)
    let den = 4.0;
    let e_int = 1.0;
    let cons: Cons2 = Cons2::adiabatic(
        Density(den),
        u.scale(den),
        EnergyDensity(den * (e_int + 0.5 * u.dot(&u))),
    );

    // (1) lambda_rho dt = 30 -> f_rho ~ 9e-14, finite. cap = infinity (raw).
    let mut acc = PenalizationRelaxation::<f64, 2>::none();
    acc.lambda_rho = 30.0;
    acc.lambda_ut = -30.0; // xi = 1, uncapped
    let (out, _) = penalize_cell(&cons, &acc, n, 1.0, 1.0, 0);
    assert!(out.den() < 1e-10 * den, "mass nearly fully drained");
    assert!(
        (out.mom()[1] - cons.mom()[1]).abs() < 1e-6,
        "tangential momentum retained (bounded)"
    );
    assert!(
        out.mom()[1] / out.den() > 1e10,
        "primitive velocity diverges"
    );

    // (2) lambda_rho dt = 1000 -> f_rho underflows to 0 -> 0 * inf = NaN.
    let mut acc = PenalizationRelaxation::<f64, 2>::none();
    acc.lambda_rho = 1e3;
    acc.lambda_ut = -1e3;
    let (out, _) = penalize_cell(&cons, &acc, n, 1.0, 1.0, 0);
    assert!(
        !out.mom()[1].is_finite(),
        "uncapped conserved momentum is NaN at underflow"
    );
}

// the retention floor keeps the conserved state finite at full evacuation
// and holds torque-free exact in the physical regime (f_rho >> f_floor).
// the Property sets the cap.
#[test]
fn torque_free_saturation_bounds_the_evacuation_limit() {
    type Cons2 = ConsG<f64, 2, Adiabatic>;
    let n = Tensor::new([1.0, 0.0]);
    let r = Tensor::new([1.5, 0.0]);
    let (den, e_int) = (4.0, 1.0);
    let kin0 = BodyKin::<f64, 2> {
        u_solid: Tensor::zeros(),
        omega: Tensor::zeros(),
        e_wall: 0.0,
    };

    // (1) full evacuation: the conserved state stays finite. the cap
    // bounds the tangential factor at 1/f_floor, so `den' (du_t g_t)` is
    // `0 * finite = 0`, avoiding the `0 * inf = NaN` pathology.
    let u = Tensor::new([0.3, 0.7]);
    let cons: Cons2 = Cons2::adiabatic(
        Density(den),
        u.scale(den),
        EnergyDensity(den * (e_int + 0.5 * u.dot(&u))),
    );
    let mut acc = PenalizationRelaxation::none();
    Property::TorqueFreeAccretor {
        inv_tau: 1e3,
        xi: 1.0,
    }
    .contribute(1.0, &kin0, &mut acc);
    let (out, _) = penalize_cell(&cons, &acc, n, 1.0, 1.0, 0);
    assert!(
        out.den().is_finite()
            && out.mom()[0].is_finite()
            && out.mom()[1].is_finite()
            && out.nrg().value().is_finite(),
        "saturated conserved state is finite at underflow"
    );

    // (2) physical regime: lambda_rho dt = 0.5 -> f_rho = 0.607, growth factor
    // 1.65 << the 1e4 cap (inert) -> torque-free is exact.
    let u2 = Tensor::new([0.3, 0.8]);
    let cons2: Cons2 = Cons2::adiabatic(
        Density(den),
        u2.scale(den),
        EnergyDensity(den * (e_int + 0.5 * u2.dot(&u2))),
    );
    let mut acc2 = PenalizationRelaxation::none();
    Property::TorqueFreeAccretor {
        inv_tau: 0.5,
        xi: 1.0,
    }
    .contribute(1.0, &kin0, &mut acc2);
    let (_o2, d2) = penalize_cell(&cons2, &acc2, n, 1.0, 1.0, 0);
    assert!(
        moment(&r, &d2.force_delta)[2].abs() < 1e-12,
        "torque-free exact above the retention floor"
    );
}

// the saturated torque-free sink holds torque == 0 across the
// whole physical range of per-step drain fractions (f_rho down to the floor)
// — the cap is inert there — and reintroduces a bounded torque once a
// cell is drained below the floor in a single step (`inv_tau dt >> 1`, an
// over-aggressive/pathological rate carrying negligible mass). this is the
// evidence that saturation preserves torque-free where the physics lives.
#[test]
fn saturated_torque_free_holds_across_the_physical_range() {
    type Cons2 = ConsG<f64, 2, Adiabatic>;
    let n = Tensor::new([1.0, 0.0]);
    let r = Tensor::new([2.0, 0.0]);
    let u = Tensor::new([0.1, 0.6]); // radial + azimuthal
    let (den, e_int, dt) = (3.0, 1.0, 1.0);
    let cons: Cons2 = Cons2::adiabatic(
        Density(den),
        u.scale(den),
        EnergyDensity(den * (e_int + 0.5 * u.dot(&u))),
    );
    let kin0 = BodyKin::<f64, 2> {
        u_solid: Tensor::zeros(),
        omega: Tensor::zeros(),
        e_wall: 0.0,
    };
    // physical per-step drain fractions, down to the floor (1e-4): torque-free.
    for &f_rho in &[0.9_f64, 0.5, 0.1, 1e-2, 1e-3, 1e-4] {
        let inv_tau = -f_rho.ln() / dt;
        let mut acc = PenalizationRelaxation::none();
        Property::TorqueFreeAccretor { inv_tau, xi: 1.0 }.contribute(1.0, &kin0, &mut acc);
        let (_o, d) = penalize_cell(&cons, &acc, n, dt, 1.0, 0);
        assert!(
            moment(&r, &d.force_delta)[2].abs() < 1e-9,
            "torque-free at f_rho = {f_rho}"
        );
    }
    // below the floor (f_rho = 1e-6): the cap fires -> a bounded standard torque.
    let inv_tau = -(1e-6_f64).ln() / dt;
    let mut acc = PenalizationRelaxation::none();
    Property::TorqueFreeAccretor { inv_tau, xi: 1.0 }.contribute(1.0, &kin0, &mut acc);
    let (_o, d) = penalize_cell(&cons, &acc, n, dt, 1.0, 0);
    let t = moment(&r, &d.force_delta)[2];
    assert!(
        t.is_finite() && t.abs() > 1e-3,
        "below the floor: bounded standard torque, not NaN"
    );
}

// the moment/cross helpers agree across dimensions: the 2D forms are the
// z-slice of the 3D embedding, and rotation has no 1D meaning.
#[test]
fn moment_and_cross_embed_consistently() {
    let w3: Tensor<f64, 3> = Tensor::new([0.0, 0.0, 0.7]);
    let r2: Tensor<f64, 2> = Tensor::new([0.3, -0.4]);
    let r3: Tensor<f64, 3> = Tensor::new([0.3, -0.4, 0.0]);
    let u2 = omega_cross(&w3, &r2);
    let u3 = omega_cross(&w3, &r3);
    assert_eq!(u2[0].to_bits(), u3[0].to_bits());
    assert_eq!(u2[1].to_bits(), u3[1].to_bits());
    assert_eq!(u3[2], 0.0);

    let f2: Tensor<f64, 2> = Tensor::new([0.9, 0.2]);
    let f3: Tensor<f64, 3> = Tensor::new([0.9, 0.2, 0.0]);
    let t2 = moment(&r2, &f2);
    let t3 = moment(&r3, &f3);
    assert_eq!(t2[2].to_bits(), t3[2].to_bits());
    assert_eq!((t3[0], t3[1]), (0.0, 0.0));

    let w1: Tensor<f64, 3> = Tensor::new([0.0, 0.0, 5.0]);
    let r1: Tensor<f64, 1> = Tensor::new([2.0]);
    assert_eq!(omega_cross(&w1, &r1)[0], 0.0);
    assert_eq!(moment(&r1, &r1), Tensor::zeros());
}

// the rotating target rides the same exponentials —
// u relaxes toward u_translation + omega x x_rel, analytic per channel.
#[test]
fn rotating_target_matches_the_analytic_exponential() {
    let cons = sample_cons();
    let (_, u0, _) = primitives(&cons);
    let base = BodyKin::<f64, 3> {
        u_solid: Tensor::new([0.05, 0.0, -0.02]),
        omega: Tensor::new([0.1, -0.3, 0.8]),
        e_wall: 0.9,
    };
    let x_rel = Tensor::new([0.21, -0.13, 0.34]);
    let k = base.at(&x_rel);
    let expect_target = base.u_solid + omega_cross(&base.omega, &x_rel);
    for a in 0..3 {
        assert_eq!(k.u_solid[a].to_bits(), expect_target[a].to_bits());
    }

    let n = normal();
    let dt = 0.23;
    let mut acc = PenalizationRelaxation::none();
    Property::Wall {
        inv_eta_n: 12.0,
        inv_eta_t: 4.0,
    }
    .contribute(0.7, &k, &mut acc);
    let (out, _) = penalize_cell(&cons, &acc, n, dt, 1.0, 0);
    let (_, u1, _) = primitives(&out);
    let du = u0 - k.u_solid;
    let du_n = n.scale(du.dot(&n));
    let du_t = du - du_n;
    let expect_u = k.u_solid
        + du_n.scale((-acc.lambda_un * dt).exp())
        + du_t.scale((-acc.lambda_ut * dt).exp());
    for a in 0..3 {
        assert!((u1[a] - expect_u[a]).abs() < 1e-13);
    }
}

// zero spin through `at()` is bit-identical to the
// constant-target path — the omega terms are exactly +-0.
#[test]
fn zero_omega_at_reduces_bit_exactly() {
    let cons = sample_cons();
    let k = kin();
    let x_rel = Tensor::new([0.4, -0.2, 0.9]);
    let n = normal();
    let dt = 0.05;
    let run = |kin_used: &BodyKin<f64, 3>| {
        let mut acc = PenalizationRelaxation::none();
        Property::Wall {
            inv_eta_n: 9.0,
            inv_eta_t: 3.0,
        }
        .contribute(0.8, kin_used, &mut acc);
        Property::Drain { inv_tau: 2.0 }.contribute(0.8, kin_used, &mut acc);
        penalize_cell(&cons, &acc, n, dt, 1.0, 0).0
    };
    let direct = run(&k);
    let via_at = run(&k.at(&x_rel));
    assert_eq!(direct.den().to_bits(), via_at.den().to_bits());
    assert_eq!(direct.nrg().to_bits(), via_at.nrg().to_bits());
    for a in 0..3 {
        assert_eq!(direct.mom()[a].to_bits(), via_at.mom()[a].to_bits());
    }
}

// gas already in rigid co-rotation with the target
// gets exactly +-0 corrections — a stiff spinning wall is a no-op on it.
#[test]
fn co_rotation_is_an_exact_no_op() {
    let base = BodyKin::<f64, 3> {
        u_solid: Tensor::new([0.02, -0.07, 0.11]),
        omega: Tensor::new([0.5, -1.1, 2.3]),
        e_wall: 0.0,
    };
    let x_rel = Tensor::new([0.17, 0.29, -0.23]);
    let k = base.at(&x_rel);
    // seed the gas exactly co-moving: same helper, same bits. den is a
    // power of two so the kernel's u = mom * (1/den) round trip is exact
    // and du is a true +-0.
    let den = 2.0;
    let u = base.u_solid + omega_cross(&base.omega, &x_rel);
    let e_int = 1.3;
    let cons: Cons3 = Cons3::adiabatic(
        Density(den),
        u.scale(den),
        EnergyDensity(den * (e_int + 0.5 * u.dot(&u))),
    );
    let mut acc = PenalizationRelaxation::none();
    Property::Wall {
        inv_eta_n: 1e12,
        inv_eta_t: 1e12,
    }
    .contribute(1.0, &k, &mut acc);
    let (out, delta) = penalize_cell(&cons, &acc, normal(), 10.0, 1.0, 0);
    assert_eq!(out.den().to_bits(), cons.den().to_bits());
    assert_eq!(out.nrg().to_bits(), cons.nrg().to_bits());
    for a in 0..3 {
        assert_eq!(out.mom()[a].to_bits(), cons.mom()[a].to_bits());
        assert_eq!(delta.force_delta[a], 0.0);
    }
}

// free-slip porous surface (the porosity-slip dial):
// inv_eta_t = 0 is an exact off switch — the tangential velocity is
// bit-untouched while the normal channel relaxes.
#[test]
fn free_slip_leaves_the_tangential_velocity_bit_untouched() {
    // den a power of two: u = mom * (1/den) round-trips exactly, so the
    // tangential projection compares bit-for-bit (the same precondition
    // as the co-rotation test).
    let den = 4.0;
    let u = Tensor::new([0.3, -0.2, 0.1]);
    let e_int = 1.7;
    let cons: Cons3 = Cons3::adiabatic(
        Density(den),
        u.scale(den),
        EnergyDensity(den * (e_int + 0.5 * u.dot(&u))),
    );
    let n = Tensor::new([1.0, 0.0, 0.0]);
    let k = BodyKin::<f64, 3> {
        u_solid: Tensor::zeros(),
        omega: Tensor::zeros(),
        e_wall: 0.0,
    };
    let mut acc = PenalizationRelaxation::none();
    Property::PorousAccretor {
        p: 0.3,
        inv_tau: 0.0,
        inv_eta_n: 1e12,
        inv_eta_t: 0.0,
    }
    .contribute(1.0, &k, &mut acc);
    let (out, _) = penalize_cell(&cons, &acc, n, 10.0, 1.0, 0);
    let u1 = out.mom().scale(1.0 / out.den());
    // normal component driven to the (zero) target, tangential exact.
    assert!(u1[0].abs() < 1e-12);
    assert_eq!(u1[1].to_bits(), u[1].to_bits());
    assert_eq!(u1[2].to_bits(), u[2].to_bits());
}

// the porosity endpoints: p = 1 accumulates exactly the [Drain] relax
// (the wall term carries an exact (1 - p) = 0 factor), and p = 0
// accumulates a zero drain rate, leaving the mass bit-exact.
#[test]
fn porosity_endpoints_reduce_exactly() {
    let cons = sample_cons();
    let k = kin();
    let n = normal();
    let (chi, dt) = (0.8, 0.02);

    let mut porous = PenalizationRelaxation::none();
    Property::PorousAccretor {
        p: 1.0,
        inv_tau: 6.0,
        inv_eta_n: 11.0,
        inv_eta_t: 7.0,
    }
    .contribute(chi, &k, &mut porous);
    let mut drain = PenalizationRelaxation::none();
    Property::Drain { inv_tau: 6.0 }.contribute(chi, &k, &mut drain);
    let (a, _) = penalize_cell(&cons, &porous, n, dt, 1.0, 0);
    let (b, _) = penalize_cell(&cons, &drain, n, dt, 1.0, 0);
    assert_eq!(a.den().to_bits(), b.den().to_bits());
    assert_eq!(a.nrg().to_bits(), b.nrg().to_bits());

    let mut sealed = PenalizationRelaxation::none();
    Property::PorousAccretor {
        p: 0.0,
        inv_tau: 6.0,
        inv_eta_n: 11.0,
        inv_eta_t: 7.0,
    }
    .contribute(chi, &k, &mut sealed);
    let (c, delta) = penalize_cell(&cons, &sealed, n, dt, 1.0, 0);
    assert_eq!(c.den().to_bits(), cons.den().to_bits());
    assert_eq!(delta.mass_delta, 0.0);
}

// the isothermal regime: no energy channel — the drain and wall still act,
// the thermal property is structurally inert (the slot discards it).
#[test]
fn iso_regime_has_no_energy_channel() {
    let cons: ConsG<f64, 2, IsoModel> =
        ConsG::<f64, 2, IsoModel>::isothermal(Density(1.4), Tensor::new([0.7, -0.3]));
    let k = BodyKin {
        u_solid: Tensor::zeros(),
        omega: Tensor::zeros(),
        e_wall: 5.0,
    };
    let n = Tensor::new([1.0, 0.0]);
    let mut acc = PenalizationRelaxation::none();
    Property::Drain { inv_tau: 4.0 }.contribute(0.5, &k, &mut acc);
    Property::IsothermalWall { inv_eta: 1e9 }.contribute(0.5, &k, &mut acc);
    let (out, delta) = penalize_cell(&cons, &acc, n, 0.1, 1.0, 0);
    let f = (-(acc.lambda_rho) * 0.1f64).exp();
    assert!((out.den() - 1.4 * f).abs() < 1e-15);
    assert_eq!(delta.energy_delta, 0.0);
    assert!(out.mom()[0].is_finite() && out.mom()[1].is_finite());
}
