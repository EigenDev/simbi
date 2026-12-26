// =============================================================================
// momentum.rs
//
// momentum checks for penalize.
//
// usage:
//   cargo test -p symbi-ib --lib tests::momentum
// =============================================================================

use super::*;

/// an adiabatic wall drives the gas entropy upward.
///
/// `K = p / rho^gamma` is one-way for a gas whose only thermal input is dissipation: drag
/// turns mechanical energy into heat and the gas keeps it. the wall's three channels each
/// respect that separately, which makes the law an exact assertion:
///
/// - the mass channel is a uniform scaling `f_rho` of the whole conserved vector, which
///   leaves the velocity untouched and sends `K -> f_rho^(1-gamma) K`. for `f_rho <= 1` and
///   `gamma > 1` that is a rise.
/// - the velocity channels move momentum toward the wall and book the difference between the
///   exact kinetic-energy change and the work done on the wall as friction heat `Q >= 0`.
/// - the thermal channel carries heat toward `e_target`, and is a reservoir: an isothermal
///   wall absorbing drag dissipation legitimately lowers the gas entropy. this sweep sets
///   `lambda_e = 0`, scoping the law to the adiabatic wall.
///
/// swept over a lattice so the claim — the sign of `Q` — is exercised where `u`, `u_solid`
/// and the normal are misaligned; a single sample covers one alignment.
#[test]
fn an_adiabatic_wall_does_not_destroy_entropy() {
    const GAMMA: f64 = 5.0 / 3.0;
    let entropy = |c: &Cons3| {
        let e_int = (c.nrg().value() - 0.5 * c.mom().dot(&c.mom()) / c.den()) / c.den();
        (GAMMA - 1.0) * e_int * c.den() / c.den().powf(GAMMA)
    };

    let mut checked = 0usize;
    let mut moved = 0usize;
    for den in [0.5, 2.5, 40.0] {
        for e_int in [0.05, 1.7, 30.0] {
            for u in [
                Tensor::new([0.0, 0.0, 0.0]),
                Tensor::new([0.3, -0.2, 0.1]),
                Tensor::new([-2.0, 1.5, 0.4]),
            ] {
                for u_solid in [
                    Tensor::new([0.0, 0.0, 0.0]),
                    Tensor::new([0.5, 0.5, -0.5]),
                    Tensor::new([-1.0, 0.0, 2.0]),
                ] {
                    for (l_rho, l_un, l_ut) in [
                        (0.0, 10.0, 0.0),
                        (0.0, 0.0, 10.0),
                        (3.0, 10.0, 10.0),
                        (3.0, 1.0e3, 1.0e3),
                    ] {
                        for dt in [1.0e-4, 1.0e-2] {
                            let cons = Cons3::adiabatic(
                                Density(den),
                                u.scale(den),
                                EnergyDensity(den * (e_int + 0.5 * u.dot(&u))),
                            );
                            let relax = PenalizationRelaxation {
                                lambda_rho: l_rho,
                                lambda_un: l_un,
                                lambda_ut: l_ut,
                                u_solid,
                                // the adiabatic wall: no thermal reservoir to lose heat to.
                                lambda_e: 0.0,
                                e_target: 0.0,
                                ut_growth_cap: f64::INFINITY,
                            };
                            // a normal deliberately misaligned with every velocity in the
                            // sweep, so the normal/tangential split is exercised on both
                            // components at once.
                            let n = Tensor::new([0.6, 0.8, 0.0]);
                            let (out, _) = penalize_cell(&cons, &relax, n, dt, 1.0, 0);

                            let (k_in, k_out) = (entropy(&cons), entropy(&out));
                            assert!(
                                k_out.is_finite() && out.den() > 0.0,
                                "penalization produced a non-finite state: den {} nrg {}",
                                out.den(),
                                out.nrg().value()
                            );
                            assert!(
                                k_out >= k_in * (1.0 - 1.0e-12),
                                "an adiabatic wall destroyed entropy: K {k_in:.12e} -> \
                                 {k_out:.12e} at den {den}, e_int {e_int}, u {u:?}, \
                                 u_solid {u_solid:?}, lambdas ({l_rho}, {l_un}, {l_ut}), \
                                 dt {dt}. drag dissipates and the mass channel scales \
                                 uniformly; neither can take heat out of the gas"
                            );
                            checked += 1;
                            if (k_out - k_in).abs() > 1.0e-9 * k_in {
                                moved += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    // non-vacuity: the wall has to have moved the entropy on a substantial fraction of the
    // lattice. a `PenalizationRelaxation` that reduced to a no-op everywhere would satisfy the inequality
    // trivially.
    println!("adiabatic wall: {moved}/{checked} lattice points moved the entropy");
    assert!(
        moved * 4 > checked,
        "only {moved} of {checked} lattice points changed K at all; the wall is close to a \
         no-op over this lattice and the law is nearly vacuous"
    );
}

// the single-property (p = 1) case: the [Drain]-only stack reduces bit-for-bit
// to drain_cell's uniform scaling — every correction term is an exact zero.
#[test]
fn drain_only_stack_is_bit_identical_to_drain_cell() {
    let cons = sample_cons();
    let (chi, tau, dt, vol) = (0.73, 0.04, 0.011, 1.5e-3);
    // contribute adds chi * inv_tau; inv_tau = 1/tau makes lambda = chi/tau,
    // matching drain_cell's exponent exactly.
    let mut acc = PenalizationRelaxation::none();
    Property::Drain { inv_tau: 1.0 / tau }.contribute(chi, &kin(), &mut acc);
    let (pen, pen_delta) = penalize_cell(&cons, &acc, normal(), dt, vol, 0);
    let (dr, dr_delta) = drain_cell(&cons, chi, tau, dt, vol, 0);
    assert_eq!(pen.den().to_bits(), dr.den().to_bits());
    for a in 0..3 {
        assert_eq!(pen.mom()[a].to_bits(), dr.mom()[a].to_bits());
    }
    assert_eq!(pen.nrg().to_bits(), dr.nrg().to_bits());
    assert_eq!(
        pen_delta.mass_delta.to_bits(),
        dr_delta.mass_delta.to_bits()
    );
    assert_eq!(
        pen_delta.energy_delta.to_bits(),
        dr_delta.energy_delta.to_bits()
    );
    for a in 0..3 {
        assert_eq!(
            pen_delta.force_delta[a].to_bits(),
            dr_delta.force_delta[a].to_bits()
        );
    }
}

// the material-drain separation law in a strongly magnetized cell. the gas drain
// scales the conserved gas vector uniformly, so the recovered specific internal
// energy is invariant and admissible at any magnetization — but only when the
// magnetic energy 1/2|B|^2 is stripped before the scaling and restored after. a
// naive scaling of the total energy (field energy included) drives the recovered
// gas energy negative in a low-beta cell, an inadmissible pressure. the field
// energy can dominate the gas energy by orders of magnitude, so the sandwich is
// load-bearing rather than a convenience.
#[test]
fn low_beta_drain_stays_admissible_only_through_the_energy_sandwich() {
    // a low-beta cell at rest: gas internal energy 0.01, magnetic energy 5.0, so
    // the field energy is 500x the gas energy (plasma beta ~ 2e-3).
    let den = 1.0;
    let e_int = 0.01;
    let e_gas = den * e_int; // v = 0: gas total energy is the internal energy
    let e_mag = 5.0; // 1/2|B|^2, carried in the same nrg slot by the MHD store
    let e_total = e_gas + e_mag;

    // a strong pure drain: f_rho = exp(-inv_tau dt) = 1/2.
    let (inv_tau, dt) = (f64::ln(2.0), 1.0);
    let mut acc = PenalizationRelaxation::none();
    Property::Drain { inv_tau }.contribute(1.0, &kin(), &mut acc);
    let f_rho = (-(inv_tau * dt)).exp();

    // the sandwich: strip 1/2|B|^2, drain the gas-only energy, restore the field.
    let gas = Cons3::adiabatic(Density(den), Tensor::zeros(), EnergyDensity(e_gas));
    let (drained_gas, _) = penalize_cell(&gas, &acc, normal(), dt, 1.0, 0);
    let recovered_total = drained_gas.nrg().value() + e_mag;
    let recovered_e_int = (recovered_total - e_mag) / drained_gas.den();
    assert!(
        recovered_e_int > 0.0,
        "the sandwiched drain produced an inadmissible pressure at low beta: \
         e_int {recovered_e_int}"
    );
    assert!(
        (recovered_e_int - e_int).abs() < 1e-12,
        "uniform gas drain must preserve the specific internal energy: \
         {e_int} -> {recovered_e_int}"
    );

    // the naive drain: scale the total energy (field included), then recover the gas.
    // f_rho e_total - e_mag = 0.5 * 5.01 - 5 = -2.495, so the recovered gas energy is
    // negative and the pressure inadmissible.
    let total = Cons3::adiabatic(Density(den), Tensor::zeros(), EnergyDensity(e_total));
    let (drained_total, _) = penalize_cell(&total, &acc, normal(), dt, 1.0, 0);
    let naive_e_int = (drained_total.nrg().value() - e_mag) / drained_total.den();
    assert!(
        naive_e_int < 0.0,
        "the naive drain must drive the recovered gas energy negative at low beta \
         (the counterexample the sandwich averts): e_int {naive_e_int}"
    );
    let expect_naive = (f_rho * e_total - e_mag) / (den * f_rho);
    assert!((naive_e_int - expect_naive).abs() < 1e-12);
}

// each channel's exact exponential against the analytic frozen-
// coefficient solution, all three active at once.
#[test]
fn channels_match_the_analytic_exponentials() {
    let cons = sample_cons();
    let (d0, u0, e0) = primitives(&cons);
    let k = kin();
    let n = normal();
    let dt = 0.37;
    let mut acc = PenalizationRelaxation::none();
    Property::Drain { inv_tau: 2.0 }.contribute(0.8, &k, &mut acc);
    Property::Wall {
        inv_eta_n: 30.0,
        inv_eta_t: 5.0,
    }
    .contribute(0.8, &k, &mut acc);
    Property::IsothermalWall { inv_eta: 11.0 }.contribute(0.8, &k, &mut acc);
    let (out, _) = penalize_cell(&cons, &acc, n, dt, 1.0, 0);
    let (d1, u1, e1) = primitives(&out);

    assert!((d1 - d0 * (-acc.lambda_rho * dt).exp()).abs() < 1e-14);
    let du = u0 - k.u_solid;
    let du_n = n.scale(du.dot(&n));
    let du_t = du - du_n;
    let expect_u = k.u_solid
        + du_n.scale((-acc.lambda_un * dt).exp())
        + du_t.scale((-acc.lambda_ut * dt).exp());
    for a in 0..3 {
        assert!(
            (u1[a] - expect_u[a]).abs() < 1e-13,
            "axis {a}: {} vs {}",
            u1[a],
            expect_u[a]
        );
    }
    // the velocity relaxation dissipates the frictional heat Q = |du_n|^2 g_n(1 - g_n/2) +
    // |du_t|^2 g_t(1 - g_t/2); the thermal channel then carries off a fraction g_e of it to the
    // wall reservoir, so the gas retains (1 - g_e) = exp(-lambda_e dt) of Q on top of the pure
    // thermal relaxation. e1 = thermal-relaxation + Q*(1 - g_e).
    let expect_e_thermal = k.e_wall + (e0 - k.e_wall) * (-acc.lambda_e * dt).exp();
    let g_n = 1.0 - (-acc.lambda_un * dt).exp();
    let g_t = 1.0 - (-acc.lambda_ut * dt).exp();
    let heat =
        du_n.dot(&du_n) * g_n * (1.0 - 0.5 * g_n) + du_t.dot(&du_t) * g_t * (1.0 - 0.5 * g_t);
    let retained = heat * (-acc.lambda_e * dt).exp();
    assert!(
        (e1 - (expect_e_thermal + retained)).abs() < 1e-13,
        "internal energy off: e1 {e1} vs thermal {expect_e_thermal} + retained heat {retained}"
    );
}

// the properties act on disjoint channels, so every stack
// ordering accumulates the same PenalizationRelaxation and produces the same bits.
#[test]
fn stack_order_does_not_change_a_single_bit() {
    let cons = sample_cons();
    let k = kin();
    let n = normal();
    let props = [
        Property::Drain { inv_tau: 3.0 },
        Property::Wall {
            inv_eta_n: 20.0,
            inv_eta_t: 7.0,
        },
        Property::IsothermalWall { inv_eta: 9.0 },
    ];
    let orders: [[usize; 3]; 6] = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    let run = |order: &[usize; 3]| {
        let mut acc = PenalizationRelaxation::none();
        for &i in order {
            props[i].contribute(0.6, &k, &mut acc);
        }
        penalize_cell(&cons, &acc, n, 0.02, 1.0, 0).0
    };
    let first = run(&orders[0]);
    for order in &orders[1..] {
        let out = run(order);
        assert_eq!(out.den().to_bits(), first.den().to_bits());
        for a in 0..3 {
            assert_eq!(out.mom()[a].to_bits(), first.mom()[a].to_bits());
        }
        assert_eq!(out.nrg().to_bits(), first.nrg().to_bits());
    }
}

// unconditional stability: a rate stiff beyond any explicit scheme's CFL
// drives the state onto the target, finitely, for any dt.
#[test]
fn stiff_rates_saturate_to_the_targets() {
    let cons = sample_cons();
    let k = kin();
    let n = normal();
    let mut acc = PenalizationRelaxation::none();
    Property::Wall {
        inv_eta_n: 1e12,
        inv_eta_t: 1e12,
    }
    .contribute(1.0, &k, &mut acc);
    Property::IsothermalWall { inv_eta: 1e12 }.contribute(1.0, &k, &mut acc);
    let (out, _) = penalize_cell(&cons, &acc, n, 10.0, 1.0, 0);
    let (_, u1, e1) = primitives(&out);
    for a in 0..3 {
        assert!(u1[a].is_finite());
        assert!((u1[a] - k.u_solid[a]).abs() < 1e-12);
    }
    // the stiff velocity relaxation dumps its full relative KE as frictional heat, but the stiff
    // isothermal channel absorbs all of it (the heat flows to the wall reservoir), so the gas
    // saturates back to the wall temperature e_wall.
    assert!((e1 - k.e_wall).abs() < 1e-12);
    // the drain channel was off: density untouched, bit-exact.
    assert_eq!(out.den().to_bits(), cons.den().to_bits());
}

// the returned body delta is the gas's loss — conservation is a
// subtraction, exact by construction, pinned here against regressions.
#[test]
fn gas_loss_equals_body_gain_exactly() {
    let cons = sample_cons();
    let mut acc = PenalizationRelaxation::none();
    Property::PorousAccretor {
        p: 0.4,
        inv_tau: 8.0,
        inv_eta_n: 15.0,
        inv_eta_t: 15.0,
    }
    .contribute(0.9, &kin(), &mut acc);
    let (vol, dt) = (2.5e-3, 0.013);
    let (out, delta) = penalize_cell(&cons, &acc, normal(), dt, vol, 0);
    assert_eq!(
        delta.mass_delta.to_bits(),
        ((cons.den() - out.den()) * vol).to_bits()
    );
    for a in 0..3 {
        assert_eq!(
            delta.force_delta[a].to_bits(),
            ((cons.mom()[a] - out.mom()[a]) * (vol / dt)).to_bits(),
        );
    }
    assert_eq!(
        delta.energy_delta.to_bits(),
        ((cons.nrg() - out.nrg()) * vol).to_bits()
    );
}

// what the penalization sink does to a 2D orbiting flow: the pure drain
// (p = 1) removes mass at the local gas velocity, so the body absorbs the
// gas's full momentum -- force = Mdot u -- and the accretion torque is the
// moment of that, Mdot (r x u)_z = Mdot |r| v_orb for azimuthal motion. this
// is a standard (angular-momentum-absorbing) sink: the booked torque is the
// physical angular-momentum flux of the accreted gas, exact by conservation
// (gas loss = body gain). a
// purely radial inflow (u parallel r) carries zero angular momentum and books
// exactly zero torque -- the torque tracks the flow it is given.
#[test]
fn drain_books_the_physical_accretion_torque_in_2d() {
    type Cons2 = ConsG<f64, 2, Adiabatic>;
    let r = Tensor::new([1.5, 0.0]); // gas-cell offset from the body center
    let v_orb = 0.8;
    let u = Tensor::new([0.0, v_orb]); // azimuthal: u perpendicular to r
    let den = 3.0;
    let e_int = 1.1;
    let cons: Cons2 = Cons2::adiabatic(
        Density(den),
        u.scale(den),
        EnergyDensity(den * (e_int + 0.5 * u.dot(&u))),
    );
    let (tau, dt, vol) = (0.05, 0.01, 2.0);
    let (_, delta) = drain_cell(&cons, 1.0, tau, dt, vol, 0); // chi = 1: inside the mask

    let mdot = delta.mass_delta / dt;
    // force = Mdot u: momentum absorbed at the local velocity.
    for a in 0..2 {
        assert!((delta.force_delta[a] - mdot * u[a]).abs() < 1e-12);
    }
    // accretion torque = moment(r, force) = Mdot (r x u)_z = Mdot |r| v_orb.
    let tau_z = moment(&r, &delta.force_delta)[2];
    assert!((tau_z - mdot * (r[0] * u[1] - r[1] * u[0])).abs() < 1e-12);
    assert!(
        tau_z > 0.0,
        "an orbiting standard sink absorbs angular momentum"
    );

    // purely radial inflow (u along -r) carries no angular momentum: zero
    // torque even for the standard sink -- the booked torque is physical.
    let u_rad = Tensor::new([-0.5, 0.0]);
    let cons_r: Cons2 = Cons2::adiabatic(
        Density(den),
        u_rad.scale(den),
        EnergyDensity(den * (e_int + 0.5 * u_rad.dot(&u_rad))),
    );
    let (_, delta_r) = drain_cell(&cons_r, 1.0, tau, dt, vol, 0);
    assert_eq!(moment(&r, &delta_r.force_delta)[2], 0.0);
}
