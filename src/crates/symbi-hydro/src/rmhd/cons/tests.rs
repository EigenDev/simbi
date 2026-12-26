// =============================================================================
// tests.rs
//
// cons checks.
//
// usage:
//   cargo test -p symbi-hydro --lib tests::
// =============================================================================

use super::*;

use crate::eos::IdealGas;

use symbi_algebra::Tensor;

// direct f64 reference for `kkc_fmu49` (KKC Eq. 49).
fn ref_fmu49(mu: f64, beesq: f64, beedrsq: f64, r: f64) -> f64 {
    let x = 1.0 / (1.0 + mu * beesq);
    let rbar_sq = r * r * x * x + mu * x * (1.0 + x) * beedrsq;
    mu * (1.0 + rbar_sq).sqrt() - 1.0
}

// direct f64 reference for `kkc_fmu44` (KKC Eq. 44).
#[allow(clippy::too_many_arguments)]
fn ref_fmu44(
    mu: f64,
    r: f64,
    rperp: f64,
    beesq: f64,
    beedrsq: f64,
    qterm: f64,
    dterm: f64,
    gamma: f64,
) -> f64 {
    let x = 1.0 / (1.0 + mu * beesq);
    let rbar_sq = r * r * x * x + mu * x * (1.0 + x) * beedrsq;
    let qbar = qterm - 0.5 * (beesq + mu * mu * x * x * beesq * rperp);
    let z_upper = r;
    let v_limit = z_upper / (1.0 + z_upper * z_upper).sqrt();
    let vsq = (mu * mu * rbar_sq).min(v_limit * v_limit);
    let gbsq = vsq / (1.0 - vsq);
    let g = (1.0 + gbsq).sqrt();
    let rhohat = dterm / g;
    let eps = g * (qbar - mu * rbar_sq) + gbsq / (1.0 + g);
    let phat = (gamma - 1.0) * rhohat * eps;
    let ahat = phat / (rhohat * (1.0 + eps));
    let nu_hat_a = (1.0 + ahat) * (1.0 + eps) / g;
    let nu_hat_b = (1.0 + ahat) * (1.0 + qbar - mu * rbar_sq);
    let nu_hat = nu_hat_a.max(nu_hat_b);
    let muhat = 1.0 / (nu_hat + rbar_sq * mu);
    mu - muhat
}

/// the `(bee_sq, rdb_sq, r)` invariant lattice a conserved state can present to the bracket,
/// spanning unmagnetized to `b^2 = 1e8` and static to `r = 1e8`. `rdb_sq = (r.b)^2` obeys
/// cauchy-schwarz, `(r.b)^2 <= r^2 b^2`, so the aligned end of each row is the largest value
/// the pairing can reach; the fractions walk from perpendicular (0) to fully aligned.
fn admissible_bracket_invariants() -> Vec<(f64, f64, f64)> {
    let mut out = Vec::new();
    for bee_sq in [0.0, 1e-12, 1e-3, 1.0, 1e3, 1e8] {
        for r in [0.0, 1e-8, 1e-3, 1.0, 10.0, 1e3, 1e8] {
            let aligned = r * r * bee_sq;
            for frac in [0.0, 0.25, 0.5, 1.0] {
                out.push((bee_sq, frac * aligned, r));
            }
        }
    }
    out
}

// =========================================================================
// c2p iteration-count distribution
//
// measures actual iteration counts for `find_mu_plus` (bisection) and the main
// false-position loop on orszag_tang IC states, each terminating on convergence rather
// than a fixed iteration budget, so the two loops' relative cost is measurable.
//
// run: `cargo test --release -p symbi-hydro c2p_iter_distribution -- --nocapture`
// =========================================================================

/// instrumented `find_mu_plus`: bisection over [0,1] with real `break` when
/// the bracket falls below `tol`. returns (mu_plus, actual_iters).
fn find_mu_plus_instrumented(bee_sq: f64, rdb_sq: f64, r: f64, tol: f64) -> (f64, usize) {
    let mut mu_l = 0.0_f64;
    let mut mu_u = 1.0_f64;
    // f_l = kkc_fmu49(0, ..) = -1 always (the bracket's left end); the full
    // expression simplifies to exactly this, so bind it directly.
    let mut f_l = -1.0_f64;
    let mut mu_mid = 0.5_f64;
    let max_iter = 60_usize;
    let mut iters = max_iter;
    for ii in 0..max_iter {
        let mid = 0.5 * (mu_l + mu_u);
        let f_mid = kkc_fmu49::<f64>(mid, bee_sq, rdb_sq, r);
        if (mu_u - mu_l).abs() < tol {
            iters = ii;
            mu_mid = mid;
            break;
        }
        let cond = f_mid * f_l < 0.0;
        if cond {
            mu_u = mid;
        } else {
            mu_l = mid;
            f_l = f_mid;
        }
        mu_mid = mid;
    }
    let result = if r < 1.0 { 1.0 } else { mu_mid * 1.000001 };
    (result, iters)
}

/// instrumented full c2p with real `break` on convergence. returns
/// (mu_root, find_mu_plus_iters, false_position_iters).
fn instrumented_c2p(
    cons: MhdCons<f64, 3>,
    gamma: f64,
    max_fp_iter: usize,
    tol: f64,
) -> (f64, usize, usize) {
    let dd = cons.den;
    let tau = cons.nrg;
    let bfield = cons.mag;
    let inv_d = 1.0 / dd;
    let isqrtd = inv_d.sqrt();
    let qq = tau * inv_d;
    let rvec = cons.mom.scale(inv_d);
    let r_sq = rvec.dot(&rvec);
    let r_mag = r_sq.sqrt();
    let hvec = bfield.scale(isqrtd);
    let bee_sq = hvec.dot(&hvec) + tol;
    let rdb = rvec.dot(&hvec);
    let rdb_sq = rdb * rdb;
    let rparr = hvec.scale(rdb / bee_sq);
    let rperp = rvec - rparr;
    let rp_sq = rperp.dot(&rperp);

    // bracket via instrumented bisection.
    let (muu0, fmp_iters) = find_mu_plus_instrumented(bee_sq, rdb_sq, r_mag, tol);

    // false-position with Illinois half-damp, terminating on convergence.
    let mut mul = 0.0_f64;
    let mut muu = muu0;
    let mut f_lo = kkc_fmu44::<f64>(mul, r_mag, rp_sq, bee_sq, rdb_sq, qq, dd, gamma);
    let mut f_hi = kkc_fmu44::<f64>(muu, r_mag, rp_sq, bee_sq, rdb_sq, qq, dd, gamma);
    let mut mu = 0.0_f64;
    let mut fp_iters = max_fp_iter;
    for ii in 0..max_fp_iter {
        let mu_new = (mul * f_hi - muu * f_lo) / (f_hi - f_lo);
        let ff = kkc_fmu44::<f64>(mu_new, r_mag, rp_sq, bee_sq, rdb_sq, qq, dd, gamma);
        let cond = ff * f_hi < 0.0;
        let mul_n = if cond { muu } else { mul };
        let f_lo_n = if cond { f_hi } else { 0.5 * f_lo };
        // post-update convergence (matches production: |mul-mu| or |f| below tol).
        let bracket_tight = (mul_n - mu_new).abs() < tol;
        let func_tight = ff.abs() < tol;
        if bracket_tight || func_tight {
            fp_iters = ii + 1;
            mu = mu_new;
            break;
        }
        mul = mul_n;
        f_lo = f_lo_n;
        muu = mu_new;
        f_hi = ff;
        mu = mu_new;
    }
    (mu, fmp_iters, fp_iters)
}

/// orszag_tang IC at coords (x, y), matching `crates/symbi/examples/rmhd_orszag_tang.rs`.
fn orszag_tang_prim(x: f64, y: f64, gamma: f64, v0: f64, b0: f64) -> MhdPrim<f64, 3> {
    let pi = std::f64::consts::PI;
    let rho = gamma * gamma;
    let pre = gamma;
    let vx = -v0 * (2.0 * pi * y).sin();
    let vy = v0 * (2.0 * pi * x).sin();
    let vz = 0.0;
    let bx = -b0 * (2.0 * pi * y).sin();
    let by = b0 * (4.0 * pi * x).sin();
    let bz = 0.0;
    MhdPrim {
        hydro: Prim {
            rho,
            vel: Tensor::new([vx, vy, vz]),
            pre,
        },
        mag: Tensor::new([bx, by, bz]),
    }
}

/// inline prim->cons mirroring `Rmhd::to_conserved`. avoids the trait import.
fn rmhd_prim_to_cons(prim: &MhdPrim<f64, 3>, gamma: f64) -> MhdCons<f64, 3> {
    let v_sq = prim.vel.dot(&prim.vel);
    let w_sq = 1.0 / (1.0 - v_sq);
    let ww = w_sq.sqrt();
    let h = 1.0 + gamma * prim.pre / (prim.rho * (gamma - 1.0));
    let rho_h_w2 = prim.rho * h * w_sq;
    let bsq = prim.mag.dot(&prim.mag);
    let vdb = prim.vel.dot(&prim.mag);
    let b_mu_sq = bsq / w_sq + vdb * vdb;
    let p_tot = prim.pre + 0.5 * b_mu_sq;
    let den = prim.rho * ww;
    let mom = prim.vel.scale(rho_h_w2 + bsq) - prim.mag.scale(vdb);
    let nrg = rho_h_w2 + bsq - p_tot - den;
    MhdCons {
        hydro: crate::state::Cons {
            chi: Default::default(),
            den,
            mom,
            nrg,
        },
        mag: prim.mag,
    }
}

/// the false-position bracket endpoints f_lower0 = kkc_fmu44(0), f_upper0 =
/// kkc_fmu44(muu0=1) for a cons state — the invariant rmhd_recover relies on.
fn bracket_endpoints(cons: &MhdCons<f64, 3>, gamma: f64) -> (f64, f64) {
    let dd = cons.den;
    let inv_d = 1.0 / dd;
    let isqrtd = inv_d.sqrt();
    let qq = cons.nrg * inv_d;
    let rvec = cons.mom.scale(inv_d);
    let r_mag = rvec.dot(&rvec).sqrt();
    let hvec = cons.mag.scale(isqrtd);
    let bee_sq = hvec.dot(&hvec) + CONVERGENCE_TOL;
    let rdb = rvec.dot(&hvec);
    let rdb_sq = rdb * rdb;
    let rparr = hvec.scale(rdb / bee_sq);
    let rperp = rvec - rparr;
    let rp_sq = rperp.dot(&rperp);
    let f = |mu: f64| kkc_fmu44::<f64>(mu, r_mag, rp_sq, bee_sq, rdb_sq, qq, dd, gamma);
    (f(0.0), f(1.0))
}

// =========================================================================
// conserved states below the magnetized energy bound
//
// every state with rho > 0, p >= 0, |v| < 1 and an ideal-gas index of at most 2 satisfies,
// for each trial velocity w with |w| < 1,
//   tau + D >= S.w + D sqrt(1 - w^2) + [B^2 (1 - w^2) + (B.w)^2] / 2.
// the gas part follows from W (1 - v.w) >= sqrt(1 - w^2) for two timelike velocities and
// gamma / (gamma - 1) W^2 (1 - v.w) >= 1; the field part leaves |(v - w) x B|^2 / 2 >= 0.
// a conserved state that violates the inequality at one w lies outside the image of the
// primitive map: its recovery has a physical answer for no pressure, density or velocity.
// =========================================================================

/// the conserved state of a planar cell from its x and y components
fn planar(den: f64, mom: [f64; 2], tau: f64, mag: [f64; 2]) -> MhdCons<f64, 3> {
    MhdCons {
        hydro: crate::state::Cons {
            chi: Default::default(),
            den,
            mom: Tensor::new([mom[0], mom[1], 0.0]),
            nrg: tau,
        },
        mag: Tensor::new([mag[0], mag[1], 0.0]),
    }
}

/// the energy a magnetized conserved state holds above the bound: tau + D minus the right
/// side at the trial velocity that maximizes it for the state's field, S_par / Z along the
/// field and S_perp / (Z + B^2) across it, with Z = D / sqrt(1 - w^2) found by bisection.
/// every |w| < 1 gives a valid bound, so a negative return proves the state inadmissible
/// whatever trial velocity the bisection lands on.
fn energy_above_bound(cons: &MhdCons<f64, 3>) -> f64 {
    let (den, mom, mag) = (cons.den, cons.mom, cons.mag);
    let b_sq = mag.dot(&mag);
    // a field-free state carries its whole momentum across the absent field
    let along = if b_sq > 0.0 { mag.scale(1.0 / b_sq.sqrt()) } else { mag };
    let s_par = mom.dot(&along);
    let across = mom - along.scale(s_par);
    let s_perp = across.dot(&across).sqrt();
    // Z solves (D^2 + S_par^2) / Z^2 + S_perp^2 / (Z + B^2)^2 = 1 on [D, sqrt(D^2 + S^2)]
    let (mut lo, mut hi) = (den, (den * den + mom.dot(&mom)).sqrt());
    for _ in 0..200 {
        let z = 0.5 * (lo + hi);
        if (den * den + s_par * s_par) / (z * z) + (s_perp / (z + b_sq)).powi(2) > 1.0 {
            lo = z;
        } else {
            hi = z;
        }
    }
    let (w_par, w_perp) = (s_par / hi, s_perp / (hi + b_sq));
    let w_sq = w_par * w_par + w_perp * w_perp;
    assert!(w_sq < 1.0, "the trial velocity is subluminal: w^2 = {w_sq}");
    let bound = s_par * w_par + s_perp * w_perp + den * (1.0 - w_sq).sqrt() + 0.5 * b_sq * (1.0 - w_perp * w_perp);
    cons.nrg + den - bound
}

/// the rescaled invariants of a conserved state on a flat metric, formed in the order the
/// recovery forms them
struct Rescaled {
    dd: f64,
    qq: f64,
    rvec: Tensor<f64, 3>,
    r_sq: f64,
    hvec: Tensor<f64, 3>,
    bee_sq: f64,
    rdb: f64,
    rp_sq: f64,
    gamma: f64,
}

impl Rescaled {
    fn of(cons: &MhdCons<f64, 3>, gamma: f64) -> Self {
        let dd = cons.den;
        let inv_d = 1.0 / dd;
        let rvec = cons.mom.scale(inv_d);
        let hvec = cons.mag.scale(inv_d.sqrt());
        let bee_sq = hvec.dot(&hvec);
        let rdb = rvec.dot(&hvec);
        let across = rvec - hvec.scale(rdb / bee_sq);
        Self {
            dd,
            qq: cons.nrg * inv_d,
            rvec,
            r_sq: rvec.dot(&rvec),
            hvec,
            bee_sq,
            rdb,
            rp_sq: across.dot(&across),
            gamma,
        }
    }

    fn master(&self, mu: f64) -> f64 {
        kkc_fmu44::<f64>(mu, self.r_sq.sqrt(), self.rp_sq, self.bee_sq, self.rdb * self.rdb, self.qq, self.dd, self.gamma)
    }

    fn mu_plus(&self) -> f64 {
        find_mu_plus::<f64>(self.bee_sq, self.rdb * self.rdb, self.r_sq.sqrt())
    }
}

/// the master function at the two ends of the false position's interval: (mu_+, f(0),
/// f(mu_+))
fn master_bracket(cons: &MhdCons<f64, 3>, gamma: f64) -> (f64, f64, f64) {
    let state = Rescaled::of(cons, gamma);
    let mu_plus = state.mu_plus();
    (mu_plus, state.master(0.0), state.master(mu_plus))
}

/// the false position of `rmhd_recover` on the host, step for step, with the facts of its
/// exit: the first trial, the number of trials, which of the two convergence tests ended
/// it, the iterate it returns with that iterate's residual, and the velocity the recovery
/// forms from it
struct FalsePosition {
    mu_plus: f64,
    first_trial: f64,
    trials: usize,
    width_fired: bool,
    residual_fired: bool,
    mu: f64,
    residual: f64,
    vel: Tensor<f64, 3>,
}

fn false_position(cons: &MhdCons<f64, 3>, gamma: f64) -> FalsePosition {
    let state = Rescaled::of(cons, gamma);
    let mu_plus = state.mu_plus();
    let (mut mul, mut muu, mut f_lo, mut f_hi) = (0.0, mu_plus, state.master(0.0), state.master(mu_plus));
    let (mut mu, mut residual, mut first_trial) = (0.0, f64::NAN, f64::NAN);
    let (mut trials, mut width_fired, mut residual_fired) = (0, false, false);
    for step in 0..RMHD_MAX_ITER {
        mu = (mul * f_hi - muu * f_lo) / (f_hi - f_lo);
        residual = state.master(mu);
        if step == 0 {
            first_trial = mu;
        }
        trials = step + 1;
        let crossed = residual * f_hi < 0.0;
        (mul, f_lo) = if crossed { (muu, f_hi) } else { (mul, 0.5 * f_lo) };
        width_fired = (mul - mu).abs() < CONVERGENCE_TOL;
        residual_fired = residual.abs() < CONVERGENCE_TOL;
        (muu, f_hi) = (mu, residual);
        if width_fired || residual_fired {
            break;
        }
    }
    let x = 1.0 / (1.0 + mu * state.bee_sq);
    let vel = (state.rvec + state.hvec.scale(state.rdb * mu)).scale(mu * x);
    FalsePosition {
        mu_plus,
        first_trial,
        trials,
        width_fired,
        residual_fired,
        mu,
        residual,
        vel,
    }
}

/// the three verdicts a recovered state meets: the host audit, the recovery status on the
/// carrier, and the rule the first-order correction's freeze select applies to the recovered
/// primitive (finite positive density and pressure, finite velocity)
fn verdicts(cons: &MhdCons<f64, 3>, gamma: f64) -> (bool, bool, bool) {
    let eos = IdealGas { gamma };
    let host = rmhd_to_primitive(&eos, cons).is_ok();
    let prim = rmhd_recover(&eos, cons, &SpatialMetric::flat(), RMHD_MAX_ITER);
    let (prim, status) = crate::traced_recovery::relativistic_mhd(prim, &SpatialMetric::flat()).into_parts();
    let kept = crate::traced_recovery::host_interior_accepts(prim.hydro.rho, Some(prim.hydro.pre), &prim.hydro.vel, Some(&prim.mag));
    (host, status.accepted(), kept)
}

/// the largest componentwise departure of a recovered primitive's conserved image from the
/// state it was recovered from, relative to the state's energy tau + D
fn round_trip_departure(cons: &MhdCons<f64, 3>, gamma: f64) -> f64 {
    let prim = rmhd_recover(&IdealGas { gamma }, cons, &SpatialMetric::flat(), RMHD_MAX_ITER);
    let image = rmhd_prim_to_cons(&prim, gamma);
    let scale = cons.nrg + cons.den;
    let mut worst = ((image.den - cons.den) / scale).abs().max(((image.nrg - cons.nrg) / scale).abs());
    for kk in 0..3 {
        worst = worst.max(((image.mom[kk] - cons.mom[kk]) / scale).abs());
    }
    worst
}

const BLAST_GAMMA: f64 = 4.0 / 3.0;

/// conserved states of one cell of a strongly magnetized blast (b^2 / rho near 90, plasma
/// beta near 1e-4) whose gas and field left the admissible set together. constrained
/// transport advanced the cell field through a corner it shares with a troubled cell while
/// the gas stayed where it was, and each state below pairs a gas with that field:
/// - the second-order gas update with the field of the first-order redo;
/// - the gas of the stage's entry with the same field, the pair a freeze holds;
/// - the same cell at the end of that step and of the two steps after it.
fn states_without_a_root() -> [(&'static str, MhdCons<f64, 3>); 5] {
    [
        (
            "second-order gas, redo field",
            planar(
                0.00014474299537881556,
                [-0.0002040256329589172, -0.0019192213778856536],
                0.00654721784610589,
                [0.11272057341619593, -0.01116836837535459],
            ),
        ),
        (
            "entry gas, redo field",
            planar(
                0.00014118093036802418,
                [-0.00018121693319279677, -0.0018011050551755173],
                0.0064513229260640455,
                [0.11272057341619593, -0.01116836837535459],
            ),
        ),
        (
            "end of the step",
            planar(
                0.00014280748086289942,
                [-0.00020295428835347416, -0.0019590620494361584],
                0.006493813532929956,
                [0.11264623563807136, -0.011212560557731208],
            ),
        ),
        (
            "one step later",
            planar(
                0.00014662983618592555,
                [-0.00025774724316449365, -0.002304401177331685],
                0.0066038058956136856,
                [0.11341602231697512, -0.011725534309356939],
            ),
        ),
        (
            "two steps later",
            planar(
                0.00014668489828036568,
                [-0.0002592111563417392, -0.0023150055518548146],
                0.006602808161494179,
                [0.1134298305170901, -0.011734419521550438],
            ),
        ),
    ]
}

/// the same cell where its gas and field belong together: at the entry of the stage, and
/// after the second-order update with the field that update produced. both lie above the
/// energy bound, by 9.4e-6 and by 1.7e-6 of an energy of 6.6e-3.
fn states_beside_the_bound() -> [(&'static str, MhdCons<f64, 3>); 2] {
    [
        (
            "stage entry",
            planar(
                0.00014118093036802418,
                [-0.00018121693319279677, -0.0018011050551755173],
                0.0064513229260640455,
                [0.11186155572111803, -0.010661457528966752],
            ),
        ),
        (
            "second-order update",
            planar(
                0.00014474299537881556,
                [-0.0002040256329589172, -0.0019192213778856536],
                0.00654721784610589,
                [0.11258174603671953, -0.01130719575483098],
            ),
        ),
    ]
}

/// the neighboring cell the second-order update left below the bound by 1.5e-6: its false
/// position ends on an iterate of negative pressure
fn state_refused_by_its_pressure() -> MhdCons<f64, 3> {
    planar(
        0.00015972262928231137,
        [-0.0002453398165760921, -0.002003713484845361],
        0.006576017708155496,
        [0.1126328017703757, -0.012288344684304056],
    )
}

/// unit density with momentum 20 across a field of 10: the zero-pressure state of this D, S
/// and B carries E = tau + D = 52.98, and `tau` places the state under or over it
fn state_across_a_strong_field(tau: f64) -> MhdCons<f64, 3> {
    planar(1.0, [0.0, 20.0], tau, [10.0, 0.0])
}

/// a primitive of the blast's ambient medium: density 1.4e-4, the field of magnitude 0.113
/// at the stated angle to the x axis, the velocity of magnitude `speed` along -y
fn magnetized_prim(pre: f64, speed: f64, field_angle: f64) -> MhdPrim<f64, 3> {
    MhdPrim {
        hydro: Prim {
            rho: 1.4e-4,
            vel: Tensor::new([0.0, -speed, 0.0]),
            pre,
        },
        mag: Tensor::new([0.113 * field_angle.cos(), 0.113 * field_angle.sin(), 0.0]),
    }
}

/// a deterministic stream of uniform samples (splitmix64)
struct SplitMix(u64);

impl SplitMix {
    fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    fn decades(&mut self, lo: f64, hi: f64) -> f64 {
        10f64.powf(lo + (hi - lo) * self.unit())
    }

    fn direction(&mut self) -> Tensor<f64, 3> {
        let cz = 2.0 * self.unit() - 1.0;
        let phi = 2.0 * std::f64::consts::PI * self.unit();
        let sz = (1.0 - cz * cz).sqrt();
        Tensor::new([sz * phi.cos(), sz * phi.sin(), cz])
    }
}

/// the field of a sampled state relative to its flow
const GEOMETRIES: [&str; 4] = ["oblique field", "field along the flow", "field across the flow", "no field"];

/// a primitive state drawn log-uniformly: density over [1e-6, 1e2], p / rho over
/// `pressure_decades`, four-speed over [1e-3, 10^max_speed_decade], b^2 / rho over
/// [1e-6, 1e4], with the field placed by `geometry`
fn sampled_prim(rng: &mut SplitMix, geometry: usize, pressure_decades: (f64, f64), max_speed_decade: f64) -> (MhdPrim<f64, 3>, f64) {
    let gamma = if rng.unit() < 0.5 { 4.0 / 3.0 } else { 5.0 / 3.0 };
    let rho = rng.decades(-6.0, 2.0);
    let pre = rho * rng.decades(pressure_decades.0, pressure_decades.1);
    let four_speed = rng.decades(-3.0, max_speed_decade);
    let flow = rng.direction();
    let vel = flow.scale(four_speed / (1.0 + four_speed * four_speed).sqrt());
    let field = (rho * rng.decades(-6.0, 4.0)).sqrt();
    let other = rng.direction();
    let mag = match geometry {
        0 => other.scale(field),
        1 => flow.scale(field),
        2 => {
            let across = other - flow.scale(other.dot(&flow));
            across.scale(field / across.dot(&across).sqrt())
        }
        _ => Tensor::new([0.0, 0.0, 0.0]),
    };
    (MhdPrim { hydro: Prim { rho, vel, pre }, mag }, gamma)
}

/// the rescaled invariants as the recovery forms them, including a field-free state, whose
/// momentum lies wholly across the absent field
fn rescaled_as_recovered(cons: &MhdCons<f64, 3>, gamma: f64) -> Rescaled {
    if cons.mag.dot(&cons.mag) > 0.0 {
        return Rescaled::of(cons, gamma);
    }
    let mut state = Rescaled::of(&MhdCons { hydro: cons.hydro, mag: Tensor::new([1.0, 0.0, 0.0]) }, gamma);
    state.hvec = Tensor::new([0.0, 0.0, 0.0]);
    (state.bee_sq, state.rdb, state.rp_sq) = (0.0, 0.0, state.r_sq);
    state
}

/// mu_+ to the last bit: bisection of the monotone auxiliary function on [0, 1]
fn mu_plus_bisected(state: &Rescaled) -> f64 {
    let (mut lo, mut hi) = (0.0f64, 1.0f64);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if kkc_fmu49::<f64>(mid, state.bee_sq, state.rdb * state.rdb, state.r_sq.sqrt()) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    hi
}

/// the sweep's sample per field geometry
const SWEEP: usize = 20_000;

mod recovery;

mod iterations;

mod admissibility;

mod bracket;
