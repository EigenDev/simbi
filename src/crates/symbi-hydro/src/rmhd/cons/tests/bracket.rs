// =============================================================================
// bracket.rs
//
// bracket checks for cons.
//
// usage:
//   cargo test -p symbi-hydro --lib tests::bracket
// =============================================================================

use super::*;

#[test]
fn the_false_position_ends_away_from_a_root_when_its_bracket_holds_one_sign() {
    let mut below = states_without_a_root().to_vec();
    below.push(("negative pressure", state_refused_by_its_pressure()));
    for (label, cons) in below {
        let trace = false_position(&cons, BLAST_GAMMA);
        // premise: the host replica is the recovery's own search, to the last bit of the
        // velocity formed from its iterate
        let prim = rmhd_recover(&IdealGas { gamma: BLAST_GAMMA }, &cons, &SpatialMetric::flat(), RMHD_MAX_ITER);
        for kk in 0..3 {
            assert_eq!(trace.vel[kk].to_bits(), prim.hydro.vel[kk].to_bits(), "{label}: velocity component {kk}");
        }
        // one of the two convergence tests ends the search before the iteration cap, on an
        // iterate outside the interval or with a residual far above the tolerance
        assert!(trace.trials < RMHD_MAX_ITER && (trace.width_fired || trace.residual_fired), "{label}: {} trials", trace.trials);
        let inside = trace.mu >= 0.0 && trace.mu <= trace.mu_plus;
        assert!(
            !inside || trace.residual.abs() > 0.1,
            "{label}: the search returned mu = {} in [0, {}] with residual {:e}",
            trace.mu,
            trace.mu_plus,
            trace.residual
        );
    }
}

#[test]
fn states_beside_the_energy_bound_are_accepted_and_reproduce_their_conserved_state() {
    for (label, cons) in states_beside_the_bound() {
        let above = energy_above_bound(&cons);
        assert!(above > 1.0e-6, "{label}: the state sits {above:e} above the energy bound");
        let (host, status, kept) = verdicts(&cons, BLAST_GAMMA);
        assert!(host && status && kept, "{label}: verdicts host {host}, status {status}, select {kept}");
        // the recovered primitive maps back onto the conserved state to roundoff of the
        // false position's 1e-12 tolerance
        let departure = round_trip_departure(&cons, BLAST_GAMMA);
        assert!(departure < 1.0e-10, "{label}: the recovered primitive departs from its state by {departure:e}");
    }
}

#[test]
fn a_state_under_the_bound_whose_end_values_straddle_zero_is_refused_by_every_verdict() {
    // at E = 51.5 and 52 the specific internal energy at mu_+ lies under -W_+^2 / gamma: the
    // denominator of muhat is negative there and the end values of the master function
    // straddle zero, as they do for a state with a recovery. the recovered pressure is
    // negative and every verdict refuses the state.
    for tau in [50.5, 51.0] {
        let cons = state_across_a_strong_field(tau);
        let above = energy_above_bound(&cons);
        let (mu_plus, at_zero, at_mu_plus) = master_bracket(&cons, BLAST_GAMMA);
        // premise: the state lies under the bound and its end values straddle zero
        assert!(above < -0.9, "tau = {tau}: the state sits {above:e} above the energy bound");
        assert!(
            at_zero < 0.0 && at_mu_plus > 0.0,
            "tau = {tau}: f(0) = {at_zero:e}, f(mu_+ = {mu_plus}) = {at_mu_plus:e}; the end values hold one sign"
        );
        let (host, status, kept) = verdicts(&cons, BLAST_GAMMA);
        assert!(!host && !status && !kept, "tau = {tau}: verdicts host {host}, status {status}, select {kept}");
        let prim = rmhd_recover(&IdealGas { gamma: BLAST_GAMMA }, &cons, &SpatialMetric::flat(), RMHD_MAX_ITER);
        assert!(prim.hydro.pre < 0.0, "tau = {tau}: recovered pressure {:e}", prim.hydro.pre);
    }
    // E = 52.5, still under the bound: the denominator is positive at mu_+ and the end
    // values hold one sign
    let cons = state_across_a_strong_field(51.5);
    let (mu_plus, at_zero, at_mu_plus) = master_bracket(&cons, BLAST_GAMMA);
    assert!(energy_above_bound(&cons) < -0.4, "tau = 51.5 sits {:e} above the energy bound", energy_above_bound(&cons));
    assert!(at_zero < 0.0 && at_mu_plus < 0.0, "tau = 51.5: f(0) = {at_zero:e}, f(mu_+ = {mu_plus}) = {at_mu_plus:e}");
    let (host, status, kept) = verdicts(&cons, BLAST_GAMMA);
    assert!(!host && !status && !kept, "tau = 51.5: verdicts host {host}, status {status}, select {kept}");
    // E = 53 and 53.5, over the bound: accepted, and the recovered primitive maps back onto
    // the conserved state to roundoff of the false position's 1e-12 tolerance
    for tau in [52.0, 52.5] {
        let cons = state_across_a_strong_field(tau);
        let above = energy_above_bound(&cons);
        let (mu_plus, at_zero, at_mu_plus) = master_bracket(&cons, BLAST_GAMMA);
        assert!(above > 0.01, "tau = {tau}: the state sits {above:e} above the energy bound");
        assert!(at_zero < 0.0 && at_mu_plus >= 0.0, "tau = {tau}: f(0) = {at_zero:e}, f(mu_+ = {mu_plus}) = {at_mu_plus:e}");
        let (host, status, kept) = verdicts(&cons, BLAST_GAMMA);
        assert!(host && status && kept, "tau = {tau}: verdicts host {host}, status {status}, select {kept}");
        let departure = round_trip_departure(&cons, BLAST_GAMMA);
        assert!(departure < 1.0e-10, "tau = {tau}: the recovered primitive departs from its state by {departure:e}");
    }
}

#[test]
fn low_pressure_strongly_magnetized_states_are_accepted_and_recovered() {
    // plasma beta from 5e-4 down to 2e-9 at b^2 / rho = 91, with the field along the flow,
    // across it and oblique, from a tenth of light speed to a lorentz factor of 7
    for pre in [3.0e-6, 5.0e-7, 1.0e-8, 1.0e-10, 1.0e-11] {
        for speed in [0.0, 0.14, 0.6, 0.99] {
            for field_angle in [0.0, -0.1, 0.8, std::f64::consts::FRAC_PI_2] {
                let prim = magnetized_prim(pre, speed, field_angle);
                let cons = rmhd_prim_to_cons(&prim, BLAST_GAMMA);
                let label = format!("p = {pre:e}, v = {speed}, field angle {field_angle}");
                let (_, at_zero, at_mu_plus) = master_bracket(&cons, BLAST_GAMMA);
                assert!(at_zero < 0.0 && at_mu_plus >= 0.0, "{label}: f(0) = {at_zero:e}, f(mu_+) = {at_mu_plus:e}");
                let (host, status, kept) = verdicts(&cons, BLAST_GAMMA);
                assert!(host && status && kept, "{label}: verdicts host {host}, status {status}, select {kept}");
                let got = rmhd_recover(&IdealGas { gamma: BLAST_GAMMA }, &cons, &SpatialMetric::flat(), RMHD_MAX_ITER);
                // the specific internal energy is the difference of terms of size
                // W (1 + b^2 / rho), so its roundoff is 1e-16 W (1 + 91) of rho: the
                // pressure is resolved to 1e-13 rho W in absolute terms
                let resolved = 1.0e-13 * prim.hydro.rho / (1.0 - speed * speed).sqrt();
                assert!(
                    (got.hydro.pre - pre).abs() < 1.0e-6 * pre + resolved,
                    "{label}: recovered pressure {:e}",
                    got.hydro.pre
                );
                assert!(
                    (got.hydro.vel[1] + speed).abs() < 1.0e-9,
                    "{label}: recovered velocity {:e}",
                    got.hydro.vel[1]
                );
            }
        }
    }
}

#[test]
fn the_upper_bracket_lies_within_the_tolerance_of_mu_plus() {
    // the search ends on an upper trial with 0 <= f_a < 1e-12 or on a bracket narrower than
    // 1e-12. on [mu_+, 1] the slope of f_a is at least 1 / (mu (1 + mu b^2)), from
    // d(g^2)/dmu >= 2 x g^2 / mu with g = f_a + 1 >= 1 and x = 1 / (1 + mu b^2), so the
    // returned end exceeds mu_+ by at most 1e-12 max(1, mu (1 + mu b^2)).
    let mut rng = SplitMix(0x3B5A);
    for (geometry, name) in GEOMETRIES.iter().enumerate() {
        let mut linear = 0;
        for _ in 0..SWEEP {
            let (prim, gamma) = sampled_prim(&mut rng, geometry, (-6.0, 3.0), 2.0);
            let state = rescaled_as_recovered(&rmhd_prim_to_cons(&prim, gamma), gamma);
            let (returned, exact) = (state.mu_plus(), mu_plus_bisected(&state));
            let allowed = 1.0e-12 * (1.0 + returned * (1.0 + returned * state.bee_sq));
            assert!(
                returned - exact >= -1.0e-15 && returned - exact <= allowed,
                "{name}: the search returned {returned} for mu_+ = {exact}, r = {}, b^2 = {}",
                state.r_sq.sqrt(),
                state.bee_sq
            );
            // momentum along the field, or no field, leaves rbar^2 = r^2 for every mu: the
            // auxiliary function is linear and the first trial lands on its root. the momentum
            // S = v (rho h W^2 + B^2) - B (v.B) of an aligned state is a difference of terms
            // of relative size b^2, so its part across the field is roundoff of that size.
            let aligned = state.rp_sq <= 1.0e-30 * (1.0 + state.bee_sq).powi(2) * state.r_sq;
            linear += (aligned || state.bee_sq == 0.0) as usize;
        }
        // premise: the two geometries with a linear auxiliary function are sampled as such
        assert_eq!(linear == SWEEP, geometry == 1 || geometry == 3, "{name}: {linear} linear states");
    }
}

#[test]
fn resolved_states_are_recovered_in_every_field_geometry() {
    // lorentz factors up to 10 and p / rho from 1e-6 to 1e2. the false position stops at
    // 1e-12 in mu, which over this range leaves the pressure within 1.4e-6 of its value and
    // W^2 |dv| within 1.7e-7 (the largest departures over 200,000 states); a search that
    // starts without a sign change returns a velocity near zero and a pressure wrong by
    // orders of magnitude.
    let mut rng = SplitMix(0x51DE);
    for (geometry, name) in GEOMETRIES.iter().enumerate() {
        let mut relativistic = 0;
        for _ in 0..SWEEP {
            let (prim, gamma) = sampled_prim(&mut rng, geometry, (-6.0, 2.0), 1.0);
            let cons = rmhd_prim_to_cons(&prim, gamma);
            let state = rescaled_as_recovered(&cons, gamma);
            relativistic += (state.r_sq > 1.0) as usize;
            let label = format!(
                "{name}: gamma {gamma:.3}, rho {:e}, p {:e}, v ({:e}, {:e}, {:e}), B ({:e}, {:e}, {:e})",
                prim.hydro.rho, prim.hydro.pre, prim.hydro.vel[0], prim.hydro.vel[1], prim.hydro.vel[2], prim.mag[0], prim.mag[1], prim.mag[2]
            );
            let (host, status, kept) = verdicts(&cons, gamma);
            assert!(host && status && kept, "{label}: verdicts host {host}, status {status}, select {kept}");
            let got = rmhd_recover(&IdealGas { gamma }, &cons, &SpatialMetric::flat(), RMHD_MAX_ITER);
            let w_sq = 1.0 / (1.0 - prim.hydro.vel.dot(&prim.hydro.vel));
            let slip = got.hydro.vel - prim.hydro.vel;
            assert!(
                (got.hydro.pre - prim.hydro.pre).abs() < 1.0e-5 * prim.hydro.pre && w_sq * slip.dot(&slip).sqrt() < 1.0e-6,
                "{label}: recovered p {:e}, v ({:e}, {:e}, {:e})",
                got.hydro.pre,
                got.hydro.vel[0],
                got.hydro.vel[1],
                got.hydro.vel[2]
            );
        }
        // premise: the sample reaches r = |S| / D > 1, where the interval [0, 1] holds the
        // spurious root beside the physical one
        assert!(relativistic > SWEEP / 4, "{name}: {relativistic} states with r > 1");
    }
}

#[test]
fn the_verdict_follows_the_energy_bound_on_both_sides() {
    // each sampled state is moved to its energy bound and then off it by a stated fraction
    // of the scale E + B^2 / 2, with E = tau + D the total energy. over lorentz factors up to
    // 10 the recovered pressure resolves the side of the bound down to 1e-12 of that scale
    // (1 state in 50,000 on the wrong side at 1e-12, none at 1e-9), so the margins start
    // three decades above it. under the bound they run on to half the scale, through the
    // states whose end values straddle zero by way of the pole of muhat.
    let mut rng = SplitMix(0xE4E6);
    for (geometry, name) in GEOMETRIES.iter().enumerate() {
        let mut straddling = 0;
        for _ in 0..SWEEP {
            let (prim, gamma) = sampled_prim(&mut rng, geometry, (-6.0, 2.0), 1.0);
            let cons = rmhd_prim_to_cons(&prim, gamma);
            let surplus = energy_above_bound(&cons);
            let scale = cons.nrg + cons.den + 0.5 * cons.mag.dot(&cons.mag);
            // premise: the sampled state itself lies above its bound
            assert!(surplus > 0.0, "{name}: a sampled state sits {surplus:e} above its bound");
            for margin in [1.0e-3, 1.0e-6, 1.0e-9] {
                let mut moved = cons;
                moved.hydro.nrg = cons.nrg - surplus + margin * scale;
                let (host, status, kept) = verdicts(&moved, gamma);
                assert!(
                    host && status && kept,
                    "{name}: {margin:e} of the scale above the bound: host {host}, status {status}, select {kept}; D {:e}, S ({:e}, {:e}, {:e}), tau {:e}, B ({:e}, {:e}, {:e})",
                    moved.den, moved.mom[0], moved.mom[1], moved.mom[2], moved.nrg, moved.mag[0], moved.mag[1], moved.mag[2]
                );
            }
            for margin in [0.5, 1.0e-1, 1.0e-2, 1.0e-3, 1.0e-6, 1.0e-9] {
                let mut moved = cons;
                moved.hydro.nrg = cons.nrg - surplus - margin * scale;
                let state = rescaled_as_recovered(&moved, gamma);
                let mu_plus = state.mu_plus();
                straddling += (state.master(0.0) < 0.0 && state.master(mu_plus) >= 0.0) as usize;
                let (host, status, kept) = verdicts(&moved, gamma);
                assert!(
                    !host && !status && !kept,
                    "{name}: {margin:e} of the scale below the bound: host {host}, status {status}, select {kept}; D {:e}, S ({:e}, {:e}, {:e}), tau {:e}, B ({:e}, {:e}, {:e})",
                    moved.den, moved.mom[0], moved.mom[1], moved.mom[2], moved.nrg, moved.mag[0], moved.mag[1], moved.mag[2]
                );
            }
        }
        // premise: the margins reach the pole (588 to 4,978 of the 120,000 states under the
        // bound per geometry)
        assert!(straddling > 100, "{name}: {straddling} states under the bound straddle zero");
    }
}
