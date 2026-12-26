// =============================================================================
// admissibility.rs
//
// admissibility checks for cons.
//
// usage:
//   cargo test -p symbi-hydro --lib tests::admissibility
// =============================================================================

use super::*;

#[test]
fn a_state_below_the_magnetized_energy_bound_is_refused_by_every_verdict() {
    let mut refused = states_without_a_root().to_vec();
    refused.push(("negative pressure", state_refused_by_its_pressure()));
    for (label, cons) in refused {
        // premise: the state lies below the bound by more than 1e-6, ten orders above the
        // roundoff of the bound's own evaluation at an energy of 7e-3
        let above = energy_above_bound(&cons);
        assert!(above < -1.0e-6, "{label}: the state sits {above:e} above the energy bound");
        let (host, status, kept) = verdicts(&cons, BLAST_GAMMA);
        assert!(!host, "{label}: the host audit accepts a state {above:e} above the energy bound");
        assert!(!status, "{label}: the recovery status accepts a state {above:e} above the energy bound");
        assert!(!kept, "{label}: the freeze select would keep a state {above:e} above the energy bound");
    }
}

/// the six blast states lie under the bound by less than D W_+ / gamma, the depth at which
/// the denominator of muhat turns negative at mu_+; their end values hold one sign.
#[test]
fn the_master_function_keeps_one_sign_at_the_blast_states_below_the_energy_bound() {
    let mut below = states_without_a_root().to_vec();
    below.push(("negative pressure", state_refused_by_its_pressure()));
    for (label, cons) in below {
        let (mu_plus, at_zero, at_mu_plus) = master_bracket(&cons, BLAST_GAMMA);
        assert!(
            at_zero < 0.0 && at_mu_plus < 0.0,
            "{label}: f(0) = {at_zero:e}, f(mu_+ = {mu_plus}) = {at_mu_plus:e}"
        );
        // the false position's first trial then lies outside the interval it searches
        let trace = false_position(&cons, BLAST_GAMMA);
        assert!(
            trace.first_trial < 0.0 || trace.first_trial > mu_plus,
            "{label}: first trial {} inside [0, {mu_plus}]",
            trace.first_trial
        );
    }
    for (label, cons) in states_beside_the_bound() {
        let (mu_plus, at_zero, at_mu_plus) = master_bracket(&cons, BLAST_GAMMA);
        assert!(
            at_zero < 0.0 && at_mu_plus >= 0.0,
            "{label}: f(0) = {at_zero:e}, f(mu_+ = {mu_plus}) = {at_mu_plus:e}"
        );
    }
}
