// =============================================================================
// sensors.rs
//
// sensors checks for HLLC.
//
// usage:
//   cargo test -p symbi-hydro --lib tests::sensors
// =============================================================================

use super::*;

#[test]
fn the_relativistic_sound_speed_is_not_the_newtonian_one() {
    // the trap in porting the scaling. the relativistic sound speed carries the specific
    // enthalpy that the newtonian expression leaves out, and on a relativistic gas that
    // newtonian value exceeds the speed of light — a mach number built on it runs low by that
    // factor and pushes faces onto the ramp that belong at phi = 1.
    let eos = IdealGas {
        gamma: 4.0 / 3.0f64,
    };
    let (rho, pre) = (1.0f64, 1.0f64);
    let newtonian = (4.0 / 3.0 * pre / rho).sqrt();
    let relativistic = crate::rhd::sound_speed_sq(&eos, rho, pre).sqrt();
    assert!(
        newtonian > 1.0,
        "this state must be one where the newtonian expression is superluminal, got {newtonian}"
    );
    assert!(
        relativistic < 1.0,
        "the relativistic sound speed must be subluminal, got {relativistic}"
    );
    // the acoustic wave speeds of a state at rest are exactly +/- cs, which pins which of the
    // two the solver uses.
    let at_rest = Prim {
        rho,
        vel: Tensor::new([0.0, 0.0]),
        pre,
    };
    let (a_l, a_r) =
        crate::rhd::Rhd.extremal_speeds(&eos, &at_rest, &at_rest, &Normalized::axis(0));
    assert!(
        (a_r - relativistic).abs() < 1.0e-12 && (a_l + relativistic).abs() < 1.0e-12,
        "a state at rest must have acoustic speeds +/- cs_rel = +/-{relativistic}, got \
         ({a_l}, {a_r})"
    );
}

#[test]
fn the_relativistic_shear_coefficient_reduces_to_the_newtonian_one() {
    // the coefficient carrying the transverse viscosity is the inertia the transverse
    // momentum equation gives that jump: the mass density `rho` in the newtonian momentum
    // `rho v`, and the enthalpy density `rho h W^2 = e + p` in the relativistic `rho h W^2 v`.
    // the two agree in the limit the relativistic system reduces in, and this pins that:
    // as the flow slows and the gas cools, `h -> 1` and `W -> 1` and the relativistic
    // coefficient must approach the newtonian one it generalizes.
    //
    // the coefficient is `(e + p)(a - v)` against `rho (S - u)`, so the ratio measured is
    // `(e + p)/rho = h W^2`, which carries the whole departure.
    let gamma = 5.0f64 / 3.0;
    let eos = IdealGas { gamma };
    let nhat: Normalized<Physical<f64, 2>> = Normalized::axis(0);
    let mut previous = f64::INFINITY;
    // colder and slower at each step: the two knobs that carry `h` and `W` to one.
    for (speed, theta) in [
        (0.3f64, 0.3f64),
        (0.1, 3.0e-2),
        (0.03, 3.0e-3),
        (0.01, 3.0e-4),
    ] {
        let rho = 1.0;
        let prim = Prim {
            rho,
            vel: Tensor::new([speed, 0.0]),
            pre: theta * rho,
        };
        let cons = crate::rhd::Rhd.to_conserved(&eos, &prim);
        // `e = tau + D` is the total energy density; `e + p = rho h W^2`.
        let enthalpy_density = cons.nrg + cons.den + prim.pre;
        let departure = (enthalpy_density / rho - 1.0).abs();
        assert!(
            departure < previous,
            "at v = {speed}, p/rho = {theta} the relativistic inertia departs from the \
             newtonian one by {departure:.3e}, no closer than the previous {previous:.3e}; \
             the coefficient must converge on `rho` as the gas cools and slows"
        );
        previous = departure;
        let _ = nhat;
    }
    assert!(
        previous < 1.0e-3,
        "at the coldest, slowest state the relativistic inertia still departs from the \
         newtonian one by {previous:.3e}; the reduction is not being reached"
    );
}

#[test]
fn the_relativistic_shear_term_vanishes_without_a_transverse_velocity_jump() {
    // the term carries the in-plane velocity jump as a factor, so a face whose two states
    // share their transverse velocity receives the classical Mignone-Bodo flux however
    // strong the shock across it. this is what keeps the viscosity out of a
    // one-dimensional problem, where no shear wave exists to damp.
    let eos = IdealGas {
        gamma: 4.0f64 / 3.0,
    };
    let nhat: Normalized<Physical<f64, 2>> = Normalized::axis(0);
    // a strong relativistic shock, with the transverse component equal on both sides.
    for shared_vt in [0.0f64, 0.2, -0.35] {
        let l = Prim {
            rho: 1.0,
            vel: Tensor::new([0.6, shared_vt]),
            pre: 10.0,
        };
        let r = Prim {
            rho: 0.2,
            vel: Tensor::new([0.1, shared_vt]),
            pre: 0.5,
        };
        let sensors = HllcPlusSensors {
            // a strong shock as far as the sensors are concerned, so the weight is at full
            // strength and the vanishing is attributable to the jump alone.
            pressure_ratio: 0.05,
            shocked: 1.0,
        };
        let classical = hllc_rhd(&eos, &l, &r, &nhat, 0.0, None);
        let sheared = hllc_rhd(&eos, &l, &r, &nhat, 0.0, Some(sensors));
        assert_eq!(
            (
                classical.den.to_bits(),
                classical.mom[1].to_bits(),
                classical.nrg.to_bits()
            ),
            (
                sheared.den.to_bits(),
                sheared.mom[1].to_bits(),
                sheared.nrg.to_bits()
            ),
            "at a shared transverse velocity {shared_vt} the shear term moved the flux; it \
             carries the in-plane velocity jump as a factor and that jump is zero here"
        );
    }
}

#[test]
fn the_relativistic_shear_term_damps_a_transverse_velocity_jump() {
    // and where the jump exists the term opposes it: the transverse momentum flux moves
    // against the jump, which is what removes energy from the perturbation a grid-aligned
    // front grows through.
    let eos = IdealGas {
        gamma: 4.0f64 / 3.0,
    };
    let nhat: Normalized<Physical<f64, 2>> = Normalized::axis(0);
    let sensors = HllcPlusSensors {
        pressure_ratio: 0.05,
        shocked: 1.0,
    };
    for jump in [0.2f64, -0.2] {
        let l = Prim {
            rho: 1.0,
            vel: Tensor::new([0.6, -0.5 * jump]),
            pre: 10.0,
        };
        let r = Prim {
            rho: 0.2,
            vel: Tensor::new([0.1, 0.5 * jump]),
            pre: 0.5,
        };
        let classical = hllc_rhd(&eos, &l, &r, &nhat, 0.0, None);
        let sheared = hllc_rhd(&eos, &l, &r, &nhat, 0.0, Some(sensors));
        let delta = sheared.mom[1] - classical.mom[1];
        assert!(
            delta * jump < 0.0,
            "a transverse jump of {jump} moved the transverse momentum flux by \
             {delta:.3e}, which carries the jump's own sign; the viscosity must oppose the \
             jump rather than reinforce it"
        );
        assert!(
            delta.abs() > 1.0e-6,
            "the shear term moved the transverse momentum flux by only {delta:.3e} on a \
             jump of {jump}; the term is present but inert and the sign check is vacuous"
        );
    }
}

#[test]
fn the_hllc_plus_corrections_vanish_on_a_stagnant_stratified_face() {
    // the property that makes the correction safe on a hydrostatic background. the term it
    // adds carries the face's normal velocity jump as a factor, so two states at a common
    // velocity — the face a stratified column at rest presents, whatever pressure and
    // density contrast it carries across it — receive the classical HLLC flux with its
    // full pressure-jump dissipation intact. the scaling of the acoustic signal speeds
    // instead attenuates that dissipation on the same face, which is what leaves a
    // hydrostatic truncation residual undamped.
    let eos = IdealGas { gamma: 5.0 / 3.0 };
    let nhat: Normalized<Physical<f64, 2>> = Normalized::axis(0);
    // a strong stratification: a factor of two in density and pressure across one face,
    // both sides drifting at a common deeply subsonic velocity so the correction's mach
    // scaling is far from saturation and its absence is attributable to the jump alone.
    for common_v in [0.0f64, 1.0e-3, -4.0e-3] {
        let l = Prim {
            rho: 2.0,
            vel: Tensor::new([common_v, 0.0]),
            pre: 3.0,
        };
        let r = Prim {
            rho: 1.0,
            vel: Tensor::new([common_v, 0.0]),
            pre: 1.5,
        };
        let std = hllc(&eos, &l, &r, &nhat, 0.0, ShockwaveLimiter::Standard, None);
        let plus = hllc(&eos, &l, &r, &nhat, 0.0, ShockwaveLimiter::HllcPlus, None);
        assert_eq!(
            (std.den.to_bits(), std.mom[0].to_bits(), std.nrg.to_bits()),
            (
                plus.den.to_bits(),
                plus.mom[0].to_bits(),
                plus.nrg.to_bits()
            ),
            "at a common velocity {common_v} the correction moved the flux; it carries the \
             velocity jump as a factor and the jump is zero here"
        );
        // the premise: this face is deeply subsonic, so the correction is at full strength
        // wherever a velocity jump does exist, and its absence measures the jump.
        let cs = eos.sound_speed(Density(l.rho), Pressure(l.pre));
        assert!(
            common_v.abs() / cs < 0.1,
            "the face must sit deep in the low-mach regime for the vanishing to be \
             attributable to the jump rather than to a saturated scaling"
        );
    }
}

#[test]
fn hllc_plus_removes_the_normal_velocity_jump_dissipation_at_low_mach() {
    // the correction's purpose, stated as the term it cancels. the classical flux damps a
    // face's normal velocity jump at the acoustic impedance, `rho c du`, which at low mach
    // number exceeds the convective flux it corrects by an order in `1/Ma`. the correction
    // rescales that term to `Ma * rho c du`, so the residual dissipation falls linearly
    // with the mach number and the difference between the two fluxes approaches the whole
    // classical term.
    let eos = IdealGas { gamma: 5.0 / 3.0 };
    let nhat: Normalized<Physical<f64, 1>> = Normalized::axis(0);
    let cs = eos.sound_speed(Density(1.0), Pressure(1.0));
    let mut previous = f64::INFINITY;
    for mach in [0.2f64, 0.1, 0.05, 0.025] {
        let v = mach * cs;
        // a symmetric compression: the two sides converge on the face, so the velocity jump
        // is the whole of the face data and the pressure jump is zero.
        let l = Prim {
            rho: 1.0,
            vel: Tensor::new([v]),
            pre: 1.0,
        };
        let r = Prim {
            rho: 1.0,
            vel: Tensor::new([-v]),
            pre: 1.0,
        };
        let std = hllc(&eos, &l, &r, &nhat, 0.0, ShockwaveLimiter::Standard, None);
        let plus = hllc(&eos, &l, &r, &nhat, 0.0, ShockwaveLimiter::HllcPlus, None);
        // the surviving fraction of the classical velocity-jump dissipation, read off the
        // normal momentum flux against the jump-free reference the two states share.
        let reference = 1.0f64;
        let surviving = (plus.mom[0] - reference).abs() / (std.mom[0] - reference).abs();
        assert!(
            surviving < previous,
            "at Ma = {mach} the surviving dissipation fraction {surviving:.4} did not fall \
             below the previous {previous:.4}; the correction is meant to scale it with the \
             mach number"
        );
        // the scaling is `min(1, Ma)`, so the survivor is the mach number itself to within
        // the difference between the face mach number and the two states' own.
        assert!(
            (surviving - mach).abs() < 0.1 * mach,
            "at Ma = {mach} the surviving fraction is {surviving:.4}; the correction scales \
             the velocity-jump dissipation by the local mach number"
        );
        previous = surviving;
    }
}
