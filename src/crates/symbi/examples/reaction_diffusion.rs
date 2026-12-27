// =============================================================================
// reaction_diffusion.rs
//
// advance a logistic population that diffuses along a uniform line.
// compare the coupled Heun step with a traveling front of known speed.
//
// usage:
//   cargo run -p symbi --example reaction_diffusion
//   cargo test -p symbi --example reaction_diffusion
// =============================================================================

use symbi::reaction::{Scalar, logistic};
use symbi::stencil::{diffusion, rk2_stencil};

fn fisher<S: Scalar>(r: S, capacity: S, d: S, dx: S) -> impl Fn([S; 3]) -> S {
    let grow = logistic(r, capacity);
    let spread = diffusion(d, dx);
    move |cells| grow(cells[1]) + spread(cells)
}

// monotonicity of the complete Euler predictor preserves [0, capacity].
fn checked_rate(
    r: f64,
    capacity: f64,
    d: f64,
    dx: f64,
    dt: f64,
) -> Result<impl Fn([f64; 3]) -> f64, &'static str> {
    if !capacity.is_finite() || capacity <= 0.0 {
        return Err("capacity must be finite and positive");
    }
    if !r.is_finite() || r < 0.0 || !d.is_finite() || d < 0.0 {
        return Err("growth and diffusivity must be finite and nonnegative");
    }
    if !dx.is_finite() || dx <= 0.0 || !dt.is_finite() || dt <= 0.0 {
        return Err("spacing and timestep must be finite and positive");
    }
    if dt * (r + 2.0 * (d / dx / dx)) > 1.0 {
        return Err("reaction and diffusion together require dt (r + 2D / dx^2) <= 1");
    }
    Ok(fisher(r, capacity, d, dx))
}

// D = 1, r = 6. the quarter-capacity point travels at speed five.
const CAPACITY: f64 = 2.0;
const END: f64 = 0.25;

fn front(x: f64, t: f64) -> f64 {
    CAPACITY / (1.0 + (x - 5.0 * t).exp()).powi(2)
}

fn front_residual(per_unit: usize, substeps: usize) -> Vec<f64> {
    let dx = 1.0 / per_unit as f64;
    let dt = 0.25 * dx * dx / substeps as f64;
    let steps = per_unit * per_unit * substeps;
    assert_eq!(steps as f64 * dt, END);
    let rate = checked_rate(6.0, CAPACITY, 1.0, dx, dt).unwrap();
    let step = rk2_stencil(rate, dt);

    // retain [-6, 8] at the final time. each step consumes two cells per side.
    let count = 14 * per_unit + 1;
    let x = |ii: usize| -6.0 + ii as f64 * dx;
    let margin = 2 * steps;
    let mut old: Vec<_> = (0..count + 2 * margin)
        .map(|ii| front(x(ii) - margin as f64 * dx, 0.0))
        .collect();
    let mut next = vec![0.0; old.len()];
    for _ in 0..steps {
        next.truncate(old.len() - 4);
        for (out, samples) in next.iter_mut().zip(old.array_windows::<5>()) {
            *out = step(*samples);
            assert!((0.0..=CAPACITY).contains(out));
        }
        std::mem::swap(&mut old, &mut next);
    }
    assert_eq!(old.len(), count);
    for (ii, u) in old.iter_mut().enumerate() {
        *u -= front(x(ii), END);
    }
    old
}

fn errors(per_unit: usize) -> (f64, f64) {
    let full = front_residual(per_unit, 1);
    let half = front_residual(per_unit, 2);
    // cancel the leading dt^2 error at each position before taking the norm.
    let mut raw = 0.0_f64;
    let mut spatial = 0.0_f64;
    for (a, b) in full.into_iter().zip(half) {
        assert!(a.is_finite() && b.is_finite());
        raw = raw.max(a.abs());
        spatial = spatial.max(((4.0 * b - a) / 3.0).abs());
    }
    (raw, spatial)
}

fn main() {
    println!("max errors at t = {END}");
    println!("cells/unit   full dt      extrapolated");
    for n in [4, 8, 16, 32] {
        let (raw, spatial) = errors(n);
        println!("{n:10}   {raw:.5e}   {spatial:.5e}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use symbi::reaction::{Dual, compile_cpu, rk2};
    use symbi::stencil::{PeriodicLine, Schedule};

    #[test]
    fn each_law_recovers_its_own_step() {
        let samples = [0.125, 0.25, 1.0, 0.5, 1.5];
        let dt = 0.125;
        let step = |r, d| rk2_stencil(fisher(r, 2.0, d, 1.0), dt)(samples);
        assert_eq!(step(2.0, 0.0), rk2(logistic(2.0, 2.0))(samples[2], dt));
        assert_eq!(
            step(0.0, 1.0),
            rk2_stencil(diffusion(1.0, 1.0), dt)(samples)
        );
    }

    #[test]
    fn both_laws_read_the_same_prediction() {
        let step = rk2_stencil(fisher(2.0, 2.0, 1.0, 1.0), 0.125);
        // rates -1 and -33/64, with [1/8, 7/8, 1/8] at the second stage.
        assert_eq!(step([0.0, 0.0, 1.0, 0.0, 0.0]), 927.0 / 1024.0);
    }

    #[test]
    fn the_neighbor_responds_to_growth_locally_and_through_incoming_flux() {
        let initial = [0.0_f64, 1.0, 0.0, 0.0, 0.0];
        let fixed = Dual::constant;
        let rate = fisher(Dual::variable(2.0), fixed(2.0), fixed(1.0), fixed(1.0));
        let neighbor = rk2_stencil(rate, fixed(0.125))(initial.map(fixed));
        // d/dr of the second rate includes 15/128 from the local
        // prediction and 1/16 from the growing cell to the left.
        assert_eq!(neighbor.value, 119.0 / 1024.0);
        assert_eq!(neighbor.tangent, (15.0 / 128.0 + 1.0 / 16.0) / 16.0);
        let compiled = compile_cpu(
            |[r, k, d, dx, dt, far_left, left, center, right, far_right]| {
                rk2_stencil(fisher(r, k, d, dx), dt)([far_left, left, center, right, far_right])
            },
        )
        .unwrap();
        assert_eq!(
            compiled([2.0, 2.0, 1.0, 1.0, 0.125, 0.0, 1.0, 0.0, 0.0, 0.0]),
            neighbor.value
        );
    }

    #[test]
    fn two_admissible_steps_can_overfill_a_cell_together() {
        assert!(checked_rate(1.0, 1.0, 0.0, 1.0, 1.0).is_ok());
        assert!(checked_rate(0.0, 1.0, 0.5, 1.0, 1.0).is_ok());
        let predictor = 0.75 + fisher(1.0, 1.0, 0.5, 1.0)([1.0, 0.75, 1.0]);
        assert_eq!(predictor, 1.1875);
        let together = |dt| checked_rate(1.0, 1.0, 0.5, 1.0, dt);
        assert!(together(1.0).is_err());
        assert!(together(0.5_f64.next_up()).is_err());
        assert!(together(0.5).is_ok());
    }

    #[test]
    fn the_front_converges_at_second_order() {
        let mut previous = None;
        for n in [4, 8, 16, 32] {
            let (raw, spatial) = errors(n);
            assert!(raw > 0.0 && raw < CAPACITY / (n * n) as f64);
            if let Some((prev_raw, prev_spatial)) = previous {
                // the raw step includes an O(dx^4) temporal contribution.
                assert!(prev_raw / raw > 3.7);
                assert!((3.7..4.3).contains(&(prev_spatial / spatial)));
            }
            previous = Some((raw, spatial));
        }
    }

    #[test]
    fn time_refinement_at_fixed_spacing_is_second_order() {
        let [full, half, quarter] = [1, 2, 4].map(|parts| front_residual(4, parts));
        let difference = |a: &[f64], b: &[f64]| {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0, f64::max)
        };
        let coarse = difference(&full, &half);
        let fine = difference(&half, &quarter);
        assert!(coarse > fine && fine > 0.0);
        let ratio = coarse / fine;
        assert!((3.7..4.3).contains(&ratio), "{ratio}");
    }

    #[test]
    fn an_empty_neighbor_grows_during_the_same_step() {
        let initial = [0.0, 0.0, 1.0, 0.0, 0.0];
        let dt = 0.125;
        let rate = checked_rate(2.0, 2.0, 1.0, 1.0, dt).unwrap();
        let grow = logistic(2.0, 2.0);
        assert_eq!(grow(initial[3]), 0.0);
        let predicted = initial[3] + dt * rate([initial[2], initial[3], initial[4]]);
        assert_eq!(predicted, 0.125);
        assert_eq!(grow(predicted), 15.0 / 64.0);
        let sequential = rk2_stencil(diffusion(1.0, 1.0), dt)(initial.map(|y| rk2(&grow)(y, dt)));
        assert_eq!(sequential, 0.8957061767578125);
        for schedule in [Schedule::Staged, Schedule::Fused] {
            let mut line = PeriodicLine::new(&initial).unwrap();
            line.step(&rate, dt, schedule).unwrap();
            assert_eq!(
                line.values(),
                [8.0, 119.0, 927.0, 119.0, 8.0].map(|x| x / 1024.0)
            );
            assert_ne!(line.values()[2], sequential);
        }
    }

    #[test]
    fn invalid_parameters_are_refused_before_building_the_step() {
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(checked_rate(1.0, bad, 1.0, 1.0, 0.125).is_err());
            assert!(checked_rate(1.0, 1.0, 1.0, bad, 0.125).is_err());
            assert!(checked_rate(1.0, 1.0, 1.0, 1.0, bad).is_err());
            if bad != 0.0 {
                assert!(checked_rate(bad, 1.0, 1.0, 1.0, 0.125).is_err());
                assert!(checked_rate(1.0, 1.0, bad, 1.0, 0.125).is_err());
            }
        }
    }

    #[test]
    fn only_growth_changes_the_periodic_total() {
        use std::f64::consts::TAU;
        let (r, capacity, d, dx, dt) = (1.5, 2.0, 1.0 / 128.0, 1.0 / 32.0, 1.0 / 64.0);
        let rate = checked_rate(r, capacity, d, dx, dt).unwrap();
        let initial: Vec<_> = (0..32)
            .map(|ii| 0.5 + 0.2 * (TAU * f64::from(ii) * dx).cos())
            .collect();
        let mut staged = PeriodicLine::new(&initial).unwrap();
        let mut fused = PeriodicLine::new(&initial).unwrap();
        let growth = |y: f64| r * y * (1.0 - y / capacity);
        for _ in 0..16 {
            let u = staged.values();
            let n = u.len();
            let total = u.iter().sum::<f64>();
            let mut gain = 0.0;
            let mut local_only = 0.0;
            for ii in 0..n {
                let y = u[ii];
                let curvature = (u[(ii + n - 1) % n] - 2.0 * y + u[(ii + 1) % n]) / dx.powi(2);
                let predicted = y + dt * (growth(y) + d * curvature);
                gain += 0.5 * dt * (growth(y) + growth(predicted));
                local_only += 0.5 * dt * (growth(y) + growth(y + dt * growth(y)));
            }
            assert!(gain > 0.0 && (gain - local_only).abs() > 1e-8);
            staged.step(&rate, dt, Schedule::Staged).unwrap();
            fused.step(&rate, dt, Schedule::Fused).unwrap();
            for (a, b) in staged.values().iter().zip(fused.values()) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
            let change = staged.values().iter().sum::<f64>() - total;
            assert!((change - gain).abs() < 2e-14);
        }
        assert_eq!(16.0 * dt, END);
    }
}
