// =============================================================================
// isothermal_riemann_exact.rs
//
// the newtonian isothermal gas under one sound speed on a uniform cartesian
// line against the exact solution of its riemann problem. with p = c_s^2 rho
// the problem has two waves and one star state (rho*, u*):
// - across a rarefaction the invariant u +/- c_s ln(rho) holds, so the
//   velocity changes by c_s ln(rho* / rho_K)
// - across a shock the jump conditions give a velocity change of
//   c_s (rho* - rho_K) / sqrt(rho* rho_K) and a shock speed of
//   u_K -/+ c_s sqrt(rho* / rho_K)
// the data rho = (1, 1/8) at rest gives a left rarefaction and a right shock;
// its mirror image runs the waves the other way.
// - the exact star state satisfies both jump conditions across its shock and
//   the invariant across its fan
// - the run, with plm at two limiter compressions and ssp-rk2, holds the exact
//   star density and velocity on the plateau and the shock at its exact
//   position, and its l1 errors fall under refinement
// - the mirrored data gives the mirrored profile
//
// run: cargo test -p symbi --test isothermal_riemann_exact
// =============================================================================

use symbi::regimes::substrate::IsoSubstrateKernelSet;
use symbi::sim::evolve::evolve;
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_geometry::Cartesian;
use symbi_hydro::eos::Isothermal;
use symbi_hydro::isothermal::IsoNewtonian;
use symbi_hydro::quantity::Density;
use symbi_hydro::state::PrimG;
use symbi_xpu::{CpuSpace, HostMemory};

type Sim = SimState<IsoNewtonian, 1, Cartesian, Isothermal<f64>, CpuSpace, HostMemory>;
const CS: f64 = 1.0;
const T_END: f64 = 0.2;
const X0: f64 = 0.5;
const CFL: f64 = 0.4;

/// a uniform state (rho, u)
#[derive(Clone, Copy, Debug)]
struct State {
    rho: f64,
    u: f64,
}

impl State {
    fn mirrored(&self) -> State {
        State { rho: self.rho, u: -self.u }
    }
}

const LEFT: State = State { rho: 1.0, u: 0.0 };
const RIGHT: State = State { rho: 0.125, u: 0.0 };

/// the velocity change across one side's wave as a function of the star density: the shock
/// branch above the side's density and the rarefaction branch below it
fn side(rho: f64, k: &State) -> f64 {
    if rho > k.rho { CS * (rho - k.rho) / (rho * k.rho).sqrt() } else { CS * (rho / k.rho).ln() }
}

/// the star density and velocity between the two waves; the sum of the two sides' velocity
/// changes rises with the star density, so bisection on its logarithm finds the root
fn star(l: &State, r: &State) -> (f64, f64) {
    let residual = |rho: f64| side(rho, l) + side(rho, r) + r.u - l.u;
    let (mut lo, mut hi) = (-40.0_f64, 40.0_f64);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if residual(mid.exp()) > 0.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let rho = (0.5 * (lo + hi)).exp();
    (rho, 0.5 * (l.u + r.u) + 0.5 * (side(rho, r) - side(rho, l)))
}

/// the exact state on the ray x / t = `xi`
fn sample(l: &State, r: &State, xi: f64) -> State {
    let (rho_s, u_s) = star(l, r);
    if xi <= u_s {
        if rho_s > l.rho {
            if xi <= l.u - CS * (rho_s / l.rho).sqrt() { *l } else { State { rho: rho_s, u: u_s } }
        } else if xi <= l.u - CS {
            *l
        } else if xi >= u_s - CS {
            State { rho: rho_s, u: u_s }
        } else {
            // inside the fan the ray is the characteristic u - c_s, and u + c_s ln(rho) holds
            let u = xi + CS;
            State { rho: l.rho * ((l.u - u) / CS).exp(), u }
        }
    } else {
        // the right side is the left side of the mirrored problem
        sample(&r.mirrored(), &l.mirrored(), -xi).mirrored()
    }
}

/// the density and velocity profiles at `T_END` on `n` cells, cell centers at (ii + 1/2) / n
fn evolved(n: usize, theta: f64, l: State, r: State) -> Vec<State> {
    let dx = 1.0 / n as f64;
    let mut sim = Sim::build(IsoNewtonian, Isothermal { cs: CS }, Cartesian)
        .cells([n])
        .spacing([dx])
        .boundaries(Boundaries::uniform(BoundaryType::Outflow))
        .cfl(CFL)
        .timestepping(Timestepping::Rk2)
        .allocate()
        .expect("sim construction failed")
        .set_initial(|[x]| {
            let k = if x < X0 { l } else { r };
            PrimG::isothermal(Density(k.rho), Tensor::new([k.u]))
        })
        .build();
    let sub = IsoSubstrateKernelSet::<HostMemory, f64, 1>::new(CS, CFL, &sim.geom.allocated).theta(theta);
    evolve(&mut sim, &sub, T_END).expect("evolve failed");
    assert!((sim.time - T_END).abs() < 1.0e-12, "the run stopped at t = {} of {T_END}", sim.time);
    sim.geom.interior.iter().map(|c| State { rho: *sim.fields.prim.rho.view().at(c), u: *sim.fields.prim.vel[0].view().at(c) }).collect()
}

fn center(ii: usize, n: usize) -> f64 {
    (ii as f64 + 0.5) / n as f64
}

#[derive(Debug)]
struct Measured {
    /// the l1 errors of density and velocity against the exact profile at the cell centers
    l1: [f64; 2],
    /// the largest relative departures of density and velocity from the star state over the
    /// middle half of the plateau
    plateau: [f64; 2],
    /// the position where the density crosses the mean of the star and right densities, less
    /// the exact shock position, in cell widths
    shock_at: f64,
}

fn measure(n: usize, theta: f64) -> Measured {
    let profile = evolved(n, theta, LEFT, RIGHT);
    let (rho_s, u_s) = star(&LEFT, &RIGHT);
    let shock = RIGHT.u + CS * (rho_s / RIGHT.rho).sqrt();
    let (tail, front) = (X0 + (u_s - CS) * T_END, X0 + shock * T_END);
    let (from, to) = (tail + 0.25 * (front - tail), front - 0.25 * (front - tail));
    let mut out = Measured { l1: [0.0; 2], plateau: [0.0; 2], shock_at: f64::NAN };
    let mut on_plateau = 0;
    for (ii, got) in profile.iter().enumerate() {
        let x = center(ii, n);
        let want = sample(&LEFT, &RIGHT, (x - X0) / T_END);
        out.l1[0] += (got.rho - want.rho).abs() / n as f64;
        out.l1[1] += (got.u - want.u).abs() / n as f64;
        if x > from && x < to {
            out.plateau[0] = out.plateau[0].max((got.rho / rho_s - 1.0).abs());
            out.plateau[1] = out.plateau[1].max((got.u / u_s - 1.0).abs());
            on_plateau += 1;
        }
    }
    assert!(on_plateau >= n / 20, "{on_plateau} cells on the plateau");
    let level = 0.5 * (rho_s + RIGHT.rho);
    for ii in 0..n - 1 {
        let (a, b) = (profile[ii].rho - level, profile[ii + 1].rho - level);
        if center(ii, n) > to && a > 0.0 && b <= 0.0 {
            out.shock_at = (center(ii, n) + a / (a - b) / n as f64 - front) * n as f64;
            break;
        }
    }
    out
}

#[test]
fn the_exact_star_state_satisfies_the_jump_conditions_and_the_fan_invariant() {
    let (rho_s, u_s) = star(&LEFT, &RIGHT);
    println!("star state rho = {rho_s:.12}, u = {u_s:.12}");
    assert!(rho_s > RIGHT.rho && rho_s < LEFT.rho && u_s > 0.0, "a left rarefaction and a right shock: rho* = {rho_s}, u* = {u_s}");
    // mass and momentum across the shock moving at s: s [rho] = [rho u], s [rho u] = [rho u^2 + c_s^2 rho]
    let s = RIGHT.u + CS * (rho_s / RIGHT.rho).sqrt();
    let mass = s * (rho_s - RIGHT.rho) - (rho_s * u_s - RIGHT.rho * RIGHT.u);
    let momentum = s * (rho_s * u_s - RIGHT.rho * RIGHT.u) - (rho_s * u_s * u_s + CS * CS * rho_s - RIGHT.rho * RIGHT.u * RIGHT.u - CS * CS * RIGHT.rho);
    assert!(mass.abs() < 1.0e-13 && momentum.abs() < 1.0e-13, "jump residuals {mass} and {momentum}");
    // u + c_s ln(rho) across the left fan, and at a ray inside it
    let inside = sample(&LEFT, &RIGHT, 0.5 * (LEFT.u - CS + u_s - CS));
    for k in [State { rho: rho_s, u: u_s }, inside] {
        assert!((k.u + CS * k.rho.ln() - LEFT.u - CS * LEFT.rho.ln()).abs() < 1.0e-13, "the invariant at {k:?}");
    }
    assert!(inside.rho < LEFT.rho && inside.rho > rho_s, "the ray lies inside the fan: {inside:?}");
}

/// the bounds sit above the largest departures measured over the two compressions: the plateau
/// 8.5e-4 off on 200 cells and 2.2e-4 on 400, the shock 0.11 of a cell from its exact position,
/// and the l1 errors of density and velocity falling by 2.03 and 1.84 per halving, the first
/// order of a profile holding a shock and the two corners of a fan
#[test]
fn the_run_holds_the_exact_star_state_and_shock_position_and_converges() {
    for theta in [1.0, 1.5] {
        let (coarse, fine) = (measure(200, theta), measure(400, theta));
        println!("theta = {theta}\n 200: {coarse:?}\n 400: {fine:?}");
        for (m, off) in [(&coarse, 1.5e-3), (&fine, 4.0e-4)] {
            assert!(m.plateau[0] < off && m.plateau[1] < off, "theta = {theta}: the plateau departs from the star state by {:?}", m.plateau);
            assert!(m.shock_at.abs() < 0.5, "theta = {theta}: the shock stands {} cells from its exact position", m.shock_at);
        }
        assert!(fine.l1[0] < 1.8e-3 && fine.l1[1] < 5.0e-3, "theta = {theta}: l1 errors {:?} on 400 cells", fine.l1);
        assert!(coarse.l1[0] / fine.l1[0] > 1.8 && coarse.l1[1] / fine.l1[1] > 1.7, "theta = {theta}: l1 errors {:?} on 200 cells and {:?} on 400", coarse.l1, fine.l1);
    }
}

#[test]
fn the_mirrored_data_gives_the_mirrored_profile() {
    let n = 200;
    let (profile, mirrored) = (evolved(n, 1.5, LEFT, RIGHT), evolved(n, 1.5, RIGHT.mirrored(), LEFT.mirrored()));
    // the mirrored run carries the shock leftward
    let (rho_s, _) = star(&LEFT, &RIGHT);
    let front = X0 - CS * (rho_s / RIGHT.rho).sqrt() * T_END;
    assert!(mirrored[((front - 0.05) * n as f64) as usize].rho < 0.13 && mirrored[((front + 0.05) * n as f64) as usize].rho > 0.3, "the mirrored shock stands near {front}");
    for ii in 0..n {
        let (a, b) = (profile[ii], mirrored[n - 1 - ii]);
        assert!((a.rho - b.rho).abs() < 1.0e-12 && (a.u + b.u).abs() < 1.0e-12, "cell {ii}: {a:?} against the mirrored run's {b:?}");
    }
}
