// =============================================================================
// newtonian_sod_exact.rs
//
// the newtonian ideal gas on a uniform cartesian line against the exact
// solution of the riemann problem (toro, riemann solvers and numerical methods
// for fluid dynamics, 3rd ed., section 4): a left rarefaction, a contact and a
// right shock from the sod initial data, and its mirror image, whose waves run
// the other way.
// - the exact solution solves the pressure function for the star pressure by
//   newton iteration and samples the self-similar profile at x / t
// - each admitted riemann solver (hlle, hllc, hllc+) with plm and ssp-rk2
//   evolves the data to t = 0.2 on 200 and on 400 cells
// - the star plateaus hold the exact pressure, velocity and the two densities
// - the shock and the contact stand at their exact positions
// - the l1 errors of density, velocity and pressure fall under refinement
// - the mirrored data gives the mirrored profile
//
// run: cargo test -p symbi --test newtonian_sod_exact
// =============================================================================

use symbi::prelude::Solver;
use symbi::regimes::substrate_newton::AdiabaticSubstrateKernelSet;
use symbi::sim::evolve::evolve;
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_geometry::Cartesian;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::newtonian::Newtonian;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::state::Prim;
use symbi_xpu::{CpuSpace, HostMemory};

type Sim = SimState<Newtonian, 1, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>;
const GAMMA: f64 = 1.4;
const T_END: f64 = 0.2;
const X0: f64 = 0.5;
const CFL: f64 = 0.4;

/// a uniform state (rho, u, p)
#[derive(Clone, Copy, Debug)]
struct State {
    rho: f64,
    u: f64,
    p: f64,
}

impl State {
    fn sound(&self) -> f64 {
        (GAMMA * self.p / self.rho).sqrt()
    }
    fn mirrored(&self) -> State {
        State { rho: self.rho, u: -self.u, p: self.p }
    }
}

const LEFT: State = State { rho: 1.0, u: 0.0, p: 1.0 };
const RIGHT: State = State { rho: 0.125, u: 0.0, p: 0.1 };

/// the pressure function of one side and its derivative: the velocity change across that
/// side's wave as a function of the star pressure, a shock branch above the side's pressure
/// and a rarefaction branch below it
fn side(p: f64, k: &State) -> (f64, f64) {
    let a = k.sound();
    if p > k.p {
        let ak = 2.0 / ((GAMMA + 1.0) * k.rho);
        let bk = (GAMMA - 1.0) / (GAMMA + 1.0) * k.p;
        let root = (ak / (p + bk)).sqrt();
        ((p - k.p) * root, root * (1.0 - 0.5 * (p - k.p) / (p + bk)))
    } else {
        let power = (GAMMA - 1.0) / (2.0 * GAMMA);
        (2.0 * a / (GAMMA - 1.0) * ((p / k.p).powf(power) - 1.0), (p / k.p).powf(-(GAMMA + 1.0) / (2.0 * GAMMA)) / (k.rho * a))
    }
}

/// the star pressure and velocity between the two nonlinear waves
fn star(l: &State, r: &State) -> (f64, f64) {
    let mut p = 0.5 * (l.p + r.p);
    for _ in 0..60 {
        let (fl, dl) = side(p, l);
        let (fr, dr) = side(p, r);
        let next = (p - (fl + fr + r.u - l.u) / (dl + dr)).max(1.0e-12);
        let moved = (next - p).abs() / (0.5 * (next + p));
        p = next;
        if moved < 1.0e-15 {
            break;
        }
    }
    let (fl, _) = side(p, l);
    let (fr, _) = side(p, r);
    (p, 0.5 * (l.u + r.u) + 0.5 * (fr - fl))
}

/// the exact state on the ray x / t = `xi`
fn sample(l: &State, r: &State, xi: f64) -> State {
    let (ps, us) = star(l, r);
    let g = GAMMA;
    if xi <= us {
        let a = l.sound();
        if ps > l.p {
            let ratio = ps / l.p;
            let speed = l.u - a * ((g + 1.0) / (2.0 * g) * ratio + (g - 1.0) / (2.0 * g)).sqrt();
            if xi <= speed {
                *l
            } else {
                State { rho: l.rho * (ratio + (g - 1.0) / (g + 1.0)) / ((g - 1.0) / (g + 1.0) * ratio + 1.0), u: us, p: ps }
            }
        } else {
            let a_star = a * (ps / l.p).powf((g - 1.0) / (2.0 * g));
            if xi <= l.u - a {
                *l
            } else if xi >= us - a_star {
                State { rho: l.rho * (ps / l.p).powf(1.0 / g), u: us, p: ps }
            } else {
                let c = 2.0 / (g + 1.0) + (g - 1.0) / ((g + 1.0) * a) * (l.u - xi);
                State { rho: l.rho * c.powf(2.0 / (g - 1.0)), u: 2.0 / (g + 1.0) * (a + (g - 1.0) / 2.0 * l.u + xi), p: l.p * c.powf(2.0 * g / (g - 1.0)) }
            }
        }
    } else {
        // the right side is the left side of the mirrored problem
        let m = sample(&r.mirrored(), &l.mirrored(), -xi);
        m.mirrored()
    }
}

/// the three primitive profiles at `T_END` on `n` cells, cell centers at (ii + 1/2) / n
fn evolved(n: usize, solver: Solver, l: State, r: State) -> Vec<State> {
    let dx = 1.0 / n as f64;
    let mut sim = Sim::build(Newtonian, IdealGas { gamma: GAMMA }, Cartesian)
        .cells([n])
        .spacing([dx])
        .boundaries(Boundaries::uniform(BoundaryType::Outflow))
        .cfl(CFL)
        .timestepping(Timestepping::Rk2)
        .allocate()
        .expect("sim construction failed")
        .set_initial(|[x]| {
            let k = if x < X0 { l } else { r };
            Prim::adiabatic(Density(k.rho), Tensor::new([k.u]), Pressure(k.p))
        })
        .build();
    let sub = AdiabaticSubstrateKernelSet::<HostMemory, f64, 1>::new(GAMMA, CFL, &sim.geom.allocated).with_solver(solver).expect("solver/regime mismatch");
    evolve(&mut sim, &sub, T_END).expect("evolve failed");
    assert!((sim.time - T_END).abs() < 1.0e-12, "the run stopped at t = {} of {T_END}", sim.time);
    let pre = sim.fields.prim.pre_field().expect("prim.pre");
    sim.geom
        .interior
        .iter()
        .map(|c| State { rho: *sim.fields.prim.rho.view().at(c), u: *sim.fields.prim.vel[0].view().at(c), p: *pre.view().at(c) })
        .collect()
}

fn center(ii: usize, n: usize) -> f64 {
    (ii as f64 + 0.5) / n as f64
}

/// the l1 errors of (rho, u, p) against the exact profile sampled at the cell centers
fn l1(profile: &[State], l: &State, r: &State) -> [f64; 3] {
    let n = profile.len();
    let mut sum = [0.0; 3];
    for (ii, got) in profile.iter().enumerate() {
        let want = sample(l, r, (center(ii, n) - X0) / T_END);
        sum[0] += (got.rho - want.rho).abs() / n as f64;
        sum[1] += (got.u - want.u).abs() / n as f64;
        sum[2] += (got.p - want.p).abs() / n as f64;
    }
    sum
}

/// the position where `field` crosses `level` between cells, searched over cells whose centers
/// lie in [lo, hi], by linear interpolation
fn crossing(profile: &[State], field: impl Fn(&State) -> f64, level: f64, lo: f64, hi: f64) -> f64 {
    let n = profile.len();
    for ii in 0..n - 1 {
        let (xa, xb) = (center(ii, n), center(ii + 1, n));
        if xa < lo || xb > hi {
            continue;
        }
        let (fa, fb) = (field(&profile[ii]) - level, field(&profile[ii + 1]) - level);
        if fa == 0.0 || fa * fb < 0.0 {
            return xa + (xb - xa) * fa / (fa - fb);
        }
    }
    panic!("the profile never crosses {level} between {lo} and {hi}");
}

struct Measured {
    l1: [f64; 3],
    plateau: [f64; 4],
    shock_at: f64,
    contact_at: f64,
}

/// the errors of one run of the sod data: l1 norms, the largest relative departures of the
/// star pressure, the star velocity and the two star densities over the middle half of each
/// plateau, and the shock and contact positions less the exact ones, in cell widths
fn measure(n: usize, solver: Solver) -> Measured {
    let profile = evolved(n, solver, LEFT, RIGHT);
    let (ps, us) = star(&LEFT, &RIGHT);
    let g = GAMMA;
    let tail = us - LEFT.sound() * (ps / LEFT.p).powf((g - 1.0) / (2.0 * g));
    let shock = RIGHT.u + RIGHT.sound() * ((g + 1.0) / (2.0 * g) * ps / RIGHT.p + (g - 1.0) / (2.0 * g)).sqrt();
    let rho_left = sample(&LEFT, &RIGHT, 0.5 * (tail + us)).rho;
    let rho_right = sample(&LEFT, &RIGHT, 0.5 * (us + shock)).rho;
    // the middle half of each plateau, away from the smeared waves bounding it
    let within = |a: f64, b: f64, x: f64| {
        let (lo, hi) = (X0 + a * T_END, X0 + b * T_END);
        x > lo + 0.25 * (hi - lo) && x < hi - 0.25 * (hi - lo)
    };
    let mut plateau = [0.0f64; 4];
    let mut cells = [0usize; 2];
    for (ii, got) in profile.iter().enumerate() {
        let x = center(ii, n);
        // pressure and velocity are continuous across the contact
        if within(tail, shock, x) {
            plateau[0] = plateau[0].max((got.p - ps).abs() / ps);
            plateau[1] = plateau[1].max((got.u - us).abs() / us);
        }
        if within(tail, us, x) {
            plateau[2] = plateau[2].max((got.rho - rho_left).abs() / rho_left);
            cells[0] += 1;
        }
        if within(us, shock, x) {
            plateau[3] = plateau[3].max((got.rho - rho_right).abs() / rho_right);
            cells[1] += 1;
        }
    }
    assert!(cells[0] >= 8 && cells[1] >= 8, "the star plateaus span {cells:?} cells; the plateau check needs eight in each");
    let dx = 1.0 / n as f64;
    let shock_at = crossing(&profile, |s| s.p, 0.5 * (ps + RIGHT.p), X0 + us * T_END, 1.0);
    let contact_at = crossing(&profile, |s| s.rho, 0.5 * (rho_left + rho_right), X0 + 0.5 * (tail + us) * T_END, X0 + 0.5 * (us + shock) * T_END);
    Measured { l1: l1(&profile, &LEFT, &RIGHT), plateau, shock_at: (shock_at - (X0 + shock * T_END)) / dx, contact_at: (contact_at - (X0 + us * T_END)) / dx }
}

#[test]
fn the_exact_solution_reproduces_the_published_sod_star_state() {
    // the sod data at rest: p* = 0.30313, u* = 0.92745, rho*L = 0.42632, rho*R = 0.26557
    // (toro, table 4.2, test 1)
    let (ps, us) = star(&LEFT, &RIGHT);
    assert!((ps - 0.30313).abs() < 5.0e-6 && (us - 0.92745).abs() < 5.0e-6, "p* = {ps}, u* = {us}");
    let (tail, shock) = (us - 0.9, us + 0.5);
    assert!((sample(&LEFT, &RIGHT, 0.5 * (tail + us)).rho - 0.42632).abs() < 5.0e-6);
    assert!((sample(&LEFT, &RIGHT, 0.5 * (us + shock)).rho - 0.26557).abs() < 5.0e-6);
    // the rankine-hugoniot mass condition across the exact shock
    let s = RIGHT.sound() * ((GAMMA + 1.0) / (2.0 * GAMMA) * ps / RIGHT.p + (GAMMA - 1.0) / (2.0 * GAMMA)).sqrt();
    let behind = sample(&LEFT, &RIGHT, s - 1.0e-9);
    assert!((behind.rho * (behind.u - s) - RIGHT.rho * (RIGHT.u - s)).abs() < 1.0e-9, "mass flux across the exact shock");
}

const SOLVERS: [(Solver, &str); 3] = [(Solver::Hlle, "hlle"), (Solver::Hllc, "hllc"), (Solver::HllcPlus, "hllc+")];

// measured on 200 and 400 cells over the three solvers: star pressure and velocity within
// 3.5e-4 and 1.2e-4 of exact, star densities within 2.6e-3 and 5.1e-4, the shock 0.32 to 0.38
// cell ahead of its exact position and the contact 0.12 to 0.31 cell behind, l1 errors falling
// by 1.73 to 1.77 in density and 1.94 to 1.98 in velocity and pressure per halving. the bounds
// sit at about twice the measured plateau errors. one cell at 400 cells is a 0.7 percent error
// of the shock speed and a 1.3 percent error of the contact speed; a one percent error of the
// adiabatic index moves the star pressure by 3e-3. a captured shock converges at first order in
// l1 (a ratio of 2) and a contact smeared by a second-order scheme near h^(2/3) (a ratio of 1.6)
#[test]
fn each_solver_holds_the_exact_star_states_and_wave_positions_and_converges() {
    for (solver, tag) in SOLVERS {
        let (coarse, fine) = (measure(200, solver), measure(400, solver));
        for (n, m, pressure, density) in [(200, &coarse, 7.0e-4, 5.0e-3), (400, &fine, 2.5e-4, 1.0e-3)] {
            eprintln!(
                "{tag} n={n}: l1 rho {:.3e} u {:.3e} p {:.3e} | plateau p {:.2e} u {:.2e} rhoL {:.2e} rhoR {:.2e} | shock {:+.2} dx contact {:+.2} dx",
                m.l1[0], m.l1[1], m.l1[2], m.plateau[0], m.plateau[1], m.plateau[2], m.plateau[3], m.shock_at, m.contact_at
            );
            assert!(m.plateau[0] < pressure && m.plateau[1] < pressure, "{tag} n={n}: star pressure off by {:.2e}, star velocity by {:.2e}", m.plateau[0], m.plateau[1]);
            assert!(m.plateau[2] < density && m.plateau[3] < density, "{tag} n={n}: star densities off by {:.2e} and {:.2e}", m.plateau[2], m.plateau[3]);
            assert!(m.shock_at.abs() < 1.0, "{tag} n={n}: the shock stands {:+.2} cells from its exact position", m.shock_at);
            assert!(m.contact_at.abs() < 1.0, "{tag} n={n}: the contact stands {:+.2} cells from its exact position", m.contact_at);
        }
        let ratio: [f64; 3] = std::array::from_fn(|k| coarse.l1[k] / fine.l1[k]);
        assert!(ratio[0] > 1.6 && ratio[1] > 1.8 && ratio[2] > 1.8, "{tag}: l1 errors fall by {ratio:?} per halving");
        assert!(fine.l1[0] < 3.0e-3 && fine.l1[1] < 5.0e-3 && fine.l1[2] < 2.0e-3, "{tag}: l1 errors on 400 cells {:?}", fine.l1);
    }
}

// the mirrored data reproduce the mirrored profile to rounding (measured: exactly under hlle,
// 2e-15 under hllc, 3e-12 under hllc+), and its left-running shock stands within a cell of the
// exact position
#[test]
fn the_mirrored_data_gives_the_mirrored_profile() {
    for (solver, tag) in SOLVERS {
        let n = 200;
        let forward = evolved(n, solver, LEFT, RIGHT);
        let backward = evolved(n, solver, RIGHT.mirrored(), LEFT.mirrored());
        let mut worst = [0.0f64; 3];
        for ii in 0..n {
            let (a, b) = (&forward[ii], &backward[n - 1 - ii]);
            worst[0] = worst[0].max((a.rho - b.rho).abs());
            worst[1] = worst[1].max((a.u + b.u).abs());
            worst[2] = worst[2].max((a.p - b.p).abs());
        }
        assert!(worst.iter().all(|&w| w < 1.0e-10), "{tag}: the mirrored run departs from the mirror image by {worst:?}");
        let (ps, us) = star(&LEFT, &RIGHT);
        let shock = RIGHT.sound() * ((GAMMA + 1.0) / (2.0 * GAMMA) * ps / RIGHT.p + (GAMMA - 1.0) / (2.0 * GAMMA)).sqrt();
        let at = crossing(&backward, |s| s.p, 0.5 * (ps + RIGHT.p), 0.0, X0 - us * T_END);
        assert!(us > 0.5 && (at - (X0 - shock * T_END)).abs() < 1.0 / n as f64, "{tag}: the left-running shock stands at {at}, exact {}", X0 - shock * T_END);
    }
}
