// =============================================================================
// imhd_varying_closure_pressure_balance.rs
//
// the newtonian isothermal magnetized gas under a sound speed that varies in
// space, on a uniform periodic cartesian plane with three vector components,
// against a magnetic pressure balance at rest.
// - the state varies along x on the unit period and is uniform along y:
//   B_y = 1 + 0.4 sin(2 pi x), c_s^2 = 1 + 0.3 cos(4 pi x), and the density
//   rho = (P_0 - B_y^2 / 2) / c_s^2 with P_0 = 2, in units where the magnetic
//   pressure is B^2 / 2
// - the gas pressure rho c_s^2 and the magnetic pressure each vary by 0.8 and
//   their sum is P_0, so the gas stays at rest
// - under any single sound speed c the same density and field leave the force
//   -d/dx (rho (c^2 - c_s^2)); the smallest such force over all c is of the
//   size of the magnetic pressure gradient
// - the residual acceleration is the largest |v_x| / t at a matched time over
//   the largest acceleration the magnetic pressure gradient alone would give;
//   it falls at second order under refinement
// - with the closure field replaced by one sound speed, the best one or the
//   mean of the closure, the gas accelerates at the predicted force
// - each case runs under hlle and hlld
//
// run: cargo test -p symbi --test imhd_varying_closure_pressure_balance
// =============================================================================

use std::f64::consts::PI;

use symbi::prelude::Solver;
use symbi::regimes::substrate_isothermal_mhd::IsothermalMhdSubstrateKernelSet;
use symbi::sim::evolve::{KernelSet, evolve};
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_geometry::Cartesian;
use symbi_hydro::energy::IsoModel;
use symbi_hydro::eos::Isothermal;
use symbi_hydro::isothermal_mhd::IsothermalMhd;
use symbi_hydro::mhd_state::MhdPrimG;
use symbi_hydro::quantity::Density;
use symbi_hydro::state::PrimG;
use symbi_xpu::{CpuSpace, HostMemory};

type Sim = SimStateGeneric<IsothermalMhd, 2, 3, Cartesian, Isothermal<f64>, CpuSpace, HostMemory>;

const CFL: f64 = 0.4;
const THETA: f64 = 1.5;
const P0: f64 = 2.0;
const NY: usize = 4;
/// the time of the balance measurement, 0.3 of the fastest signal's crossing of the period
const T_BALANCE: f64 = 0.2;
/// the time of the single-speed measurement, short against every signal's crossing of a
/// feature of the profile
const T_FORCE: f64 = 0.01;

fn b_y(x: f64) -> f64 {
    1.0 + 0.4 * (2.0 * PI * x).sin()
}

fn d_b_y(x: f64) -> f64 {
    0.8 * PI * (2.0 * PI * x).cos()
}

fn cs2(x: f64) -> f64 {
    1.0 + 0.3 * (4.0 * PI * x).cos()
}

fn d_cs2(x: f64) -> f64 {
    -1.2 * PI * (4.0 * PI * x).sin()
}

/// the gas pressure of the balance, P_0 - B_y^2 / 2
fn gas_pressure(x: f64) -> f64 {
    P0 - 0.5 * b_y(x) * b_y(x)
}

fn d_gas_pressure(x: f64) -> f64 {
    -b_y(x) * d_b_y(x)
}

fn rho(x: f64) -> f64 {
    gas_pressure(x) / cs2(x)
}

fn d_rho(x: f64) -> f64 {
    (d_gas_pressure(x) - rho(x) * d_cs2(x)) / cs2(x)
}

/// the acceleration along x of the balanced density and field under one sound speed squared
/// `c2`: -(c2 rho' - p') / rho, the gradient of rho c2 + B_y^2 / 2 with B_y B_y' = -p'
fn single_speed_acceleration(c2: f64, x: f64) -> f64 {
    -(c2 * d_rho(x) - d_gas_pressure(x)) / rho(x)
}

/// the largest acceleration the magnetic pressure gradient alone gives the gas
fn magnetic_acceleration() -> f64 {
    samples().map(|x| (d_gas_pressure(x) / rho(x)).abs()).fold(0.0, f64::max)
}

fn samples() -> impl Iterator<Item = f64> {
    (0..4096).map(|ii| (ii as f64 + 0.5) / 4096.0)
}

/// the single sound speed squared whose force c2 rho' - p' has the least mean square over the
/// period, and the root of that mean square over the root mean square of p'
fn best_single_speed() -> (f64, f64) {
    let mean = |f: &dyn Fn(f64) -> f64| samples().map(f).sum::<f64>() / 4096.0;
    let rr = mean(&|x| d_rho(x) * d_rho(x));
    let rp = mean(&|x| d_rho(x) * d_gas_pressure(x));
    let pp = mean(&|x| d_gas_pressure(x) * d_gas_pressure(x));
    let c2 = rp / rr;
    (c2, ((pp - rp * rp / rr) / pp).sqrt())
}

/// the balanced state on `nx` by `NY` square cells. `closure` gives the sound speed squared
/// the store holds at each x
fn balanced(nx: usize, closure: impl Fn(f64) -> f64) -> Sim {
    let dx = 1.0 / nx as f64;
    let sim: Sim = Sim::build(IsothermalMhd, Isothermal { cs: 1.0 }, Cartesian)
        .cells([nx, NY])
        .spacing([dx, dx])
        .boundaries(Boundaries::uniform(BoundaryType::Periodic))
        .cfl(CFL)
        .timestepping(Timestepping::Rk2)
        .allocate()
        .expect("sim construction failed")
        .set_initial(|[x, _]| MhdPrimG::<f64, 3, IsoModel>::new(PrimG::isothermal(Density(rho(x)), Tensor::new([0.0; 3])), Tensor::new([0.0, b_y(x), 0.0])))
        .seed_faces(|axis, [x, _]| match axis {
            0 => 0.0,
            _ => b_y(x),
        })
        .build();
    let field = sim.fields.cs2.as_ref().expect("an isothermal closure field");
    for c in sim.geom.interior.iter() {
        field.set(c, closure(sim.geom.cell_coord(c)[0]));
    }
    sim.extend_isothermal_cs2_into_ghosts(&sim.geom.interior);
    sim
}

#[derive(Debug)]
struct State {
    /// x, v_x, the largest of |v_y| and |v_z|, and rho of each interior cell
    cells: Vec<[f64; 4]>,
    /// the largest in-plane face divergence times the cell width
    divergence: f64,
}

fn run(nx: usize, solver: Solver, closure: impl Fn(f64) -> f64, until: f64) -> State {
    let mut sim = balanced(nx, closure);
    let sub = IsothermalMhdSubstrateKernelSet::<HostMemory, f64, 2>::new(1.0, CFL, THETA, &sim.geom.allocated).with_solver(solver).expect("solver/regime mismatch");
    evolve(&mut sim, &sub, until).expect("evolve failed");
    assert!((sim.time - until).abs() < 1.0e-12, "the run stopped at t = {} of {until}", sim.time);
    sub.c2p(&sim);
    let vel = |kk: usize, c| *sim.fields.prim.vel[kk].view().at(c);
    let cells = sim.geom.interior.iter().map(|c| [sim.geom.cell_coord(c)[0], vel(0, c), vel(1, c).abs().max(vel(2, c).abs()), *sim.fields.prim.rho.view().at(c)]).collect();
    let mhd = sim.fields.mhd.as_ref().expect("magnetized fields");
    let mut divergence = 0.0_f64;
    for c in sim.geom.interior.iter() {
        let dbx = *mhd.bface[0].view().at([c[0] + 1, c[1]]) - *mhd.bface[0].view().at(c);
        let dby = *mhd.bface[1].view().at([c[0], c[1] + 1]) - *mhd.bface[1].view().at(c);
        divergence = divergence.max((dbx + dby).abs());
    }
    State { cells, divergence }
}

/// the largest |v_x| / `until` over the magnetic acceleration, and the largest relative
/// departure of the density from the balance
fn residual(state: &State, until: f64) -> (f64, f64) {
    let v = state.cells.iter().map(|c| c[1].abs()).fold(0.0, f64::max);
    let drho = state.cells.iter().map(|c| (c[3] / rho(c[0]) - 1.0).abs()).fold(0.0, f64::max);
    (v / (until * magnetic_acceleration()), drho)
}

#[test]
fn every_single_sound_speed_leaves_a_force_of_the_size_of_the_magnetic_one() {
    let (c2, left) = best_single_speed();
    println!("best single c^2 = {c2}, force left = {left} of the gas pressure gradient");
    assert!(left > 0.7, "the best single sound speed squared {c2} leaves {left} of the force");
    // the gas and magnetic pressures each vary and both stay positive
    let (lo, hi) = samples().map(gas_pressure).fold((f64::MAX, f64::MIN), |(lo, hi), p| (lo.min(p), hi.max(p)));
    assert!(lo > 1.0 && hi - lo > 0.75, "gas pressure between {lo} and {hi}");
    assert!(samples().all(|x| cs2(x) >= 0.7 && rho(x) > 0.7));
    // the closure itself varies by 60% of its mean
    let spread = samples().map(cs2).fold((f64::MAX, f64::MIN), |(lo, hi), c| (lo.min(c), hi.max(c)));
    assert!(spread.1 - spread.0 > 0.59);
}

/// the bounds sit above the largest values measured over the two solvers. the balance at
/// `T_BALANCE` on 32, 64 and 128 cells: residual acceleration 3.5e-2, 6.8e-3 and 1.7e-3 of the
/// magnetic one, falling by 3.8 to 5.1 per halving of the cell width, and density departure
/// 2.6e-2, 7.1e-3 and 2.1e-3, falling by 3.5 to 4.0. at `T_FORCE` on 128 cells, two to five
/// steps in: the balanced gas accelerates at 2.9e-2 of the magnetic acceleration at the common
/// minimum of B_y and c_s^2, where the slope limiter flattens the profile. the gas under the
/// best single sound speed accelerates at 1.01 times the magnetic acceleration and under the
/// mean of the closure at 1.64 times, each within 1.6% and 2.6% of the peak of its predicted
/// force at every cell; the pressure the moving gas builds by `T_FORCE` adds to the departure
/// of the faster case
fn check(solver: Solver) {
    let scale = magnetic_acceleration();

    // the balance under the varying closure at a matched time on three grids
    let got = [32, 64, 128].map(|nx| {
        let state = run(nx, solver, cs2, T_BALANCE);
        let (acc, drho) = residual(&state, T_BALANCE);
        let transverse = state.cells.iter().map(|c| c[2]).fold(0.0, f64::max);
        println!("{solver:?} balance nx = {nx}: residual acceleration {acc:.3e}, density departure {drho:.3e}");
        assert!(transverse < 1.0e-13 && state.divergence < 1.0e-13, "{solver:?} nx = {nx}: transverse velocity {transverse}, face divergence {}", state.divergence);
        (acc, drho)
    });
    let [coarse, mid, fine] = got;
    assert!(fine.0 < 2.5e-3 && fine.1 < 3.0e-3, "{solver:?}: residual acceleration {} and density departure {} on 128 cells", fine.0, fine.1);
    assert!(coarse.0 / mid.0 > 3.3 && mid.0 / fine.0 > 3.3, "{solver:?}: residual accelerations {got:?}");
    assert!(coarse.1 / mid.1 > 3.0 && mid.1 / fine.1 > 3.0, "{solver:?}: density departures {got:?}");

    // the same density and field under a single sound speed: the best one, and the mean of the
    // varying closure
    let (balanced_early, _) = residual(&run(128, solver, cs2, T_FORCE), T_FORCE);
    println!("{solver:?} balance at the short time: residual acceleration {balanced_early:.3e}");
    assert!(balanced_early < 4.0e-2, "{solver:?}: the balanced gas accelerates at {balanced_early} of the magnetic acceleration by t = {T_FORCE}");
    for c2 in [best_single_speed().0, 1.0] {
        let state = run(128, solver, |_| c2, T_FORCE);
        let predicted = samples().map(|x| single_speed_acceleration(c2, x).abs()).fold(0.0, f64::max);
        let off = state.cells.iter().map(|c| (c[1] / T_FORCE - single_speed_acceleration(c2, c[0])).abs()).fold(0.0, f64::max) / predicted;
        let size = state.cells.iter().map(|c| c[1].abs() / T_FORCE).fold(0.0, f64::max) / scale;
        println!("{solver:?} single c^2 = {c2:.4}: acceleration {size:.4} of the magnetic one, {off:.3e} of the predicted peak off the predicted force");
        assert!(size > 0.9, "{solver:?} c^2 = {c2}: the gas accelerates at {size} of the magnetic acceleration");
        assert!(off < 4.0e-2, "{solver:?} c^2 = {c2}: acceleration {off} of the predicted peak off the predicted force");
    }
}

#[test]
fn hlle_holds_the_balance_at_second_order_and_feels_a_single_sound_speed() {
    check(Solver::Hlle);
}

#[test]
fn hlld_holds_the_balance_at_second_order_and_feels_a_single_sound_speed() {
    check(Solver::Hlld);
}
