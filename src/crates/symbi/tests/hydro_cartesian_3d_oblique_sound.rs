// =============================================================================
// hydro_cartesian_3d_oblique_sound.rs
//
// the newtonian gas on a static periodic cartesian box in three dimensions
// against a small sound wave oblique to all three axes, for the adiabatic gas
// and for the isothermal gas under one sound speed.
// - the box is 1 x 1.2 x 1.5 on n cells along each axis, so the three cell
//   widths differ, and the wave holds one period along each axis: its wave
//   vector 2 pi (1, 1/1.2, 1/1.5) has three distinct components and the unit
//   direction (0.684, 0.570, 0.456)
// - a wave f(n . x - c t) of gas at rest moves the gas along n:
//   drho = rho_0 a f, dv = c a f n, and dp = gamma p_0 a f for the adiabatic
//   gas, at c = sqrt(gamma p_0 / rho_0); the isothermal gas runs at its
//   prescribed sound speed
// - the signed phase speed is read from the density, from the velocity along
//   n and, for the adiabatic gas, from the pressure, at 0.4 of a period
// - the velocity's three components stand in the ratio of n, each read
//   apart, and the velocity across n stays small
// - at one period the amplitude and the l1 error against the exact profile
//   are read, under refinement
// - each wave runs both ways along n, under hlle, hllc and hllc+ for the
//   adiabatic gas and under hlle for the isothermal gas
//
// run: cargo test -p symbi --test hydro_cartesian_3d_oblique_sound
// =============================================================================

use std::f64::consts::PI;

use symbi::prelude::*;
use symbi_hydro::isothermal::IsoNewtonian;
use symbi_hydro::state::PrimG;

const GAMMA: f64 = 5.0 / 3.0;
const RHO: f64 = 1.0;
/// the adiabatic sound speed sqrt(gamma p / rho) is 1.2
const PRE: f64 = 1.44 * RHO / GAMMA;
/// the prescribed isothermal sound speed
const CS_ISOTHERMAL: f64 = 0.8;
/// the step is `CFL` times the shortest sound crossing of a cell over the three axes. the
/// update advances all three axes at once, so it is stable while the sum over the axes of
/// c dt / dx stays below one: 0.75 here, where a step of 0.4 would give 1.0
const CFL: f64 = 0.3;
const THETA: f64 = 1.5;
const EPS: f64 = 1.0e-6;
const BOX: [f64; 3] = [1.0, 1.2, 1.5];

/// the wave vector over 2 pi: one period along each axis of the box
fn wave_vector() -> [f64; 3] {
    BOX.map(|l| 1.0 / l)
}

fn wavenumber() -> f64 {
    wave_vector().iter().map(|k| k * k).sum::<f64>().sqrt()
}

/// the unit direction of the wave
fn direction() -> [f64; 3] {
    wave_vector().map(|k| k / wavenumber())
}

fn phase(x: [f64; 3]) -> f64 {
    2.0 * PI * (0..3).map(|kk| wave_vector()[kk] * x[kk]).sum::<f64>()
}

/// the fields of one cell over the wave's own amplitudes: drho / (rho_0 EPS), the three
/// components of v / (c EPS) and dp / (gamma p_0 EPS), the last absent for the isothermal gas
type Cell = (f64, [f64; 5]);

/// the cells at 0.4 of a period and at one period of the wave running along `sign` n at the
/// sound speed `c`
fn adiabatic(n: usize, solver: Solver, sign: f64, c: f64) -> [Vec<Cell>; 2] {
    type Sim = SimCpu<Newtonian, 3, Cartesian, IdealGas<f64>>;
    let dir = direction();
    let mut sim = Sim::build(Newtonian, IdealGas { gamma: GAMMA }, Cartesian)
        .cells([n, n, n])
        .spacing(BOX.map(|l| l / n as f64))
        .boundaries(Boundaries::uniform(BoundaryType::Periodic))
        .cfl(CFL)
        .timestepping(Timestepping::Rk2)
        .allocate()
        .expect("sim construction failed")
        .set_initial(move |x| {
            let a = EPS * phase(x).sin();
            Prim::adiabatic(Density(RHO * (1.0 + a)), Tensor::new(dir.map(|d| sign * c * a * d)), Pressure(PRE * (1.0 + GAMMA * a)))
        })
        .build();
    let sub = sim.substrate().theta(THETA).with_solver(solver).expect("solver/regime mismatch");
    let period = 1.0 / (wavenumber() * c);
    [0.4 * period, period].map(|t| {
        evolve(&mut sim, &sub, t).expect("evolve failed");
        assert!((sim.time - t).abs() < 1.0e-12, "the run stopped at t = {} of {t}", sim.time);
        sub.c2p(&sim);
        let pre = sim.fields.prim.pre_field().expect("prim.pre");
        sim.geom
            .interior
            .iter()
            .map(|cell| {
                let v: [f64; 3] = std::array::from_fn(|kk| *sim.fields.prim.vel[kk].view().at(cell) / (c * EPS));
                (phase(sim.geom.cell_coord(cell)), [(*sim.fields.prim.rho.view().at(cell) / RHO - 1.0) / EPS, v[0], v[1], v[2], (*pre.view().at(cell) / PRE - 1.0) / (GAMMA * EPS)])
            })
            .collect()
    })
}

/// the isothermal gas under its one flux, hlle
fn isothermal(n: usize, _solver: Solver, sign: f64, c: f64) -> [Vec<Cell>; 2] {
    type Sim = SimCpu<IsoNewtonian, 3, Cartesian, Isothermal<f64>>;
    let dir = direction();
    let mut sim = Sim::build(IsoNewtonian, Isothermal { cs: c }, Cartesian)
        .cells([n, n, n])
        .spacing(BOX.map(|l| l / n as f64))
        .boundaries(Boundaries::uniform(BoundaryType::Periodic))
        .cfl(CFL)
        .timestepping(Timestepping::Rk2)
        .allocate()
        .expect("sim construction failed")
        .set_initial(move |x| {
            let a = EPS * phase(x).sin();
            PrimG::isothermal(Density(RHO * (1.0 + a)), Tensor::new(dir.map(|d| sign * c * a * d)))
        })
        .build();
    let sub = sim.substrate().theta(THETA);
    let period = 1.0 / (wavenumber() * c);
    [0.4 * period, period].map(|t| {
        evolve(&mut sim, &sub, t).expect("evolve failed");
        assert!((sim.time - t).abs() < 1.0e-12, "the run stopped at t = {} of {t}", sim.time);
        sub.c2p(&sim);
        sim.geom
            .interior
            .iter()
            .map(|cell| {
                let v: [f64; 3] = std::array::from_fn(|kk| *sim.fields.prim.vel[kk].view().at(cell) / (c * EPS));
                (phase(sim.geom.cell_coord(cell)), [(*sim.fields.prim.rho.view().at(cell) / RHO - 1.0) / EPS, v[0], v[1], v[2], f64::NAN])
            })
            .collect()
    })
}

#[derive(Debug)]
struct Measured {
    /// the signed phase speed at 0.4 of a period over the sound speed, from the density, from
    /// the velocity along n and from the pressure (absent for the isothermal gas)
    speed: [f64; 3],
    /// each velocity component's amplitude on the wave over its share n_k of the velocity
    /// along n, at 0.4 of a period
    components: [f64; 3],
    /// the amplitude of the velocity across n over the amplitude along it, at 0.4 of a period
    across: f64,
    /// the density amplitude after one period over the seeded one
    amplitude: f64,
    /// the mean l1 error of the density and the three velocity components after one period,
    /// over the wave's amplitude
    l1: f64,
}

/// the sine and cosine coefficients of a field over the cells
fn coefficients(cells: &[Cell], field: impl Fn(&[f64; 5]) -> f64) -> (f64, f64) {
    let scale = 2.0 / cells.len() as f64;
    cells.iter().fold((0.0, 0.0), |(s, c), (ph, w)| (s + scale * field(w) * ph.sin(), c + scale * field(w) * ph.cos()))
}

fn measure(snapshots: &[Vec<Cell>; 2], sign: f64) -> Measured {
    let dir = direction();
    let (early, last) = (&snapshots[0], &snapshots[1]);
    let along = |w: &[f64; 5]| (0..3).map(|kk| w[1 + kk] * dir[kk]).sum::<f64>();
    // a field a sin(phase - advance) has sine and cosine coefficients a cos and -a sin of the
    // advance, which is 0.8 pi times the signed speed over the sound speed
    let turned = |(s, c): (f64, f64), a: f64| (-a * c).atan2(a * s) / (0.8 * PI);
    let density = coefficients(early, |w| w[0]);
    let velocity = coefficients(early, along);
    let pressure = coefficients(early, |w| w[4]);
    let size = velocity.0.hypot(velocity.1);
    // each component projected on the fitted phase of the velocity along n
    let components = std::array::from_fn(|kk| {
        let (s, c) = coefficients(early, |w| w[1 + kk]);
        (s * velocity.0 + c * velocity.1) / (size * size * dir[kk])
    });
    let across = (0..3)
        .map(|kk| {
            let (s, c) = coefficients(early, |w| w[1 + kk] - along(w) * dir[kk]);
            s * s + c * c
        })
        .sum::<f64>()
        .sqrt()
        / size;
    let after = coefficients(last, |w| w[0]);
    let l1 = last.iter().map(|(ph, w)| (w[0] - ph.sin()).abs() + (0..3).map(|kk| (w[1 + kk] - sign * dir[kk] * ph.sin()).abs()).sum::<f64>()).sum::<f64>() / (4.0 * last.len() as f64);
    Measured { speed: [turned(density, 1.0), turned(velocity, sign), turned(pressure, 1.0)], components, across, amplitude: after.0.hypot(after.1), l1 }
}

#[test]
fn the_wave_is_oblique_to_every_axis_on_unequal_cells() {
    let dir = direction();
    println!("direction {dir:?}, wavelength {}", 1.0 / wavenumber());
    assert!(dir[0] > dir[1] + 0.1 && dir[1] > dir[2] + 0.1 && dir[2] > 0.4, "direction {dir:?}");
    assert!(((GAMMA * PRE / RHO).sqrt() - 1.2).abs() < 1.0e-14 && (1.2 - CS_ISOTHERMAL).abs() > 0.3);
    // the sum over the axes of c dt / dx at the step the grid takes
    let narrowest = BOX.iter().fold(f64::MAX, |m, l| m.min(*l));
    let courant: f64 = BOX.iter().map(|l| CFL * narrowest / l).sum();
    assert!(courant < 0.8, "the three axes together advance {courant} of a cell per step");
}

/// the wave both ways under one solver on 16, 32 and 64 cells along each axis
///
/// the bounds sit above the largest departures measured over hlle, hllc and hllc+ for the
/// adiabatic gas and hlle for the isothermal gas: the phase speed 1.6%, 0.42% and 0.10% off
/// from any field; each velocity component 2.9e-3, 4.5e-4 and 6.9e-5 from its share of the
/// velocity along n and the velocity across n 2.7e-3, 3.3e-4 and 4.4e-5 of it, both carried by
/// hllc alone, the other two paths keeping the direction to 1e-9; the amplitude after one
/// period 0.834, 0.980 and 0.9979; the l1 error 0.073, 0.026 and 0.0078, falling by 2.5 and
/// then 3.3 per halving of the cell widths
fn check(name: &str, solver: Solver, c: f64, run: impl Fn(usize, Solver, f64, f64) -> [Vec<Cell>; 2]) {
    let mut forward = [0.0; 2];
    for sign in [1.0, -1.0] {
        let got = [16, 32, 64].map(|n| measure(&run(n, solver, sign, c), sign));
        println!("{name} {solver:?} sign = {sign:+}\n  16: {:?}\n  32: {:?}\n  64: {:?}", got[0], got[1], got[2]);
        // the speeds read: the pressure's is absent for the isothermal gas
        let speeds = |m: &Measured| m.speed.iter().copied().filter(|s| !s.is_nan()).collect::<Vec<_>>();
        let off = |m: &Measured| speeds(m).iter().map(|s| (s * sign - 1.0).abs()).fold(0.0, f64::max);
        for (m, (speed, share, kept)) in got.iter().zip([(2.0e-2, 4.0e-3, 0.82), (5.5e-3, 7.0e-4, 0.975), (1.4e-3, 1.2e-4, 0.997)]) {
            assert!(speeds(m).len() >= 2 && off(m) < speed, "{name} {solver:?} sign = {sign}: speeds {:?} of the sound speed", m.speed);
            assert!(m.components.iter().all(|r| (r - 1.0).abs() < share), "{name} {solver:?} sign = {sign}: velocity components {:?} of their shares", m.components);
            assert!(m.across < share, "{name} {solver:?} sign = {sign}: {} of the velocity lies across the wave vector", m.across);
            assert!(m.amplitude > kept && m.amplitude < 1.0 + 1.0e-6, "{name} {solver:?} sign = {sign}: amplitude {}", m.amplitude);
        }
        assert!(off(&got[0]) / off(&got[1]) > 2.5 && off(&got[1]) / off(&got[2]) > 3.0, "{name} {solver:?} sign = {sign}: speed errors {}, {}, {}", off(&got[0]), off(&got[1]), off(&got[2]));
        assert!(got[2].l1 < 0.009 && got[0].l1 / got[1].l1 > 2.3 && got[1].l1 / got[2].l1 > 3.0, "{name} {solver:?} sign = {sign}: l1 errors {}, {}, {}", got[0].l1, got[1].l1, got[2].l1);
        if sign > 0.0 {
            forward = [got[2].speed[0], got[2].speed[1]];
        } else {
            // the wave running the other way is the mirror image through the origin
            for (a, b) in forward.iter().zip([got[2].speed[0], got[2].speed[1]]) {
                assert!((a + b).abs() < 1.0e-9, "{name} {solver:?}: speeds {a} one way and {b} the other");
            }
        }
    }
}

#[test]
fn hlle_carries_the_adiabatic_wave_along_its_wave_vector() {
    check("adiabatic", Solver::Hlle, (GAMMA * PRE / RHO).sqrt(), adiabatic);
}

#[test]
fn hllc_carries_the_adiabatic_wave_along_its_wave_vector() {
    check("adiabatic", Solver::Hllc, (GAMMA * PRE / RHO).sqrt(), adiabatic);
}

#[test]
fn hllc_plus_carries_the_adiabatic_wave_along_its_wave_vector() {
    check("adiabatic", Solver::HllcPlus, (GAMMA * PRE / RHO).sqrt(), adiabatic);
}

#[test]
fn hlle_carries_the_isothermal_wave_at_its_prescribed_speed() {
    check("isothermal", Solver::Hlle, CS_ISOTHERMAL, isothermal);
}
