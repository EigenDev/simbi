// =============================================================================
// hydro_spherical_3d_translating_sound.rs
//
// the isothermal gas at one sound speed and the adiabatic Newtonian gas on a
// static spherical (r, theta, phi) wedge away from the poles, against a plane
// sound wave on a gas in uniform translation.
// - drho = rho_0 a sin(psi), v = V + s c a n sin(psi), psi = k n . x - k (n . V +
//   s c) t solves the linearized equations about gas moving at the uniform
//   cartesian velocity V; half the difference of the angular frequencies of the
//   two senses s is k c and half their sum is k n . V
// - V = c (0.3, 0.2, 0.25) and n = (0, 0.6, 0.8): the stored orthonormal
//   components of the uniform flow vary with theta and phi, so the flux
//   differences of the translation balance the geometric terms in v_theta^2,
//   v_phi^2, v_r v_theta, v_r v_phi and cot(theta) v_phi^2, v_theta v_phi; the
//   wave carries 0.25 or more of its velocity in each of the radial, polar and
//   azimuthal components in every cell read
// - the grid is 1 < r < 3, 0.45 < theta < 1.75, an arc of 1.8 rad about
//   phi = pi / 4, with open faces; the fields are read in 1.6 < r < 2.4 within
//   0.25 rad of theta = 1.1 and 0.3 rad of pi / 4, 0.6 or more inside the open
//   faces, where signals from them cover (c + |V|) t = 0.36 by the end
// - each wave is half the difference of the runs at +a and -a; half their sum
//   is the translating gas by itself, read against V and rho_0
// - the control seeds the same numbers on a grid moved 0.47 rad toward the
//   equator, where sin(theta) over the cells read is 0.97 to 1 in place of
//   0.75 to 0.98
//
// run: cargo test -p symbi --test hydro_spherical_3d_translating_sound
// =============================================================================

use std::f64::consts::PI;

use symbi::prelude::*;
use symbi_hydro::isothermal::IsoNewtonian;
use symbi_hydro::state::PrimG;

const RHO: f64 = 1.0;
const GAMMA: f64 = 5.0 / 3.0;
/// both gases carry the sound speed one
const CS: f64 = 1.0;
const PRE: f64 = RHO * CS * CS / GAMMA;
/// the translation over the sound speed, cartesian
const FLOW: [f64; 3] = [0.3, 0.2, 0.25];
/// the direction of the wave, cartesian
const DIR: [f64; 3] = [0.0, 0.6, 0.8];
const WAVELENGTH: f64 = 1.0;
const EPS: f64 = 1.0e-3;
const CFL: f64 = 0.25;
const THETA: f64 = 1.5;
const T_END: f64 = 0.25;
const R_LO: f64 = 1.0;
const R_HI: f64 = 3.0;
/// the middle of the polar range, its half width, and the half width of the arc in phi
const POLAR_MID: f64 = 1.1;
const POLAR: f64 = 0.65;
const ARC: f64 = 0.9;
const READ_R: [f64; 2] = [1.6, 2.4];
const READ_POLAR: f64 = 0.25;
const READ_ARC: f64 = 0.3;
/// the polar distance the control moves the grid under the seeded numbers
const CONTROL_SHIFT: f64 = 0.5 * PI - POLAR_MID;

fn wavenumber() -> f64 {
    2.0 * PI / WAVELENGTH
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// the unit vectors along r, theta and phi at (theta, phi), cartesian
fn basis(theta: f64, phi: f64) -> [[f64; 3]; 3] {
    let ((st, ct), (sp, cp)) = (theta.sin_cos(), phi.sin_cos());
    [[st * cp, st * sp, ct], [ct * cp, ct * sp, -st], [-sp, cp, 0.0]]
}

/// the stored (r, theta, phi) components of a cartesian vector at `x`
fn stored(v: [f64; 3], x: [f64; 3]) -> [f64; 3] {
    basis(x[1], x[2]).map(|e| dot(e, v))
}

/// the cartesian components of a stored vector at `x`
fn cartesian(v: [f64; 3], x: [f64; 3]) -> [f64; 3] {
    let e = basis(x[1], x[2]);
    std::array::from_fn(|kk| v[0] * e[0][kk] + v[1] * e[1][kk] + v[2] * e[2][kk])
}

/// the phase of the wave at t = 0
fn phase([r, theta, phi]: [f64; 3]) -> f64 {
    wavenumber() * r * dot(DIR, basis(theta, phi)[0])
}

/// one cell read: its position, its density over rho_0, its cartesian velocity over c, and its
/// pressure over p_0 (absent without an energy)
type Cell = ([f64; 3], f64, [f64; 3], f64);

struct Run {
    cells: Vec<Cell>,
    dt: f64,
}

fn spacing(cells: [usize; 3]) -> [f64; 3] {
    [(R_HI - R_LO) / cells[0] as f64, 2.0 * POLAR / cells[1] as f64, 2.0 * ARC / cells[2] as f64]
}

fn boundaries() -> Boundaries<3> {
    Boundaries::per_axis([[BoundaryType::Outflow; 2]; 3])
}

fn inside([r, theta, phi]: [f64; 3]) -> bool {
    r > READ_R[0] && r < READ_R[1] && (theta - POLAR_MID).abs() < READ_POLAR && (phi - 0.25 * PI).abs() < READ_ARC
}

/// the place the seeded numbers of the cell at `x` belong to on a grid moved by `shift` in theta
fn seeded_at([r, theta, phi]: [f64; 3], shift: f64) -> [f64; 3] {
    [r, theta - shift, phi]
}

/// the isothermal gas under its one flux, the wave of signed amplitude `amplitude` running
/// along `sign` n, on the grid moved by `shift` in theta under the seeded numbers
fn isothermal(cells: [usize; 3], _solver: Solver, sign: f64, amplitude: f64, shift: f64) -> Run {
    type Sim = SimCpu<IsoNewtonian, 3, Spherical, Isothermal<f64>>;
    let mut sim = Sim::build(IsoNewtonian, Isothermal { cs: CS }, Spherical)
        .cells(cells)
        .origin([R_LO, POLAR_MID - POLAR + shift, 0.25 * PI - ARC])
        .spacing(spacing(cells))
        .boundaries(boundaries())
        .cfl(CFL)
        .timestepping(Timestepping::Rk2)
        .allocate()
        .expect("sim construction failed")
        .set_initial(move |x: [f64; 3]| {
            let x = seeded_at(x, shift);
            let a = amplitude * phase(x).sin();
            let v: [f64; 3] = std::array::from_fn(|kk| CS * (FLOW[kk] + sign * a * DIR[kk]));
            PrimG::isothermal(Density(RHO * (1.0 + a)), Tensor::new(stored(v, x)))
        })
        .build();
    let sub = sim.substrate().theta(THETA);
    let mut dt = 0.0;
    symbi::sim::evolve::evolve_with_callback(&mut sim, &sub, T_END, 1, |s| {
        if dt == 0.0 {
            dt = s.dt;
        }
    })
    .expect("evolve failed");
    assert!((sim.time - T_END).abs() < 1.0e-12, "the run stopped at t = {} of {T_END}", sim.time);
    sub.c2p(&sim);
    let read = sim
        .geom
        .interior
        .iter()
        .filter_map(|c| {
            let x = seeded_at(sim.geom.cell_coord(c), shift);
            let v: [f64; 3] = std::array::from_fn(|kk| *sim.fields.prim.vel[kk].view().at(c) / CS);
            inside(x).then(|| (x, *sim.fields.prim.rho.view().at(c) / RHO, cartesian(v, x), f64::NAN))
        })
        .collect();
    Run { cells: read, dt }
}

/// the adiabatic gas under `solver`
fn adiabatic(cells: [usize; 3], solver: Solver, sign: f64, amplitude: f64, shift: f64) -> Run {
    type Sim = SimCpu<Newtonian, 3, Spherical, IdealGas<f64>>;
    let mut sim = Sim::build(Newtonian, IdealGas { gamma: GAMMA }, Spherical)
        .cells(cells)
        .origin([R_LO, POLAR_MID - POLAR + shift, 0.25 * PI - ARC])
        .spacing(spacing(cells))
        .boundaries(boundaries())
        .cfl(CFL)
        .timestepping(Timestepping::Rk2)
        .allocate()
        .expect("sim construction failed")
        .set_initial(move |x: [f64; 3]| {
            let x = seeded_at(x, shift);
            let a = amplitude * phase(x).sin();
            let v: [f64; 3] = std::array::from_fn(|kk| CS * (FLOW[kk] + sign * a * DIR[kk]));
            Prim::adiabatic(Density(RHO * (1.0 + a)), Tensor::new(stored(v, x)), Pressure(PRE * (1.0 + GAMMA * a)))
        })
        .build();
    let sub = sim.substrate().theta(THETA).with_solver(solver).expect("solver/regime mismatch");
    let mut dt = 0.0;
    symbi::sim::evolve::evolve_with_callback(&mut sim, &sub, T_END, 1, |s| {
        if dt == 0.0 {
            dt = s.dt;
        }
    })
    .expect("evolve failed");
    assert!((sim.time - T_END).abs() < 1.0e-12, "the run stopped at t = {} of {T_END}", sim.time);
    sub.c2p(&sim);
    let pre = sim.fields.prim.pre_field().expect("prim.pre");
    let read = sim
        .geom
        .interior
        .iter()
        .filter_map(|c| {
            let x = seeded_at(sim.geom.cell_coord(c), shift);
            let v: [f64; 3] = std::array::from_fn(|kk| *sim.fields.prim.vel[kk].view().at(c) / CS);
            inside(x).then(|| (x, *sim.fields.prim.rho.view().at(c) / RHO, cartesian(v, x), *pre.view().at(c) / PRE))
        })
        .collect();
    Run { cells: read, dt }
}

/// what the two runs at +a and -a of one sense leave
#[derive(Debug, Clone, Copy)]
struct Sense {
    /// the angular frequency over k c, from the density, the velocity along n and the pressure
    frequency: [f64; 3],
    /// the amplitudes of the three over the seeded ones
    amplitude: [f64; 3],
    /// the rms of the wave's velocity across n over the rms along n
    across: f64,
    /// the largest distance of the translating gas by itself from V over |V|, and of its
    /// density from rho_0
    flow: [f64; 2],
}

/// the two parts of the cells read: toward the pole (theta below its middle) and toward the
/// equator
fn measure(plus: &Run, minus: &Run, sign: f64, toward_pole: bool, has_pressure: bool) -> (Sense, usize) {
    let speed = dot(FLOW, FLOW).sqrt();
    let part: Vec<(&Cell, &Cell)> = plus.cells.iter().zip(&minus.cells).filter(|(p, _)| (p.0[1] < POLAR_MID) == toward_pole).collect();
    // the least-squares fit a sin(psi) + b cos(psi) of half the difference of a field
    let fit = |field: &dyn Fn(&Cell) -> f64| {
        let (mut ss, mut sc, mut cc, mut fs, mut fc) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for (p, m) in &part {
            let (s, c) = phase(p.0).sin_cos();
            let f = 0.5 * (field(p) - field(m)) / EPS;
            ss += s * s;
            sc += s * c;
            cc += c * c;
            fs += f * s;
            fc += f * c;
        }
        let det = ss * cc - sc * sc;
        let (a, b) = ((fs * cc - fc * sc) / det, (fc * ss - fs * sc) / det);
        // a sin(psi - advance) has coefficients a cos and -a sin of the advance
        (a.hypot(b), a, b)
    };
    let read = |field: &dyn Fn(&Cell) -> f64, scale: f64| {
        let (amplitude, a, b) = fit(field);
        ((-scale * b).atan2(scale * a) / (wavenumber() * CS * T_END), amplitude)
    };
    let density = read(&|c| c.1, 1.0);
    let along = read(&|c| dot(c.2, DIR), sign);
    let pressure = if has_pressure { read(&|c| c.3 / GAMMA, 1.0) } else { (f64::NAN, f64::NAN) };
    let rms = |f: &dyn Fn(&Cell, &Cell) -> f64| (part.iter().map(|(p, m)| f(p, m).powi(2)).sum::<f64>() / part.len() as f64).sqrt();
    let wave_along = rms(&|p, m| 0.5 * (dot(p.2, DIR) - dot(m.2, DIR)));
    let wave_across = rms(&|p, m| {
        let d: [f64; 3] = std::array::from_fn(|kk| 0.5 * (p.2[kk] - m.2[kk]));
        let along = dot(d, DIR);
        (dot(d, d) - along * along).max(0.0).sqrt()
    });
    let mut flow = [0.0f64; 2];
    for (p, m) in &part {
        let d: [f64; 3] = std::array::from_fn(|kk| 0.5 * (p.2[kk] + m.2[kk]) - FLOW[kk]);
        flow[0] = flow[0].max(dot(d, d).sqrt() / speed);
        flow[1] = flow[1].max((0.5 * (p.1 + m.1) - 1.0).abs());
    }
    (Sense { frequency: [density.0, along.0, pressure.0], amplitude: [density.1, along.1, pressure.1], across: wave_across / wave_along, flow }, part.len())
}

/// the wave's two senses in one part: the sound speed and the translation along n over their
/// exact values less one, from each field, and the worst of the other measures
#[derive(Debug, Clone, Copy)]
struct Measured {
    sound: f64,
    translation: f64,
    amplitude: f64,
    across: f64,
    flow: [f64; 2],
}

fn both_senses(run: &dyn Fn(f64, f64) -> Run, has_pressure: bool) -> ([Measured; 2], f64) {
    let runs: Vec<[Run; 2]> = [1.0, -1.0].iter().map(|&sign| [run(sign, EPS), run(sign, -EPS)]).collect();
    let fields = if has_pressure { 3 } else { 2 };
    let out = [true, false].map(|toward_pole| {
        let (forward, cells) = measure(&runs[0][0], &runs[0][1], 1.0, toward_pole, has_pressure);
        let (backward, _) = measure(&runs[1][0], &runs[1][1], -1.0, toward_pole, has_pressure);
        assert!(cells > 100, "{cells} cells in the part");
        println!("    forward {forward:?}\n    backward {backward:?}");
        let (mut sound, mut translation) = (0.0f64, 0.0f64);
        for ff in 0..fields {
            sound = sound.max((0.5 * (forward.frequency[ff] - backward.frequency[ff]) - 1.0).abs());
            translation = translation.max((0.5 * (forward.frequency[ff] + backward.frequency[ff]) / dot(DIR, FLOW) - 1.0).abs());
        }
        let worst = |f: &dyn Fn(&Sense) -> f64| f(&forward).max(f(&backward));
        Measured {
            sound,
            translation,
            amplitude: (0..fields).map(|ff| forward.amplitude[ff].min(backward.amplitude[ff])).fold(f64::INFINITY, f64::min),
            across: worst(&|s| s.across),
            flow: [worst(&|s| s.flow[0]), worst(&|s| s.flow[1])],
        }
    });
    (out, runs[0][0].dt)
}

/// the step the rule gives the translating gas: `CFL` over the largest of (|v_d| + c) / width_d
/// over the axes and the cells, with the widths dr, r dtheta and r `azimuthal_factor(theta)`
/// dphi. returns the step and the largest azimuthal rate over the largest of the other two
fn expected_step(cells: [usize; 3], azimuthal_factor: fn(f64) -> f64) -> (f64, f64) {
    let dx = spacing(cells);
    let (mut azimuthal, mut other) = (0.0f64, 0.0f64);
    for ii in 0..cells[0] {
        let r = R_LO + (ii as f64 + 0.5) * dx[0];
        for jj in 0..cells[1] {
            let theta = POLAR_MID - POLAR + (jj as f64 + 0.5) * dx[1];
            for kk in 0..cells[2] {
                let v = stored(FLOW, [r, theta, 0.25 * PI - ARC + (kk as f64 + 0.5) * dx[2]]);
                azimuthal = azimuthal.max((v[2].abs() + 1.0) * CS / (r * azimuthal_factor(theta) * dx[2]));
                other = other.max((v[0].abs() + 1.0) * CS / dx[0]).max((v[1].abs() + 1.0) * CS / (r * dx[1]));
            }
        }
    }
    (CFL / azimuthal.max(other), azimuthal / other)
}

#[test]
fn the_cells_read_lie_inside_the_reach_of_the_open_faces_and_the_wave_carries_every_stored_component() {
    let lowest = (POLAR_MID - READ_POLAR).sin();
    let gap = (READ_R[0] - R_LO).min(R_HI - READ_R[1]).min(READ_R[0] * (POLAR - READ_POLAR)).min(READ_R[0] * lowest * (ARC - READ_ARC));
    let reach = (1.0 + dot(FLOW, FLOW).sqrt()) * CS * T_END;
    assert!(reach < 0.6 * gap, "signals reach {reach} of the {gap} to the cells read");
    assert!((dot(DIR, DIR) - 1.0).abs() < 1.0e-14 && dot(DIR, FLOW) > 0.3);
    // the grid stays 0.4 rad or more from either pole, moved or in place
    assert!(POLAR_MID - POLAR > 0.4 && POLAR_MID + POLAR + CONTROL_SHIFT < PI - 0.4);
    // over the cells read: the least share of the wave's velocity in each stored component, and
    // the range of each stored component of the flow
    let mut least = [f64::INFINITY; 3];
    let mut range = [[f64::INFINITY, f64::NEG_INFINITY]; 3];
    for jj in 0..=20 {
        for kk in 0..=20 {
            let x = [2.0, POLAR_MID + READ_POLAR * (jj as f64 / 10.0 - 1.0), 0.25 * PI + READ_ARC * (kk as f64 / 10.0 - 1.0)];
            let (n, v) = (stored(DIR, x), stored(FLOW, x));
            for slot in 0..3 {
                least[slot] = least[slot].min(n[slot].abs());
                range[slot] = [range[slot][0].min(v[slot]), range[slot][1].max(v[slot])];
            }
        }
    }
    println!("least shares {least:?}, flow ranges {range:?}");
    assert!(least.iter().all(|&s| s > 0.25), "the wave's stored components fall to {least:?} of its velocity");
    assert!(range.iter().all(|r| r[1] - r[0] > 0.07), "the stored flow varies by {range:?}");
    // the azimuthal metric factor over the cells read, in place and under the control
    let moved = (POLAR_MID - READ_POLAR + CONTROL_SHIFT).sin();
    assert!(lowest < 0.76 && moved > 0.96, "sin(theta) from {lowest} in place and from {moved} moved");
}

const GRIDS: [[usize; 3]; 3] = [[24, 24, 24], [48, 48, 48], [96, 96, 96]];

/// (sound speed, translation along n, amplitude lost, velocity across n, flow off V, density of
/// the flow off rho_0) allowed on each grid. measured, the larger of the two parts and of the
/// fluxes: the sound speed 1.9e-2, 3.4e-3 and 8.0e-4 off; the translation along n 3.8e-2,
/// 6.1e-3 and 1.5e-3 off; the amplitude 3.6e-2, 5.2e-3 and 9.7e-4 short; under hllc and hllc+
/// the wave's velocity across n 2.2e-2, 3.4e-3 and 6.8e-4 of that along n and the translating
/// gas by itself 3.8e-4, 1.8e-5 and 5.0e-6 of |V| from V; its density 1.8e-4, 1.6e-5 and
/// 4.2e-6 from rho_0
const BOUNDS: [[f64; 6]; 3] = [[2.4e-2, 4.6e-2, 4.5e-2, 2.7e-2, 5.0e-4, 2.4e-4], [4.2e-3, 7.5e-3, 6.5e-3, 4.3e-3, 2.3e-5, 2.0e-5], [1.0e-3, 1.8e-3, 1.25e-3, 8.5e-4, 6.5e-6, 5.5e-6]];

/// the velocity across n and the flow off V allowed under hlle, the adiabatic and the
/// isothermal alike: the wave's velocity across n is 3.8e-2, 2.1e-2 and 9.7e-3 of that along n
/// and the translating gas lies 1.9e-3, 7.7e-4 and 3.0e-4 of |V| from V, both falling by 1.8
/// to 2.6 per halving in either part, where the contact-resolving fluxes fall at second order
const HLLE_ACROSS_AND_FLOW: [[f64; 2]; 3] = [[4.6e-2, 2.4e-3], [2.5e-2, 9.5e-4], [1.2e-2, 3.7e-4]];

type Runner = fn([usize; 3], Solver, f64, f64, f64) -> Run;

fn check(name: &str, solver: Solver, levels: usize, run: Runner, has_pressure: bool) {
    let mut failures = Vec::new();
    let mut worst = Vec::new();
    for (level, cells) in GRIDS.into_iter().take(levels).enumerate() {
        println!("{name} {solver:?} {cells:?}");
        let (parts, dt) = both_senses(&|sign, amplitude| run(cells, solver, sign, amplitude, 0.0), has_pressure);
        let (step, margin) = expected_step(cells, f64::sin);
        // the rule with the azimuthal width r dphi in place of r sin(theta) dphi
        let (flat, _) = expected_step(cells, |_| 1.0);
        println!("  {name} {solver:?} {cells:?} dt {dt:e} against {step:e} ({flat:e} with the width r dphi); the azimuthal rate is {margin} of the next");
        if !(margin > 1.5 && (dt / step - 1.0).abs() < 2.0e-3 && flat / step > 1.5) {
            failures.push(format!("{cells:?}: the step {dt} against {step} from the widths dr, r dtheta, r sin(theta) dphi and {flat} from r dphi"));
        }
        let mut bound = BOUNDS[level];
        if matches!(solver, Solver::Hlle) {
            [bound[3], bound[4]] = HLLE_ACROSS_AND_FLOW[level];
        }
        let mut sound = 0.0f64;
        for (part, got) in ["toward the pole", "toward the equator"].iter().zip(parts) {
            println!("  {name} {solver:?} {cells:?} {part}: {got:?}");
            let within = got.sound < bound[0]
                && got.translation < bound[1]
                && got.amplitude > 1.0 - bound[2]
                && got.amplitude < 1.0 + 1.0e-3
                && got.across < bound[3]
                && got.flow[0] < bound[4]
                && got.flow[1] < bound[5];
            if !within {
                failures.push(format!("{cells:?} {part}: {got:?} against {bound:?}"));
            }
            sound = sound.max(got.sound);
        }
        worst.push(sound);
    }
    println!("{name} {solver:?} sound speed errors {worst:?}");
    assert!(failures.is_empty(), "{name} {solver:?}:\n{}", failures.join("\n"));
    for pair in worst.windows(2) {
        assert!(pair[0] / pair[1] > 2.8, "{name} {solver:?}: sound speed errors {worst:?}");
    }
}

#[test]
fn the_isothermal_wave_runs_at_the_prescribed_sound_speed_on_the_translating_gas() {
    check("isothermal", Solver::Hlle, 3, isothermal, false);
}

#[test]
fn the_adiabatic_wave_runs_at_the_sound_speed_on_the_translating_gas_under_hllc() {
    check("adiabatic", Solver::Hllc, 3, adiabatic, true);
}

#[test]
fn the_adiabatic_wave_runs_at_the_sound_speed_on_the_translating_gas_under_hlle() {
    check("adiabatic", Solver::Hlle, 2, adiabatic, true);
}

#[test]
fn the_adiabatic_wave_runs_at_the_sound_speed_on_the_translating_gas_under_hllc_plus() {
    check("adiabatic", Solver::HllcPlus, 2, adiabatic, true);
}

/// the same numbers on the grid moved toward the equator: the azimuthal widths, the areas and
/// the cot(theta) terms belong to another sin(theta), and the plane wave and the uniform flow
/// of the seeded place are no solution there. measured on 24 and 48 cells per axis: the density
/// of the translating gas by itself leaves rho_0 by 1.31e-2 and 1.34e-2, the same on both grids,
/// where the grid in place leaves 1.8e-4 and 1.6e-5; the translation along n is 4.2e-2 off on
/// 48 cells against 6.1e-3
#[test]
fn the_same_numbers_under_another_azimuthal_metric_factor_leave_the_bounds() {
    for (name, run, has_pressure) in [("isothermal", isothermal as Runner, false), ("adiabatic", adiabatic as Runner, true)] {
        let mut density = Vec::new();
        for (level, cells) in GRIDS.into_iter().take(2).enumerate() {
            let (parts, _) = both_senses(&|sign, amplitude| run(cells, Solver::Hlle, sign, amplitude, CONTROL_SHIFT), has_pressure);
            for got in parts {
                println!("control {name} {cells:?}: {got:?} against {:?}", BOUNDS[level]);
                assert!(got.flow[1] > 20.0 * BOUNDS[level][5], "control {name} {cells:?}: the density of the flow leaves rho_0 by {}", got.flow[1]);
                assert!(level == 0 || got.translation > 5.0 * BOUNDS[level][1], "control {name} {cells:?}: translation along n off by {}", got.translation);
                density.push(got.flow[1]);
            }
        }
        // the error belongs to the metric factor and stays under refinement
        let (least, most) = density.iter().fold((f64::INFINITY, 0.0f64), |(lo, hi), &d| (lo.min(d), hi.max(d)));
        assert!(most / least < 1.1, "control {name}: the density of the flow leaves rho_0 by {density:?}");
    }
}
