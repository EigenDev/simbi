// =============================================================================
// hydro_cylindrical_3d_translating_sound.rs
//
// the isothermal and the adiabatic Newtonian gas on a static cylindrical
// (R, phi, z) grid with three velocity components, against a plane sound wave
// on a gas in uniform translation.
// - drho = rho_0 a sin(psi), v = V + s c a n sin(psi), psi = k n . x - k (n . V +
//   s c) t solves the linearized equations about gas moving at the uniform
//   cartesian velocity V; half the difference of the angular frequencies of the
//   two senses s is k c and half their sum is k n . V
// - V = c (0.3, 0.2, 0.25) and n = (0.8, 0, 0.6): the stored components
//   v_R = v_x cos(phi) + v_y sin(phi), v_phi = -v_x sin(phi) + v_y cos(phi) of
//   the uniform flow vary around the axis, so the flux differences of the
//   translation balance the geometric terms rho v_phi^2 / R and -rho v_R v_phi
//   / R, which left to themselves would turn the velocity by V t / R = 0.07
//   rad over the run; the wave's vector lies 0.39 to 1.19 rad from the radial
//   direction over the cells read and carries all three stored components
// - the grid is 1 < R < 3, an arc of 1.6 rad about phi = pi / 4 with open
//   faces, and one period of the wave along z; the fields are read in
//   1.6 < R < 2.4 within 0.4 rad of pi / 4, 0.6 or more inside the open faces,
//   where signals from them cover (c + |V|) t = 0.36 by the end
// - each wave is half the difference of the runs at +a and -a; half their sum
//   is the translating gas by itself, read against V and rho_0
//
// run: cargo test -p symbi --test hydro_cylindrical_3d_translating_sound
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
const DIR: [f64; 3] = [0.8, 0.0, 0.6];
const WAVELENGTH: f64 = 1.0;
const EPS: f64 = 1.0e-3;
const CFL: f64 = 0.25;
const THETA: f64 = 1.5;
const T_END: f64 = 0.25;
const R_LO: f64 = 1.0;
const R_HI: f64 = 3.0;
const ARC: f64 = 0.8;
const READ_R: [f64; 2] = [1.6, 2.4];
const READ_ARC: f64 = 0.4;

fn wavenumber() -> f64 {
    2.0 * PI / WAVELENGTH
}

/// the period of the wave along z
fn height() -> f64 {
    WAVELENGTH / DIR[2]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// the stored (R, phi, z) components of a cartesian vector at the azimuth `phi`
fn stored(v: [f64; 3], phi: f64) -> [f64; 3] {
    let (s, c) = phi.sin_cos();
    [v[0] * c + v[1] * s, -v[0] * s + v[1] * c, v[2]]
}

/// the cartesian components of a stored vector at the azimuth `phi`
fn cartesian(v: [f64; 3], phi: f64) -> [f64; 3] {
    let (s, c) = phi.sin_cos();
    [v[0] * c - v[1] * s, v[0] * s + v[1] * c, v[2]]
}

/// the phase of the wave at t = 0
fn phase([r, phi, z]: [f64; 3]) -> f64 {
    wavenumber() * (DIR[0] * r * phi.cos() + DIR[1] * r * phi.sin() + DIR[2] * z)
}

/// one cell read: its position, its density over rho_0, its cartesian velocity over c, and its
/// pressure over p_0 (absent without an energy)
type Cell = ([f64; 3], f64, [f64; 3], f64);

struct Run {
    cells: Vec<Cell>,
    dt: f64,
}

fn spacing(cells: [usize; 3]) -> [f64; 3] {
    [(R_HI - R_LO) / cells[0] as f64, 2.0 * ARC / cells[1] as f64, height() / cells[2] as f64]
}

fn boundaries() -> Boundaries<3> {
    Boundaries::per_axis([[BoundaryType::Outflow; 2], [BoundaryType::Outflow; 2], [BoundaryType::Periodic; 2]])
}

fn inside([r, phi, _]: [f64; 3]) -> bool {
    r > READ_R[0] && r < READ_R[1] && (phi - 0.25 * PI).abs() < READ_ARC
}

/// the isothermal gas under its one flux, the wave of signed amplitude `amplitude` running
/// along `sign` n
fn isothermal(cells: [usize; 3], _solver: Solver, sign: f64, amplitude: f64) -> Run {
    type Sim = SimCpu<IsoNewtonian, 3, Cylindrical, Isothermal<f64>>;
    let mut sim = Sim::build(IsoNewtonian, Isothermal { cs: CS }, Cylindrical)
        .cells(cells)
        .origin([R_LO, 0.25 * PI - ARC, 0.0])
        .spacing(spacing(cells))
        .boundaries(boundaries())
        .cfl(CFL)
        .timestepping(Timestepping::Rk2)
        .allocate()
        .expect("sim construction failed")
        .set_initial(move |x: [f64; 3]| {
            let a = amplitude * phase(x).sin();
            let v: [f64; 3] = std::array::from_fn(|kk| CS * (FLOW[kk] + sign * a * DIR[kk]));
            PrimG::isothermal(Density(RHO * (1.0 + a)), Tensor::new(stored(v, x[1])))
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
            let x = sim.geom.cell_coord(c);
            let v: [f64; 3] = std::array::from_fn(|kk| *sim.fields.prim.vel[kk].view().at(c) / CS);
            inside(x).then(|| (x, *sim.fields.prim.rho.view().at(c) / RHO, cartesian(v, x[1]), f64::NAN))
        })
        .collect();
    Run { cells: read, dt }
}

/// the adiabatic gas under `solver`
fn adiabatic(cells: [usize; 3], solver: Solver, sign: f64, amplitude: f64) -> Run {
    type Sim = SimCpu<Newtonian, 3, Cylindrical, IdealGas<f64>>;
    let mut sim = Sim::build(Newtonian, IdealGas { gamma: GAMMA }, Cylindrical)
        .cells(cells)
        .origin([R_LO, 0.25 * PI - ARC, 0.0])
        .spacing(spacing(cells))
        .boundaries(boundaries())
        .cfl(CFL)
        .timestepping(Timestepping::Rk2)
        .allocate()
        .expect("sim construction failed")
        .set_initial(move |x: [f64; 3]| {
            let a = amplitude * phase(x).sin();
            let v: [f64; 3] = std::array::from_fn(|kk| CS * (FLOW[kk] + sign * a * DIR[kk]));
            Prim::adiabatic(Density(RHO * (1.0 + a)), Tensor::new(stored(v, x[1])), Pressure(PRE * (1.0 + GAMMA * a)))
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
            let x = sim.geom.cell_coord(c);
            let v: [f64; 3] = std::array::from_fn(|kk| *sim.fields.prim.vel[kk].view().at(c) / CS);
            inside(x).then(|| (x, *sim.fields.prim.rho.view().at(c) / RHO, cartesian(v, x[1]), *pre.view().at(c) / PRE))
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

/// the two parts of the cells read: where the wave's vector lies nearer the radial direction
/// (phi below pi / 4) and nearer the azimuthal one
fn measure(plus: &Run, minus: &Run, sign: f64, toward_radius: bool, has_pressure: bool) -> (Sense, usize) {
    let speed = dot(FLOW, FLOW).sqrt();
    let part: Vec<(&Cell, &Cell)> = plus.cells.iter().zip(&minus.cells).filter(|(p, _)| (p.0[1] < 0.25 * PI) == toward_radius).collect();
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
    let out = [true, false].map(|toward_radius| {
        let (forward, cells) = measure(&runs[0][0], &runs[0][1], 1.0, toward_radius, has_pressure);
        let (backward, _) = measure(&runs[1][0], &runs[1][1], -1.0, toward_radius, has_pressure);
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
/// over the axes and the cells, with the widths dR, R dphi and dz. the largest is the azimuthal
/// rate at the inner radius
fn expected_step(cells: [usize; 3]) -> (f64, f64) {
    let dx = spacing(cells);
    let r = R_LO + 0.5 * dx[0];
    let (mut azimuthal, mut other) = (0.0f64, 0.0f64);
    for jj in 0..cells[1] {
        let v = stored(FLOW, 0.25 * PI - ARC + (jj as f64 + 0.5) * dx[1]);
        azimuthal = azimuthal.max((v[1].abs() + 1.0) * CS / (r * dx[1]));
        other = other.max((v[0].abs() + 1.0) * CS / dx[0]).max((v[2].abs() + 1.0) * CS / dx[2]);
    }
    (CFL / azimuthal, azimuthal / other)
}

#[test]
fn the_cells_read_lie_inside_the_reach_of_the_open_faces_and_the_flow_turns_around_the_axis() {
    let gap = (READ_R[0] - R_LO).min(R_HI - READ_R[1]).min(READ_R[0] * (ARC - READ_ARC));
    let reach = (1.0 + dot(FLOW, FLOW).sqrt()) * CS * T_END;
    assert!(reach < 0.6 * gap, "signals reach {reach} of the {gap} to the cells read");
    assert!((dot(DIR, DIR) - 1.0).abs() < 1.0e-14 && dot(DIR, FLOW) > 0.35);
    // unbalanced, the geometric terms turn the velocity by |V_xy| t / R
    let turn = FLOW[0].hypot(FLOW[1]) * CS * T_END / READ_R[0];
    assert!(turn > 0.05, "the geometric terms turn the flow by {turn} rad over the run");
    // the stored azimuthal velocity changes sign and the radial one varies by half over the arc
    let (a, b) = (stored(FLOW, 0.25 * PI - READ_ARC), stored(FLOW, 0.25 * PI + READ_ARC));
    assert!(a[1] * b[1] < 0.0 && (a[0] - b[0]).abs() > 0.05, "stored flow {a:?} and {b:?}");
    // the wave's vector against the radial direction over the cells read
    assert!((0.25 * PI - READ_ARC) < 0.4 && (0.25 * PI + READ_ARC) > 1.18);
}

const GRIDS: [[usize; 3]; 3] = [[24, 40, 12], [48, 80, 24], [96, 160, 48]];

/// (sound speed, translation along n, amplitude lost, velocity across n, flow off V, density of
/// the flow off rho_0) allowed on each grid under hllc and hllc+. measured, the larger of the
/// two parts and the two fluxes: the sound speed 1.35e-2, 3.2e-3 and 7.9e-4 off; the
/// translation along n 1.2e-2, 3.1e-3 and 8.5e-4 off; the amplitude 3.9e-2, 4.4e-3 and 4.9e-4
/// short; the wave's velocity across n 1.9e-2, 3.7e-3 and 7.7e-4 of that along n; the
/// translating gas by itself 7.6e-5, 8.6e-6 and 2.8e-6 of |V| from V, where the geometric terms
/// left unbalanced would turn it by 5.6e-2, and 2.8e-5, 4.7e-6 and 1.6e-6 from rho_0
const BOUNDS: [[f64; 6]; 3] = [[1.6e-2, 1.5e-2, 5.5e-2, 2.4e-2, 1.0e-4, 3.5e-5], [3.8e-3, 3.8e-3, 6.5e-3, 4.6e-3, 1.2e-5, 6.0e-6], [1.0e-3, 1.1e-3, 8.0e-4, 1.0e-3, 4.0e-6, 2.2e-6]];

/// the velocity across n and the flow off V allowed under hlle, the adiabatic and the
/// isothermal alike. where the wave's vector lies toward the radius, the part holding the zero
/// of the stored azimuthal velocity of the flow at phi = 0.588, the wave's velocity across n is
/// 2.2e-2, 9.1e-3 and 4.1e-3 of that along n and the translating gas lies 4.4e-4, 1.8e-4 and
/// 6.8e-5 of |V| from V: both fall by 2.2 to 2.6 per halving there, and at second order in the
/// other part and under the contact-resolving fluxes. the amplitude is 4.6e-2, 5.1e-3 and
/// 5.7e-4 short
const HLLE_ACROSS_AND_FLOW: [[f64; 2]; 3] = [[2.8e-2, 5.5e-4], [1.15e-2, 2.3e-4], [5.2e-3, 8.5e-5]];

fn check(name: &str, solver: Solver, levels: usize, run: fn([usize; 3], Solver, f64, f64) -> Run, has_pressure: bool) {
    let mut worst = Vec::new();
    for (level, cells) in GRIDS.into_iter().take(levels).enumerate() {
        println!("{name} {solver:?} {cells:?}");
        let (parts, dt) = both_senses(&|sign, amplitude| run(cells, solver, sign, amplitude), has_pressure);
        let (step, margin) = expected_step(cells);
        println!("  dt {dt:e} against {step:e}; the azimuthal rate is {margin} of the next");
        assert!(margin > 1.5 && (dt / step - 1.0).abs() < 2.0e-3, "{name} {cells:?}: the step {dt} against {step} from the widths dR, R dphi, dz");
        let mut bound = BOUNDS[level];
        if matches!(solver, Solver::Hlle) {
            [bound[3], bound[4]] = HLLE_ACROSS_AND_FLOW[level];
        }
        let mut sound = 0.0f64;
        for (part, got) in ["toward the radius", "toward the azimuth"].iter().zip(parts) {
            println!("  {part}: {got:?}");
            assert!(got.sound < bound[0], "{name} {solver:?} {cells:?} {part}: sound speed off by {}", got.sound);
            assert!(got.translation < bound[1], "{name} {solver:?} {cells:?} {part}: translation along n off by {}", got.translation);
            assert!(got.amplitude > 1.0 - bound[2] && got.amplitude < 1.0 + 1.0e-3, "{name} {solver:?} {cells:?} {part}: amplitude {}", got.amplitude);
            assert!(got.across < bound[3], "{name} {solver:?} {cells:?} {part}: {} of the wave's velocity lies across n", got.across);
            assert!(got.flow[0] < bound[4] && got.flow[1] < bound[5], "{name} {solver:?} {cells:?} {part}: the translating gas moves by {:?}", got.flow);
            sound = sound.max(got.sound);
        }
        worst.push(sound);
    }
    println!("{name} {solver:?} sound speed errors {worst:?}");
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
