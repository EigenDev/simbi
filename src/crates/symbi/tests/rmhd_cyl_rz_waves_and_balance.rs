// =============================================================================
// rmhd_cyl_rz_waves_and_balance.rs
//
// the special-relativistic ideal magnetized gas on the axisymmetric
// cylindrical (r, z) plane with three vector components against two sets of
// closed-form solutions. units c = 1 and magnetic pressure B^2 / 2; the
// enthalpy density of gas at rest is w = rho + gamma p / (gamma - 1).
//
// axial waves on a uniform axial field B_z, periodic along z with unit
// wavelength, on the annulus 1 <= r <= 4. each is an exact solution of the
// linearized equations at every radius, so its phase speed along z is the
// same on every radial row:
// - the alfven wave polarized along phi, dB_phi = sin(k z), uniform in r
// - the alfven wave polarized along r, dB_r = sin(k z) / r, whose radial
//   field keeps r B_r uniform and so stays divergence-free
// - the sound wave along the field, uniform in r
// the alfven waves run at B_z / sqrt(w + B_z^2), the field adding B_z^2 to
// the inertia of the gas, and the sound wave at sqrt(gamma p / w). the state
// rho = 1, p = 0.5, gamma = 5/3, B_z = 1.2 gives 0.6247 and 0.6086, where the
// newtonian speeds B_z / sqrt(rho) and sqrt(gamma p / rho) are 1.2 and 0.913
// and the alfven speed without the field in the inertia, B_z / sqrt(w), is
// 0.8. the signed phase speed is read row by row from the velocity and from
// the magnetic field at 0.4 of a period, for both senses along the axis, and
// the l1 error against the exact profile falls under refinement at that time.
// these waves leave the geometric source of the radial momentum unchanged to
// first order: they carry no B_phi^2, no pressure and no dB_z. they run
// under hlle, hllc and hlld. the hllc runs tally, by a host replay of the
// face states at every eighth step, the faces that keep the three-wave flux
// and the faces whose intermediate state is superluminal and take the
// two-wave flux.
//
// radial magnetic forces on the annulus 1 <= r <= 2, uniform along z, which
// act through that geometric source:
// - a uniform azimuthal field B_phi = B_0 feels the hoop stress alone and
//   accelerates inward at B_0^2 / ((w + B_0^2) r); with rho = p = B_0 = 1 the
//   inertia is 4.5 where the newtonian one is 1 and the enthalpy alone 3.5
// - the current-free azimuthal field B_phi = B_0 / r balances its hoop stress
//   against its magnetic pressure gradient and stays at rest
// - the uniform-current field B_phi = B_0 r is held at rest by the gas
//   pressure p = p_0 - B_0^2 r^2
// - the current-free radial field B_r = B_0 / r stays at rest
// the forces run under hlle, hllc and hlld.
//
// run: cargo test -p symbi --test rmhd_cyl_rz_waves_and_balance
// =============================================================================

use std::f64::consts::PI;

use symbi::prelude::Solver;
use symbi::regimes::substrate_rmhd::RmhdSubstrateKernelSet;
use symbi::sim::evolve::{KernelSet, evolve, evolve_with_callback};
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_geometry::Cylindrical;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::mhd_state::MhdPrim;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::rmhd::Rmhd;
use symbi_hydro::state::Prim;
use symbi_xpu::{CpuSpace, HostMemory};

#[path = "support/rmhd_face_replay.rs"]
mod rmhd_face_replay;
use rmhd_face_replay::Tally;

type Sim = SimStateGeneric<Rmhd, 2, 3, Cylindrical, IdealGas<f64>, CpuSpace, HostMemory, f64>;

const GAMMA: f64 = 5.0 / 3.0;
const CFL: f64 = 0.4;
const THETA: f64 = 1.5;
/// the fields of a cell: rho, v_r, v_phi, v_z, p, B_r, B_phi, B_z
const FIELDS: usize = 8;
type Row = [f64; FIELDS];

/// a state of the (r, z) plane from a closure over the cell or face position; the r faces
/// take B_r and the z faces B_z
fn seeded(cells: [usize; 2], lo: [f64; 2], hi: [f64; 2], at: impl Fn([f64; 2]) -> Row + Copy) -> Sim {
    let sim = Sim::build(Rmhd, IdealGas { gamma: GAMMA }, Cylindrical)
        .cells(cells)
        .bounds(lo, hi)
        .boundaries(Boundaries::uniform(BoundaryType::Outflow).axis(1, BoundaryType::Periodic, BoundaryType::Periodic))
        .cfl(CFL)
        .timestepping(Timestepping::Rk2)
        .allocate()
        .expect("sim construction failed")
        .set_initial(move |x| {
            let w = at(x);
            MhdPrim::new(Prim::adiabatic(Density(w[0]), Tensor::new([w[1], w[2], w[3]]), Pressure(w[4])), Tensor::new([w[5], w[6], w[7]]))
        })
        .seed_faces(move |axis, x| if axis == 0 { at(x)[5] } else { at(x)[7] })
        .build();
    assert_eq!(sim.geom.axes, [0, 2], "the (r, z) chart carries components 0 and 2");
    sim
}

fn kernels(sim: &Sim, solver: Solver) -> RmhdSubstrateKernelSet<HostMemory, f64, 2> {
    RmhdSubstrateKernelSet::<HostMemory, f64, 2>::new(GAMMA, CFL, THETA, &sim.geom.allocated).with_solver(solver).expect("solver/regime mismatch")
}

/// the index, position and fields of every interior cell
fn cells(sim: &Sim) -> Vec<([isize; 2], [f64; 2], Row)> {
    let pre = sim.fields.prim.pre_field().expect("prim.pre");
    let mhd = sim.fields.mhd.as_ref().expect("magnetized fields");
    sim.geom
        .interior
        .iter()
        .map(|c| {
            let v: [f64; 3] = std::array::from_fn(|kk| *sim.fields.prim.vel[kk].view().at(c));
            let b: [f64; 3] = std::array::from_fn(|kk| *mhd.bcell[kk].view().at(c));
            (c, sim.geom.cell_coord(c), [*sim.fields.prim.rho.view().at(c), v[0], v[1], v[2], *pre.view().at(c), b[0], b[1], b[2]])
        })
        .collect()
}

/// the largest cylindrical face divergence (1 / r) d_r (r B_r) + d_z B_z times the cell width
fn divergence(sim: &Sim, dr: f64, dz: f64) -> f64 {
    let mhd = sim.fields.mhd.as_ref().expect("magnetized fields");
    let mut worst = 0.0_f64;
    for c in sim.geom.interior.iter() {
        let [r, _] = sim.geom.cell_coord(c);
        let (r_lo, r_hi) = (r - 0.5 * dr, r + 0.5 * dr);
        let radial = (r_hi * *mhd.bface[0].view().at([c[0] + 1, c[1]]) - r_lo * *mhd.bface[0].view().at(c)) / (r * dr);
        let axial = (*mhd.bface[1].view().at([c[0], c[1] + 1]) - *mhd.bface[1].view().at(c)) / dz;
        worst = worst.max((radial + axial).abs() * dr);
    }
    worst
}

// ---------------------------------------------------------------------------------------------
// axial waves
// ---------------------------------------------------------------------------------------------

const EPS: f64 = 1.0e-6;
const RHO: f64 = 1.0;
const PRE: f64 = 0.5;
const BZ: f64 = 1.2;
/// the annulus of the wave runs and its radial cells per wavelength of cells along z
const R_IN: f64 = 1.0;
const R_OUT: f64 = 4.0;
const ROWS_PER_WAVE: usize = 3;

/// the enthalpy density of the gas at rest, rho + gamma p / (gamma - 1)
fn enthalpy(rho: f64, p: f64) -> f64 {
    rho + GAMMA * p / (GAMMA - 1.0)
}
const VELOCITY: [usize; 3] = [1, 2, 3];
const MAGNETIC: [usize; 3] = [5, 6, 7];

#[derive(Clone, Copy, Debug, PartialEq)]
enum Wave {
    AlfvenPhi,
    AlfvenR,
    Sound,
}

impl Wave {
    /// the phase speed along the field, positive: B_z / sqrt(w + B_z^2) for the alfven waves,
    /// the field adding B^2 to the inertia of the gas, and sqrt(gamma p / w) for the sound wave
    fn speed(self) -> f64 {
        let w = enthalpy(RHO, PRE);
        match self {
            Wave::Sound => (GAMMA * PRE / w).sqrt(),
            _ => BZ / (w + BZ * BZ).sqrt(),
        }
    }

    /// the speed the newtonian equations give the same state: B_z / sqrt(rho) and
    /// sqrt(gamma p / rho)
    fn newtonian_speed(self) -> f64 {
        match self {
            Wave::Sound => (GAMMA * PRE / RHO).sqrt(),
            _ => BZ / RHO.sqrt(),
        }
    }

    /// the polarization of the wave with signed phase speed `c`. induction gives a transverse
    /// field perturbation dB the velocity dv = -c dB / B_z, which the momentum equation
    /// (w + B_z^2) d_t dv = B_z d_z dB holds at c^2 = B_z^2 / (w + B_z^2). a sound wave of
    /// density perturbation rho moves the gas along the field at c with pressure
    /// perturbation gamma p
    fn polarization(self, c: f64) -> Row {
        let v = -c / BZ;
        match self {
            Wave::AlfvenPhi => [0.0, 0.0, v, 0.0, 0.0, 0.0, 1.0, 0.0],
            Wave::AlfvenR => [0.0, v, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            Wave::Sound => [RHO, 0.0, 0.0, c, GAMMA * PRE, 0.0, 0.0, 0.0],
        }
    }

    /// the radial profile of the perturbation
    fn profile(self, r: f64) -> f64 {
        if self == Wave::AlfvenR { 1.0 / r } else { 1.0 }
    }

    /// the radial rows read: every row of a wave uniform in r, whose outflow radial ghosts
    /// continue it, and for the 1 / r wave the rows the radial boundaries leave untouched over
    /// the run
    fn window(self) -> (f64, f64) {
        if self == Wave::AlfvenR { (1.75, 3.25) } else { (R_IN, R_OUT) }
    }

    fn reads_field(self) -> bool {
        self != Wave::Sound
    }
}

const BACKGROUND: Row = [RHO, 0.0, 0.0, 0.0, PRE, 0.0, 0.0, BZ];

#[derive(Debug)]
struct Waved {
    /// the largest departure over the rows of the phase speed over the exact one from one, read
    /// from the velocity and from the magnetic field
    speed_off: [f64; 2],
    /// the phase speeds of the innermost and outermost rows read, from the velocity
    ends: [f64; 2],
    /// the smallest and largest amplitude over the rows, over the seeded amplitude
    amplitude: [f64; 2],
    /// the l1 error of the eight fields over the rows read, in units of `EPS`
    l1: f64,
    divergence: f64,
    /// under hllc, the flux taken at the radial and at the axial faces
    tally: Option<[Tally; 2]>,
}

/// one wave with signed phase speed `c` on 3 n by n square cells under `solver`, read at 0.4
/// of a period
fn wave(mode: Wave, c: f64, n: usize, solver: Solver) -> Waved {
    let pol = mode.polarization(c);
    let at = move |[r, z]: [f64; 2]| -> Row { std::array::from_fn(|ff| BACKGROUND[ff] + EPS * pol[ff] * mode.profile(r) * (2.0 * PI * z).sin()) };
    let mut sim = seeded([ROWS_PER_WAVE * n, n], [R_IN, 0.0], [R_OUT, 1.0], at);
    let sub = kernels(&sim, solver);
    let t = 0.4 / c.abs();
    let (lo, hi) = mode.window();
    // the fast speed across the field carries the radial boundaries' influence
    let across = ((GAMMA * PRE + BZ * BZ) / (enthalpy(RHO, PRE) + BZ * BZ)).sqrt();
    assert!(mode != Wave::AlfvenR || (lo - R_IN > across * t + 0.2 && R_OUT - hi > across * t + 0.2), "the radial boundaries reach the rows read: {} in {t}", across * t);

    let tally = if solver == Solver::Hllc {
        let mut tally = [Tally::default(); 2];
        evolve_with_callback(&mut sim, &sub, t, 8, |sim| {
            sub.c2p(sim);
            rmhd_face_replay::count(sim, GAMMA, THETA, [false, true], &mut tally);
        })
        .expect("evolve failed");
        Some(tally)
    } else {
        evolve(&mut sim, &sub, t).expect("evolve failed");
        None
    };
    assert!((sim.time - t).abs() < 1.0e-12, "the run stopped at t = {} of {t}", sim.time);
    sub.c2p(&sim);

    // the sine and cosine coefficients along z of each field on each radial row, in units of
    // the seeded amplitude at that radius
    let nr = ROWS_PER_WAVE * n;
    let mut coefficient = vec![([0.0; FIELDS], [0.0; FIELDS]); nr];
    let mut radius = vec![0.0; nr];
    let (mut l1, mut counted) = (0.0, 0usize);
    for (c_at, [r, z], w) in cells(&sim) {
        let row = c_at[0] as usize;
        radius[row] = r;
        let scale = EPS * mode.profile(r);
        for ff in 0..FIELDS {
            let d = (w[ff] - BACKGROUND[ff]) / scale;
            coefficient[row].0[ff] += 2.0 / n as f64 * d * (2.0 * PI * z).sin();
            coefficient[row].1[ff] += 2.0 / n as f64 * d * (2.0 * PI * z).cos();
            if r > lo && r < hi {
                l1 += (d - pol[ff] * (2.0 * PI * (z - c * t)).sin()).abs();
            }
        }
        counted += usize::from(r > lo && r < hi);
    }
    let mut out = Waved { speed_off: [0.0; 2], ends: [0.0; 2], amplitude: [f64::MAX, 0.0], l1: l1 / counted as f64, divergence: divergence(&sim, 1.0 / n as f64, 1.0 / n as f64) / BZ, tally };
    let read: Vec<usize> = (0..nr).filter(|&row| radius[row] > lo && radius[row] < hi).collect();
    assert!(read.len() >= n / 2, "{} rows read", read.len());
    for (nth, &row) in read.iter().enumerate() {
        let (s, cc) = &coefficient[row];
        let on = |which: &[usize]| -> (f64, f64) { (which.iter().map(|&ff| pol[ff] * s[ff]).sum(), which.iter().map(|&ff| pol[ff] * cc[ff]).sum()) };
        let speed = |which: &[usize]| {
            let (on_sin, on_cos) = on(which);
            (-on_cos).atan2(on_sin) / (2.0 * PI * t)
        };
        let from_velocity = speed(&VELOCITY);
        out.speed_off[0] = out.speed_off[0].max((from_velocity / c - 1.0).abs());
        if mode.reads_field() {
            out.speed_off[1] = out.speed_off[1].max((speed(&MAGNETIC) / c - 1.0).abs());
        }
        if nth == 0 {
            out.ends[0] = from_velocity;
        }
        out.ends[1] = from_velocity;
        let all: Vec<usize> = (0..FIELDS).collect();
        let (on_sin, on_cos) = on(&all);
        let amplitude = on_sin.hypot(on_cos) / pol.iter().map(|x| x * x).sum::<f64>();
        out.amplitude = [out.amplitude[0].min(amplitude), out.amplitude[1].max(amplitude)];
    }
    out
}

const WAVES: [Wave; 3] = [Wave::AlfvenPhi, Wave::AlfvenR, Wave::Sound];

// ---------------------------------------------------------------------------------------------
// radial magnetic forces
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
enum Field {
    UniformAzimuthal,
    CurrentFreeAzimuthal,
    UniformCurrent,
    CurrentFreeRadial,
}

const B0: f64 = 1.0;
const P0: f64 = 6.0;

impl Field {
    fn at(self, r: f64) -> Row {
        match self {
            Field::UniformAzimuthal => [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, B0, 0.0],
            Field::CurrentFreeAzimuthal => [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, B0 / r, 0.0],
            Field::UniformCurrent => [1.0, 0.0, 0.0, 0.0, P0 - B0 * B0 * r * r, 0.0, B0 * r, 0.0],
            Field::CurrentFreeRadial => [1.0, 0.0, 0.0, 0.0, 1.0, B0 / r, 0.0, 0.0],
        }
    }

    /// the inertia of gas at rest moving off along r: the momentum density is
    /// (w + B^2) v - (v . B) B, so a field across the motion adds B^2 to the enthalpy
    /// density w and a field along it adds nothing
    fn inertia(self, r: f64) -> f64 {
        let w = self.at(r);
        enthalpy(w[0], w[4]) + w[6] * w[6]
    }

    /// the radial acceleration of the gas at rest: -[d_r (p + B_phi^2 / 2) + B_phi^2 / r]
    /// over the inertia for an azimuthal field, zero for the curl-free radial field
    fn acceleration(self, r: f64) -> f64 {
        match self {
            Field::UniformAzimuthal => -B0 * B0 / (r * self.inertia(r)),
            _ => 0.0,
        }
    }

    /// the acceleration the newtonian equations give the same state, -B_0^2 / (rho r)
    fn newtonian_acceleration(self, r: f64) -> f64 {
        match self {
            Field::UniformAzimuthal => -B0 * B0 / (r * self.at(r)[0]),
            _ => 0.0,
        }
    }

    /// the size of each force the balance holds against the other, over the inertia
    fn force_scale(self, r: f64) -> f64 {
        let force = match self {
            Field::UniformCurrent => 2.0 * B0 * B0 * r,
            Field::UniformAzimuthal => B0 * B0 / r,
            Field::CurrentFreeAzimuthal | Field::CurrentFreeRadial => B0 * B0 / (r * r * r),
        };
        force / self.inertia(r)
    }
}

/// the radial velocity over `t` on `nr` radial cells, at radii the boundaries leave untouched:
/// the largest departure from `acceleration * t` over the force scale times `t`, and the
/// largest speed along phi and z over the same scale
fn pushed(field: Field, nr: usize, t: f64, solver: Solver) -> [f64; 2] {
    let mut sim = seeded([nr, 8], [1.0, 0.0], [2.0, 8.0 / nr as f64], move |[r, _]| field.at(r));
    let sub = kernels(&sim, solver);
    sub.c2p(&sim);
    // light bounds the boundaries' reach
    let fastest = 1.0;
    assert!(0.3 > fastest * t + 0.1, "the radial boundaries reach the cells read: {} in {t}", fastest * t);
    evolve(&mut sim, &sub, t).expect("evolve failed");
    assert!((sim.time - t).abs() < 1.0e-12, "the run stopped at t = {} of {t}", sim.time);
    sub.c2p(&sim);
    let mut worst = [0.0_f64; 2];
    let mut counted = 0;
    for (_, [r, _], w) in cells(&sim) {
        if r > 1.3 && r < 1.7 {
            let scale = field.force_scale(r) * t;
            worst[0] = worst[0].max((w[1] - field.acceleration(r) * t).abs() / scale);
            worst[1] = worst[1].max(w[2].abs().max(w[3].abs()) / scale);
            counted += 1;
        }
    }
    assert!(counted >= 8 * nr / 4, "{counted} cells read");
    worst
}

/// every wave in both directions under one solver with 32, 64 and 128 cells to the wavelength,
/// each read at 0.4 of a period
///
/// measured over hlle, hllc and hlld, the two senses alike to 1e-6: the phase speed off by
/// 0.260%, 0.078%, 0.021% on the three grids, from the velocity and from the field; the two
/// ends of the radial range 3.1e-5 apart or less; the amplitude 0.9957, 0.99953, 0.99995; the
/// l1 error falling by 3.3 to 4.1 per halving to 2.5e-3 of the amplitude on 128 cells. the
/// speed bounds stand a quarter above the measured departures. under hllc the radial faces,
/// tangent to B_z, take the null-field flux where the staggered radial field is zero, and on
/// the 128-cell azimuthal alfven wave 5.8% of them carry a residual radial field under a
/// superluminal intermediate state and take the two-wave flux
fn check_waves(solver: Solver) {
    for mode in WAVES {
        let mut right = [0.0; 2];
        for sign in [1.0, -1.0] {
            let c = sign * mode.speed();
            let runs: Vec<Waved> = GRIDS
                .iter()
                .map(|&n| {
                    let m = wave(mode, c, n, solver);
                    println!("WAVE {solver:?} {mode:?} c = {c:+.4} n = {n}: {m:?}");
                    m
                })
                .collect();
            for (level, m) in runs.iter().enumerate() {
                let (off, kept) = (SPEED_BOUNDS[level], AMPLITUDE_BOUNDS[level]);
                assert!(m.speed_off[0] < off && m.speed_off[1] < off, "{solver:?} {mode:?} c = {c}: phase speed off by {:?} from the velocity and the magnetic field", m.speed_off);
                // the newtonian speed of the same state lies fifty of these bounds away or more
                assert!((mode.newtonian_speed() / mode.speed() - 1.0).abs() > 50.0 * off, "{mode:?}: the newtonian speed {} against {}", mode.newtonian_speed(), mode.speed());
                assert!(m.ends.iter().all(|speed| speed * c > 0.0) && ((m.ends[0] - m.ends[1]) / c).abs() < 1.0e-4, "{solver:?} {mode:?} c = {c}: phase speeds {:?} at the two ends of the radial range", m.ends);
                assert!(m.amplitude[0] > kept && m.amplitude[1] < 1.0 + 1.0e-6, "{solver:?} {mode:?} c = {c}: amplitudes {:?}", m.amplitude);
                assert!(m.divergence < 1.0e-13, "{solver:?} {mode:?} c = {c}: face divergence {}", m.divergence);
                if let Some([radial, axial]) = m.tally {
                    println!("TALLY {mode:?} c = {c:+.4} n = {}: radial faces {radial:?} ({:.2}% two-wave), axial faces {axial:?}", GRIDS[level], 100.0 * radial.hll_share());
                    // the axial faces carry the wave through the field B_z and keep the
                    // three-wave flux at every face replayed
                    assert!(axial.normal_field > 0 && axial.faces() == axial.normal_field, "{mode:?} c = {c}: axial faces {axial:?}");
                }
            }
            for pair in runs.windows(2) {
                assert!(pair[0].l1 / pair[1].l1 > 3.2, "{solver:?} {mode:?} c = {c}: l1 errors {} then {}", pair[0].l1, pair[1].l1);
            }
            assert!(runs[2].l1 < L1_BOUND, "{solver:?} {mode:?} c = {c}: l1 error {} on 128 cells", runs[2].l1);
            if sign > 0.0 {
                right = runs[1].ends;
            } else if mode != Wave::AlfvenR {
                // the wave running down the axis is the mirror image of the one running up it
                for (a, b) in right.iter().zip(runs[1].ends) {
                    assert!((a + b).abs() < 1.0e-8, "{solver:?} {mode:?}: speeds {a} up the axis and {b} down it");
                }
            }
        }
    }
}

const GRIDS: [usize; 3] = [32, 64, 128];
const SPEED_BOUNDS: [f64; 3] = [3.25e-3, 9.8e-4, 2.7e-4];
const AMPLITUDE_BOUNDS: [f64; 3] = [0.995, 0.9994, 0.99993];
const L1_BOUND: f64 = 3.2e-3;
const PUSH_BOUNDS: [f64; 2] = [1.35e-5, 3.8e-6];

/// every radial force under one solver on 64 and 128 radial cells
///
/// the uniform azimuthal field moves the gas at B_0^2 / ((w + B_0^2) r) over t = 0.01, before
/// the gas responds, to 1.08e-5 of that acceleration on 64 cells and 3.0e-6 on 128, alike under
/// the three solvers; the bounds stand a quarter above. the acceleration with the enthalpy alone
/// as inertia lies 29% away and the newtonian one 350%. each balanced field holds the gas at
/// rest over t = 0.1: the residual is 8.0e-5 and 2.0e-5 of either force of the balance for
/// B_phi = B_0 / r, 3.0e-6 and 7.5e-7 for B_phi = B_0 r, 7.6e-5 and 1.9e-5 for B_r = B_0 / r
fn check_forces(solver: Solver) {
    for (level, nr) in [64, 128].into_iter().enumerate() {
        let [off, transverse] = pushed(Field::UniformAzimuthal, nr, 0.01, solver);
        println!("FORCE {solver:?} UniformAzimuthal nr = {nr}: {off:e} {transverse:e}");
        assert!(off < PUSH_BOUNDS[level], "{solver:?}: the hoop acceleration is off by {off} of itself on {nr} cells");
        // the inertia without the field lies a thousand of these bounds away or more
        assert!(Field::UniformAzimuthal.inertia(1.5) / enthalpy(1.0, 1.0) - 1.0 > 1.0e3 * PUSH_BOUNDS[level]);
        assert!(transverse < 1.0e-12, "{solver:?}: speed {transverse} along phi or z");
    }
    for field in [Field::CurrentFreeAzimuthal, Field::UniformCurrent, Field::CurrentFreeRadial] {
        let (coarse, fine) = (pushed(field, 64, 0.1, solver), pushed(field, 128, 0.1, solver));
        println!("FORCE {solver:?} {field:?}: {coarse:?} {fine:?}");
        assert!(fine[0] < 1.0e-4 && coarse[0] / fine[0] > 3.0, "{solver:?} {field:?}: net force {} of the balanced forces on 64 cells and {} on 128", coarse[0], fine[0]);
        assert!(coarse[1] < 1.0e-12 && fine[1] < 1.0e-12, "{solver:?} {field:?}: speed {} along phi or z", fine[1]);
    }
}

#[test]
fn the_states_tell_the_relativistic_predictions_from_the_newtonian_ones() {
    let (alfven, sound) = (Wave::AlfvenPhi.speed(), Wave::Sound.speed());
    assert!((alfven - 0.6247).abs() < 1.0e-4 && (sound - 0.6086).abs() < 1.0e-4, "speeds {alfven} and {sound}");
    // the newtonian alfven speed of this state exceeds the speed of light, and the alfven speed
    // with the field left out of the inertia lies 28% above the relativistic one
    assert!(Wave::AlfvenPhi.newtonian_speed() > 1.19 && Wave::Sound.newtonian_speed() > 1.4 * sound);
    assert!(BZ / enthalpy(RHO, PRE).sqrt() > 1.25 * alfven);
    // the hoop acceleration: the newtonian value is 4.5 times the relativistic one, and the
    // value with the enthalpy alone as inertia 9/7 of it
    let field = Field::UniformAzimuthal;
    let (a, newtonian) = (field.acceleration(1.5), field.newtonian_acceleration(1.5));
    assert!(a < -0.1 && (newtonian / a - 4.5).abs() < 1.0e-12, "accelerations {a} and {newtonian}");
    assert!((field.inertia(1.5) / enthalpy(1.0, 1.0) - 9.0 / 7.0).abs() < 1.0e-12);
    // the uniform-current field's gas pressure falls outward and stays positive
    assert!(Field::UniformCurrent.at(1.7)[4] < Field::UniformCurrent.at(1.3)[4] - 0.2 && Field::UniformCurrent.at(2.0)[4] > 1.0);
}

#[test]
fn hlle_carries_axial_waves_at_the_relativistic_speed_on_every_radius() {
    check_waves(Solver::Hlle);
}

#[test]
fn hllc_carries_axial_waves_at_the_relativistic_speed_on_every_radius() {
    check_waves(Solver::Hllc);
}

#[test]
fn hlld_carries_axial_waves_at_the_relativistic_speed_on_every_radius() {
    check_waves(Solver::Hlld);
}

#[test]
fn hlle_gives_the_relativistic_hoop_acceleration_and_holds_the_balances() {
    check_forces(Solver::Hlle);
}

#[test]
fn hllc_gives_the_relativistic_hoop_acceleration_and_holds_the_balances() {
    check_forces(Solver::Hllc);
}

#[test]
fn hlld_gives_the_relativistic_hoop_acceleration_and_holds_the_balances() {
    check_forces(Solver::Hlld);
}
