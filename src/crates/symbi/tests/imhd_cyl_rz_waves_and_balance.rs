// =============================================================================
// imhd_cyl_rz_waves_and_balance.rs
//
// the newtonian isothermal magnetized gas under one sound speed c_s on the
// axisymmetric cylindrical (r, z) plane with three vector components against
// two sets of closed-form solutions. the gas pressure is c_s^2 rho.
//
// axial waves on a uniform axial field B_z, periodic along z with unit
// wavelength, on the annulus 1 <= r <= 3. each is an exact solution of the
// linearized equations at every radius, so its phase speed along z is the
// same on every radial row:
// - the alfven wave polarized along phi, dB_phi = sin(k z), uniform in r
// - the alfven wave polarized along r, dB_r = sin(k z) / r, whose radial
//   field keeps r B_r uniform and so stays divergence-free
// - the sound wave along the field at c_s, uniform in r
// the signed phase speed is read row by row from the velocity and from the
// magnetic field at 0.4 of a period, and the l1 error against the exact
// profile falls under refinement.
//
// radial magnetic forces on the annulus 1 <= r <= 2, uniform along z:
// - a uniform azimuthal field B_phi = B_0 feels the hoop stress alone and
//   accelerates inward at B_0^2 / (rho r)
// - the current-free azimuthal field B_phi = B_0 / r balances its hoop stress
//   against its magnetic pressure gradient and stays at rest
// - the uniform-current field B_phi = B_0 r is held at rest by the gas of
//   density rho = (p_0 - B_0^2 r^2) / c_s^2
// - the current-free radial field B_r = B_0 / r stays at rest
//
// run: cargo test -p symbi --test imhd_cyl_rz_waves_and_balance
// =============================================================================

use std::f64::consts::PI;

use symbi::prelude::Solver;
use symbi::regimes::substrate_isothermal_mhd::IsothermalMhdSubstrateKernelSet;
use symbi::sim::evolve::{KernelSet, evolve};
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_geometry::Cylindrical;
use symbi_hydro::energy::IsoModel;
use symbi_hydro::eos::Isothermal;
use symbi_hydro::isothermal_mhd::IsothermalMhd;
use symbi_hydro::mhd_state::MhdPrimG;
use symbi_hydro::quantity::Density;
use symbi_hydro::state::PrimG;
use symbi_xpu::{CpuSpace, HostMemory};

type Sim = SimStateGeneric<IsothermalMhd, 2, 3, Cylindrical, Isothermal<f64>, CpuSpace, HostMemory, f64>;

const CS: f64 = 1.0;
const CFL: f64 = 0.4;
const THETA: f64 = 1.5;
/// the fields of a cell: rho, v_r, v_phi, v_z, the pressure c_s^2 rho, B_r, B_phi, B_z
const FIELDS: usize = 8;
type Row = [f64; FIELDS];

/// a state of the (r, z) plane from a closure over the cell or face position; the r faces
/// take B_r and the z faces B_z
fn seeded(cells: [usize; 2], lo: [f64; 2], hi: [f64; 2], at: impl Fn([f64; 2]) -> Row + Copy) -> Sim {
    let sim = Sim::build(IsothermalMhd, Isothermal { cs: CS }, Cylindrical)
        .cells(cells)
        .bounds(lo, hi)
        .boundaries(Boundaries::uniform(BoundaryType::Outflow).axis(1, BoundaryType::Periodic, BoundaryType::Periodic))
        .cfl(CFL)
        .timestepping(Timestepping::Rk2)
        .allocate()
        .expect("sim construction failed")
        .set_initial(move |x| {
            let w = at(x);
            assert!((w[4] - CS * CS * w[0]).abs() < 1.0e-14, "the stated pressure {} against c_s^2 rho = {}", w[4], CS * CS * w[0]);
            MhdPrimG::<f64, 3, IsoModel>::new(PrimG::isothermal(Density(w[0]), Tensor::new([w[1], w[2], w[3]])), Tensor::new([w[5], w[6], w[7]]))
        })
        .seed_faces(move |axis, x| if axis == 0 { at(x)[5] } else { at(x)[7] })
        .build();
    assert_eq!(sim.geom.axes, [0, 2], "the (r, z) chart carries components 0 and 2");
    sim
}

fn kernels(sim: &Sim, solver: Solver) -> IsothermalMhdSubstrateKernelSet<HostMemory, f64, 2> {
    IsothermalMhdSubstrateKernelSet::<HostMemory, f64, 2>::new(CS, CFL, THETA, &sim.geom.allocated).with_solver(solver).expect("solver/regime mismatch")
}

/// the index, position and fields of every interior cell
fn cells(sim: &Sim) -> Vec<([isize; 2], [f64; 2], Row)> {
    let mhd = sim.fields.mhd.as_ref().expect("magnetized fields");
    sim.geom
        .interior
        .iter()
        .map(|c| {
            let v: [f64; 3] = std::array::from_fn(|kk| *sim.fields.prim.vel[kk].view().at(c));
            let b: [f64; 3] = std::array::from_fn(|kk| *mhd.bcell[kk].view().at(c));
            (c, sim.geom.cell_coord(c), [*sim.fields.prim.rho.view().at(c), v[0], v[1], v[2], CS * CS * *sim.fields.prim.rho.view().at(c), b[0], b[1], b[2]])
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
const BZ: f64 = 1.5;
const VELOCITY: [usize; 3] = [1, 2, 3];
const MAGNETIC: [usize; 3] = [5, 6, 7];

#[derive(Clone, Copy, Debug, PartialEq)]
enum Wave {
    AlfvenPhi,
    AlfvenR,
    Sound,
}

impl Wave {
    /// the phase speed along the field, positive: B_z / sqrt(rho) for the alfven waves and
    /// c_s for the sound wave
    fn speed(self) -> f64 {
        match self {
            Wave::Sound => CS,
            _ => BZ / RHO.sqrt(),
        }
    }

    /// the polarization of the wave with signed phase speed `c`: a transverse field
    /// perturbation dB moves the gas at dv = -B_z dB / (rho c), and a sound wave of density
    /// perturbation rho moves it along the field at c with pressure perturbation c_s^2 rho
    fn polarization(self, c: f64) -> Row {
        let v = -BZ / (RHO * c);
        match self {
            Wave::AlfvenPhi => [0.0, 0.0, v, 0.0, 0.0, 0.0, 1.0, 0.0],
            Wave::AlfvenR => [0.0, v, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            Wave::Sound => [RHO, 0.0, 0.0, c, CS * CS * RHO, 0.0, 0.0, 0.0],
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
        if self == Wave::AlfvenR { (1.7, 2.3) } else { (1.0, 3.0) }
    }

    fn reads_field(self) -> bool {
        self != Wave::Sound
    }
}

const BACKGROUND: Row = [RHO, 0.0, 0.0, 0.0, CS * CS * RHO, 0.0, 0.0, BZ];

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
}

/// one wave with signed phase speed `c` on 2 n by n square cells under `solver`, read at 0.4
/// of a period
fn wave(mode: Wave, c: f64, n: usize, solver: Solver) -> Waved {
    let pol = mode.polarization(c);
    let at = move |[r, z]: [f64; 2]| -> Row { std::array::from_fn(|ff| BACKGROUND[ff] + EPS * pol[ff] * mode.profile(r) * (2.0 * PI * z).sin()) };
    let mut sim = seeded([2 * n, n], [1.0, 0.0], [3.0, 1.0], at);
    let sub = kernels(&sim, solver);
    let t = 0.4 / c.abs();
    let (lo, hi) = mode.window();
    // the fast speed across the field carries the radial boundaries' influence
    let across = (CS * CS + BZ * BZ / RHO).sqrt();
    assert!(mode != Wave::AlfvenR || (lo - 1.0 > across * t + 0.2 && 3.0 - hi > across * t + 0.2), "the radial boundaries reach the rows read: {} in {t}", across * t);

    evolve(&mut sim, &sub, t).expect("evolve failed");
    assert!((sim.time - t).abs() < 1.0e-12, "the run stopped at t = {} of {t}", sim.time);

    // the sine and cosine coefficients along z of each field on each radial row, in units of
    // the seeded amplitude at that radius
    let nr = 2 * n;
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
    let mut out = Waved { speed_off: [0.0; 2], ends: [0.0; 2], amplitude: [f64::MAX, 0.0], l1: l1 / counted as f64, divergence: divergence(&sim, 1.0 / n as f64, 1.0 / n as f64) / BZ };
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

const B0: f64 = 0.5;
const P0: f64 = 2.0;

impl Field {
    fn at(self, r: f64) -> Row {
        match self {
            Field::UniformAzimuthal => [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, B0, 0.0],
            Field::CurrentFreeAzimuthal => [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, B0 / r, 0.0],
            Field::UniformCurrent => [(P0 - B0 * B0 * r * r) / (CS * CS), 0.0, 0.0, 0.0, P0 - B0 * B0 * r * r, 0.0, B0 * r, 0.0],
            Field::CurrentFreeRadial => [1.0, 0.0, 0.0, 0.0, 1.0, B0 / r, 0.0, 0.0],
        }
    }

    /// the radial acceleration of the gas at rest: -(1 / rho) [d_r (p + B_phi^2 / 2) +
    /// B_phi^2 / r] for an azimuthal field, zero for the curl-free radial field
    fn acceleration(self, r: f64) -> f64 {
        match self {
            Field::UniformAzimuthal => -B0 * B0 / r,
            _ => 0.0,
        }
    }

    /// the size of each force the balance holds against the other, per unit mass
    fn force_scale(self, r: f64) -> f64 {
        match self {
            Field::UniformCurrent => 2.0 * B0 * B0 * r / self.at(r)[0],
            Field::UniformAzimuthal => B0 * B0 / r,
            Field::CurrentFreeAzimuthal | Field::CurrentFreeRadial => B0 * B0 / (r * r * r),
        }
    }
}

/// the radial velocity over `t` on `nr` radial cells, at radii the boundaries leave untouched:
/// the largest departure from `acceleration * t` over the force scale times `t`, and the
/// largest speed along phi and z over the same scale
fn pushed(field: Field, nr: usize, t: f64, solver: Solver) -> [f64; 2] {
    let mut sim = seeded([nr, 8], [1.0, 0.0], [2.0, 8.0 / nr as f64], move |[r, _]| field.at(r));
    let sub = kernels(&sim, solver);
    sub.c2p(&sim);
    // the fastest signal of the seeded state bounds the boundaries' reach
    let fastest = cells(&sim).iter().map(|(_, _, w)| ((w[4] + w[5] * w[5] + w[6] * w[6]) / w[0]).sqrt()).fold(0.0, f64::max);
    assert!(0.3 > fastest * t + 0.1, "the radial boundaries reach the cells read: {} in {t}", fastest * t);
    evolve(&mut sim, &sub, t).expect("evolve failed");
    assert!((sim.time - t).abs() < 1.0e-12, "the run stopped at t = {} of {t}", sim.time);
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

/// every wave in both directions under one solver with 32 and 64 cells to the wavelength
///
/// the bounds sit above the largest departures measured over the two solvers: the phase
/// speed 0.27% and 0.080% off, the amplitude 0.9937 and 0.9993, the l1 error 0.0128 at 64
/// cells and falling by 3.6 to 3.95 per halving. the speeds at the two ends of the radial
/// range stand 1.0e-4 apart on 32 cells and 7.3e-6 on 64 for the 1 / r wave, whose truncation
/// error varies with radius, and at rounding for the waves uniform in r; a wave advancing by
/// angle would differ by the ratio of the radii
fn check_waves(solver: Solver) {
    for mode in WAVES {
        let mut right = [0.0; 2];
        for sign in [1.0, -1.0] {
            let c = sign * mode.speed();
            let (coarse, fine) = (wave(mode, c, 32, solver), wave(mode, c, 64, solver));
            println!("{solver:?} {mode:?} c = {c:+.3}\n  32: {coarse:?}\n  64: {fine:?}");
            for (m, off, kept, apart) in [(&coarse, 4.0e-3, 0.99, 2.0e-4), (&fine, 1.2e-3, 0.999, 2.0e-5)] {
                assert!(m.speed_off[0] < off && m.speed_off[1] < off, "{solver:?} {mode:?} c = {c}: phase speed off by {:?} from the velocity and the magnetic field", m.speed_off);
                assert!(m.ends.iter().all(|speed| speed * c > 0.0) && ((m.ends[0] - m.ends[1]) / c).abs() < apart, "{solver:?} {mode:?} c = {c}: phase speeds {:?} at the two ends of the radial range", m.ends);
                assert!(m.amplitude[0] > kept && m.amplitude[1] < 1.0 + 1.0e-6, "{solver:?} {mode:?} c = {c}: amplitudes {:?}", m.amplitude);
                assert!(m.divergence < 1.0e-13, "{solver:?} {mode:?} c = {c}: face divergence {}", m.divergence);
            }
            assert!(fine.l1 < 0.015 && coarse.l1 / fine.l1 > 3.2, "{solver:?} {mode:?} c = {c}: l1 error {} on 32 cells and {} on 64", coarse.l1, fine.l1);
            if sign > 0.0 {
                right = fine.ends;
            } else if mode != Wave::AlfvenR {
                // the wave running down the axis is the mirror image of the one running up it;
                // for the waves uniform in r the two runs agree to 2e-10 at most measured
                for (a, b) in right.iter().zip(fine.ends) {
                    assert!((a + b).abs() < 1.0e-8, "{solver:?} {mode:?}: speeds {a} up the axis and {b} down it");
                }
            }
        }
    }
}

/// every radial force under one solver on 64 and 128 radial cells
///
/// the uniform azimuthal field moves the gas at its hoop acceleration over t = 0.01, before
/// the gas responds, to 1.8e-5 of that acceleration on 64 cells and 8.2e-6 on 128. each
/// balanced field holds the gas at rest over t = 0.1 to under 1e-4 of either force of the
/// balance on 128 cells, and the residual falls by more than 3 per halving
fn check_forces(solver: Solver) {
    for nr in [64, 128] {
        let [off, transverse] = pushed(Field::UniformAzimuthal, nr, 0.01, solver);
        println!("{solver:?} UniformAzimuthal nr = {nr}: {off:e} {transverse:e}");
        assert!(off < 1.0e-4, "{solver:?}: the hoop acceleration is off by {off} of itself on {nr} cells");
        assert!(transverse < 1.0e-12, "{solver:?}: speed {transverse} along phi or z");
    }
    for field in [Field::CurrentFreeAzimuthal, Field::UniformCurrent, Field::CurrentFreeRadial] {
        let (coarse, fine) = (pushed(field, 64, 0.1, solver), pushed(field, 128, 0.1, solver));
        println!("{solver:?} {field:?}: {coarse:?} {fine:?}");
        assert!(fine[0] < 1.0e-4 && coarse[0] / fine[0] > 3.0, "{solver:?} {field:?}: net force {} of the balanced forces on 64 cells and {} on 128", coarse[0], fine[0]);
        assert!(coarse[1] < 1.0e-12 && fine[1] < 1.0e-12, "{solver:?} {field:?}: speed {} along phi or z", fine[1]);
    }
}

#[test]
fn the_wave_and_force_cases_are_distinct_and_unbalanced_where_stated() {
    assert!((Wave::AlfvenPhi.speed() - 1.5).abs() < 1.0e-14 && (Wave::Sound.speed() - 1.0).abs() < 1.0e-14, "the alfven and sound speeds along the field");
    // the uniform azimuthal field has no pressure gradient to hold its hoop stress, and the
    // uniform-current field's gas pressure falls outward
    assert!(Field::UniformAzimuthal.acceleration(1.5) < -0.1);
    assert!(Field::UniformCurrent.at(1.7)[4] < Field::UniformCurrent.at(1.3)[4] - 0.2);
}

#[test]
fn hlle_carries_axial_waves_at_one_speed_on_every_radius() {
    check_waves(Solver::Hlle);
}

#[test]
fn hlld_carries_axial_waves_at_one_speed_on_every_radius() {
    check_waves(Solver::Hlld);
}

#[test]
fn hlle_gives_the_radial_magnetic_force_and_holds_its_balances() {
    check_forces(Solver::Hlle);
}

#[test]
fn hlld_gives_the_radial_magnetic_force_and_holds_its_balances() {
    check_forces(Solver::Hlld);
}
