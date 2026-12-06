// =============================================================================
// imhd_sph_rtheta_waves_and_forces.rs
//
// the newtonian isothermal magnetized gas on the axisymmetric spherical
// (r, theta) plane with three vector components against two sets of
// closed-form solutions.
//
// the torsional alfven wave of the current-free poloidal field
// B_theta = B_0 / (r sin(theta)). a perturbation of v_phi and B_phi obeys, to
// first order and with no radial derivative,
//   rho d_t v_phi = B_0 / (r^2 sin^2(theta)) d_theta (sin(theta) B_phi),
//   d_t B_phi     = (B_0 / r^2) d_theta (v_phi / sin(theta)).
// under the density rho = rho_0 / sin^4(theta), held at uniform pressure by
// the sound speed c_s^2 = p_0 sin^4(theta) / rho_0 of each colatitude, the pair
// (sin(theta) B_phi, v_phi / sin(theta)) obeys the wave equation with one
// speed in sigma = ln tan(theta / 2), whose increment is the angle at the
// equator: sin(theta) B_phi = f(sigma - c t) at
// c(r) = B_0 / (r^2 sqrt(rho_0)), one power of r from the field strength and
// one from the arc length r dtheta.
// - the signed speed is read row by row from the velocity and from the
//   magnetic field at rows and colatitudes the boundaries leave untouched,
//   both ways along theta, and the l1 error falls under refinement
//
// magnetic forces on gas at rest of uniform density under one sound speed:
// - a uniform toroidal field B_phi = B_1 accelerates the gas at
//   -B_1^2 / (rho r) along r and -B_1^2 cot(theta) / (rho r) along theta
// - the poloidal field B_theta = B_1 / sin(theta) accelerates it at
//   -B_theta^2 / (rho r) along r alone
// - the current-free fields B_phi = B_1 / (r sin(theta)),
//   B_theta = B_1 / (r sin(theta)) and B_r = B_1 / r^2 hold it at rest
//
// run: cargo test -p symbi --test imhd_sph_rtheta_waves_and_forces
// =============================================================================

use std::f64::consts::PI;

use symbi::prelude::Solver;
use symbi::regimes::substrate_isothermal_mhd::IsothermalMhdSubstrateKernelSet;
use symbi::sim::evolve::evolve;
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_geometry::Spherical;
use symbi_hydro::energy::IsoModel;
use symbi_hydro::eos::Isothermal;
use symbi_hydro::isothermal_mhd::IsothermalMhd;
use symbi_hydro::mhd_state::MhdPrimG;
use symbi_hydro::quantity::Density;
use symbi_hydro::state::PrimG;
use symbi_xpu::{CpuSpace, HostMemory};

type Sim = SimStateGeneric<IsothermalMhd, 2, 3, Spherical, Isothermal<f64>, CpuSpace, HostMemory, f64>;

const CFL: f64 = 0.4;
const THETA: f64 = 1.5;
/// rho, v_r, v_theta, v_phi, c_s^2, B_r, B_theta, B_phi
const FIELDS: usize = 8;
type Row = [f64; FIELDS];

/// a state of the (r, theta) plane from a closure over the cell or face position; the r faces
/// take B_r and the theta faces B_theta, and the store's sound speed squared takes the
/// state's at each cell, continued beyond the boundaries from the nearest cell
fn seeded(cells: [usize; 2], lo: [f64; 2], hi: [f64; 2], at: impl Fn([f64; 2]) -> Row + Copy) -> Sim {
    let sim = Sim::build(IsothermalMhd, Isothermal { cs: 1.0 }, Spherical)
        .cells(cells)
        .bounds(lo, hi)
        .boundaries(Boundaries::uniform(BoundaryType::Outflow))
        .cfl(CFL)
        .timestepping(Timestepping::Rk2)
        .allocate()
        .expect("sim construction failed")
        .set_initial(move |x| {
            let w = at(x);
            MhdPrimG::<f64, 3, IsoModel>::new(PrimG::isothermal(Density(w[0]), Tensor::new([w[1], w[2], w[3]])), Tensor::new([w[5], w[6], w[7]]))
        })
        .seed_faces(move |axis, x| if axis == 0 { at(x)[5] } else { at(x)[6] })
        .build();
    assert_eq!(sim.geom.axes, [0, 1], "the (r, theta) chart carries components 0 and 1");
    let closure = sim.fields.cs2.as_ref().expect("an isothermal closure field");
    for c in sim.geom.interior.iter() {
        closure.set(c, at(sim.geom.cell_coord(c))[4]);
    }
    sim.extend_isothermal_cs2_into_ghosts(&sim.geom.interior);
    sim
}

fn kernels(sim: &Sim, solver: Solver) -> IsothermalMhdSubstrateKernelSet<HostMemory, f64, 2> {
    IsothermalMhdSubstrateKernelSet::<HostMemory, f64, 2>::new(1.0, CFL, THETA, &sim.geom.allocated).with_solver(solver).expect("solver/regime mismatch")
}

/// the index, position and fields of every interior cell
fn cells(sim: &Sim) -> Vec<([isize; 2], [f64; 2], Row)> {
    let closure = sim.fields.cs2.as_ref().expect("an isothermal closure field");
    let mhd = sim.fields.mhd.as_ref().expect("magnetized fields");
    sim.geom
        .interior
        .iter()
        .map(|c| {
            let v: [f64; 3] = std::array::from_fn(|kk| *sim.fields.prim.vel[kk].view().at(c));
            let b: [f64; 3] = std::array::from_fn(|kk| *mhd.bcell[kk].view().at(c));
            (c, sim.geom.cell_coord(c), [*sim.fields.prim.rho.view().at(c), v[0], v[1], v[2], *closure.view().at(c), b[0], b[1], b[2]])
        })
        .collect()
}

/// the largest face divergence (1 / r^2) d_r (r^2 B_r) + (1 / (r sin)) d_theta (sin B_theta)
/// times the radial cell width
fn divergence(sim: &Sim, dr: f64, dth: f64) -> f64 {
    let mhd = sim.fields.mhd.as_ref().expect("magnetized fields");
    let mut worst = 0.0_f64;
    for c in sim.geom.interior.iter() {
        let [r, th] = sim.geom.cell_coord(c);
        let (r_lo, r_hi, th_lo, th_hi) = (r - 0.5 * dr, r + 0.5 * dr, th - 0.5 * dth, th + 0.5 * dth);
        let radial = (r_hi * r_hi * *mhd.bface[0].view().at([c[0] + 1, c[1]]) - r_lo * r_lo * *mhd.bface[0].view().at(c)) / (r * r * dr);
        let polar = (th_hi.sin() * *mhd.bface[1].view().at([c[0], c[1] + 1]) - th_lo.sin() * *mhd.bface[1].view().at(c)) / (r * th.sin() * dth);
        worst = worst.max((radial + polar).abs() * dr);
    }
    worst
}

// ---------------------------------------------------------------------------------------------
// torsional alfven wave
// ---------------------------------------------------------------------------------------------

const EPS: f64 = 1.0e-6;
const RHO0: f64 = 1.0;
const PRE: f64 = 0.3;
const B0: f64 = 1.0;
/// the wavenumber in sigma; the grid spans four wavelengths about the equator
const M: f64 = 32.0;
const SIGMA_MAX: f64 = 4.0 * PI / M;
const R_READ: (f64, f64) = (1.35, 1.65);
/// the phase m c t reaches 0.6 pi at r = 1.5 and stays inside (0, pi) on every row read
const T_END: f64 = 0.6 * PI * 1.5 * 1.5 / M;

fn sigma(theta: f64) -> f64 {
    (0.5 * theta).tan().ln()
}

/// the speed of the wave in sigma at radius `r`, positive
fn speed(r: f64) -> f64 {
    B0 / (r * r * RHO0.sqrt())
}

#[derive(Debug)]
struct Waved {
    /// the largest departure over the rows read of the speed over the exact one from one,
    /// from the velocity and from the magnetic field
    speed_off: [f64; 2],
    /// the speeds of the innermost and outermost rows read, from the velocity
    ends: [f64; 2],
    /// the smallest amplitude of sin(theta) B_phi over the rows read, over the seeded one
    amplitude: f64,
    /// the l1 error of v_phi / sin(theta) and sin(theta) B_phi over the cells read, in units of `EPS`
    l1: f64,
    /// the largest in-plane speed over the cells read, over the alfven speed there
    in_plane: f64,
    divergence: f64,
}

/// the wave running along theta at `sign` times speed(r), on 3 n radial by 4 n polar cells
fn wave(sign: f64, n: usize, solver: Solver) -> Waved {
    let (nr, nth) = (3 * n, 4 * n);
    let (th_lo, th_hi) = (2.0 * (-SIGMA_MAX).exp().atan(), 2.0 * SIGMA_MAX.exp().atan());
    let at = move |[r, th]: [f64; 2]| -> Row {
        let b = EPS * (M * sigma(th)).sin();
        // sin(theta) B_phi = b moves the gas at v_phi / sin(theta) = -sign b / sqrt(rho_0)
        [RHO0 / th.sin().powi(4), 0.0, 0.0, -sign * b * th.sin() / RHO0.sqrt(), PRE * th.sin().powi(4) / RHO0, 0.0, B0 / (r * th.sin()), b / th.sin()]
    };
    let mut sim = seeded([nr, nth], [1.0, th_lo], [2.0, th_hi], at);
    let sub = kernels(&sim, solver);
    // the fast speed across the field carries the boundaries' influence; the rows read lie
    // 0.35 from the radial boundaries and the colatitudes read one wavelength from the polar ones
    let reach = ((PRE + B0 * B0 / th_lo.sin().powi(2)) / RHO0).sqrt() * T_END;
    let polar_margin = R_READ.0 * (th_hi - 0.5 * PI - 2.0 * (0.5 * SIGMA_MAX).exp().atan() + 0.5 * PI);
    assert!(R_READ.0 - 1.0 > reach + 0.1 && 2.0 - R_READ.1 > reach + 0.1 && polar_margin > reach + 0.05, "the boundaries reach the cells read: {reach} against {polar_margin}");

    evolve(&mut sim, &sub, T_END).expect("evolve failed");
    assert!((sim.time - T_END).abs() < 1.0e-12, "the run stopped at t = {} of {T_END}", sim.time);

    // per radial row, the least-squares sine and cosine coefficients in sigma of
    // (-sign sqrt(rho_0) v_phi / sin, sin B_phi) over the two central wavelengths, in units of `EPS`
    let mut sums = vec![[[0.0_f64; 5]; 2]; nr];
    let mut radius = vec![0.0; nr];
    let mut out = Waved { speed_off: [0.0; 2], ends: [0.0; 2], amplitude: f64::MAX, l1: 0.0, in_plane: 0.0, divergence: divergence(&sim, 1.0 / nr as f64, (th_hi - th_lo) / nth as f64) / B0 };
    let mut counted = 0;
    for (c, [r, th], w) in cells(&sim) {
        let row = c[0] as usize;
        radius[row] = r;
        let s = sigma(th);
        if s.abs() < 0.5 * SIGMA_MAX {
            let got = [-sign * RHO0.sqrt() * w[3] / th.sin() / EPS, w[7] * th.sin() / EPS];
            let (sn, cs) = ((M * s).sin(), (M * s).cos());
            for ff in 0..2 {
                let acc = &mut sums[row][ff];
                acc[0] += sn * sn;
                acc[1] += sn * cs;
                acc[2] += cs * cs;
                acc[3] += got[ff] * sn;
                acc[4] += got[ff] * cs;
            }
            if r > R_READ.0 && r < R_READ.1 {
                let exact = (M * (s - sign * speed(r) * T_END)).sin();
                out.l1 += (got[0] - exact).abs() + (got[1] - exact).abs();
                let alfven = B0 / (r * th.sin()) / w[0].sqrt();
                out.in_plane = out.in_plane.max(w[1].abs().max(w[2].abs()) / alfven);
                counted += 1;
            }
        }
    }
    out.l1 /= counted as f64;
    let read: Vec<usize> = (0..nr).filter(|&row| radius[row] > R_READ.0 && radius[row] < R_READ.1).collect();
    assert!(read.len() >= nr / 4 && counted >= read.len() * n, "{} rows and {counted} cells read", read.len());
    for (nth_row, &row) in read.iter().enumerate() {
        let fit = |acc: &[f64; 5]| {
            let det = acc[0] * acc[2] - acc[1] * acc[1];
            ((acc[3] * acc[2] - acc[4] * acc[1]) / det, (acc[4] * acc[0] - acc[3] * acc[1]) / det)
        };
        let want = sign * speed(radius[row]);
        let mut speeds = [0.0; 2];
        for ff in 0..2 {
            let (on_sin, on_cos) = fit(&sums[row][ff]);
            speeds[ff] = (-on_cos).atan2(on_sin) / (M * T_END);
            out.speed_off[ff] = out.speed_off[ff].max((speeds[ff] / want - 1.0).abs());
            if ff == 1 {
                out.amplitude = out.amplitude.min(on_sin.hypot(on_cos));
            }
        }
        if nth_row == 0 {
            out.ends[0] = speeds[0];
        }
        out.ends[1] = speeds[0];
    }
    out
}

// ---------------------------------------------------------------------------------------------
// magnetic forces
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
enum Field {
    UniformToroidal,
    Poloidal,
    CurrentFreeToroidal,
    CurrentFreePoloidal,
    Monopole,
}

const B1: f64 = 0.5;

impl Field {
    /// (B_r, B_theta, B_phi)
    fn at(self, r: f64, th: f64) -> [f64; 3] {
        match self {
            Field::UniformToroidal => [0.0, 0.0, B1],
            Field::Poloidal => [0.0, B1 / th.sin(), 0.0],
            Field::CurrentFreeToroidal => [0.0, 0.0, B1 / (r * th.sin())],
            Field::CurrentFreePoloidal => [0.0, B1 / (r * th.sin()), 0.0],
            Field::Monopole => [B1 / (r * r), 0.0, 0.0],
        }
    }

    /// the acceleration (a_r, a_theta) of gas of unit density at rest, (curl B) x B
    fn acceleration(self, r: f64, th: f64) -> [f64; 2] {
        let b = self.at(r, th);
        match self {
            Field::UniformToroidal => [-b[2] * b[2] / r, -b[2] * b[2] / (r * th.tan())],
            Field::Poloidal => [-b[1] * b[1] / r, 0.0],
            _ => [0.0, 0.0],
        }
    }
}

/// gas of unit density and sound speed at rest in `field` on `n` by `n` cells over `t`, at cells
/// the boundaries leave untouched: the largest departures of v_r and v_theta from the
/// acceleration times `t`, and the largest |v_phi|, each over B^2 t / r
fn pushed(field: Field, n: usize, t: f64, solver: Solver) -> [f64; 3] {
    let mut sim = seeded([n, n], [1.0, 0.7], [2.0, 1.3], move |[r, th]| {
        let b = field.at(r, th);
        [1.0, 0.0, 0.0, 0.0, 1.0, b[0], b[1], b[2]]
    });
    let sub = kernels(&sim, solver);
    let reach = (1.0 + B1 * B1 / 0.7_f64.sin().powi(2)).sqrt() * t;
    assert!(0.26 > reach + 0.1, "the boundaries reach the cells read: {reach}");
    evolve(&mut sim, &sub, t).expect("evolve failed");
    assert!((sim.time - t).abs() < 1.0e-12, "the run stopped at t = {} of {t}", sim.time);
    let (mut worst, mut counted) = ([0.0_f64; 3], 0);
    for (_, [r, th], w) in cells(&sim) {
        if r > 1.3 && r < 1.7 && th > 0.9 && th < 1.1 {
            let b = field.at(r, th);
            let scale = (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]) / r * t;
            let a = field.acceleration(r, th);
            worst[0] = worst[0].max((w[1] - a[0] * t).abs() / scale);
            worst[1] = worst[1].max((w[2] - a[1] * t).abs() / scale);
            worst[2] = worst[2].max(w[3].abs() / scale);
            counted += 1;
        }
    }
    assert!(counted >= n * n / 10, "{counted} cells read");
    worst
}

/// the wave both ways along theta under one solver with 32 and 64 cells to the wavelength
///
/// the bounds sit above the largest departures measured over the two solvers: the speed
/// 0.23% and 0.07% off its radius's own, the amplitude 0.9967 and 0.9996, the l1 error 0.0060
/// at 64 cells and falling by 3.9 per halving. the density varies along theta at uniform
/// rho c_s^2, and each face takes its pressure from the density reconstructed to it times the
/// sound speed of its cell, so the gas at rest feels a truncation force: the in-plane speed
/// is 3.1e-5 and 7.7e-6 of the alfven speed, falling by 4.0 per halving
fn check_wave(solver: Solver) {
    let mut along = [0.0; 2];
    for sign in [1.0, -1.0] {
        let (coarse, fine) = (wave(sign, 32, solver), wave(sign, 64, solver));
        println!("{solver:?} sign = {sign:+}\n  32: {coarse:?}\n  64: {fine:?}");
        for (m, off, kept, rest) in [(&coarse, 3.5e-3, 0.995, 4.5e-5), (&fine, 1.1e-3, 0.999, 1.1e-5)] {
            assert!(m.speed_off[0] < off && m.speed_off[1] < off, "{solver:?} sign = {sign}: speed off by {:?} from the velocity and the magnetic field", m.speed_off);
            // the rows read span speeds a factor (1.65 / 1.35)^2 apart, so a wave advancing by
            // angle at one rate on every row fails the row-by-row comparison
            assert!(m.ends.iter().all(|speed| speed * sign > 0.0) && m.ends[0] / m.ends[1] > 1.4, "{solver:?} sign = {sign}: speeds {:?} at the two ends of the rows read", m.ends);
            assert!(m.amplitude > kept, "{solver:?} sign = {sign}: amplitude {}", m.amplitude);
            assert!(m.in_plane < rest, "{solver:?} sign = {sign}: in-plane speed {} of the alfven speed", m.in_plane);
            assert!(m.divergence < 1.0e-13, "{solver:?} sign = {sign}: face divergence {}", m.divergence);
        }
        assert!(coarse.in_plane / fine.in_plane > 3.5, "{solver:?} sign = {sign}: in-plane speeds {} on 32 cells and {} on 64", coarse.in_plane, fine.in_plane);
        assert!(fine.l1 < 0.008 && coarse.l1 / fine.l1 > 3.5, "{solver:?} sign = {sign}: l1 error {} on 32 cells and {} on 64", coarse.l1, fine.l1);
        if sign > 0.0 {
            along = fine.ends;
        } else {
            // the two senses are mirror images through the equatorial plane. the bound is on
            // the absolute sum of the two signed speeds in sigma, read from the velocity on
            // the innermost and outermost rows at 64 cells to the wavelength and amplitude
            // `EPS`. under hlle the two runs agree to rounding, 2e-16 measured. under hlld
            // the sum measures 2.8e-8 on the innermost row, where the speed is 0.548, and
            // 1.9e-9 on the outermost; the ceiling of 2e-7 for this fixture sits seven times
            // above the larger one and holds a regression of the directional difference
            let mirror = if solver == Solver::Hlle { 1.0e-10 } else { 2.0e-7 };
            for (a, b) in along.iter().zip(fine.ends) {
                assert!((a + b).abs() < mirror, "{solver:?}: speeds {a} one way along theta and {b} the other");
            }
        }
    }
}

/// every field under one solver on 64 and 128 cells along each axis
///
/// the two unbalanced fields move the gas at their accelerations over t = 0.01, before the
/// gas responds, to 3.5e-5 of B^2 / r at most measured. each current-free field holds the gas
/// at rest over t = 0.1 to under 1e-4 of B^2 / r on 128 cells, the radial residual falling by
/// 3.9 to 4.0 per halving
fn check_forces(solver: Solver) {
    for field in [Field::UniformToroidal, Field::Poloidal] {
        for n in [64, 128] {
            let off = pushed(field, n, 0.01, solver);
            println!("{solver:?} {field:?} n = {n}: {off:?}");
            assert!(off[0] < 1.0e-4 && off[1] < 1.0e-4, "{solver:?} {field:?}: the acceleration is off by {off:?} of B^2 / r on {n} cells");
            assert!(off[2] < 1.0e-12, "{solver:?} {field:?}: speed {} along phi", off[2]);
        }
    }
    for field in [Field::CurrentFreeToroidal, Field::CurrentFreePoloidal, Field::Monopole] {
        let (coarse, fine) = (pushed(field, 64, 0.1, solver), pushed(field, 128, 0.1, solver));
        println!("{solver:?} {field:?}: {coarse:?} {fine:?}");
        assert!(fine[0] < 1.0e-4 && fine[1] < 1.0e-4 && coarse[0] / fine[0] > 3.0, "{solver:?} {field:?}: net force {coarse:?} of B^2 / r on 64 cells and {fine:?} on 128");
        assert!(fine[2] < 1.0e-12, "{solver:?} {field:?}: speed {} along phi", fine[2]);
    }
}

#[test]
fn the_unbalanced_fields_carry_the_stated_forces() {
    // both components of the toroidal field's force and the radial force of the poloidal field
    // are a sizable fraction of B^2 / r at the cells read
    let (a, b) = (Field::UniformToroidal.acceleration(1.5, 1.0), Field::Poloidal.acceleration(1.5, 1.0));
    assert!(a[0] < -0.1 && a[1] < -0.1 && b[0] < -0.2 && b[1] == 0.0, "accelerations {a:?} and {b:?}");
    // the wave's density, and with it the sound speed that holds the pressure uniform, varies
    // across the colatitudes read
    assert!(1.0 / (2.0 * (0.5 * SIGMA_MAX).exp().atan()).sin().powi(4) > 1.07);
}

#[test]
fn hlle_carries_the_torsional_alfven_wave_at_each_radius_speed() {
    check_wave(Solver::Hlle);
}

#[test]
fn hlld_carries_the_torsional_alfven_wave_at_each_radius_speed() {
    check_wave(Solver::Hlld);
}

#[test]
fn hlle_gives_the_magnetic_forces_and_holds_the_current_free_fields() {
    check_forces(Solver::Hlle);
}

#[test]
fn hlld_gives_the_magnetic_forces_and_holds_the_current_free_fields() {
    check_forces(Solver::Hlld);
}
