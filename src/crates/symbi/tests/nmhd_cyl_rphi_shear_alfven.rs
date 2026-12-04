// =============================================================================
// nmhd_cyl_rphi_shear_alfven.rs
//
// the newtonian ideal magnetized gas on the cylindrical (r, phi) plane with
// three vector components against the shear alfven wave of a current-free
// azimuthal field B_phi = B_0 / r.
// - a perturbation of v_z and B_z, out of the plane, obeys
//     rho d_t v_z = (B_phi / r) d_phi B_z,   d_t B_z = (B_phi / r) d_phi v_z
//   to first order, with no radial derivative, so each radius carries its own
//   wave B_z = sin(m (phi - Omega t)) at the angular phase speed
//   Omega(r) = B_0 / (r^2 sqrt(rho)): one power of r from the field strength
//   and one from the arc length r dphi
// - the grid is a periodic wedge of one azimuthal wavelength, 2 pi / 32, on
//   the annulus 1 <= r <= 2; the rows read lie where the radial boundaries'
//   influence stays out over the run
// - the signed angular phase speed is read row by row from the velocity and
//   from the magnetic field, both ways around, and the l1 error against the
//   exact profile falls at second order under refinement
// - a uniform azimuthal field B_phi = B_1, with no pressure gradient to hold
//   it, accelerates the gas inward at its hoop stress B_1^2 / (rho r)
//
// run: cargo test -p symbi --test nmhd_cyl_rphi_shear_alfven
// =============================================================================

use std::f64::consts::PI;

use symbi::prelude::{CylPlane, Solver};
use symbi::regimes::substrate_newtonian_mhd::NewtonianMhdSubstrateKernelSet;
use symbi::sim::evolve::evolve;
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_geometry::Cylindrical;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::mhd_state::MhdPrim;
use symbi_hydro::newtonian_mhd::NewtonianMhd;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::state::Prim;
use symbi_xpu::{CpuSpace, HostMemory};

type Sim = SimStateGeneric<NewtonianMhd, 2, 3, Cylindrical, IdealGas<f64>, CpuSpace, HostMemory, f64>;

const GAMMA: f64 = 5.0 / 3.0;
const CFL: f64 = 0.4;
const THETA: f64 = 1.5;
const EPS: f64 = 1.0e-6;
const RHO: f64 = 1.0;
const PRE: f64 = 0.3;
const B0: f64 = 1.0;
/// the azimuthal wavenumber; the wedge spans one wavelength
const M: f64 = 32.0;
const R_READ: (f64, f64) = (1.35, 1.65);
/// the phase m Omega t reaches 0.6 pi at r = 1.5 and stays inside (0, pi) on every row read
const T_END: f64 = 0.6 * PI * 1.5 * 1.5 / M;

/// the angular phase speed of the wave at radius `r`, positive
fn omega(r: f64) -> f64 {
    B0 / (r * r * RHO.sqrt())
}

#[derive(Debug)]
struct Measured {
    /// the largest departure over the rows read of the angular phase speed over the exact one
    /// from one, from the velocity and from the magnetic field
    speed_off: [f64; 2],
    /// the angular phase speeds of the innermost and outermost rows read, from the velocity
    ends: [f64; 2],
    /// the smallest amplitude of B_z over the rows read, over the seeded amplitude
    amplitude: f64,
    /// the l1 error of v_z and B_z over the rows read, in units of `EPS`
    l1: f64,
    /// the largest in-plane speed over the rows read, over the alfven speed there
    in_plane: f64,
    divergence: f64,
}

/// the wave running around at `sign` times omega(r), on 3 n radial by n azimuthal cells
fn measure(sign: f64, n: usize, solver: Solver) -> Measured {
    let (nr, wedge) = (3 * n, 2.0 * PI / M);
    let (dr, dphi) = (1.0 / nr as f64, wedge / n as f64);
    let mut sim = Sim::build(NewtonianMhd, IdealGas { gamma: GAMMA }, Cylindrical)
        .cells([nr, n])
        .bounds([1.0, 0.0], [2.0, wedge])
        .boundaries(Boundaries::uniform(BoundaryType::Outflow).axis(1, BoundaryType::Periodic, BoundaryType::Periodic))
        .cfl(CFL)
        .timestepping(Timestepping::Rk2)
        .cyl_plane(CylPlane::RPhi)
        .allocate()
        .expect("sim construction failed")
        .set_initial(move |[r, phi]| {
            // a field perturbation dB_z moves the gas at dv_z = -B_phi dB_z / (rho c) with
            // c = sign B_phi / sqrt(rho)
            let wave = EPS * (M * phi).sin();
            MhdPrim::new(Prim::adiabatic(Density(RHO), Tensor::new([0.0, 0.0, -sign * wave / RHO.sqrt()]), Pressure(PRE)), Tensor::new([0.0, B0 / r, wave]))
        })
        .seed_faces(|axis, [r, _]| if axis == 1 { B0 / r } else { 0.0 })
        .build();
    assert_eq!(sim.geom.axes, [0, 1], "the (r, phi) chart carries components 0 and 1");
    let sub = NewtonianMhdSubstrateKernelSet::<HostMemory, f64, 2>::new(GAMMA, CFL, THETA, &sim.geom.allocated).with_solver(solver).expect("solver/regime mismatch");
    // the fast speed across the field carries the radial boundaries' influence
    let reach = ((GAMMA * PRE + B0 * B0) / RHO).sqrt() * T_END;
    assert!(R_READ.0 - 1.0 > reach + 0.1 && 2.0 - R_READ.1 > reach + 0.1, "the radial boundaries reach the rows read: {reach}");

    evolve(&mut sim, &sub, T_END).expect("evolve failed");
    assert!((sim.time - T_END).abs() < 1.0e-12, "the run stopped at t = {} of {T_END}", sim.time);

    let mhd = sim.fields.mhd.as_ref().expect("magnetized fields");
    // the sine and cosine coefficients along phi of (v_z, B_z) on each radial row, in units of `EPS`
    let mut coefficient = vec![[[0.0; 2]; 2]; nr];
    let mut radius = vec![0.0; nr];
    let mut out = Measured { speed_off: [0.0; 2], ends: [0.0; 2], amplitude: f64::MAX, l1: 0.0, in_plane: 0.0, divergence: 0.0 };
    let mut counted = 0;
    for c in sim.geom.interior.iter() {
        let [r, phi] = sim.geom.cell_coord(c);
        let row = c[0] as usize;
        radius[row] = r;
        let got = [*sim.fields.prim.vel[2].view().at(c) / EPS, *mhd.bcell[2].view().at(c) / EPS];
        for (ff, value) in got.iter().enumerate() {
            coefficient[row][ff][0] += 2.0 / n as f64 * value * (M * phi).sin();
            coefficient[row][ff][1] += 2.0 / n as f64 * value * (M * phi).cos();
        }
        let (r_lo, r_hi) = (r - 0.5 * dr, r + 0.5 * dr);
        let radial = (r_hi * *mhd.bface[0].view().at([c[0] + 1, c[1]]) - r_lo * *mhd.bface[0].view().at(c)) / (r * dr);
        let azimuthal = (*mhd.bface[1].view().at([c[0], c[1] + 1]) - *mhd.bface[1].view().at(c)) / (r * dphi);
        out.divergence = out.divergence.max((radial + azimuthal).abs() * dr / B0);
        if r > R_READ.0 && r < R_READ.1 {
            let exact = (M * (phi - sign * omega(r) * T_END)).sin();
            out.l1 += (got[0] + sign * exact / RHO.sqrt()).abs() + (got[1] - exact).abs();
            let speed = sim.fields.prim.vel[0].view().at(c).abs().max(sim.fields.prim.vel[1].view().at(c).abs());
            out.in_plane = out.in_plane.max(speed / (omega(r) * r));
            counted += 1;
        }
    }
    out.l1 /= counted as f64;
    let read: Vec<usize> = (0..nr).filter(|&row| radius[row] > R_READ.0 && radius[row] < R_READ.1).collect();
    assert!(read.len() >= nr / 4, "{} rows read", read.len());
    for (nth, &row) in read.iter().enumerate() {
        let [v, b] = coefficient[row];
        // v_z = -sign sin(m phi - advance) / sqrt(rho) and B_z = sin(m phi - advance)
        let from_velocity = (sign * v[1]).atan2(-sign * v[0]) / (M * T_END);
        let from_field = (-b[1]).atan2(b[0]) / (M * T_END);
        let want = sign * omega(radius[row]);
        out.speed_off = [out.speed_off[0].max((from_velocity / want - 1.0).abs()), out.speed_off[1].max((from_field / want - 1.0).abs())];
        out.amplitude = out.amplitude.min(b[0].hypot(b[1]));
        if nth == 0 {
            out.ends[0] = from_velocity;
        }
        out.ends[1] = from_velocity;
    }
    out
}

/// the strength of the uniform azimuthal field of the hoop-stress case
const B_HOOP: f64 = 0.5;

/// the gas at rest under a uniform B_phi = `B_HOOP` on `nr` radial cells over t = 0.01, at radii
/// the boundaries leave untouched: the largest departure of v_r from -B^2 t / (rho r) over
/// that value, and the largest speed along phi and z over it
fn hoop(nr: usize, solver: Solver) -> [f64; 2] {
    let t = 0.01;
    let mut sim = Sim::build(NewtonianMhd, IdealGas { gamma: GAMMA }, Cylindrical)
        .cells([nr, 8])
        .bounds([1.0, 0.0], [2.0, 8.0 / nr as f64])
        .boundaries(Boundaries::uniform(BoundaryType::Outflow).axis(1, BoundaryType::Periodic, BoundaryType::Periodic))
        .cfl(CFL)
        .timestepping(Timestepping::Rk2)
        .cyl_plane(CylPlane::RPhi)
        .allocate()
        .expect("sim construction failed")
        .set_initial(|_| MhdPrim::new(Prim::adiabatic(Density(RHO), Tensor::new([0.0; 3]), Pressure(1.0)), Tensor::new([0.0, B_HOOP, 0.0])))
        .seed_faces(|axis, _| if axis == 1 { B_HOOP } else { 0.0 })
        .build();
    let sub = NewtonianMhdSubstrateKernelSet::<HostMemory, f64, 2>::new(GAMMA, CFL, THETA, &sim.geom.allocated).with_solver(solver).expect("solver/regime mismatch");
    let reach = ((GAMMA + B_HOOP * B_HOOP) / RHO).sqrt() * t;
    assert!(0.3 > reach + 0.1, "the radial boundaries reach the cells read: {reach}");
    evolve(&mut sim, &sub, t).expect("evolve failed");
    assert!((sim.time - t).abs() < 1.0e-12, "the run stopped at t = {} of {t}", sim.time);
    let (mut worst, mut counted) = ([0.0_f64; 2], 0);
    for c in sim.geom.interior.iter() {
        let [r, _] = sim.geom.cell_coord(c);
        if r > 1.3 && r < 1.7 {
            let want = -B_HOOP * B_HOOP * t / (RHO * r);
            worst[0] = worst[0].max((*sim.fields.prim.vel[0].view().at(c) / want - 1.0).abs());
            worst[1] = worst[1].max(sim.fields.prim.vel[1].view().at(c).abs().max(sim.fields.prim.vel[2].view().at(c).abs()) / want.abs());
            counted += 1;
        }
    }
    assert!(counted >= 2 * nr, "{counted} cells read");
    worst
}

/// the wave both ways around under one solver with 32 and 64 cells to the wavelength
///
/// the bounds sit above the largest departures measured over the three solvers: the angular
/// phase speed 0.246% and 0.071% off its radius's own, the amplitude 0.99622 and 0.99957, the
/// in-plane speed 2.5e-6 of the alfven speed, the l1 error 0.0063 at 64 cells and falling by
/// 3.8 to 3.95 per halving
fn check(solver: Solver) {
    let mut around = [0.0; 2];
    for sign in [1.0, -1.0] {
        let (coarse, fine) = (measure(sign, 32, solver), measure(sign, 64, solver));
        println!("{solver:?} sign = {sign:+}\n  32: {coarse:?}\n  64: {fine:?}");
        for (m, off, kept) in [(&coarse, 3.5e-3, 0.995), (&fine, 1.1e-3, 0.999)] {
            assert!(m.speed_off[0] < off && m.speed_off[1] < off, "{solver:?} sign = {sign}: angular phase speed off by {:?} from the velocity and the magnetic field", m.speed_off);
            // the rows read span angular speeds a factor (1.65 / 1.35)^2 apart, so one speed
            // on every row fails the row-by-row comparison
            assert!(m.ends.iter().all(|speed| speed * sign > 0.0) && m.ends[0] / m.ends[1] > 1.4, "{solver:?} sign = {sign}: angular speeds {:?} at the two ends of the rows read", m.ends);
            assert!(m.amplitude > kept, "{solver:?} sign = {sign}: amplitude {}", m.amplitude);
            assert!(m.in_plane < 1.0e-5, "{solver:?} sign = {sign}: in-plane speed {} of the alfven speed", m.in_plane);
            assert!(m.divergence < 1.0e-13, "{solver:?} sign = {sign}: face divergence {}", m.divergence);
        }
        assert!(fine.l1 < 0.008 && coarse.l1 / fine.l1 > 3.5, "{solver:?} sign = {sign}: l1 error {} on 32 cells and {} on 64", coarse.l1, fine.l1);
        if sign > 0.0 {
            around = fine.ends;
        } else {
            // the two senses are mirror images, and their speeds agree to 5e-14 at most measured
            for (a, b) in around.iter().zip(fine.ends) {
                assert!((a + b).abs() < 1.0e-10, "{solver:?}: angular speeds {a} one way around and {b} the other");
            }
        }
    }
}

#[test]
fn hlle_carries_the_shear_alfven_wave_at_each_radius_angular_speed() {
    check(Solver::Hlle);
}

#[test]
fn hllc_carries_the_shear_alfven_wave_at_each_radius_angular_speed() {
    check(Solver::Hllc);
}

#[test]
fn hlld_carries_the_shear_alfven_wave_at_each_radius_angular_speed() {
    check(Solver::Hlld);
}

/// the hoop acceleration under one solver: 1.7e-5 of itself off on 64 radial cells and 7.9e-6
/// on 128, with the gas at rest along phi and z
fn check_hoop(solver: Solver) {
    for nr in [64, 128] {
        let [off, transverse] = hoop(nr, solver);
        println!("{solver:?} nr = {nr}: {off:e} {transverse:e}");
        assert!(off < 1.0e-4, "{solver:?}: the hoop acceleration is off by {off} of itself on {nr} cells");
        assert!(transverse < 1.0e-12, "{solver:?}: speed {transverse} along phi or z");
    }
}

#[test]
fn hlle_gives_the_hoop_acceleration_of_a_uniform_azimuthal_field() {
    check_hoop(Solver::Hlle);
}

#[test]
fn hllc_gives_the_hoop_acceleration_of_a_uniform_azimuthal_field() {
    check_hoop(Solver::Hllc);
}

#[test]
fn hlld_gives_the_hoop_acceleration_of_a_uniform_azimuthal_field() {
    check_hoop(Solver::Hlld);
}
