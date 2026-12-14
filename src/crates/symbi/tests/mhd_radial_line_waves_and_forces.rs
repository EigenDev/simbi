// =============================================================================
// mhd_radial_line_waves_and_forces.rs
//
// the magnetized gas on the radial line of the cylindrical chart (r, phi, z)
// and of the spherical chart (r, theta, phi) at the equator: one grid axis,
// three vector components, the radial field on the faces and the two
// transverse components at cell centers, on 1 <= r <= 2 with open ends. the
// closures are the newtonian ideal gas, the newtonian isothermal gas and the
// special-relativistic ideal gas.
//
// forces on gas at rest.
// a transverse field B_t(r) acts on gas at rest with the radial force density
//   f = -d_r (p + B_t^2 / 2) - h B_t^2 / r,
// h = 1 for a component whose field lines curve about the axis or the center
// (phi on both charts, theta at the spherical equator) and h = 0 for the
// straight cylindrical z. the gas moves off at f over its inertia: rho for
// the newtonian closures, w + B_t^2 for the relativistic one, w the enthalpy
// density.
// - a uniform curved component feels its hoop stress alone, f = -B^2 / r
// - the current-free B_t = B / r balances its hoop stress against its
//   pressure gradient and stays at rest
// - B_t = B r is held at rest by the gas pressure p = p_0 - (1 + h) B^2 r^2 / 2
//   (the isothermal gas takes rho = p / c_s^2); the cylindrical z component
//   takes the h = 0 pressure, which leaves a curved component unbalanced
// - the cylindrical B_z = B r under uniform pressure feels its pressure
//   gradient alone, f = -B^2 r
// - the divergence-free radial field, B / r on the cylindrical line and
//   B / r^2 on the spherical one, stays at rest and keeps its face values
// the accelerations are read over t = 0.01, before the gas responds, and the
// balances over t = 0.1, on 64 and 128 cells at radii the open ends leave
// untouched.
//
// with the magnetic part of the geometric momentum source scaled by 1.02 the
// hoop acceleration is 2.0e-2 off on every chart and closure.
//
// alfven pulses along the divergence-free radial field B_r = B / r^n, n = 1
// on the cylindrical line and 2 on the spherical one, in gas at rest under
// uniform pressure. a transverse pair (b, v) obeys, to first order, with the
// inertia I(r) of the gas (rho, or w + B_r^2 for the relativistic closure),
//   cylindrical z:    d_t b = (B / r) d_r v,          I d_t v = (B / r) d_r b
//   cylindrical phi:  d_t b = B d_r (v / r),          I d_t v = (B / r^2) d_r (r b)
//   spherical t:      d_t b = (B / r) d_r (v / r),    I d_t v = (B / r^3) d_r (r b)
// (t either theta or phi at the equator). with a = 1 for the first and a = r
// for the others, the pair (a b, v / a) obeys the wave equation with the one
// speed c = B / sqrt(I_0) in the coordinate xi = r^2 / 2, ln r, r when the
// inertia is I_0, I_0 / r^4, I_0 / r^4: every profile a b = f(xi -+ c t),
// v / a = -+ f / sqrt(I_0) is a solution. the density carries the inertia
// profile; the isothermal gas, whose uniform pressure fixes a uniform
// density, runs the cylindrical z pulse alone.
// - a gaussian pulse of amplitude 1e-6 is carried a fixed distance in xi,
//   outward and inward; its signed speed is read from the centroid of the
//   field and of the velocity, with its amplitude and its l1 error against
//   the exact profile, on 128, 256 and 512 cells
// - the pulse moves the cell-centered transverse field through its induction
//   flux and the gas through the term B_n B_t of the momentum flux and the
//   geometric source
//
// the kernel names the radial-line layouts compose are baked: the face flux
// `{regime}_face_flux{solver}_1d_0`, the gas update
// `{regime}_godunov_stage_{cyl,sph}_1d` with the geometric source, and the
// flux-divergence update `rmhd_bcell_godunov_rk2_{cyl,sph}_1d` of the two
// cell-centered components. every radial face of every run is finite and
// bitwise equal to its seeded value at the end.
//
// run: cargo test -p symbi --test mhd_radial_line_waves_and_forces
// =============================================================================

use symbi::prelude::Solver;
use symbi::regimes::substrate_isothermal_mhd::IsothermalMhdSubstrateKernelSet;
use symbi::regimes::substrate_kernels::kernel_exists;
use symbi::regimes::substrate_newtonian_mhd::NewtonianMhdSubstrateKernelSet;
use symbi::regimes::substrate_rmhd::RmhdSubstrateKernelSet;
use symbi::sim::evolve::{KernelSet, evolve};
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_geometry::{Cylindrical, Metric, Spherical};
use symbi_hydro::energy::IsoModel;
use symbi_hydro::eos::{IdealGas, Isothermal};
use symbi_hydro::isothermal_mhd::IsothermalMhd;
use symbi_hydro::mhd_state::{MhdPrim, MhdPrimG};
use symbi_hydro::newtonian_mhd::NewtonianMhd;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::rmhd::Rmhd;
use symbi_hydro::state::{Prim, PrimG};
use symbi_xpu::{CpuSpace, HostMemory};

const GAMMA: f64 = 5.0 / 3.0;
const CS: f64 = 1.0;
const CFL: f64 = 0.4;
const THETA: f64 = 1.5;
/// rho, the three velocity components, p, the three field components
type Row = [f64; 8];

#[derive(Clone, Copy, Debug, PartialEq)]
enum Chart {
    Cylindrical,
    Spherical,
}

impl Chart {
    /// 1 for a transverse component whose field lines curve, 0 for the straight cylindrical z
    fn hoop(self, component: usize) -> f64 {
        if self == Chart::Cylindrical && component == 2 { 0.0 } else { 1.0 }
    }

    /// the power of 1 / r of the divergence-free radial field
    fn radial_power(self) -> i32 {
        if self == Chart::Cylindrical { 1 } else { 2 }
    }

    fn slug(self) -> &'static str {
        if self == Chart::Cylindrical { "cyl" } else { "sph" }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Closure {
    Ideal,
    Isothermal,
    Relativistic,
}

impl Closure {
    /// the field strength B and the central pressure p_0 of the pressure-held fields
    fn scales(self) -> (f64, f64) {
        if self == Closure::Relativistic { (1.0, 6.0) } else { (0.5, 2.0) }
    }

    /// the inertia of gas at rest moving off along r. the relativistic momentum density is
    /// (w + B^2) v - (v . B) B, so a field across the motion adds B^2 to the enthalpy density
    /// and a field along it adds nothing
    fn inertia(self, w: &Row) -> f64 {
        match self {
            Closure::Relativistic => w[0] + GAMMA * w[4] / (GAMMA - 1.0) + w[6] * w[6] + w[7] * w[7],
            _ => w[0],
        }
    }

    /// an upper bound on the signal speed of a state at rest
    fn fastest(self, w: &Row) -> f64 {
        let b2 = w[5] * w[5] + w[6] * w[6] + w[7] * w[7];
        match self {
            Closure::Ideal => ((GAMMA * w[4] + b2) / w[0]).sqrt(),
            Closure::Isothermal => (CS * CS + b2 / w[0]).sqrt(),
            Closure::Relativistic => 1.0,
        }
    }

    fn solvers(self) -> &'static [Solver] {
        if self == Closure::Isothermal { &[Solver::Hlle, Solver::Hlld] } else { &[Solver::Hlle, Solver::Hllc, Solver::Hlld] }
    }

    fn prefix(self) -> &'static str {
        match self {
            Closure::Ideal => "nmhd",
            Closure::Isothermal => "imhd",
            Closure::Relativistic => "rmhd",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Case {
    /// a uniform transverse component under uniform pressure
    Uniform(usize),
    /// the transverse component B / r under uniform pressure
    CurrentFree(usize),
    /// the transverse component B r held by the gas pressure
    Held(usize),
    /// the transverse component B r under uniform pressure
    Gradient(usize),
    /// the divergence-free radial field
    Radial,
}

impl Case {
    fn at(self, closure: Closure, chart: Chart, r: f64) -> Row {
        let (b, p0) = closure.scales();
        let mut w: Row = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
        match self {
            Case::Uniform(component) => w[5 + component] = b,
            Case::CurrentFree(component) => w[5 + component] = b / r,
            Case::Held(component) => {
                w[5 + component] = b * r;
                w[4] = p0 - 0.5 * (1.0 + chart.hoop(component)) * b * b * r * r;
            }
            Case::Gradient(component) => w[5 + component] = b * r,
            Case::Radial => w[5] = b / r.powi(chart.radial_power()),
        }
        if closure == Closure::Isothermal {
            w[0] = w[4] / (CS * CS);
        }
        w
    }

    /// the radial force density on the gas at rest
    fn force(self, closure: Closure, chart: Chart, r: f64) -> f64 {
        let (b, _) = closure.scales();
        match self {
            Case::Uniform(component) => -chart.hoop(component) * b * b / r,
            Case::Gradient(component) => -(1.0 + chart.hoop(component)) * b * b * r,
            _ => 0.0,
        }
    }

    /// the size of each force a balance holds against the other, or of the net force
    fn force_scale(self, closure: Closure, chart: Chart, r: f64) -> f64 {
        let (b, _) = closure.scales();
        match self {
            Case::Uniform(_) => b * b / r,
            Case::CurrentFree(_) => b * b / (r * r * r),
            Case::Held(component) | Case::Gradient(component) => (1.0 + chart.hoop(component)) * b * b * r,
            Case::Radial => (b / r.powi(chart.radial_power())).powi(2) / r,
        }
    }
}

/// the cell radii and states of the radial line of `$regime` on a chart after a time `t`
/// from the state `at(r)`; every radial face, the outer one included, is checked finite and
/// bitwise equal to its seeded value
macro_rules! line_runner {
    ($name:ident, $regime:expr, $regime_ty:ty, $eos_ty:ty, $eos:expr, $param:expr, $kernels:ident, $prim:expr, $has_pressure:literal) => {
        fn $name<M>(chart: M, nr: usize, t: f64, solver: Solver, at: impl Fn(f64) -> Row + Copy + Send + Sync + 'static) -> Vec<(f64, Row)>
        where
            M: Metric<f64, 1> + Metric<f64, 3> + Copy + Send + Sync,
        {
            let mut sim = SimStateGeneric::<$regime_ty, 1, 3, M, $eos_ty, CpuSpace, HostMemory>::build($regime, $eos, chart)
                .cells([nr])
                .bounds([1.0], [2.0])
                .boundaries(Boundaries::uniform(BoundaryType::Outflow))
                .cfl(CFL)
                .timestepping(Timestepping::Rk2)
                .allocate()
                .expect("sim construction failed")
                .set_initial(move |[r]| $prim(at(r)))
                .seed_faces(move |_, [r]| at(r)[5])
                .build();
            assert_eq!(sim.geom.axes, [0], "the line carries the radial component");
            let sub = $kernels::<HostMemory, f64, 1>::new($param, CFL, THETA, &sim.geom.allocated).with_solver(solver).expect("solver/regime mismatch");
            let faces = |sim: &SimStateGeneric<$regime_ty, 1, 3, M, $eos_ty, CpuSpace, HostMemory>| -> Vec<([isize; 1], f64)> {
                let mhd = sim.fields.mhd.as_ref().expect("magnetized fields");
                sim.geom.interior.extend(0, 0, 1).iter().map(|c| (c, *mhd.bface[0].view().at(c))).collect()
            };
            let seeded = faces(&sim);
            evolve(&mut sim, &sub, t).expect("evolve failed");
            assert!((sim.time - t).abs() < 1.0e-12, "the run stopped at t = {} of {t}", sim.time);
            sub.c2p(&sim);
            let evolved = faces(&sim);
            assert!(!seeded.is_empty() && seeded.len() == evolved.len(), "the line has radial faces");
            for ((face, before), (_, after)) in seeded.iter().zip(&evolved) {
                assert!(before.is_finite() && after.is_finite() && before.to_bits() == after.to_bits(), "the radial face {face:?} held {before:?} at the start and {after:?} at the end");
            }
            let mhd = sim.fields.mhd.as_ref().expect("magnetized fields");
            sim.geom
                .interior
                .iter()
                .map(|c| {
                    let v: [f64; 3] = std::array::from_fn(|kk| *sim.fields.prim.vel[kk].view().at(c));
                    let b: [f64; 3] = std::array::from_fn(|kk| *mhd.bcell[kk].view().at(c));
                    let rho = *sim.fields.prim.rho.view().at(c);
                    let p = if $has_pressure { *sim.fields.prim.pre_field().expect("prim.pre").view().at(c) } else { CS * CS * rho };
                    (sim.geom.cell_coord(c)[0], [rho, v[0], v[1], v[2], p, b[0], b[1], b[2]])
                })
                .collect()
        }
    };
}

fn ideal_prim(w: Row) -> MhdPrim<f64, 3> {
    MhdPrim::new(Prim::adiabatic(Density(w[0]), Tensor::new([w[1], w[2], w[3]]), Pressure(w[4])), Tensor::new([w[5], w[6], w[7]]))
}

fn isothermal_prim(w: Row) -> MhdPrimG<f64, 3, IsoModel> {
    MhdPrimG::<f64, 3, IsoModel>::new(PrimG::isothermal(Density(w[0]), Tensor::new([w[1], w[2], w[3]])), Tensor::new([w[5], w[6], w[7]]))
}

line_runner!(ideal_line, NewtonianMhd, NewtonianMhd, IdealGas<f64>, IdealGas { gamma: GAMMA }, GAMMA, NewtonianMhdSubstrateKernelSet, ideal_prim, true);
line_runner!(isothermal_line, IsothermalMhd, IsothermalMhd, Isothermal<f64>, Isothermal { cs: CS }, CS, IsothermalMhdSubstrateKernelSet, isothermal_prim, false);
line_runner!(relativistic_line, Rmhd, Rmhd, IdealGas<f64>, IdealGas { gamma: GAMMA }, GAMMA, RmhdSubstrateKernelSet, ideal_prim, true);

fn line(closure: Closure, chart: Chart, nr: usize, t: f64, solver: Solver, at: impl Fn(f64) -> Row + Copy + Send + Sync + 'static) -> Vec<(f64, Row)> {
    match (closure, chart) {
        (Closure::Ideal, Chart::Cylindrical) => ideal_line(Cylindrical, nr, t, solver, at),
        (Closure::Ideal, Chart::Spherical) => ideal_line(Spherical, nr, t, solver, at),
        (Closure::Isothermal, Chart::Cylindrical) => isothermal_line(Cylindrical, nr, t, solver, at),
        (Closure::Isothermal, Chart::Spherical) => isothermal_line(Spherical, nr, t, solver, at),
        (Closure::Relativistic, Chart::Cylindrical) => relativistic_line(Cylindrical, nr, t, solver, at),
        (Closure::Relativistic, Chart::Spherical) => relativistic_line(Spherical, nr, t, solver, at),
    }
}

#[derive(Debug)]
struct Pushed {
    /// the largest departure of the radial velocity from `force / inertia * t`, over the force
    /// scale over the inertia times `t`
    off: f64,
    /// the largest transverse speed over the same scale
    transverse: f64,
}

/// the gas of one case after `t` on `nr` cells, read at 1.3 < r < 1.7
fn pushed(closure: Closure, chart: Chart, case: Case, nr: usize, t: f64, solver: Solver) -> Pushed {
    let at = move |r: f64| case.at(closure, chart, r);
    // the fastest signal of the seeded state bounds the reach of the open ends
    let fastest = (0..=100).map(|ii| closure.fastest(&at(1.0 + 0.01 * ii as f64))).fold(0.0, f64::max);
    assert!(0.3 > fastest * t + 0.1, "the open ends reach the cells read: {} in {t}", fastest * t);
    let rows = line(closure, chart, nr, t, solver, at);
    let mut out = Pushed { off: 0.0, transverse: 0.0 };
    let mut counted = 0;
    for (r, w) in rows {
        if r > 1.3 && r < 1.7 {
            let inertia = closure.inertia(&at(r));
            let scale = case.force_scale(closure, chart, r) / inertia * t;
            out.off = out.off.max((w[1] - case.force(closure, chart, r) / inertia * t).abs() / scale);
            out.transverse = out.transverse.max(w[2].abs().max(w[3].abs()) / scale);
            counted += 1;
        }
    }
    assert!(counted >= nr / 4, "{counted} cells read");
    out
}

/// the cases of a chart: the accelerated ones and the ones at rest
fn cases(chart: Chart) -> (Vec<Case>, Vec<Case>) {
    match chart {
        Chart::Cylindrical => (vec![Case::Uniform(1), Case::Gradient(2)], vec![Case::CurrentFree(1), Case::Held(1), Case::Held(2), Case::Radial]),
        Chart::Spherical => (vec![Case::Uniform(1), Case::Uniform(2)], vec![Case::CurrentFree(1), Case::CurrentFree(2), Case::Held(1), Case::Held(2), Case::Radial]),
    }
}

/// every case of a chart under every solver the closure admits
///
/// the bounds sit above the largest departures measured over the closures, charts and solvers.
/// the accelerated gas moves at its predicted rate to 4.3e-5 of it on either grid; over
/// t = 0.01 the response of the gas, which the grid leaves unchanged, is the larger part of
/// that. each balance holds the gas to 7.7e-5 of either balanced force on 128 cells, 3.8 times
/// less than on 64 or better. no transverse velocity appears, and the runner compares every
/// radial face with its seed
fn check(closure: Closure, chart: Chart) {
    let (prefix, slug) = (closure.prefix(), chart.slug());
    let mut names = vec![format!("{prefix}_godunov_stage_{slug}_1d"), format!("rmhd_bcell_godunov_rk2_{slug}_1d")];
    names.extend(closure.solvers().iter().map(|solver| format!("{prefix}_face_flux{}_1d_0", solver.kernel_suffix())));
    for name in names {
        assert!(kernel_exists(&name), "{name} is baked");
    }
    let (accelerated, at_rest) = cases(chart);
    for &solver in closure.solvers() {
        let label = format!("{closure:?} {chart:?} {solver:?}");
        for &case in &accelerated {
            for nr in [64, 128] {
                let got = pushed(closure, chart, case, nr, 0.01, solver);
                println!("{label} {case:?} nr = {nr}: {got:?}");
                assert!(got.off < 1.0e-4, "{label} {case:?}: the acceleration is off by {} of itself on {nr} cells", got.off);
                assert!(got.transverse < 1.0e-12, "{label} {case:?}: transverse speed {}", got.transverse);
            }
        }
        for &case in &at_rest {
            let (coarse, fine) = (pushed(closure, chart, case, 64, 0.1, solver), pushed(closure, chart, case, 128, 0.1, solver));
            println!("{label} {case:?}: {coarse:?} {fine:?}");
            assert!(fine.off < 1.0e-4 && coarse.off > 3.0 * fine.off, "{label} {case:?}: net force {} of the balanced forces on 64 cells and {} on 128", coarse.off, fine.off);
            for got in [&coarse, &fine] {
                assert!(got.transverse < 1.0e-12, "{label} {case:?}: transverse speed {}", got.transverse);
            }
        }
    }
}

const EPS: f64 = 1.0e-6;

/// a transverse polarization on a radial line
#[derive(Clone, Copy, Debug, PartialEq)]
enum Mode {
    CylindricalAxial,
    CylindricalAzimuthal,
    /// the spherical line's theta (1) or phi (2) component
    Spherical(usize),
}

impl Mode {
    fn chart(self) -> Chart {
        if let Mode::Spherical(_) = self { Chart::Spherical } else { Chart::Cylindrical }
    }

    fn component(self) -> usize {
        match self {
            Mode::CylindricalAxial => 2,
            Mode::CylindricalAzimuthal => 1,
            Mode::Spherical(component) => component,
        }
    }

    /// the coordinate the pulse moves along at one speed
    fn xi(self, r: f64) -> f64 {
        match self {
            Mode::CylindricalAxial => 0.5 * r * r,
            Mode::CylindricalAzimuthal => r.ln(),
            Mode::Spherical(_) => r,
        }
    }

    /// d xi / d r
    fn slope(self, r: f64) -> f64 {
        match self {
            Mode::CylindricalAxial => r,
            Mode::CylindricalAzimuthal => 1.0 / r,
            Mode::Spherical(_) => 1.0,
        }
    }

    /// the factor a: a b and v / a keep their profile
    fn lever(self, r: f64) -> f64 {
        if self == Mode::CylindricalAxial { 1.0 } else { r }
    }

    /// the inertia profile over I_0
    fn inertia_profile(self, r: f64) -> f64 {
        if self == Mode::CylindricalAxial { 1.0 } else { r.powi(-4) }
    }

    /// the pulse's starting place in xi, its width and the distance it is carried
    fn pulse(self) -> (f64, f64, f64) {
        match self {
            Mode::CylindricalAxial => (1.25, 0.06, 0.3),
            Mode::CylindricalAzimuthal => (0.4, 0.03, 0.15),
            Mode::Spherical(_) => (1.5, 0.05, 0.25),
        }
    }
}

/// the radial field strength B, the inertia I_0 and the uniform pressure of a closure's medium
fn medium(closure: Closure) -> (f64, f64, f64) {
    match closure {
        Closure::Ideal => (1.0, 1.0, 0.5),
        Closure::Isothermal => (1.0, 1.0, CS * CS),
        Closure::Relativistic => (1.0, 8.0, 0.05),
    }
}

/// the pulse speed in xi
fn pulse_speed(closure: Closure) -> f64 {
    let (b, i0, _) = medium(closure);
    b / i0.sqrt()
}

/// the exact pulse of a mode running toward `sign` r, at radius `r` and time `t`
fn pulse_at(closure: Closure, mode: Mode, sign: f64, r: f64, t: f64) -> Row {
    let (b, i0, p) = medium(closure);
    let (start, width, _) = mode.pulse();
    let radial = b / r.powi(mode.chart().radial_power());
    let inertia = i0 * mode.inertia_profile(r);
    let rho = if closure == Closure::Relativistic { inertia - radial * radial - GAMMA * p / (GAMMA - 1.0) } else { inertia };
    let profile = EPS * (-((mode.xi(r) - start - sign * pulse_speed(closure) * t) / width).powi(2)).exp();
    let mut w: Row = [rho, 0.0, 0.0, 0.0, p, radial, 0.0, 0.0];
    w[5 + mode.component()] = profile / mode.lever(r);
    w[1 + mode.component()] = -sign * profile * mode.lever(r) / i0.sqrt();
    w
}

#[derive(Debug)]
struct Waved {
    /// the departure of the signed speed from the exact one, over it, from the centroid in xi
    /// of the field and of the velocity
    speed_off: [f64; 2],
    /// the largest a b and v sqrt(I_0) / a over the starting amplitude
    amplitude: [f64; 2],
    /// the l1 error of a b and v sqrt(I_0) / a in xi over the l1 norm of the exact pulse
    l1: f64,
    /// the largest size of the other transverse component of the field and of the velocity,
    /// over the amplitude
    stray: f64,
}

/// one pulse carried its distance on `nr` cells
fn waved(closure: Closure, mode: Mode, sign: f64, nr: usize, solver: Solver) -> Waved {
    let (_, i0, _) = medium(closure);
    let (start, _, travel) = mode.pulse();
    let (c, component, other) = (sign * pulse_speed(closure), mode.component(), 3 - mode.component());
    let t = travel / c.abs();
    let density = (0..=100).map(|ii| pulse_at(closure, mode, sign, 1.0 + 0.01 * ii as f64, 0.0)[0]).fold(f64::INFINITY, f64::min);
    assert!(density > 0.05, "the medium keeps a positive density: {density}");
    let rows = line(closure, mode.chart(), nr, t, solver, move |r| pulse_at(closure, mode, sign, r, 0.0));
    let mut out = Waved { speed_off: [0.0; 2], amplitude: [0.0; 2], l1: 0.0, stray: 0.0 };
    // sums over the cells in the measure d xi: the pulse's weight, its first moment, and the
    // l1 error and norm
    let (mut weight, mut moment, mut error, mut norm) = ([0.0; 2], [0.0; 2], 0.0, 0.0);
    for (r, w) in rows {
        let (lever, measure, exact) = (mode.lever(r), mode.slope(r), pulse_at(closure, mode, sign, r, t));
        // a b, and v sqrt(I_0) / a with the sign that makes it the same profile
        let read = |w: &Row| [w[5 + component] * lever, -sign * w[1 + component] * i0.sqrt() / lever];
        let (got, want) = (read(&w), read(&exact));
        for kk in 0..2 {
            weight[kk] += got[kk] * got[kk] * measure;
            moment[kk] += got[kk] * got[kk] * measure * mode.xi(r);
            out.amplitude[kk] = out.amplitude[kk].max(got[kk].abs() / EPS);
            error += (got[kk] - want[kk]).abs() * measure;
            norm += want[kk].abs() * measure;
        }
        out.stray = out.stray.max(w[5 + other].abs().max(w[1 + other].abs()) / EPS);
    }
    for kk in 0..2 {
        out.speed_off[kk] = ((moment[kk] / weight[kk] - start) / t - c) / c;
    }
    out.l1 = error / norm;
    out
}

/// the modes a closure's medium admits
fn modes(closure: Closure) -> &'static [Mode] {
    if closure == Closure::Isothermal { &[Mode::CylindricalAxial] } else { &[Mode::CylindricalAxial, Mode::CylindricalAzimuthal, Mode::Spherical(1), Mode::Spherical(2)] }
}

/// every pulse of a closure, outward and inward, under every solver it admits
///
/// the bounds sit above the largest departures measured over the closures, modes, directions
/// and solvers: the signed speed 5.7e-3, 2.3e-3 and 6.3e-4 off on 128, 256 and 512 cells, the
/// same from the field and from the velocity to within 1e-3; the amplitude 0.834, 0.937 and
/// 0.978 at least; the l1 error 9.4e-3 on 512 cells, falling 3.1 times or more from 128 to
/// 256 and 3.4 or more from 256 to 512. the other transverse component stays at zero. with
/// the gas divergence in place of the curl of a curved component the pulse keeps its speed
/// and changes its amplitude as r^(-1/2), an l1 error of 0.14 to 0.17 on every grid
fn check_waves(closure: Closure) {
    for &solver in closure.solvers() {
        for &mode in modes(closure) {
            for sign in [1.0, -1.0] {
                let label = format!("{closure:?} {solver:?} {mode:?} toward {sign:+}");
                let runs = [128, 256, 512].map(|nr| waved(closure, mode, sign, nr, solver));
                println!("{label}\n  128: {:?}\n  256: {:?}\n  512: {:?}", runs[0], runs[1], runs[2]);
                for (m, off, kept) in [(&runs[0], 8.0e-3, 0.82), (&runs[1], 3.0e-3, 0.93), (&runs[2], 9.0e-4, 0.975)] {
                    assert!(m.speed_off.iter().all(|x| x.abs() < off), "{label}: signed speed off by {:?} from the field and the velocity", m.speed_off);
                    assert!(m.amplitude.iter().all(|&x| x > kept && x < 1.0 + 1.0e-6), "{label}: amplitudes {:?}", m.amplitude);
                    assert!(m.stray < 1.0e-12, "{label}: the other transverse component reaches {} of the amplitude", m.stray);
                }
                assert!(runs[2].l1 < 0.011 && runs[0].l1 > 3.0 * runs[1].l1 && runs[1].l1 > 3.3 * runs[2].l1, "{label}: l1 errors {}, {}, {}", runs[0].l1, runs[1].l1, runs[2].l1);
            }
        }
    }
}

#[test]
fn the_newtonian_ideal_gas_carries_alfven_pulses_along_the_radial_lines() {
    check_waves(Closure::Ideal);
}

#[test]
fn the_isothermal_gas_carries_the_axial_alfven_pulse_along_the_cylindrical_line() {
    check_waves(Closure::Isothermal);
}

#[test]
fn the_relativistic_gas_carries_alfven_pulses_along_the_radial_lines() {
    check_waves(Closure::Relativistic);
}

#[test]
fn the_cases_are_unbalanced_where_stated_and_tell_the_components_apart() {
    for closure in [Closure::Ideal, Closure::Isothermal, Closure::Relativistic] {
        let (b, _) = closure.scales();
        for chart in [Chart::Cylindrical, Chart::Spherical] {
            let (accelerated, at_rest) = cases(chart);
            assert!(accelerated.iter().all(|case| case.force(closure, chart, 1.5) < -0.1 * b * b), "{closure:?} {chart:?}: every accelerated case has a net force");
            assert!(at_rest.iter().all(|case| case.force(closure, chart, 1.5) == 0.0));
        }
        // the pressure that holds the straight axial field leaves a curved one with half its
        // force unbalanced
        let (axial, curved) = (Case::Held(2).at(closure, Chart::Cylindrical, 1.5), Case::Held(1).at(closure, Chart::Cylindrical, 1.5));
        assert!((axial[4] - curved[4] - 0.5 * b * b * 2.25).abs() < 1.0e-14, "pressures {} and {}", axial[4], curved[4]);
    }
}

#[test]
fn the_newtonian_ideal_gas_on_the_cylindrical_line() {
    check(Closure::Ideal, Chart::Cylindrical);
}

#[test]
fn the_newtonian_ideal_gas_on_the_spherical_line() {
    check(Closure::Ideal, Chart::Spherical);
}

#[test]
fn the_isothermal_gas_on_the_cylindrical_line() {
    check(Closure::Isothermal, Chart::Cylindrical);
}

#[test]
fn the_isothermal_gas_on_the_spherical_line() {
    check(Closure::Isothermal, Chart::Spherical);
}

#[test]
fn the_relativistic_gas_on_the_cylindrical_line() {
    check(Closure::Relativistic, Chart::Cylindrical);
}

#[test]
fn the_relativistic_gas_on_the_spherical_line() {
    check(Closure::Relativistic, Chart::Spherical);
}
