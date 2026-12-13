// =============================================================================
// mhd_radial_line_forces.rs
//
// the magnetized gas on the radial line of the cylindrical chart (r, phi, z)
// and of the spherical chart (r, theta, phi) at the equator: one grid axis,
// three vector components, the radial field on the faces and the two
// transverse components at cell centers. each closure runs the same set of
// closed-form fields on the annulus 1 <= r <= 2 from gas at rest:
// newtonian ideal gas, newtonian isothermal gas, special-relativistic ideal
// gas.
//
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
// hoop acceleration is 2.0e-2 off on every chart and closure. the gas stays
// at rest or barely moves, so the induction flux of the transverse components
// is outside this claim.
//
// the line dispatches the face flux `{regime}_face_flux{solver}_1d_0`, the
// gas update `{regime}_godunov_stage_{cyl,sph}_1d` with the geometric source,
// and the flux-divergence update `rmhd_bcell_godunov_rk2_{cyl,sph}_1d` of the
// two cell-centered components.
//
// run: cargo test -p symbi --test mhd_radial_line_forces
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
/// from the state `at(r)`, together with the largest change of a radial face value
macro_rules! line_runner {
    ($name:ident, $regime:expr, $regime_ty:ty, $eos_ty:ty, $eos:expr, $param:expr, $kernels:ident, $prim:expr, $has_pressure:literal) => {
        fn $name<M>(chart: M, nr: usize, t: f64, solver: Solver, at: impl Fn(f64) -> Row + Copy + Send + Sync + 'static) -> (Vec<(f64, Row)>, f64)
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
            let faces = |sim: &SimStateGeneric<$regime_ty, 1, 3, M, $eos_ty, CpuSpace, HostMemory>| -> Vec<f64> {
                let mhd = sim.fields.mhd.as_ref().expect("magnetized fields");
                sim.geom.interior.extend(0, 0, 1).iter().map(|c| *mhd.bface[0].view().at(c)).collect()
            };
            let seeded = faces(&sim);
            evolve(&mut sim, &sub, t).expect("evolve failed");
            assert!((sim.time - t).abs() < 1.0e-12, "the run stopped at t = {} of {t}", sim.time);
            sub.c2p(&sim);
            let moved = seeded.iter().zip(faces(&sim)).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
            let mhd = sim.fields.mhd.as_ref().expect("magnetized fields");
            let rows = sim
                .geom
                .interior
                .iter()
                .map(|c| {
                    let v: [f64; 3] = std::array::from_fn(|kk| *sim.fields.prim.vel[kk].view().at(c));
                    let b: [f64; 3] = std::array::from_fn(|kk| *mhd.bcell[kk].view().at(c));
                    let rho = *sim.fields.prim.rho.view().at(c);
                    let p = if $has_pressure { *sim.fields.prim.pre_field().expect("prim.pre").view().at(c) } else { CS * CS * rho };
                    (sim.geom.cell_coord(c)[0], [rho, v[0], v[1], v[2], p, b[0], b[1], b[2]])
                })
                .collect();
            (rows, moved)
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

fn line(closure: Closure, chart: Chart, nr: usize, t: f64, solver: Solver, at: impl Fn(f64) -> Row + Copy + Send + Sync + 'static) -> (Vec<(f64, Row)>, f64) {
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
    /// the largest change of a radial face value
    faces: f64,
}

/// the gas of one case after `t` on `nr` cells, read at 1.3 < r < 1.7
fn pushed(closure: Closure, chart: Chart, case: Case, nr: usize, t: f64, solver: Solver) -> Pushed {
    let at = move |r: f64| case.at(closure, chart, r);
    // the fastest signal of the seeded state bounds the reach of the open ends
    let fastest = (0..=100).map(|ii| closure.fastest(&at(1.0 + 0.01 * ii as f64))).fold(0.0, f64::max);
    assert!(0.3 > fastest * t + 0.1, "the open ends reach the cells read: {} in {t}", fastest * t);
    let (rows, faces) = line(closure, chart, nr, t, solver, at);
    let mut out = Pushed { off: 0.0, transverse: 0.0, faces };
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
/// less than on 64 or better. no transverse velocity and no change of a radial face value
/// appear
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
                assert!(got.transverse < 1.0e-12 && got.faces == 0.0, "{label} {case:?}: transverse speed {} and face change {}", got.transverse, got.faces);
            }
        }
        for &case in &at_rest {
            let (coarse, fine) = (pushed(closure, chart, case, 64, 0.1, solver), pushed(closure, chart, case, 128, 0.1, solver));
            println!("{label} {case:?}: {coarse:?} {fine:?}");
            assert!(fine.off < 1.0e-4 && coarse.off > 3.0 * fine.off, "{label} {case:?}: net force {} of the balanced forces on 64 cells and {} on 128", coarse.off, fine.off);
            for got in [&coarse, &fine] {
                assert!(got.transverse < 1.0e-12 && got.faces == 0.0, "{label} {case:?}: transverse speed {} and face change {}", got.transverse, got.faces);
            }
        }
    }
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
