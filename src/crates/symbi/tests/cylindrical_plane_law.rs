// =============================================================================
// cylindrical_plane_law.rs
//
// the plane a two-dimensional cylindrical gas grid declares selects its
// geometry, and the velocity layout selects the slot a sweep reads. a gas with
// two velocity components on a two-axis cylindrical grid is one of two planes:
// - (r, z), axes [0, 2]: the second axis is a length. an acoustic wave along it
//   travels c t in every radial column at any radius, the timestep reads dz,
//   and a gas at rest under a uniform pressure stays at rest, beside the axis
//   and on an annulus, the pressure on the radial faces balancing the hoop term
// - (r, phi), axes [0, 1]: the second axis is an angle. the same disturbance
//   travels c t / r, and the timestep reads the arc r dphi where it is the
//   narrower width
// the two runs share their dimension, their component count and their seed;
// the declared plane alone tells them apart, and each names the kernels it
// dispatches. the three laws hold for the newtonian ideal gas, the isothermal
// gas and the special-relativistic ideal gas, each against its own cartesian
// plane. in single precision the newtonian (r, z) wave stays uniform in radius
// to the rounding the three-component layout shows, and the relativistic and
// isothermal waves to the same rounding beside their double-precision runs. a two-component
// cylindrical grid that declares no plane is refused before any kernel runs.
//
// run: cargo test -p symbi --test cylindrical_plane_law
// =============================================================================
use std::f64::consts::PI;
use std::ops::ControlFlow;

use symbi::prelude::SimSubstrate;
use symbi::regimes::substrate_kernels::{godunov_kernel_name, wave_speed_kernel_name};
use symbi::sim::evolve::KernelSet;
use symbi::sim::grid_march::{march, prime};
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_discretize::EosArm;
use symbi_geometry::{Cartesian, Cylindrical, CylindricalRPhi};
use symbi_hydro::energy::IsoModel;
use symbi_hydro::eos::{IdealGas, Isothermal};
use symbi_hydro::isothermal::IsoNewtonian;
use symbi_hydro::newtonian::Newtonian;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::rhd::Rhd;
use symbi_hydro::state::{Prim, PrimG};
use symbi_xpu::{CpuSpace, HostMemory};

const GAMMA: f64 = 1.4;
const CFL: f64 = 0.3;
/// radial cells by cells along the second axis, of unit length (or one radian)
const N: [usize; 2] = [8, 64];
const AMPLITUDE: f64 = 0.01;
/// the end time of the newtonian wave
const T_NEWTONIAN: f64 = 0.2;
/// the isothermal sound speed
const CS_ISO: f64 = 1.0;

type Store = FieldStore<2, 2, HostMemory, f64>;

/// the newtonian sound speed of the unit state
fn sound_speed() -> f64 {
    GAMMA.sqrt()
}

/// the relativistic sound speed of the unit state: c^2 = gamma p / (rho h) with the specific
/// enthalpy h = 1 + gamma p / ((gamma - 1) rho)
fn relativistic_sound_speed() -> f64 {
    (GAMMA / (1.0 + GAMMA / (GAMMA - 1.0))).sqrt()
}

/// the walls of a run: the radial pair and the pair across the second axis
fn walls(radial: [BoundaryType; 2], second: BoundaryType) -> Boundaries<2> {
    Boundaries::per_axis([radial, [second, second]])
}

/// the density of the own cells by radial column: `[column][cell along the second axis]`
fn columns(sim: &Store) -> Vec<Vec<f64>> {
    let lo = [sim.geom.interior.spaces[0].lo, sim.geom.interior.spaces[1].lo];
    (0..N[0]).map(|ii| (0..N[1]).map(|jj| *sim.fields.cons.den.view().at([lo[0] + ii as isize, lo[1] + jj as isize])).collect()).collect()
}

/// the distance the wave's fundamental has moved along the second axis in one column, in units
/// of the axis length and within half of it: the phase of its first fourier mode against the
/// seed's sin(2 pi s)
fn displacement(column: &[f64]) -> f64 {
    let mean = column.iter().sum::<f64>() / column.len() as f64;
    let (mut re, mut im) = (0.0, 0.0);
    for (jj, rho) in column.iter().enumerate() {
        let s = 2.0 * PI * (jj as f64 + 0.5) / column.len() as f64;
        re += (rho - mean) * s.cos();
        im -= (rho - mean) * s.sin();
    }
    let moved = -(im.atan2(re) / (2.0 * PI) + 0.25);
    moved - moved.round()
}

/// the largest difference between two runs' densities, cell by cell
fn apart(a: &[Vec<f64>], b: &[Vec<f64>]) -> f64 {
    a.iter().flatten().zip(b.iter().flatten()).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
}

/// the three laws of the two planes for one gas. `$regime` and `$eos` build the gas, `$wave`
/// seeds a right-going acoustic wave along the second axis, uniform along the first, of signal
/// speed `$c`, `$uniform` the unit state at rest, and `$rest` a gas at rest under a uniform
/// pressure whose density spans `$span`; the wave runs to `$t_end`. `$godunov` and `$speeds` are the prefixes of the stage and the
/// wave-speed map the gas dispatches
macro_rules! plane_laws {
    ($suite:ident, $regime:ty, $regime_value:expr, $eos:ty, $eos_value:expr, $wave:expr, $uniform:expr, $rest:expr, $span:expr, $c:expr, $t_end:expr, $godunov:literal, $speeds:literal) => {
        mod $suite {
            use super::*;

            type Sim<M> = SimStateGeneric<$regime, 2, 2, M, $eos, CpuSpace, HostMemory>;

            macro_rules! plane {
                ($metric:expr, $plane:expr, $r0:expr, $walls:expr, $seed:expr) => {{
                    let builder = Sim::build($regime_value, $eos_value, $metric)
                        .cells(N)
                        .origin([$r0, 0.0])
                        .spacing([1.0 / N[0] as f64, 1.0 / N[1] as f64])
                        .boundaries($walls)
                        .cfl(CFL)
                        .timestepping(Timestepping::Rk2);
                    let plane: Option<CylPlane> = $plane;
                    let builder = match plane {
                        Some(declared) => builder.cyl_plane(declared),
                        None => builder,
                    };
                    builder.allocate().expect("the plane allocates").set_initial($seed).build()
                }};
            }

            macro_rules! marched {
                ($sim:expr) => {{
                    let mut sim = $sim;
                    let k = sim.substrate();
                    prime(&mut sim, &k).expect("the seed recovers");
                    assert!(march(&mut sim, &k, $t_end, 1, |_| ControlFlow::Continue(())).halt.is_none());
                    assert_eq!(sim.time.to_bits(), ($t_end as f64).to_bits(), "the run ends at t = {}", sim.time);
                    sim
                }};
            }

            fn names(sim: &Store, plane: &str) -> bool {
                let found = (godunov_kernel_name(sim, $godunov), wave_speed_kernel_name(sim, $speeds, EosArm::IdealGamma));
                let expected = (format!("{}_godunov_stage{plane}_2d", $godunov), format!("{}_wave_speed_map{plane}_2d", $speeds));
                println!("PLANE KERNELS {}: {found:?}", stringify!($suite));
                found == expected
            }

            #[test]
            fn the_declared_plane_selects_the_law_an_acoustic_wave_along_the_second_axis_obeys() {
                let periodic = || walls([BoundaryType::Reflect, BoundaryType::Reflect], BoundaryType::Periodic);
                let travel = $c * $t_end;
                let flat = marched!(plane!(Cartesian, None, 2.0, periodic(), $wave));
                let reference = columns(&flat.store);
                let moved = displacement(&reference[0]);
                assert!((moved - travel).abs() < 2.0e-3 && flat.iteration > 50, "the cartesian wave moved {moved} against c t = {travel} in {} steps", flat.iteration);
                for r0 in [2.0, 10.0] {
                    // the (r, z) plane: the cartesian wave in every column, at either radius
                    let axial = plane!(Cylindrical, Some(CylPlane::Rz), r0, periodic(), $wave);
                    assert_eq!(axial.geom.axes, [0, 2]);
                    assert!(names(&axial.store, "_cyl_rz_compact"));
                    let axial = marched!(axial);
                    let rho = columns(&axial.store);
                    let spread = rho.iter().map(|column| apart(std::slice::from_ref(column), &rho[..1])).fold(0.0, f64::max);
                    let off = apart(&rho, &reference);
                    println!("PLANE LAW {} (r, z) R0 = {r0}: steps {} (cartesian {}), displacement {:.6}, spread across r {spread:e}, against cartesian {off:e}", stringify!($suite), axial.iteration, flat.iteration, displacement(&rho[0]));
                    // the axial sweep of a state uniform in radius is the cartesian sweep, and the radial
                    // sweep balances the uniform pressure on its faces against the hoop term to rounding
                    assert!(spread <= 1.0e-12, "R0 = {r0}: the (r, z) density varies across r by {spread:e}");
                    assert!(off <= 1.0e-12, "R0 = {r0}: the (r, z) density leaves the cartesian plane's by {off:e}");
                    assert_eq!(axial.iteration, flat.iteration, "R0 = {r0}: the (r, z) timestep reads a radius");

                    // the (r, phi) plane under the same seed, dimension and component count: the disturbance
                    // crosses the arc r dphi, so it has turned through c t / r in the column at radius r
                    let disk = plane!(CylindricalRPhi, Some(CylPlane::RPhi), r0, periodic(), $wave);
                    assert_eq!(disk.geom.axes, [0, 1]);
                    assert!(names(&disk.store, "_cyl"));
                    let disk = marched!(disk);
                    let turned: Vec<f64> = columns(&disk.store).iter().map(|column| displacement(column)).collect();
                    println!("PLANE LAW {} (r, phi) R0 = {r0}: steps {}, angle turned by column {turned:?}", stringify!($suite), disk.iteration);
                    assert!(turned.windows(2).all(|pair| pair[1] < pair[0]), "R0 = {r0}: the angle turned grows outward: {turned:?}");
                    assert!(turned[0] < 0.6 * travel, "R0 = {r0}: the innermost column turned {} of the axial c t = {travel}", turned[0]);
                    if r0 == 10.0 {
                        // far from the axis the columns shear slowly and each turns its own c t / r
                        for (ii, angle) in turned.iter().enumerate() {
                            let r = r0 + (ii as f64 + 0.5) / N[0] as f64;
                            assert!((angle * r / travel - 1.0).abs() < 0.02, "column {ii} at r = {r} turned {angle} against c t / r = {}", travel / r);
                        }
                    }
                }
            }

            #[test]
            fn the_timestep_reads_the_length_dz_on_the_axial_plane_and_the_arc_on_the_disk() {
                let open = || walls([BoundaryType::Reflect, BoundaryType::Reflect], BoundaryType::Periodic);
                let (dr, ds) = (1.0 / N[0] as f64, 1.0 / N[1] as f64);
                macro_rules! free_step {
                    ($sim:expr) => {{
                        let mut sim = $sim;
                        let k = sim.substrate();
                        prime(&mut sim, &k).expect("the seed recovers");
                        k.cfl(&sim.store)
                    }};
                }
                let flat = free_step!(plane!(Cartesian, None, 2.0, open(), $uniform));
                // the narrower width a sound wave crosses, in units of the step: dt c / cfl
                let width = |dt: f64| dt * $c / CFL;
                assert!((width(flat) / ds - 1.0).abs() < 1.0e-13, "the cartesian step reads the width {} against dz = {ds}", width(flat));
                for r0 in [2.0, 10.0] {
                    let axial = free_step!(plane!(Cylindrical, Some(CylPlane::Rz), r0, open(), $uniform));
                    let disk = free_step!(plane!(CylindricalRPhi, Some(CylPlane::RPhi), r0, open(), $uniform));
                    // the innermost cell's arc at its center, against the radial width
                    let arc = (r0 + 0.5 * dr) * ds;
                    println!("PLANE CFL {} R0 = {r0}: free step (r, z) {axial:e}, (r, phi) {disk:e}, cartesian {flat:e}; widths read {:e} and {:e}; dz {ds:e}, dr {dr:e}, inner arc {arc:e}", stringify!($suite), width(axial), width(disk));
                    assert_eq!(axial.to_bits(), flat.to_bits(), "R0 = {r0}: the (r, z) step {axial:e} against the cartesian {flat:e}");
                    assert!((width(disk) / arc.min(dr) - 1.0).abs() < 1.0e-13, "R0 = {r0}: the (r, phi) step reads the width {} against min(arc {arc}, dr {dr})", width(disk));
                }
                // the premise of the pair: at R0 = 2 the arc limits the disk, at R0 = 10 the radial width does
                assert!((2.0 + 0.5 * dr) * ds < dr && (10.0 + 0.5 * dr) * ds > dr);
            }

            #[test]
            fn a_gas_at_rest_under_a_uniform_pressure_stays_at_rest_on_the_axial_plane() {
                let cases: [(&str, f64, BoundaryType); 2] = [("beside the axis", 0.0, BoundaryType::Axis), ("on an annulus", 2.0, BoundaryType::Reflect)];
                for (name, r0, inner) in cases {
                    let sim = marched!(plane!(Cylindrical, Some(CylPlane::Rz), r0, walls([inner, BoundaryType::Reflect], BoundaryType::Reflect), $rest));
                    assert!(sim.iteration > 10, "{name}: the run took {} steps", sim.iteration);
                    let mut worst = [0.0f64; 2];
                    let (mut low, mut high) = (f64::INFINITY, f64::NEG_INFINITY);
                    for c in sim.geom.interior.iter() {
                        for comp in 0..2 {
                            worst[comp] = worst[comp].max(sim.fields.cons.mom[comp].view().at(c).abs());
                        }
                        let rho = *sim.fields.cons.den.view().at(c);
                        (low, high) = (low.min(rho), high.max(rho));
                    }
                    println!("PLANE REST {} {name}: steps {}, largest |rho v_r| {:e}, |rho v_z| {:e}, density in [{low}, {high}]", stringify!($suite), sim.iteration, worst[0], worst[1]);
                    // the premise: the seed's density spans what the closure lets a uniform pressure hold
                    let span: f64 = $span;
                    assert!((high - low - span).abs() <= 0.1 * span + 1.0e-13, "{name}: the density spans [{low}, {high}] against {span}");
                    // the pressure on a cell's two radial faces, p (A_hi - A_lo) / V, is the hoop term the
                    // source adds, formed from the same areas and volume: the two cancel to the rounding of
                    // one product and one difference a stage, and the axial faces of a cell are equal
                    assert!(worst[0] <= 1.0e-13 && worst[1] <= 1.0e-13, "{name}: the gas at rest gained the momenta {worst:?}");
                }
            }
        }
    };
}

/// a right-going acoustic wave along the second axis, uniform along the first
fn wave([_, s]: [f64; 2]) -> Prim<f64, 2> {
    let a = AMPLITUDE * (2.0 * PI * s).sin();
    Prim::adiabatic(Density(1.0 + a), Tensor::new([0.0, sound_speed() * a]), Pressure(1.0 + GAMMA * a))
}

/// the same wave of the relativistic gas: the velocity carries the relativistic sound speed
fn relativistic_wave([_, s]: [f64; 2]) -> Prim<f64, 2> {
    let a = AMPLITUDE * (2.0 * PI * s).sin();
    Prim::adiabatic(Density(1.0 + a), Tensor::new([0.0, relativistic_sound_speed() * a]), Pressure(1.0 + GAMMA * a))
}

/// the same wave of the isothermal gas, whose pressure follows the density
fn isothermal_wave([_, s]: [f64; 2]) -> PrimG<f64, 2, IsoModel> {
    let a = AMPLITUDE * (2.0 * PI * s).sin();
    PrimG::isothermal(Density(1.0 + a), Tensor::new([0.0, CS_ISO * a]))
}

/// the unit state of the ideal gas at rest
fn uniform(_: [f64; 2]) -> Prim<f64, 2> {
    Prim::adiabatic(Density(1.0), Tensor::new([0.0, 0.0]), Pressure(1.0))
}

/// a gas at rest under a uniform pressure, its density varying along both axes
fn at_rest([r, s]: [f64; 2]) -> Prim<f64, 2> {
    Prim::adiabatic(Density(1.0 + 0.3 * (2.0 * PI * s).sin() * (PI * r).cos()), Tensor::new([0.0, 0.0]), Pressure(1.0))
}

/// the isothermal gas at rest: its pressure c^2 rho is uniform where its density is
fn isothermal_at_rest(_: [f64; 2]) -> PrimG<f64, 2, IsoModel> {
    PrimG::isothermal(Density(1.0), Tensor::new([0.0, 0.0]))
}

plane_laws!(newtonian, Newtonian, Newtonian, IdealGas<f64>, IdealGas { gamma: GAMMA }, wave, uniform, at_rest, 0.56, sound_speed(), T_NEWTONIAN, "adiabatic", "iso");
plane_laws!(isothermal, IsoNewtonian, IsoNewtonian, Isothermal<f64>, Isothermal { cs: CS_ISO }, isothermal_wave, isothermal_at_rest, isothermal_at_rest, 0.0, CS_ISO, 0.25, "iso", "iso");
plane_laws!(relativistic, Rhd, Rhd, IdealGas<f64>, IdealGas { gamma: GAMMA }, relativistic_wave, uniform, at_rest, 0.56, relativistic_sound_speed(), 0.45, "rhd", "rhd");

#[test]
#[should_panic(expected = "declares no plane")]
fn a_two_component_cylindrical_grid_that_declares_no_plane_is_refused() {
    type Sim = SimStateGeneric<Newtonian, 2, 2, Cylindrical, IdealGas<f64>, CpuSpace, HostMemory>;
    let sim = Sim::build(Newtonian, IdealGas { gamma: GAMMA }, Cylindrical)
        .cells(N)
        .origin([2.0, 0.0])
        .spacing([1.0 / N[0] as f64, 1.0 / N[1] as f64])
        .boundaries(walls([BoundaryType::Reflect, BoundaryType::Reflect], BoundaryType::Periodic))
        .cfl(CFL)
        .timestepping(Timestepping::Rk2)
        .allocate()
        .expect("the plane allocates")
        .set_initial(wave)
        .build();
    let _ = godunov_kernel_name(&sim.store, "adiabatic");
}

/// the axial wave on the (r, z) annulus at inner radius `$r0` with fields in `$s` and `$dof`
/// velocity components, marched to `T_NEWTONIAN`: the largest difference of the density between a
/// radial column and the innermost one, and the accepted steps
macro_rules! axial_spread {
    ($s:ty, $dof:literal, $r0:expr) => {{
        type State = SimStateGeneric<Newtonian, 2, $dof, Cylindrical, IdealGas<$s>, CpuSpace, HostMemory, $s>;
        let mut sim = State::build(Newtonian, IdealGas { gamma: GAMMA as $s }, Cylindrical)
            .cells(N)
            .origin([$r0, 0.0])
            .spacing([1.0 / N[0] as f64, 1.0 / N[1] as f64])
            .boundaries(walls([BoundaryType::Reflect, BoundaryType::Reflect], BoundaryType::Periodic))
            .cfl(CFL)
            .timestepping(Timestepping::Rk2)
            .cyl_plane(CylPlane::Rz)
            .allocate()
            .expect("the plane allocates")
            .set_initial(|[_, z]| {
                let a = AMPLITUDE * (2.0 * PI * z).sin();
                // the axial velocity in the slot the layout gives the z coordinate
                let mut v = [0.0 as $s; $dof];
                v[$dof - 1] = (sound_speed() * a) as $s;
                Prim::adiabatic(Density((1.0 + a) as $s), Tensor::new(v), Pressure((1.0 + GAMMA * a) as $s))
            })
            .build();
        let k = sim.substrate();
        prime(&mut sim, &k).expect("the seed recovers");
        assert!(march(&mut sim, &k, T_NEWTONIAN, 1, |_| ControlFlow::Continue(())).halt.is_none());
        assert_eq!(sim.time.to_bits(), T_NEWTONIAN.to_bits());
        let lo = [sim.geom.interior.spaces[0].lo, sim.geom.interior.spaces[1].lo];
        let at = |ii: usize, jj: usize| f64::from(*sim.fields.cons.den.view().at([lo[0] + ii as isize, lo[1] + jj as isize]));
        let mut spread = 0.0f64;
        for jj in 0..N[1] {
            for ii in 1..N[0] {
                spread = spread.max((at(ii, jj) - at(0, jj)).abs());
            }
        }
        (spread, sim.iteration)
    }};
}

#[test]
fn single_precision_holds_the_axial_wave_uniform_in_radius_as_the_swirl_layout_does() {
    for r0 in [2.0, 10.0] {
        let compact64 = axial_spread!(f64, 2, r0);
        let full64 = axial_spread!(f64, 3, r0);
        let compact32 = axial_spread!(f32, 2, r0);
        let full32 = axial_spread!(f32, 3, r0);
        println!("PLANE PRECISION R0 = {r0}: spread across r, (v_r, v_z) f64 {:e} f32 {:e}; (v_r, v_phi, v_z) f64 {:e} f32 {:e}; steps {} {} {} {}", compact64.0, compact32.0, full64.0, full32.0, compact64.1, compact32.1, full64.1, full32.1);
        assert!(compact64.1 > 40 && [compact32.1, full64.1, full32.1].iter().all(|steps| *steps == compact64.1), "R0 = {r0}: the four runs took different step counts");
        // each layout keeps the wave uniform in radius to the rounding of its precision: sixteen
        // epsilon bounds the 1.1e-15 and the 7.2e-7 measured, six of single precision
        for (name, spread, eps) in [("(v_r, v_z) f64", compact64.0, f64::EPSILON), ("(v_r, v_phi, v_z) f64", full64.0, f64::EPSILON), ("(v_r, v_z) f32", compact32.0, f64::from(f32::EPSILON)), ("(v_r, v_phi, v_z) f32", full32.0, f64::from(f32::EPSILON))] {
            assert!(spread <= 16.0 * eps, "R0 = {r0}: {name} varies across r by {spread:e}");
        }
    }
}

/// the axial wave of a gas storing (v_r, v_z) on the (r, z) annulus at inner radius `$r0`, its
/// fields in `$s`, marched to `$t_end`: the density of the own cells by radial column, widened,
/// and the accepted steps. `$seed` builds the cell's state from the wave's amplitude there
macro_rules! compact_wave {
    ($s:ty, $regime:ty, $regime_value:expr, $eos:ty, $eos_value:expr, $seed:expr, $t_end:expr, $r0:expr) => {{
        type State = SimStateGeneric<$regime, 2, 2, Cylindrical, $eos, CpuSpace, HostMemory, $s>;
        let mut sim = State::build($regime_value, $eos_value, Cylindrical)
            .cells(N)
            .origin([$r0, 0.0])
            .spacing([1.0 / N[0] as f64, 1.0 / N[1] as f64])
            .boundaries(walls([BoundaryType::Reflect, BoundaryType::Reflect], BoundaryType::Periodic))
            .cfl(CFL)
            .timestepping(Timestepping::Rk2)
            .cyl_plane(CylPlane::Rz)
            .allocate()
            .expect("the plane allocates")
            .set_initial(|[_, z]| $seed(AMPLITUDE * (2.0 * PI * z).sin()))
            .build();
        let k = sim.substrate();
        prime(&mut sim, &k).expect("the seed recovers");
        assert!(march(&mut sim, &k, $t_end, 1, |_| ControlFlow::Continue(())).halt.is_none());
        assert_eq!(sim.time.to_bits(), ($t_end as f64).to_bits());
        let lo = [sim.geom.interior.spaces[0].lo, sim.geom.interior.spaces[1].lo];
        let rho: Vec<Vec<f64>> = (0..N[0]).map(|ii| (0..N[1]).map(|jj| f64::from(*sim.fields.cons.den.view().at([lo[0] + ii as isize, lo[1] + jj as isize]))).collect()).collect();
        (rho, sim.iteration)
    }};
}

/// the single-precision axial wave of `$regime` beside its double-precision run at two radii:
/// the spread of the density across r in each precision, the distance between the two runs,
/// and their step counts
macro_rules! compact_precision {
    ($name:literal, $regime:ty, $regime_value:expr, $eos:ident, $eos_value:expr, $seed:expr, $t_end:expr) => {{
        for r0 in [2.0, 10.0] {
            let (wide, wide_steps) = compact_wave!(f64, $regime, $regime_value, $eos<f64>, $eos_value, $seed, $t_end, r0);
            let (narrow, narrow_steps) = compact_wave!(f32, $regime, $regime_value, $eos<f32>, $eos_value, $seed, $t_end, r0);
            let spread = |rho: &[Vec<f64>]| rho.iter().map(|column| apart(std::slice::from_ref(column), &rho[..1])).fold(0.0, f64::max);
            let between = apart(&wide, &narrow);
            let moved = (displacement(&wide[0]), displacement(&narrow[0]));
            println!("PLANE PRECISION {} R0 = {r0}: spread across r f64 {:e} f32 {:e}; f32 against f64 {between:e}; displacement {moved:?}; steps {wide_steps} {narrow_steps}", $name, spread(&wide), spread(&narrow));
            assert!(wide_steps > 40 && narrow_steps == wide_steps, "{} R0 = {r0}: the runs took {wide_steps} and {narrow_steps} steps", $name);
            assert!(spread(&wide) <= 16.0 * f64::EPSILON, "{} R0 = {r0}: the f64 density varies across r by {:e}", $name, spread(&wide));
            // each precision keeps the wave uniform in radius to its own rounding: sixteen epsilon
            // bounds the 1.6e-15 and the 8.3e-7 measured, seven of single precision. the two
            // precisions carry one wave: 7.0e-7 apart at most, under the same sixteen
            assert!(spread(&narrow) <= 16.0 * f64::from(f32::EPSILON), "{} R0 = {r0}: the f32 density varies across r by {:e}", $name, spread(&narrow));
            assert!(between <= 16.0 * f64::from(f32::EPSILON), "{} R0 = {r0}: the f32 density leaves the f64 one by {between:e}", $name);
        }
    }};
}

#[test]
fn single_precision_holds_the_relativistic_and_isothermal_axial_waves_uniform_in_radius() {
    let c = relativistic_sound_speed();
    compact_precision!("relativistic", Rhd, Rhd, IdealGas, IdealGas { gamma: GAMMA as _ }, |a: f64| Prim::adiabatic(Density((1.0 + a) as _), Tensor::new([0.0, (c * a) as _]), Pressure((1.0 + GAMMA * a) as _)), 0.45);
    compact_precision!("isothermal", IsoNewtonian, IsoNewtonian, Isothermal, Isothermal { cs: CS_ISO as _ }, |a: f64| PrimG::isothermal(Density((1.0 + a) as _), Tensor::new([0.0, (CS_ISO * a) as _])), 0.25);
}
