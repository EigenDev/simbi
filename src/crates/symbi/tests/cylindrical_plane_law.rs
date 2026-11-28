// =============================================================================
// cylindrical_plane_law.rs
//
// the plane a two-dimensional cylindrical gas grid declares selects its
// geometry, and the velocity layout selects the slot a sweep reads. a newtonian
// ideal gas with two velocity components on a two-axis cylindrical grid is one
// of two planes:
// - (r, z), axes [0, 2]: the second axis is a length. an acoustic wave along it
//   travels c t in every radial column at any radius, the timestep reads dz,
//   and a gas at rest under a uniform pressure stays at rest, beside the axis
//   and on an annulus, the pressure on the radial faces balancing the hoop term
// - (r, phi), axes [0, 1]: the second axis is an angle. the same disturbance
//   travels c t / r, and the timestep reads the arc r dphi where it is the
//   narrower width
// the two runs share their dimension, their component count and their seed;
// the declared plane alone tells them apart, and each names the kernels it
// dispatches. a two-component cylindrical grid that declares no plane is
// refused before any kernel runs.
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
use symbi_hydro::eos::IdealGas;
use symbi_hydro::newtonian::Newtonian;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::state::Prim;
use symbi_xpu::{CpuSpace, HostMemory};

const GAMMA: f64 = 1.4;
const CFL: f64 = 0.3;
/// radial cells by cells along the second axis, of unit length (or one radian)
const N: [usize; 2] = [8, 64];
const AMPLITUDE: f64 = 0.01;
const T_END: f64 = 0.2;

type Sim<M> = SimStateGeneric<Newtonian, 2, 2, M, IdealGas<f64>, CpuSpace, HostMemory>;
type Store = FieldStore<2, 2, HostMemory, f64>;

fn sound_speed() -> f64 {
    GAMMA.sqrt()
}

/// the walls of a run: the radial pair and the pair across the second axis
fn walls(radial: [BoundaryType; 2], second: BoundaryType) -> Boundaries<2> {
    Boundaries::per_axis([radial, [second, second]])
}

macro_rules! plane {
    ($metric:expr, $plane:expr, $r0:expr, $walls:expr, $seed:expr) => {{
        let builder = Sim::build(Newtonian, IdealGas { gamma: GAMMA }, $metric)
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

/// a right-going acoustic wave along the second axis, uniform along the first
fn wave([_, s]: [f64; 2]) -> Prim<f64, 2> {
    let a = AMPLITUDE * (2.0 * PI * s).sin();
    Prim::adiabatic(Density(1.0 + a), Tensor::new([0.0, sound_speed() * a]), Pressure(1.0 + GAMMA * a))
}

/// a gas at rest under a uniform pressure, its density varying along both axes
fn at_rest([r, s]: [f64; 2]) -> Prim<f64, 2> {
    Prim::adiabatic(Density(1.0 + 0.3 * (2.0 * PI * s).sin() * (PI * r).cos()), Tensor::new([0.0, 0.0]), Pressure(1.0))
}

macro_rules! marched {
    ($sim:expr) => {{
        let mut sim = $sim;
        let k = sim.substrate();
        prime(&mut sim, &k).expect("the seed recovers");
        assert!(march(&mut sim, &k, T_END, 1, |_| ControlFlow::Continue(())).halt.is_none());
        assert_eq!(sim.time.to_bits(), T_END.to_bits(), "the run ends at t = {}", sim.time);
        sim
    }};
}

/// the density of the own cells by radial column: `[column][cell along the second axis]`
fn columns(sim: &Store) -> Vec<Vec<f64>> {
    let lo = [sim.geom.interior.spaces[0].lo, sim.geom.interior.spaces[1].lo];
    (0..N[0]).map(|ii| (0..N[1]).map(|jj| *sim.fields.cons.den.view().at([lo[0] + ii as isize, lo[1] + jj as isize])).collect()).collect()
}

/// the distance the wave's fundamental has moved along the second axis in one column, in units
/// of the axis length: the phase of its first fourier mode against the seed's sin(2 pi s)
fn displacement(column: &[f64]) -> f64 {
    let mean = column.iter().sum::<f64>() / column.len() as f64;
    let (mut re, mut im) = (0.0, 0.0);
    for (jj, rho) in column.iter().enumerate() {
        let s = 2.0 * PI * (jj as f64 + 0.5) / column.len() as f64;
        re += (rho - mean) * s.cos();
        im -= (rho - mean) * s.sin();
    }
    -(im.atan2(re) / (2.0 * PI) + 0.25)
}

/// the largest difference between two runs' densities, cell by cell
fn apart(a: &[Vec<f64>], b: &[Vec<f64>]) -> f64 {
    a.iter().flatten().zip(b.iter().flatten()).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
}

fn names(sim: &Store) -> (String, String) {
    (godunov_kernel_name(sim, "adiabatic"), wave_speed_kernel_name(sim, "iso", EosArm::IdealGamma))
}

#[test]
fn the_declared_plane_selects_the_law_an_acoustic_wave_along_the_second_axis_obeys() {
    let periodic = || walls([BoundaryType::Reflect, BoundaryType::Reflect], BoundaryType::Periodic);
    let travel = sound_speed() * T_END;
    let flat = marched!(plane!(Cartesian, None, 2.0, periodic(), wave));
    let reference = columns(&flat.store);
    let moved = displacement(&reference[0]);
    assert!((moved - travel).abs() < 2.0e-3 && flat.iteration > 50, "the cartesian wave moved {moved} against c t = {travel} in {} steps", flat.iteration);
    for r0 in [2.0, 10.0] {
        // the (r, z) plane: the cartesian wave in every column, at either radius
        let axial = plane!(Cylindrical, Some(CylPlane::Rz), r0, periodic(), wave);
        assert_eq!(axial.geom.axes, [0, 2]);
        assert_eq!(names(&axial.store), ("adiabatic_godunov_stage_cyl_rz_compact_2d".to_string(), "iso_wave_speed_map_cyl_rz_compact_2d".to_string()));
        let axial = marched!(axial);
        let rho = columns(&axial.store);
        let spread = rho.iter().map(|column| apart(std::slice::from_ref(column), &rho[..1])).fold(0.0, f64::max);
        let off = apart(&rho, &reference);
        println!("PLANE LAW (r, z) R0 = {r0}: steps {} (cartesian {}), displacement {:.6}, spread across r {spread:e}, against cartesian {off:e}", axial.iteration, flat.iteration, displacement(&rho[0]));
        // the axial sweep of a state uniform in radius is the cartesian sweep, and the radial
        // sweep balances the uniform pressure on its faces against the hoop term to rounding
        assert!(spread <= 1.0e-12, "R0 = {r0}: the (r, z) density varies across r by {spread:e}");
        assert!(off <= 1.0e-12, "R0 = {r0}: the (r, z) density leaves the cartesian plane's by {off:e}");
        assert_eq!(axial.iteration, flat.iteration, "R0 = {r0}: the (r, z) timestep reads a radius");

        // the (r, phi) plane under the same seed, dimension and component count: the disturbance
        // crosses the arc r dphi, so it has turned through c t / r in the column at radius r
        let disk = plane!(CylindricalRPhi, Some(CylPlane::RPhi), r0, periodic(), wave);
        assert_eq!(disk.geom.axes, [0, 1]);
        assert_eq!(names(&disk.store), ("adiabatic_godunov_stage_cyl_2d".to_string(), "iso_wave_speed_map_cyl_2d".to_string()));
        let disk = marched!(disk);
        let turned: Vec<f64> = columns(&disk.store).iter().map(|column| displacement(column)).collect();
        println!("PLANE LAW (r, phi) R0 = {r0}: steps {}, angle turned by column {turned:?}", disk.iteration);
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
    let rest = |_: [f64; 2]| Prim::adiabatic(Density(1.0), Tensor::new([0.0, 0.0]), Pressure(1.0));
    let (dr, ds) = (1.0 / N[0] as f64, 1.0 / N[1] as f64);
    macro_rules! free_step {
        ($sim:expr) => {{
            let mut sim = $sim;
            let k = sim.substrate();
            prime(&mut sim, &k).expect("the seed recovers");
            k.cfl(&sim.store)
        }};
    }
    let flat = free_step!(plane!(Cartesian, None, 2.0, open(), rest));
    // the narrower width a sound wave crosses, in units of the step: dt c / cfl
    let width = |dt: f64| dt * sound_speed() / CFL;
    assert!((width(flat) / ds - 1.0).abs() < 1.0e-13, "the cartesian step reads the width {} against dz = {ds}", width(flat));
    for r0 in [2.0, 10.0] {
        let axial = free_step!(plane!(Cylindrical, Some(CylPlane::Rz), r0, open(), rest));
        let disk = free_step!(plane!(CylindricalRPhi, Some(CylPlane::RPhi), r0, open(), rest));
        // the innermost cell's arc at its center, against the radial width
        let arc = (r0 + 0.5 * dr) * ds;
        println!("PLANE CFL R0 = {r0}: free step (r, z) {axial:e}, (r, phi) {disk:e}, cartesian {flat:e}; widths read {:e} and {:e}; dz {ds:e}, dr {dr:e}, inner arc {arc:e}", width(axial), width(disk));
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
        let sim = marched!(plane!(Cylindrical, Some(CylPlane::Rz), r0, walls([inner, BoundaryType::Reflect], BoundaryType::Reflect), at_rest));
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
        println!("PLANE REST {name}: steps {}, largest |rho v_r| {:e}, |rho v_z| {:e}, density in [{low}, {high}]", sim.iteration, worst[0], worst[1]);
        // the premise: the density varies, so a pressure that followed it would push the gas
        assert!(high - low > 0.3, "{name}: the density spans [{low}, {high}]");
        // the pressure on a cell's two radial faces, p (A_hi - A_lo) / V, is the hoop term the
        // source adds, formed from the same areas and volume: the two cancel to the rounding of
        // one product and one difference a stage, and the axial faces of a cell are equal
        assert!(worst[0] <= 1.0e-13 && worst[1] <= 1.0e-13, "{name}: the gas at rest gained the momenta {worst:?}");
    }
}

#[test]
#[should_panic(expected = "declares no plane")]
fn a_two_component_cylindrical_grid_that_declares_no_plane_is_refused() {
    let sim = plane!(Cylindrical, None, 2.0, walls([BoundaryType::Reflect, BoundaryType::Reflect], BoundaryType::Periodic), wave);
    let _ = names(&sim.store);
}
