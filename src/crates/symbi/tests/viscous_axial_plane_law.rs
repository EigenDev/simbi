// =============================================================================
// viscous_axial_plane_law.rs
//
// the constant-nu viscous operator of a gas storing (v_r, v_z) on the
// cylindrical (r, z) plane, whose second axis is a length:
// - a damped acoustic wave along z, uniform in radius, equals the cartesian
//   plane's at two radii in the same steps, for the newtonian ideal gas and
//   the isothermal gas. its only stress is the axial normal one, the cartesian
//   (4/3) nu rho dv_z/dz, and the viscous timestep cap reads min(dr, dz); the
//   cap binds, the viscous run taking more steps than the inviscid one
// - a shear v_r = V sin(2 pi z) decays at nu k^2 with k = 2 pi at any radius of
//   the annulus, as on the cartesian plane, and the free viscous timestep is
//   0.1 dz^2 / nu at any radius. the same rows on the (r, phi) disk vary along
//   an arc: their shear decays at nu (k / r)^2 and the isothermal disk's
//   timestep reads min(dr, r dphi)
// - an axial flow v_z = Omega r diffuses across radius: one application of
//   the operator adds dt nu rho Omega / r to the axial momentum, the
//   divergence (1/r) d(r nu rho dv_z/dr)/dr of the axisymmetric section, and
//   dt 2 nu rho Omega^2 to the total energy, and leaves the radial momentum.
//   the same rows on the (r, phi) disk are rigid rotation, which the disk's
//   operator leaves alone
// - a pulse with radial and axial motion beside the axis evolves as the
//   three-component gas with a vanishing azimuthal velocity does, whose
//   operator carries all three momenta of the section
//
// run: cargo test -p symbi --test viscous_axial_plane_law
// =============================================================================
use std::f64::consts::PI;

use symbi::prelude::SimSubstrate;
use symbi::sim::evolve::evolve;
use symbi::sim::state::*;
use symbi::sim::substrate_seam::{KernelSet, WithViscosity};
use symbi_algebra::Tensor;
use symbi_geometry::{Cartesian, Cylindrical, CylindricalRPhi};
use symbi_hydro::energy::IsoModel;
use symbi_hydro::eos::{IdealGas, Isothermal};
use symbi_hydro::isothermal::IsoNewtonian;
use symbi_hydro::newtonian::Newtonian;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::state::{Prim, PrimG};
use symbi_xpu::{CpuSpace, HostMemory};

const GAMMA: f64 = 1.4;
const CFL: f64 = 0.3;
const NU: f64 = 0.01;
/// radial cells by cells along the second axis, of unit length
const N: [usize; 2] = [8, 64];
const AMPLITUDE: f64 = 0.01;
const T_END: f64 = 0.2;

/// the walls of a run: the radial pair and the pair across the second axis
fn walls(radial: [BoundaryType; 2], second: BoundaryType) -> Boundaries<2> {
    Boundaries::per_axis([radial, [second, second]])
}

/// the own cells of one field, the radial index outermost
macro_rules! own {
    ($sim:expr, $field:expr) => {{
        let sim = &$sim;
        let field = $field;
        let lo = [sim.geom.interior.spaces[0].lo, sim.geom.interior.spaces[1].lo];
        let n = [sim.geom.interior.spaces[0].hi - lo[0], sim.geom.interior.spaces[1].hi - lo[1]];
        (0..n[0]).map(|ii| (0..n[1]).map(|jj| *field.view().at([lo[0] + ii, lo[1] + jj])).collect::<Vec<f64>>()).collect::<Vec<Vec<f64>>>()
    }};
}

/// the largest difference between two fields, cell by cell
fn apart(a: &[Vec<f64>], b: &[Vec<f64>]) -> f64 {
    assert_eq!((a.len(), a[0].len()), (b.len(), b[0].len()));
    a.iter().flatten().zip(b.iter().flatten()).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
}

/// a run of the wave on `$metric` to `T_END` under the viscosity `$nu`: the density by radial
/// column and the accepted steps
macro_rules! wave_run {
    ($regime:ty, $regime_value:expr, $eos:ty, $eos_value:expr, $metric:expr, $plane:expr, $r0:expr, $seed:expr, $nu:expr) => {{
        type Sim<M> = SimStateGeneric<$regime, 2, 2, M, $eos, CpuSpace, HostMemory>;
        let builder = Sim::build($regime_value, $eos_value, $metric)
            .cells(N)
            .origin([$r0, 0.0])
            .spacing([1.0 / N[0] as f64, 1.0 / N[1] as f64])
            .boundaries(walls([BoundaryType::Reflect, BoundaryType::Reflect], BoundaryType::Periodic))
            .cfl(CFL)
            .timestepping(Timestepping::Rk2);
        let plane: Option<CylPlane> = $plane;
        let builder = match plane {
            Some(declared) => builder.cyl_plane(declared),
            None => builder,
        };
        let mut sim = builder.allocate().expect("the plane allocates").set_initial($seed).build();
        let k = sim.substrate().with_viscosity($nu);
        evolve(&mut sim, &k, T_END).expect("the wave evolves");
        assert_eq!(sim.time.to_bits(), T_END.to_bits());
        (own!(sim, &sim.fields.cons.den), sim.iteration)
    }};
}

macro_rules! damped_wave_law {
    ($name:ident, $regime:ty, $regime_value:expr, $eos:ty, $eos_value:expr, $seed:expr) => {
        #[test]
        fn $name() {
            let (flat, flat_steps) = wave_run!($regime, $regime_value, $eos, $eos_value, Cartesian, None, 2.0, $seed, NU);
            let (ideal, ideal_steps) = wave_run!($regime, $regime_value, $eos, $eos_value, Cartesian, None, 2.0, $seed, 0.0);
            let damped = apart(&flat, &ideal);
            let amplitude = |rho: &[Vec<f64>]| (rho[0].iter().cloned().fold(f64::MIN, f64::max) - rho[0].iter().cloned().fold(f64::MAX, f64::min)) / 2.0;
            println!("VISCOUS WAVE {} amplitudes: viscous {:e}, inviscid {:e}", stringify!($name), amplitude(&flat), amplitude(&ideal));
            println!("VISCOUS WAVE {} cartesian: steps {flat_steps} (inviscid {ideal_steps}), viscous against inviscid {damped:e}", stringify!($name));
            // the premises: the stress damps the wave, and the viscous cap sets the step
            assert!(damped > 1.0e-4, "the viscous wave leaves the inviscid one by {damped:e}");
            assert!(flat_steps > ideal_steps, "the viscous run took {flat_steps} steps against the inviscid {ideal_steps}");
            for r0 in [2.0, 10.0] {
                let (rho, steps) = wave_run!($regime, $regime_value, $eos, $eos_value, Cylindrical, Some(CylPlane::Rz), r0, $seed, NU);
                let spread = rho.iter().map(|column| apart(std::slice::from_ref(column), &rho[..1])).fold(0.0, f64::max);
                let off = apart(&rho, &flat);
                println!("VISCOUS WAVE {} (r, z) R0 = {r0}: steps {steps}, spread across r {spread:e}, against cartesian {off:e}", stringify!($name));
                assert!(spread <= 1.0e-12, "R0 = {r0}: the (r, z) density varies across r by {spread:e}");
                assert!(off <= 1.0e-12, "R0 = {r0}: the (r, z) density leaves the cartesian plane's by {off:e}");
                assert_eq!(steps, flat_steps, "R0 = {r0}: the viscous (r, z) timestep reads a radius");
            }
        }
    };
}

/// a right-going acoustic wave along the second axis, uniform along the first
fn wave([_, s]: [f64; 2]) -> Prim<f64, 2> {
    let a = AMPLITUDE * (2.0 * PI * s).sin();
    Prim::adiabatic(Density(1.0 + a), Tensor::new([0.0, GAMMA.sqrt() * a]), Pressure(1.0 + GAMMA * a))
}

/// the same wave of the isothermal gas of unit sound speed
fn isothermal_wave([_, s]: [f64; 2]) -> PrimG<f64, 2, IsoModel> {
    let a = AMPLITUDE * (2.0 * PI * s).sin();
    PrimG::isothermal(Density(1.0 + a), Tensor::new([0.0, a]))
}

damped_wave_law!(a_damped_axial_wave_of_the_newtonian_gas_equals_the_cartesian_one, Newtonian, Newtonian, IdealGas<f64>, IdealGas { gamma: GAMMA }, wave);
damped_wave_law!(a_damped_axial_wave_of_the_isothermal_gas_equals_the_cartesian_one, IsoNewtonian, IsoNewtonian, Isothermal<f64>, Isothermal { cs: 1.0 }, isothermal_wave);

#[test]
fn an_axial_flow_linear_in_radius_diffuses_on_the_section_and_is_rigid_rotation_on_the_disk() {
    const OMEGA: f64 = 0.4;
    const DT: f64 = 1.0e-4;
    let (nr, ns) = (32usize, 16usize);
    let (r_lo, dr, ds) = (1.0f64, 2.0 / nr as f64, 0.5 / ns as f64);
    macro_rules! applied {
        ($metric:expr, $plane:expr) => {{
            type Sim<M> = SimStateGeneric<Newtonian, 2, 2, M, IdealGas<f64>, CpuSpace, HostMemory>;
            let sim = Sim::build(Newtonian, IdealGas { gamma: GAMMA }, $metric)
                .cells([nr, ns])
                .origin([r_lo, 0.0])
                .spacing([dr, ds])
                .boundaries(walls([BoundaryType::Outflow, BoundaryType::Outflow], BoundaryType::Periodic))
                .cfl(CFL)
                .cyl_plane($plane)
                .allocate()
                .expect("the plane allocates")
                .set_initial(|[r, _]| Prim::adiabatic(Density(1.0), Tensor::new([0.0, OMEGA * r]), Pressure(1.0)))
                .build();
            let k = sim.substrate().with_viscosity(NU);
            k.c2p(&sim);
            k.ghost_fill(&sim);
            let before = [own!(sim, &sim.fields.cons.mom[0]), own!(sim, &sim.fields.cons.mom[1]), own!(sim, sim.fields.cons.nrg_field().unwrap())];
            k.viscous(&sim, DT);
            let after = [own!(sim, &sim.fields.cons.mom[0]), own!(sim, &sim.fields.cons.mom[1]), own!(sim, sim.fields.cons.nrg_field().unwrap())];
            // the change of (radial momentum, second momentum, energy) by radial ring, two rings
            // in from each open radial face, per unit dt nu rho
            let change: Vec<[f64; 3]> = (2..nr - 2).map(|ii| [0, 1, 2].map(|f| (after[f][ii][0] - before[f][ii][0]) / (DT * NU))).collect();
            let rows_alike = (0..3).all(|f| after[f].iter().all(|ring| ring.iter().all(|x| (x - ring[0]).abs() <= 1.0e-15)));
            assert!(rows_alike, "the rings vary along the second axis");
            change
        }};
    }
    let section = applied!(Cylindrical, CylPlane::Rz);
    let disk = applied!(CylindricalRPhi, CylPlane::RPhi);
    let mut worst = [0.0f64; 3];
    for (ring, change) in section.iter().enumerate() {
        let r = r_lo + (ring as f64 + 2.5) * dr;
        worst[0] = worst[0].max(change[0].abs());
        worst[1] = worst[1].max((change[1] * r / OMEGA - 1.0).abs());
        worst[2] = worst[2].max((change[2] / (2.0 * OMEGA * OMEGA) - 1.0).abs());
    }
    let disk_worst = disk.iter().flatten().map(|x| x.abs()).fold(0.0, f64::max);
    println!("VISCOUS SHEAR (r, z): radial force {:e}, axial force against Omega / r {:e}, energy against 2 Omega^2 {:e}; (r, phi) largest change {disk_worst:e}", worst[0], worst[1], worst[2]);
    // the section: the axial force (1/r) d(r dv_z/dr)/dr = Omega / r of a profile linear in r, the
    // work of the stress 2 Omega^2, each formed from face gradients that are exact for the
    // profile, at the cell's volume centroid where the rows sit at its center: within
    // (dr / r)^2 / 12, under 4e-4 on this grid
    assert!(worst[0] <= 1.0e-10, "the axial shear pushed the gas radially by {:e}", worst[0]);
    assert!(worst[1] <= 1.0e-3, "the axial force leaves Omega / r by {:e}", worst[1]);
    assert!(worst[2] <= 1.0e-3, "the energy gained leaves 2 Omega^2 by {:e}", worst[2]);
    // the disk reads the same rows as rigid rotation, a null of its stress to the same sampling
    assert!(disk_worst <= 1.0e-3 * OMEGA / (r_lo + 2.0), "the disk's stress acts on rigid rotation by {disk_worst:e}");
}

#[test]
fn a_viscous_pulse_beside_the_axis_evolves_as_the_three_component_gas_without_swirl() {
    let n = [24usize, 24usize];
    let pulse = |r: f64, z: f64| {
        let b = (-((r - 0.4).powi(2) + (z - 0.5).powi(2)) / 0.02).exp();
        (1.0 + 0.5 * b, 0.05 * (PI * r).sin(), 0.03 * (2.0 * PI * z).sin() * (PI * r).cos(), 1.0 + b)
    };
    macro_rules! evolved {
        ($dof:literal, $nu:expr) => {{
            type Sim = SimStateGeneric<Newtonian, 2, $dof, Cylindrical, IdealGas<f64>, CpuSpace, HostMemory>;
            let mut sim = Sim::build(Newtonian, IdealGas { gamma: GAMMA }, Cylindrical)
                .cells(n)
                .origin([0.0, 0.0])
                .spacing([1.0 / n[0] as f64, 1.0 / n[1] as f64])
                .boundaries(walls([BoundaryType::Axis, BoundaryType::Reflect], BoundaryType::Periodic))
                .cfl(CFL)
                .timestepping(Timestepping::Rk2)
                .cyl_plane(CylPlane::Rz)
                .allocate()
                .expect("the plane allocates")
                .set_initial(|[r, z]| {
                    let (rho, vr, vz, p) = pulse(r, z);
                    // the axial velocity in the slot the layout gives the z coordinate
                    let mut v = [0.0; $dof];
                    v[0] = vr;
                    v[$dof - 1] = vz;
                    Prim::adiabatic(Density(rho), Tensor::new(v), Pressure(p))
                })
                .build();
            let k = sim.substrate().with_viscosity($nu);
            evolve(&mut sim, &k, 0.25).expect("the pulse evolves");
            let swirl = if $dof == 3 { own!(sim, &sim.fields.cons.mom[1]).iter().flatten().map(|x| x.abs()).fold(0.0, f64::max) } else { 0.0 };
            ([own!(sim, &sim.fields.cons.den), own!(sim, &sim.fields.cons.mom[0]), own!(sim, &sim.fields.cons.mom[$dof - 1]), own!(sim, sim.fields.cons.nrg_field().unwrap())], sim.iteration, swirl)
        }};
    }
    let (compact, steps, _) = evolved!(2, 0.02);
    let (full, full_steps, swirl) = evolved!(3, 0.02);
    let (ideal, ideal_steps, _) = evolved!(2, 0.0);
    let names = ["density", "radial momentum", "axial momentum", "energy"];
    let between: Vec<f64> = (0..4).map(|f| apart(&compact[f], &full[f])).collect();
    let acted: Vec<f64> = (0..4).map(|f| apart(&compact[f], &ideal[f])).collect();
    println!("VISCOUS PULSE: steps {steps} (three components {full_steps}, inviscid {ideal_steps}); two against three components {between:?}; viscous against inviscid {acted:?}; azimuthal momentum {swirl:e}");
    // the premise: the stress moves both momenta by far more than the layouts differ
    assert!(acted[1] > 1.0e-5 && acted[2] > 1.0e-5 && steps > 20, "the viscosity moved the momenta by {acted:?} in {steps} steps");
    assert_eq!(steps, full_steps, "the two layouts took different steps");
    assert_eq!(swirl, 0.0, "the gas without swirl gained the azimuthal momentum {swirl:e}");
    for (name, off) in names.iter().zip(&between) {
        assert!(*off <= 1.0e-12, "the {name} of the two layouts differs by {off:e}");
    }
}

/// the shear v_first = V sin(2 pi s) on `$metric` under the viscosity `$nu`, evolved to `$t`:
/// the amplitude of the first momentum's sin(2 pi s) mode in the middle radial column over its
/// seeded value, the accepted steps, and the free timestep of the seed
macro_rules! shear_run {
    ($regime:ty, $regime_value:expr, $eos:ty, $eos_value:expr, $metric:expr, $plane:expr, $r0:expr, $seed:expr, $nu:expr, $t:expr) => {{
        type Sim<M> = SimStateGeneric<$regime, 2, 2, M, $eos, CpuSpace, HostMemory>;
        let builder = Sim::build($regime_value, $eos_value, $metric)
            .cells(N)
            .origin([$r0, 0.0])
            .spacing([1.0 / N[0] as f64, 1.0 / N[1] as f64])
            .boundaries(walls([BoundaryType::Outflow, BoundaryType::Outflow], BoundaryType::Periodic))
            .cfl(CFL)
            .timestepping(Timestepping::Rk2);
        let plane: Option<CylPlane> = $plane;
        let builder = match plane {
            Some(declared) => builder.cyl_plane(declared),
            None => builder,
        };
        let mut sim = builder.allocate().expect("the plane allocates").set_initial($seed).build();
        let k = sim.substrate().with_viscosity($nu);
        k.c2p(&sim);
        k.ghost_fill(&sim);
        let free = k.cfl(&sim.store);
        let mode = |column: &[f64]| column.iter().enumerate().map(|(jj, m)| m * (2.0 * PI * (jj as f64 + 0.5) / N[1] as f64).sin()).sum::<f64>() * 2.0 / N[1] as f64;
        let seeded = mode(&own!(sim, &sim.fields.cons.mom[0])[N[0] / 2]);
        evolve(&mut sim, &k, $t).expect("the shear evolves");
        assert_eq!(sim.time.to_bits(), ($t as f64).to_bits());
        (mode(&own!(sim, &sim.fields.cons.mom[0])[N[0] / 2]) / seeded, sim.iteration, free)
    }};
}

macro_rules! shear_decay_law {
    ($name:ident, $regime:ty, $regime_value:expr, $eos:ty, $eos_value:expr, $seed:expr, $signal:expr, $disk_cap_reads_the_arc:expr) => {
        #[test]
        fn $name() {
            const NU_SHEAR: f64 = 0.05;
            const T: f64 = 0.05;
            let (dr, dz) = (1.0 / N[0] as f64, 1.0 / N[1] as f64);
            let rate = |kept: f64| -(kept.ln()) / T;
            let exact = NU_SHEAR * (2.0 * PI).powi(2);
            let (flat, flat_steps, flat_free) = shear_run!($regime, $regime_value, $eos, $eos_value, Cartesian, None, 2.0, $seed, NU_SHEAR, T);
            let (ideal, _, ideal_free) = shear_run!($regime, $regime_value, $eos, $eos_value, Cartesian, None, 2.0, $seed, 0.0, T);
            println!("VISCOUS SHEAR DECAY {} cartesian: rate {:e} against nu k^2 = {exact:e}, inviscid rate {:e}, steps {flat_steps}, free step {flat_free:e} (inviscid {ideal_free:e})", stringify!($name), rate(flat), rate(ideal));
            // the premises: the stress sets the decay and the viscous cap sets the step
            assert!(rate(ideal).abs() < 0.01 * exact, "the inviscid shear decays at {:e}", rate(ideal));
            assert!(flat_free < 0.5 * ideal_free && flat_steps > 50, "the viscous step {flat_free:e} against the inviscid {ideal_free:e}, {flat_steps} steps");
            // the cap 0.1 dz^2 / nu, and the decay nu k^2 of the discrete laplacian, low by
            // (k dz)^2 / 12 = 8e-4, over a step of rk2
            assert!((flat_free * NU_SHEAR / (0.1 * dz * dz) - 1.0).abs() < 1.0e-13, "the cartesian viscous step {flat_free:e}");
            assert!((rate(flat) / exact - 1.0).abs() < 0.01, "the cartesian shear decays at {:e} against {exact:e}", rate(flat));
            for r0 in [2.0, 10.0, 40.0] {
                let (kept, steps, free) = shear_run!($regime, $regime_value, $eos, $eos_value, Cylindrical, Some(CylPlane::Rz), r0, $seed, NU_SHEAR, T);
                let (turned, disk_steps, disk_free) = shear_run!($regime, $regime_value, $eos, $eos_value, CylindricalRPhi, Some(CylPlane::RPhi), r0, $seed, NU_SHEAR, T);
                let r = r0 + (N[0] / 2) as f64 * dr + 0.5 * dr;
                println!("VISCOUS SHEAR DECAY {} R0 = {r0}: (r, z) rate {:e} ({:e} of the cartesian), steps {steps}, free step {free:e}; (r, phi) rate {:e} against nu (k / r)^2 = {:e}, steps {disk_steps}, free step {disk_free:e}", stringify!($name), rate(kept), rate(kept) / rate(flat), rate(turned), exact / (r * r));
                // the axial width is dz at every radius: the cartesian step, bit for bit
                assert_eq!(free.to_bits(), flat_free.to_bits(), "R0 = {r0}: the (r, z) viscous step {free:e} against the cartesian {flat_free:e}");
                assert_eq!(steps, flat_steps, "R0 = {r0}: the (r, z) run took {steps} steps against the cartesian {flat_steps}");
                // a radial flow on the section also spreads: the hoop stress adds (4/3) nu / r^2 to
                // the rate, and the compression v_r / r builds a radial pressure gradient of
                // relative size gamma p t / (rho r^2 nu k^2); together under 2 / r^2 of nu k^2 here
                let curvature = 2.0 / (r0 * r0);
                assert!((rate(kept) / rate(flat) - 1.0).abs() < curvature.max(1.0e-3), "R0 = {r0}: the (r, z) shear decays at {:e} against the cartesian {:e}", rate(kept), rate(flat));
                // the disk's second axis is an arc: the same rows decay at nu (k / r)^2, a
                // hundredth of the axial rate and less from R0 = 10 outward
                if r0 >= 10.0 {
                    assert!(rate(turned) < 0.05 * exact && rate(turned) > 0.0, "R0 = {r0}: the disk's shear decays at {:e} against the axial {exact:e}", rate(turned));
                    assert!((rate(turned) / (exact / (r * r)) - 1.0).abs() < 0.5, "R0 = {r0}: the disk's shear decays at {:e} against nu (k / r)^2 = {:e}", rate(turned), exact / (r * r));
                }
                if $disk_cap_reads_the_arc {
                    // the narrower of the radial width and the innermost arc
                    let arc = (r0 + 0.5 * dr) * dz;
                    let width = dr.min(arc);
                    let cap: f64 = 0.1 * width * width / NU_SHEAR;
                    let hydro = CFL * width / $signal;
                    assert!((disk_free / cap.min(hydro) - 1.0).abs() < 1.0e-12, "R0 = {r0}: the disk's step {disk_free:e} against the cap {cap:e} and the sound step {hydro:e}");
                }
            }
        }
    };
}

/// a shear along the second axis: the first velocity component V sin(2 pi s) in the unit state
fn shear([_, s]: [f64; 2]) -> Prim<f64, 2> {
    Prim::adiabatic(Density(1.0), Tensor::new([1.0e-3 * (2.0 * PI * s).sin(), 0.0]), Pressure(1.0))
}

/// the same shear of the isothermal gas of unit sound speed
fn isothermal_shear([_, s]: [f64; 2]) -> PrimG<f64, 2, IsoModel> {
    PrimG::isothermal(Density(1.0), Tensor::new([1.0e-3 * (2.0 * PI * s).sin(), 0.0]))
}

shear_decay_law!(a_shear_along_z_of_the_newtonian_gas_decays_at_nu_k_squared_at_any_radius, Newtonian, Newtonian, IdealGas<f64>, IdealGas { gamma: GAMMA }, shear, GAMMA.sqrt(), false);
shear_decay_law!(a_shear_along_z_of_the_isothermal_gas_decays_at_nu_k_squared_at_any_radius, IsoNewtonian, IsoNewtonian, Isothermal<f64>, Isothermal { cs: 1.0 }, isothermal_shear, 1.0, true);
