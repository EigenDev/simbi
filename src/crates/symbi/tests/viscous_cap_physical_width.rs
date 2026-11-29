// =============================================================================
// viscous_cap_physical_width.rs
//
// the viscous timestep cap 0.1 w^2 / nu reads the narrowest physical width w of
// the grid's cells, the coordinate width of each axis times its scale factor:
// - on an inner annulus of the cylindrical (r, phi) disk, r < 1, the arc
//   r dphi is narrower than the angle dphi. the free timestep of a viscous gas
//   is 0.1 (r_in dphi)^2 / nu, under the limit (3/8) (r_in dphi)^2 / nu at
//   which one application of the azimuthal normal stress (4/3) nu rho
//   d(v_phi)/(r dphi) reverses the cell-to-cell mode, and a shear of the radial
//   velocity along phi decays at nu (k^2 + 1) / r^2 to a matched time
// - on an outer annulus, whose arcs are wider than the radial cells, the cap
//   reads dr, and the same shear stays bounded and decays at its slower rate
// - on the (r, z) plane both widths are lengths: the gas storing (v_r, v_z)
//   and the gas storing (v_r, v_phi, v_z) take the cartesian plane's viscous
//   timestep bit for bit at any radius, and an axial shear decays at nu k^2
// each law holds for the newtonian ideal gas and the isothermal gas
//
// run: cargo test -p symbi --test viscous_cap_physical_width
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
const NU: f64 = 0.05;
const SHEAR: f64 = 1.0e-3;
/// the wavenumber of the seeded shear along the second axis, of unit length
const K: f64 = 2.0 * PI;

/// the unit ideal gas moving at `v`
fn ideal<const C: usize>(v: [f64; C]) -> Prim<f64, C> {
    Prim::adiabatic(Density(1.0), Tensor::new(v), Pressure(1.0))
}

/// the unit isothermal gas of unit sound speed moving at `v`
fn isothermal<const C: usize>(v: [f64; C]) -> PrimG<f64, C, IsoModel> {
    PrimG::isothermal(Density(1.0), Tensor::new(v))
}

/// what a run of the shear returns
struct Shear {
    /// the free timestep of the seeded state
    free: f64,
    /// the accepted steps to the end time
    steps: u64,
    /// the amplitude of the radial momentum's sin(K s) mode in the middle radial column over
    /// its seeded value
    kept: f64,
    /// the largest radial momentum of the evolved state
    largest: f64,
}

/// the shear v_r = SHEAR sin(K s) of `$dof` velocity components on `$metric`, `$n` cells of
/// widths `$d` from the radius `$r0`, under the viscosity `$nu`, evolved to `$t`
macro_rules! shear_run {
    ($regime:ty, $regime_value:expr, $eos:ty, $eos_value:expr, $gas:ident, $dof:literal, $metric:expr, $plane:expr, $n:expr, $d:expr, $r0:expr, $nu:expr, $t:expr) => {{
        type Sim<M> = SimStateGeneric<$regime, 2, $dof, M, $eos, CpuSpace, HostMemory>;
        let (n, d): ([usize; 2], [f64; 2]) = ($n, $d);
        assert_eq!(n[1] as f64 * d[1], 1.0, "the second axis spans one period of the shear");
        let builder = Sim::build($regime_value, $eos_value, $metric)
            .cells(n)
            .origin([$r0, 0.0])
            .spacing(d)
            .boundaries(Boundaries::per_axis([[BoundaryType::Outflow, BoundaryType::Outflow], [BoundaryType::Periodic, BoundaryType::Periodic]]))
            .cfl(CFL)
            .timestepping(Timestepping::Rk2);
        let plane: Option<CylPlane> = $plane;
        let builder = match plane {
            Some(declared) => builder.cyl_plane(declared),
            None => builder,
        };
        let mut sim = builder
            .allocate()
            .expect("the plane allocates")
            .set_initial(|[_, s]| {
                let mut v = [0.0; $dof];
                v[0] = SHEAR * (K * s).sin();
                $gas(v)
            })
            .build();
        let k = sim.substrate().with_viscosity($nu);
        k.c2p(&sim);
        k.ghost_fill(&sim);
        let free = k.cfl(&sim.store);
        let lo = [sim.geom.interior.spaces[0].lo, sim.geom.interior.spaces[1].lo];
        let column = |sim: &Sim<_>, ii: usize| (0..n[1]).map(|jj| *sim.fields.cons.mom[0].view().at([lo[0] + ii as isize, lo[1] + jj as isize])).collect::<Vec<f64>>();
        let mode = |column: &[f64]| column.iter().enumerate().map(|(jj, m)| m * (K * (jj as f64 + 0.5) / n[1] as f64).sin()).sum::<f64>() * 2.0 / n[1] as f64;
        let seeded = mode(&column(&sim, n[0] / 2));
        evolve(&mut sim, &k, $t).expect("the shear evolves");
        assert_eq!(sim.time.to_bits(), ($t as f64).to_bits());
        let largest = (0..n[0]).flat_map(|ii| column(&sim, ii)).map(f64::abs).fold(0.0, f64::max);
        Shear { free, steps: sim.iteration, kept: mode(&column(&sim, n[0] / 2)) / seeded, largest }
    }};
}

macro_rules! cap_laws {
    ($module:ident, $regime:ty, $regime_value:expr, $eos:ty, $eos_value:expr, $gas:ident, $signal:expr) => {
        mod $module {
            use super::*;

            #[test]
            fn the_disk_cap_reads_the_arc_on_an_inner_annulus() {
                // the annulus 0.25 < r < 0.5: the innermost arc is a quarter of an angle's width
                const T: f64 = 0.05;
                let (n, d) = ([8usize, 64usize], [1.0 / 32.0, 1.0 / 64.0]);
                let r0 = 0.25;
                let arc = (r0 + 0.5 * d[0]) * d[1];
                let run = shear_run!($regime, $regime_value, $eos, $eos_value, $gas, 2, CylindricalRPhi, Some(CylPlane::RPhi), n, d, r0, NU, T);
                let ideal = shear_run!($regime, $regime_value, $eos, $eos_value, $gas, 2, CylindricalRPhi, Some(CylPlane::RPhi), n, d, r0, 0.0, T);
                let r = r0 + (n[0] / 2) as f64 * d[0] + 0.5 * d[0];
                let exact = NU * (K * K + 1.0) / (r * r);
                let rate = |kept: f64| -(kept.ln()) / T;
                println!(
                    "VISCOUS CAP {} inner disk: free step {:e} (inviscid {:e}), 0.1 arc^2 / nu = {:e}, 0.1 dphi^2 / nu = {:e}, reversal limit {:e}; steps {}; kept {:e}, rate {:e} against nu (k^2 + 1) / r^2 = {exact:e}, inviscid rate {:e}; largest radial momentum {:e}",
                    stringify!($module),
                    run.free,
                    ideal.free,
                    0.1 * arc * arc / NU,
                    0.1 * d[1] * d[1] / NU,
                    0.375 * arc * arc / NU,
                    run.steps,
                    run.kept,
                    rate(run.kept),
                    rate(ideal.kept),
                    run.largest
                );
                // the premises: the arc is the narrowest width, the viscous cap on it lies under
                // the sound step, and the cap an angle read as a length would give lies above the
                // reversal limit of the azimuthal stress
                assert!(arc < d[0] && arc < d[1]);
                assert!(0.1 * arc * arc / NU < 0.5 * ideal.free, "the viscous cap {:e} against the sound step {:e}", 0.1 * arc * arc / NU, ideal.free);
                assert!(0.1 * d[1] * d[1] / NU > 0.375 * arc * arc / NU);
                assert!((run.free * NU / (0.1 * arc * arc) - 1.0).abs() < 1.0e-12, "the disk's viscous step {:e} against 0.1 arc^2 / nu = {:e}", run.free, 0.1 * arc * arc / NU);
                // the shear stays a shear and decays at the arc's rate
                assert!(run.largest <= SHEAR, "the radial momentum grew to {:e}", run.largest);
                assert!(rate(ideal.kept).abs() < 0.05 * exact, "the inviscid shear decays at {:e}", rate(ideal.kept));
                // the rate of the mode in the middle ring, measured 2 percent under the local
                // nu (k^2 + 1) / r^2: the rings are a third of their radius wide, and each
                // exchanges radial momentum with a slower outer neighbor
                assert!((rate(run.kept) / exact - 1.0).abs() < 0.1, "the shear decays at {:e} against {exact:e}", rate(run.kept));
            }

            #[test]
            fn the_disk_cap_reads_the_radial_width_on_an_outer_annulus() {
                // the annulus 4 < r < 4.25: every arc is wider than a radial cell
                const T: f64 = 0.2;
                let (n, d) = ([8usize, 64usize], [1.0 / 32.0, 1.0 / 64.0]);
                let r0 = 4.0;
                let arc = (r0 + 0.5 * d[0]) * d[1];
                let run = shear_run!($regime, $regime_value, $eos, $eos_value, $gas, 2, CylindricalRPhi, Some(CylPlane::RPhi), n, d, r0, NU, T);
                let ideal = shear_run!($regime, $regime_value, $eos, $eos_value, $gas, 2, CylindricalRPhi, Some(CylPlane::RPhi), n, d, r0, 0.0, T);
                let r = r0 + (n[0] / 2) as f64 * d[0] + 0.5 * d[0];
                let exact = NU * (K * K + 1.0) / (r * r);
                let rate = |kept: f64| -(kept.ln()) / T;
                println!(
                    "VISCOUS CAP {} outer disk: free step {:e} (inviscid {:e}), 0.1 dr^2 / nu = {:e}; steps {}; rate {:e} against {exact:e}, inviscid rate {:e}; largest radial momentum {:e}",
                    stringify!($module),
                    run.free,
                    ideal.free,
                    0.1 * d[0] * d[0] / NU,
                    run.steps,
                    rate(run.kept),
                    rate(ideal.kept),
                    run.largest
                );
                assert!(d[0] < arc && 0.1 * d[0] * d[0] / NU < 0.5 * ideal.free && run.steps > 50);
                assert!((run.free * NU / (0.1 * d[0] * d[0]) - 1.0).abs() < 1.0e-12, "the disk's viscous step {:e} against 0.1 dr^2 / nu = {:e}", run.free, 0.1 * d[0] * d[0] / NU);
                assert!(run.largest <= SHEAR, "the radial momentum grew to {:e}", run.largest);
                // the stress adds its rate to the scheme's own, measured within 2 percent
                let added = rate(run.kept) - rate(ideal.kept);
                assert!((added / exact - 1.0).abs() < 0.1, "the stress adds {added:e} to the decay against {exact:e}");
            }

            #[test]
            fn the_axial_plane_cap_reads_dz_under_either_layout_at_any_radius() {
                const T: f64 = 0.05;
                let (n, d) = ([8usize, 64usize], [1.0 / 8.0, 1.0 / 64.0]);
                let exact = NU * K * K;
                let rate = |kept: f64| -(kept.ln()) / T;
                let flat = shear_run!($regime, $regime_value, $eos, $eos_value, $gas, 2, Cartesian, None, n, d, 2.0, NU, T);
                let ideal = shear_run!($regime, $regime_value, $eos, $eos_value, $gas, 2, Cartesian, None, n, d, 2.0, 0.0, T);
                assert!(flat.free < 0.5 * ideal.free && flat.steps > 50, "the viscous step {:e} against the inviscid {:e}", flat.free, ideal.free);
                assert!((flat.free * NU / (0.1 * d[1] * d[1]) - 1.0).abs() < 1.0e-13);
                for r0 in [0.25, 2.0, 10.0] {
                    let two = shear_run!($regime, $regime_value, $eos, $eos_value, $gas, 2, Cylindrical, Some(CylPlane::Rz), n, d, r0, NU, T);
                    let three = shear_run!($regime, $regime_value, $eos, $eos_value, $gas, 3, Cylindrical, Some(CylPlane::Rz), n, d, r0, NU, T);
                    println!(
                        "VISCOUS CAP {} (r, z) R0 = {r0}: cartesian step {:e}; two components step {:e}, steps {}, rate {:e}; three components step {:e}, steps {}, rate {:e}; nu k^2 = {exact:e}",
                        stringify!($module),
                        flat.free,
                        two.free,
                        two.steps,
                        rate(two.kept),
                        three.free,
                        three.steps,
                        rate(three.kept)
                    );
                    for (layout, run) in [("two", &two), ("three", &three)] {
                        assert_eq!(run.free.to_bits(), flat.free.to_bits(), "R0 = {r0}, {layout} components: the viscous step {:e} against the cartesian {:e}", run.free, flat.free);
                        assert_eq!(run.steps, flat.steps, "R0 = {r0}, {layout} components: {} steps against the cartesian {}", run.steps, flat.steps);
                        assert!(run.largest <= SHEAR, "R0 = {r0}, {layout} components: the radial momentum grew to {:e}", run.largest);
                    }
                    // a radial flow on the section also spreads, the hoop stress and the
                    // compression v_r / r adding a relative 2 / r^2 at most to the rate
                    if r0 >= 2.0 {
                        let curvature = (2.0 / (r0 * r0)).max(1.0e-3);
                        for (layout, run) in [("two", &two), ("three", &three)] {
                            assert!((rate(run.kept) / rate(flat.kept) - 1.0).abs() < curvature, "R0 = {r0}, {layout} components: the shear decays at {:e} against the cartesian {:e}", rate(run.kept), rate(flat.kept));
                        }
                    }
                }
                assert!((rate(flat.kept) / exact - 1.0).abs() < 0.01, "the cartesian shear decays at {:e} against {exact:e}", rate(flat.kept));
            }
        }
    };
}

cap_laws!(newtonian, Newtonian, Newtonian, IdealGas<f64>, IdealGas { gamma: GAMMA }, ideal, GAMMA.sqrt());
cap_laws!(isothermal_gas, IsoNewtonian, IsoNewtonian, Isothermal<f64>, Isothermal { cs: 1.0 }, isothermal, 1.0);
