// =============================================================================
// rmhd_f32_cold_cell.rs
//
// a cold magnetized cell of ideal-gas relativistic MHD in single and double
// precision: density 1, zero velocity, B = (1, 0, 0), gamma = 5/3, the
// pressure the only thing varied. at rest the conserved energy is
// tau = B^2 / 2 + p / (gamma - 1), so p = (gamma - 1) (tau - 1/2): the pressure
// is the small difference of an energy of order one, and an error dtau in the
// stored energy is an error (gamma - 1) dtau in the pressure.
// - double precision stores each of the four pressures in a distinct energy
//   and the recovery returns each within its own iteration tolerance
// - single precision resolves the energy near 1/2 to ulp(1/2) = 2^-24, so it
//   holds a pressure to (gamma - 1) 2^-24 = 4e-8: 1e-5 and 1e-7 are recovered
//   within that, and 1e-8 and 1e-9 round to the same conserved state, the
//   energy 1/2 exactly. the distinction is lost in the forward map, ahead of
//   any recovery
// - the recovery reports that stored state as it is, a cell with zero
//   pressure: the host recovery rejects it and the kernel recovery of a store
//   holding it raises a nonzero status, the signal the stage's correction and
//   retry act on
//
// run: cargo test -p symbi --test rmhd_f32_cold_cell
// =============================================================================
use symbi::regimes::substrate_rmhd::RmhdSubstrateKernelSet3D;
use symbi::sim::evolve::KernelSet;
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_geometry::Cartesian;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::mhd_state::MhdPrim;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::regime::Regime;
use symbi_hydro::rmhd::Rmhd;
use symbi_hydro::state::Prim;
use symbi_xpu::{CpuSpace, HostMemory};

const GAMMA: f64 = 5.0 / 3.0;
/// the recovery's convergence tolerance on its root
const RECOVERY_TOLERANCE: f64 = 1.0e-12;

/// what one precision makes of the cell at one pressure
struct Outcome {
    /// the stored conserved energy, widened exactly
    energy: f64,
    /// the host recovery's pressure, or `None` where it rejects the state
    host: Option<f64>,
    /// the kernel recovery's status over a store holding the cell everywhere, zero when accepted
    status: u8,
    /// the pressure the kernel recovery left in the store
    kernel: f64,
}

macro_rules! cold_cell {
    ($name:ident, $s:ty) => {
        fn $name(pressure: f64) -> Outcome {
            type Sim = SimState<Rmhd, 3, Cartesian, IdealGas<$s>, CpuSpace, HostMemory, $s>;
            let eos = IdealGas { gamma: GAMMA as $s };
            let prim = MhdPrim::new(Prim::adiabatic(Density(1.0 as $s), Tensor::new([0.0 as $s; 3]), Pressure(pressure as $s)), Tensor::new([1.0 as $s, 0.0, 0.0]));
            let cons = <Rmhd as Regime<$s, 3>>::to_conserved(&Rmhd, &eos, &prim);
            let host = <Rmhd as Regime<$s, 3>>::to_primitive(&Rmhd, &eos, &cons).ok().map(|found| found.into_inner().pre() as f64);
            let sim = Sim::build(Rmhd, eos, Cartesian)
                .cells([4; 3])
                .spacing([0.25; 3])
                .boundaries(Boundaries::uniform(BoundaryType::Periodic))
                .cfl(0.3)
                .allocate()
                .expect("a uniform store")
                .set_initial(|_| prim)
                .seed_faces(|axis, _| if axis == 0 { 1.0 } else { 0.0 })
                .build();
            let kernels = RmhdSubstrateKernelSet3D::<HostMemory, $s>::new(GAMMA, 0.3, 1.0, &sim.geom.allocated);
            let cell = sim.geom.interior.iter().next().expect("an interior cell");
            let energy = *sim.fields.cons.nrg_field().expect("an energy regime").view().at(cell) as f64;
            kernels.c2p(&sim);
            let kernel = *sim.fields.prim.pre_field().expect("an energy regime").view().at(cell) as f64;
            Outcome { energy, host, status: kernels.recovery_status(&sim), kernel }
        }
    };
}
cold_cell!(single, f32);
cold_cell!(double, f64);

#[test]
fn double_precision_stores_and_recovers_each_cold_pressure() {
    let pressures = [1.0e-5, 1.0e-7, 1.0e-8, 1.0e-9];
    let stored: Vec<Outcome> = pressures.iter().map(|&p| double(p)).collect();
    for pair in stored.windows(2) {
        assert!(pair[0].energy > pair[1].energy, "two pressures share one stored energy in double precision");
    }
    for (p, found) in pressures.iter().zip(&stored) {
        assert_eq!(found.status, 0, "the kernel recovery rejects p = {p:e} in double precision");
        let host = found.host.unwrap_or_else(|| panic!("the host recovery rejects p = {p:e} in double precision"));
        // the recovery iterates its root to 1e-12; the stored energy's own rounding, (gamma - 1)
        // ulp(1/2) = 7e-17, lies far inside that
        assert!((host - p).abs() <= RECOVERY_TOLERANCE && (found.kernel - p).abs() <= RECOVERY_TOLERANCE, "p = {p:e}: host {host:e}, kernel {:e}", found.kernel);
    }
}

#[test]
fn single_precision_holds_a_cold_pressure_to_the_resolution_of_its_stored_energy() {
    // one unit in the last place of the energy near 1/2, as a pressure
    let resolution = (GAMMA - 1.0) * f64::from(f32::EPSILON) / 2.0;
    assert!((resolution - 3.97e-8).abs() < 1.0e-10);
    for p in [1.0e-5, 1.0e-7] {
        let found = single(p);
        assert_eq!(found.status, 0, "the kernel recovery rejects p = {p:e} in single precision");
        let host = found.host.unwrap_or_else(|| panic!("the host recovery rejects p = {p:e} in single precision"));
        // half a unit from storing the energy and the recovery's own arithmetic on it: within one
        // unit. measured: 1.4e-8 at 1e-5 and 2.1e-8 at 1e-7, a fifth of the smaller pressure
        assert!((host - p).abs() <= resolution && (found.kernel - p).abs() <= resolution, "p = {p:e}: host {host:e}, kernel {:e}", found.kernel);
        assert!((host - p).abs() > RECOVERY_TOLERANCE, "p = {p:e} is recovered to the iteration tolerance; the fixture shows no precision loss");
    }
}

#[test]
fn single_precision_stores_two_colder_pressures_as_one_state_and_its_recovery_rejects_it() {
    let (warmer, colder) = (single(1.0e-8), single(1.0e-9));
    // both pressures lie under half the resolution: the forward map rounds each energy to 1/2
    assert_eq!(warmer.energy.to_bits(), colder.energy.to_bits(), "the two pressures store distinct energies in single precision");
    assert_eq!(warmer.energy, 0.5);
    assert!(double(1.0e-8).energy > double(1.0e-9).energy, "the pressures coincide in double precision too; the fixture shows no loss");
    for (p, found) in [(1.0e-8, &warmer), (1.0e-9, &colder)] {
        // the stored state is a cell of zero pressure, and the recovery says so: the host recovery
        // rejects it and the kernel recovery raises its status, leaving the candidate pressure 0
        assert!(found.host.is_none(), "the host recovery accepts the state stored for p = {p:e}");
        assert_ne!(found.status, 0, "the kernel recovery accepts the state stored for p = {p:e}");
        assert_eq!(found.kernel, 0.0, "the kernel recovery left p = {:e} for the state stored for p = {p:e}", found.kernel);
    }
}
