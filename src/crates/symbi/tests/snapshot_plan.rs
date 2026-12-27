// =============================================================================
// snapshot_plan.rs
//
// verify the step-start copy over the allocation, including ghosts.
// usage:
//   cargo test -p symbi --test snapshot_plan
// =============================================================================

use symbi::prelude::{IsoSubstrateKernelSet, KernelSet};
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_geometry::Cartesian;
use symbi_hydro::eos::Isothermal;
use symbi_hydro::isothermal::IsoNewtonian;
use symbi_hydro::quantity::Density;
use symbi_hydro::state::PrimG;
use symbi_xpu::{CpuSpace, HostMemory};

type Iso = SimState<IsoNewtonian, 2, Cartesian, Isothermal<f64>, CpuSpace, HostMemory>;

fn isothermal() -> Iso {
    let sim = Iso::build(IsoNewtonian, Isothermal { cs: 1.0 }, Cartesian)
        .cells([17, 9])
        .spacing([1.0; 2])
        .origin([0.0; 2])
        .boundaries(Boundaries::uniform(BoundaryType::Periodic))
        .allocate()
        .unwrap()
        .set_initial(|_| PrimG::isothermal(Density(1.0), Tensor::new([0.0; 2])))
        .build()
        .with_passive_scalar()
        .unwrap();
    for (ii, cell) in sim.geom.allocated.iter().enumerate() {
        sim.fields
            .cons
            .chi_field()
            .unwrap()
            .view_mut()
            .set(cell, (ii + 1) as f64 / 1024.0);
    }
    sim
}

#[test]
fn isothermal_step_holds_the_dye_on_every_allocated_cell() {
    let sim = isothermal();
    let gas = IsoSubstrateKernelSet::<HostMemory, f64, 2>::new(1.0, 0.4, &sim.geom.allocated);
    gas.snapshot(&sim);
    let mut checked = 0;
    for cell in sim.geom.allocated.iter() {
        let dye = *sim.fields.cons.chi_field().unwrap().view().at(cell);
        assert!(dye > 0.0);
        assert_eq!(*sim.workspace.u_n.chi_field().unwrap().view().at(cell), dye);
        checked += 1;
    }
    assert!(checked > 17 * 9);
}

#[test]
fn stationary_isothermal_dye_survives_the_rk_combine() {
    let mut sim = isothermal();
    sim.timestepping = Timestepping::Rk2;
    let gas = IsoSubstrateKernelSet::<HostMemory, f64, 2>::new(1.0, 0.4, &sim.geom.allocated);
    for cell in sim.geom.allocated.iter() {
        sim.fields
            .cons
            .chi_field()
            .unwrap()
            .view_mut()
            .set(cell, 0.375);
    }
    symbi::sim::evolve::evolve(&mut sim, &gas, 0.0625).unwrap();
    assert_eq!(sim.time, 0.0625);
    assert_eq!(sim.iteration, 1);
    for cell in sim.geom.interior.iter() {
        assert_eq!(*sim.fields.cons.chi_field().unwrap().view().at(cell), 0.375);
    }
}
