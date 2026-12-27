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
use std::num::NonZeroUsize;
use symbi::prelude::AdiabaticSubstrateKernelSet;
use symbi_exec::plan::{Choice, HostPlans};
use symbi_exec::policy::report_dispatch_profile;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::newtonian::Newtonian;
use symbi_hydro::quantity::Pressure;
use symbi_hydro::state::Prim;
use symbi_refinement::refinement::{Hierarchy, ProlongOrder, RefinementRegion};

const ISO: &str = "iso_dye_snapshot_2d";
const GAS: &str = "adiabatic_dye_snapshot_2d";
const RECOVER: &str = "adiabatic_dye_c2p_2d";
type Sim = SimState<Newtonian, 2, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>;
type Gas = AdiabaticSubstrateKernelSet<HostMemory, f64, 2>;

fn plane(shape: [usize; 2]) -> Sim {
    Sim::build(Newtonian, IdealGas { gamma: 1.4 }, Cartesian)
        .cells(shape)
        .spacing(shape.map(|n| 1.0 / n as f64))
        .origin([0.0; 2])
        .boundaries(Boundaries::uniform(BoundaryType::Periodic))
        .timestepping(Timestepping::Rk2)
        .allocate()
        .unwrap()
        .set_initial(|_| Prim::adiabatic(Density(1.0), Tensor::new([0.5, -0.25]), Pressure(1.0)))
        .build()
        .with_passive_scalar()
        .unwrap()
}

fn gas(sim: &Sim) -> Gas {
    Gas::new(1.4, 0.4, &sim.geom.allocated)
}
fn rounds() -> NonZeroUsize {
    NonZeroUsize::new(3).unwrap()
}
fn choice(name: &str) -> Choice {
    if symbi_aot::kernel_exists(name) {
        Choice::Fused
    } else {
        Choice::Separate
    }
}

fn copies(sim: &Sim) -> Vec<u64> {
    let mut bits = Vec::new();
    for state in [&sim.fields.cons, &sim.workspace.u_n] {
        for field in [
            &state.den,
            &state.mom[0],
            &state.mom[1],
            state.nrg_field().unwrap(),
            state.chi_field().unwrap(),
        ] {
            bits.extend(
                sim.geom
                    .allocated
                    .iter()
                    .map(|c| field.view().at(c).to_bits()),
            );
        }
    }
    bits
}

#[test]
fn both_copies_use_their_own_launch_and_calibrate_on_scratch() {
    const CHILD: &str = "SYMBI_SNAPSHOT_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "both_copies_use_their_own_launch_and_calibrate_on_scratch",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("SYMBI_BLOCK", "whole")
            .env("SYMBI_DISPATCH_PROF", "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8(out.stdout).unwrap();
        assert!(
            out.status.success() && stdout.contains("1 passed"),
            "{stdout} {}",
            String::from_utf8_lossy(&out.stderr)
        );
        return;
    }
    let mut cache = HostPlans::default();
    let sim = plane([17, 9]);
    let mut k = gas(&sim);
    let u = &sim.fields.cons;
    for (ii, cell) in sim.geom.allocated.iter().enumerate() {
        for (jj, field) in [
            &u.den,
            &u.mom[0],
            &u.mom[1],
            u.nrg_field().unwrap(),
            u.chi_field().unwrap(),
        ]
        .into_iter()
        .enumerate()
        {
            field.view_mut().set(cell, (ii * 8 + jj + 1) as f64);
        }
    }
    let before = copies(&sim);
    let calls = || report_dispatch_profile().0;
    let start = calls();
    let picked = k.prepare_snapshot(&sim, &mut cache, rounds()).unwrap();
    let after = calls();
    assert_eq!(after > start, symbi_aot::kernel_exists(GAS));
    assert_eq!(before, copies(&sim));
    assert_eq!(
        k.prepare_snapshot(&sim, &mut cache, rounds()).unwrap(),
        picked
    );
    assert_eq!(calls(), after);
    let iso = isothermal();
    assert_eq!(
        iso.geom.allocated.iter().count(),
        sim.geom.allocated.iter().count()
    );
    let mut iso_gas =
        IsoSubstrateKernelSet::<HostMemory, f64, 2>::new(1.0, 0.4, &iso.geom.allocated);
    let mut forced = HostPlans::default();
    for name in [ISO, GAS] {
        forced
            .prepare::<f64, ()>(name, &sim.geom.allocated, &sim.geom.allocated, || {
                Ok(Choice::Fused)
            })
            .unwrap();
    }
    assert_eq!(
        k.prepare_snapshot(&sim, &mut forced, rounds()).unwrap(),
        choice(GAS)
    );
    assert_eq!(
        iso_gas
            .prepare_snapshot(&iso, &mut forced, rounds())
            .unwrap(),
        choice(ISO)
    );
    assert_eq!(calls(), after);
    let count = |run: &dyn Fn()| {
        let first = calls();
        run();
        calls() - first
    };
    assert_eq!(
        count(&|| k.snapshot(&sim)),
        if choice(GAS) == Choice::Fused { 1 } else { 2 }
    );
    let copied = copies(&sim);
    let half = copied.len() / 2;
    assert_eq!(&before[..half], &copied[..half]);
    assert_eq!(&before[..half], &copied[half..]);
    assert_eq!(
        count(&|| iso_gas.snapshot(&iso)),
        if choice(ISO) == Choice::Fused { 1 } else { 2 }
    );
    for cell in iso.geom.allocated.iter() {
        assert_eq!(
            iso.fields
                .cons
                .chi_field()
                .unwrap()
                .view()
                .at(cell)
                .to_bits(),
            iso.workspace
                .u_n
                .chi_field()
                .unwrap()
                .view()
                .at(cell)
                .to_bits()
        );
    }
    let other = plane([9, 17]);
    assert_eq!(count(&|| k.snapshot(&other)), 2);
    assert_eq!(count(&|| gas(&sim).snapshot(&sim)), 2);
}

#[test]
fn a_refined_patch_reuses_only_matching_plans_and_preserves_the_dye_front() {
    let march = |plan: bool| {
        let root = plane([32, 24]);
        let k = gas(&root);
        let mut hierarchy = Hierarchy::with_refinement(
            root,
            k,
            &[RefinementRegion {
                x_lo: [0.25, 0.25],
                x_hi: [0.75, 0.5],
            }],
            ProlongOrder::Ppm,
            gas,
        )
        .unwrap();
        assert_eq!(hierarchy.levels.len(), 2);
        let mut cache = HostPlans::default();
        let mut extents = Vec::new();
        for level in &mut hierarchy.levels {
            let sim = &mut level.state;
            sim.seed_cells(|_| {
                Prim::adiabatic(Density(1.0), Tensor::new([0.5, -0.25]), Pressure(1.0))
            });
            for c in sim.geom.interior.iter() {
                let x = sim.geom.x_lo[0]
                    + ((c[0] - sim.geom.interior.spaces[0].lo) as f64 + 0.5) * sim.geom.dx[0];
                let fraction = if x < 0.375 { 0.75 } else { 0.125 };
                sim.fields
                    .cons
                    .chi_field()
                    .unwrap()
                    .view_mut()
                    .set(c, fraction);
                sim.fields
                    .prim
                    .chi_field()
                    .unwrap()
                    .view_mut()
                    .set(c, fraction);
            }
            extents.push(sim.geom.allocated.iter().count());
            if plan {
                for (name, domain) in [(GAS, &sim.geom.allocated), (RECOVER, &sim.geom.interior)] {
                    cache
                        .prepare::<f64, ()>(name, &sim.geom.allocated, domain, || Ok(Choice::Fused))
                        .unwrap();
                }
                assert_eq!(
                    level
                        .kernels
                        .prepare_snapshot(sim, &mut cache, rounds())
                        .unwrap(),
                    choice(GAS)
                );
                assert_eq!(
                    level
                        .kernels
                        .prepare_recovery(sim, &mut cache, rounds())
                        .unwrap(),
                    choice(RECOVER)
                );
            }
        }
        assert_ne!(extents[0], extents[1]);
        let end = 0.015625;
        hierarchy.evolve(end).unwrap();
        assert!(hierarchy.crash.is_none());
        let mut result = Vec::new();
        for level in &hierarchy.levels {
            let s = &level.state;
            assert_eq!(s.time, end);
            assert!(s.iteration > 0);
            let mut moved = false;
            for c in s.geom.interior.iter() {
                let dye = *s.fields.cons.chi_field().unwrap().view().at(c);
                assert!(dye.is_finite() && dye > 0.0);
                moved |= dye > 0.126 && dye < 0.749;
                result.push(dye.to_bits());
            }
            assert!(moved);
            result.extend(copies(s));
        }
        result
    };
    assert_eq!(march(false), march(true));
}
