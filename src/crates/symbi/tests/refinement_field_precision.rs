// =============================================================================
// refinement_field_precision.rs
//
// conservation and staggered divergence across a subcycled binary32 patch.
// usage: cargo test -p symbi --test refinement_field_precision
// =============================================================================

use symbi::prelude::Solver;
use symbi::regimes::substrate_rmhd::RmhdSubstrateKernelSet;
use symbi::sim::refinement::{Hierarchy, ProlongOrder, RefinementRegion};
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_geometry::Cartesian;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::mhd_state::MhdPrim;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::rmhd::Rmhd;
use symbi_hydro::state::Prim;
use symbi_xpu::{CpuSpace, HostMemory};

type Gas = SimStateGeneric<Rmhd, 2, 3, Cartesian, IdealGas<f32>, CpuSpace, HostMemory, f32>;
type Kernels = RmhdSubstrateKernelSet<HostMemory, f32, 2>;
type Mesh = Hierarchy<Rmhd, 2, 3, Cartesian, IdealGas<f32>, CpuSpace, HostMemory, Kernels, f32>;

fn mesh(scheme: Timestepping) -> Mesh {
    let gamma = 4.0f32 / 3.0;
    let kernels = |grid: &Gas| {
        Kernels::new(f64::from(gamma), 0.3, 1.5, &grid.geom.allocated)
            .with_solver(Solver::Hlle)
            .unwrap()
            .with_poynting_energy_flux()
            .unwrap()
    };
    let coarse = Gas::build(Rmhd, IdealGas { gamma }, Cartesian)
        .cells([32; 2])
        .spacing([1.0 / 32.0; 2])
        .boundaries(Boundaries::uniform(BoundaryType::Periodic))
        .cfl(0.3)
        .timestepping(scheme)
        .allocate()
        .unwrap()
        .set_initial(|[xx, yy]| {
            let wave = |coord: f64| (std::f64::consts::TAU * coord).sin() as f32;
            MhdPrim::new(
                Prim::adiabatic(
                    Density(1.0 + 0.25 * wave(xx)),
                    Tensor::new([0.125 * wave(yy), 0.0625 * wave(xx), 0.03125]),
                    Pressure(1.0 + 0.125 * wave(yy)),
                ),
                Tensor::new([0.25, 0.125, 0.0625]),
            )
        })
        .seed_faces_uniform([0.25, 0.125])
        .build();
    let region = RefinementRegion {
        x_lo: [0.25; 2],
        x_hi: [0.75; 2],
    };
    let root = kernels(&coarse);
    let mut mesh =
        Hierarchy::with_refinement(coarse, root, &[region], ProlongOrder::Plm, kernels).unwrap();
    mesh.seed_fine_from_coarse().unwrap();
    mesh.prime();
    mesh
}

fn totals(mesh: &Mesh) -> [f64; 6] {
    let mut sum = [0.0; 6];
    let mut area = 0.0;
    for level in &mesh.levels {
        let grid = &level.state;
        let gas = &grid.fields.cons;
        let magnetic = grid.fields.mhd.as_ref().unwrap();
        let volume = grid.geom.dx.iter().product::<f64>();
        for cell in grid.geom.interior.iter() {
            let [ii, jj] = cell;
            let jump = |axis: usize, high| {
                let face = &magnetic.bface[axis];
                f64::from(*face.at(high)) - f64::from(*face.at(cell))
            };
            // square cells cancel the common inverse spacing. allow one
            // rounding per incident face at each of up to six stages.
            let net = jump(0, [ii + 1, jj]) + jump(1, [ii, jj + 1]);
            assert!(
                net.abs() <= 24.0 * f64::from(f32::EPSILON),
                "{cell:?} {net}"
            );
            if level
                .coverage
                .as_ref()
                .is_some_and(|box_| box_.contains(cell))
            {
                continue;
            }
            area += volume;
            let channels = [
                &gas.den,
                &gas.mom[0],
                &gas.mom[1],
                &gas.mom[2],
                gas.nrg_field().unwrap(),
                &magnetic.bcell[2],
            ];
            for (value, field) in sum.iter_mut().zip(channels) {
                *value += volume * f64::from(*field.at(cell));
            }
        }
    }
    assert_eq!(area, 1.0);
    sum
}

#[test]
fn each_scheme_subcycles_and_conserves_the_six_leaf_totals() {
    for scheme in [Timestepping::Euler, Timestepping::Rk2, Timestepping::Rk3] {
        let mut mesh = mesh(scheme);
        let dt = 1.0 / 256.0;
        assert_eq!(mesh.levels.len(), 2);
        let before = totals(&mesh);
        let probe = mesh.levels[1].state.geom.interior.iter().next().unwrap();
        let initial = *mesh.levels[1].state.fields.cons.den.at(probe);
        mesh.step_root_with_dt(dt);
        assert_ne!(*mesh.levels[1].state.fields.cons.den.at(probe), initial);
        for (ll, level) in mesh.levels.iter().enumerate() {
            assert_eq!(level.state.iteration, 1 << ll);
            assert_eq!(level.state.time, dt);
            assert_eq!(level.state.timestepping, scheme);
        }
        // up to six updates per leaf plus restriction and reflux. scale
        // by at least unit density for a signed momentum near zero.
        for (ii, (start, end)) in before.into_iter().zip(totals(&mesh)).enumerate() {
            let bound = 16.0 * f64::from(f32::EPSILON) * start.abs().max(1.0);
            assert!(
                (end - start).abs() < bound,
                "{scheme:?} channel {ii}: {start} -> {end}"
            );
        }
    }
}

fn state_bits(mesh: &Mesh) -> Vec<u32> {
    let mut bits = Vec::new();
    for level in &mesh.levels {
        let fields = &level.state.fields;
        let magnetic = fields.mhd.as_ref().unwrap();
        let gas = &fields.cons;
        for cell in level.state.geom.interior.iter() {
            for field in [
                &gas.den,
                &gas.mom[0],
                &gas.mom[1],
                &gas.mom[2],
                gas.nrg_field().unwrap(),
                &magnetic.bcell[0],
                &magnetic.bcell[1],
                &magnetic.bcell[2],
            ] {
                bits.push(field.at(cell).to_bits());
            }
            for axis in 0..2 {
                let face = &magnetic.bface[axis];
                bits.push(face.at(cell).to_bits());
                let mut high = cell;
                high[axis] += 1;
                bits.push(face.at(high).to_bits());
            }
        }
    }
    bits
}

#[test]
fn native_single_precision_restart_preserves_both_levels_and_the_next_step() {
    use symbi::sim::checkpoint::{Metadata, write_hierarchy_checkpoint};
    let directory = std::env::temp_dir().join(format!("symbi-precision-{}", std::process::id()));
    std::fs::create_dir(&directory).unwrap();
    let file = directory.join("levels.h5");
    let path = file.to_str().unwrap();
    let dt = 1.0 / 256.0;
    let mut live = mesh(Timestepping::Rk3);
    live.step_root_with_dt(dt);
    let before = state_bits(&live);
    let levels: Vec<_> = live.levels.iter().map(|level| &level.state).collect();
    write_hierarchy_checkpoint(&levels, path, &Metadata::new()).unwrap();
    assert_eq!(state_bits(&live), before);
    let mut restored = mesh(Timestepping::Rk3);
    assert_ne!(state_bits(&restored), before);
    assert_eq!(restored.restore_from_checkpoint(path).unwrap(), 2);
    assert_eq!(state_bits(&restored), before);
    restored.prime();
    assert_eq!(state_bits(&restored), before);
    for run in [&mut live, &mut restored] {
        run.step_root_with_dt(dt);
        for (ll, level) in run.levels.iter().enumerate() {
            assert_eq!(level.state.time, 2.0 * dt);
            assert_eq!(level.state.iteration, 2 << ll);
        }
    }
    assert_ne!(state_bits(&live), before);
    assert_eq!(state_bits(&live), state_bits(&restored));
    std::fs::remove_file(file).unwrap();
    std::fs::remove_dir(directory).unwrap();
}
