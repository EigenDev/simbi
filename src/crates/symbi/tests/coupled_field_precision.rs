// =============================================================================
// coupled_field_precision.rs
//
// single-precision RMHD on a periodic square. inspect every accepted interval
// for conservation, solenoidality, and execution of the coupled transfers.
//
// usage:
//   cargo test -p symbi --test coupled_field_precision
// =============================================================================
use symbi::sim::evolve::{CoupledRk3, PredictionCounts};
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_geometry::Cartesian;
use symbi_hydro::{
    eos::IdealGas,
    mhd_state::MhdPrim,
    quantity::{Density, Pressure},
    rmhd::Rmhd,
    state::Prim,
};
use symbi_xpu::{CpuSpace, HostMemory};

#[path = "coupled_field_precision/partitions.rs"]
mod partitions;
type Grid<Sc = f32> =
    SimStateGeneric<Rmhd, 2, 3, Cartesian, IdealGas<Sc>, CpuSpace, HostMemory, Sc>;
const WIDTH: usize = 16;
const STEP: f64 = 1.0 / 512.0;
const GAMMA: f32 = 4.0 / 3.0;

fn seed(gamma: f32, speed: f32) -> Grid {
    patch(
        gamma,
        speed,
        [WIDTH; 2],
        [0; 2],
        Boundaries::uniform(BoundaryType::Periodic),
    )
}

fn patch<Sc: symbi_sim::distributed_checkpoint::BlockScalar>(
    gamma: Sc,
    speed: Sc,
    cells: [usize; 2],
    offset: [isize; 2],
    boundaries: Boundaries<2>,
) -> Grid<Sc> {
    Grid::<Sc>::build(Rmhd, IdealGas { gamma }, Cartesian)
        .cells(cells)
        .index_offset(offset)
        .ghosts(5)
        .spacing([1.0 / WIDTH as f64; 2])
        .boundaries(boundaries)
        .cfl(0.3)
        .timestepping(Timestepping::Rk3)
        .allocate()
        .unwrap()
        .set_initial(|[xx, yy]| {
            let wave = |coord: f64| (std::f64::consts::TAU * coord).sin();
            MhdPrim::new(
                Prim::adiabatic(
                    Density(Sc::from_f64(1.0 + 0.25 * wave(xx))),
                    Tensor::new([
                        speed,
                        Sc::from_f64(0.0625 * wave(xx)),
                        Sc::from_f64(0.03125),
                    ]),
                    Pressure(Sc::from_f64(1.0 + 0.125 * wave(yy))),
                ),
                Tensor::new([0.25, 0.125, 0.0625].map(Sc::from_f64)),
            )
        })
        .seed_faces_uniform([0.25, 0.125].map(Sc::from_f64))
        .build()
}

fn snapshot(grid: &Grid) -> Vec<[f32; 8]> {
    let gas = &grid.fields.cons;
    let magnetic = grid.fields.mhd.as_ref().unwrap();
    grid.geom
        .interior
        .iter()
        .map(|cell| {
            let state = [
                *gas.den.at(cell),
                *gas.nrg_field().unwrap().at(cell),
                *gas.mom[0].at(cell),
                *gas.mom[1].at(cell),
                *gas.mom[2].at(cell),
                *magnetic.bcell[2].at(cell),
                *magnetic.bface[0].at(cell),
                *magnetic.bface[1].at(cell),
            ];
            assert!(state.iter().all(|value| value.is_finite()));
            let [ii, jj] = cell;
            let net = (f64::from(*magnetic.bface[0].at([ii + 1, jj])) - f64::from(state[6]))
                + (f64::from(*magnetic.bface[1].at([ii, jj + 1])) - f64::from(state[7]));
            // one rounding per incident face per stage on the unit field scale.
            assert!(
                net.abs() <= 12.0 * grid.iteration as f64 * f64::from(f32::EPSILON),
                "{cell:?} {net}"
            );
            state
        })
        .collect()
}

#[test]
fn coupled_single_precision_transports_periodic_gas_and_field() {
    let mut grid = seed(GAMMA, 0.125);
    let entry = snapshot(&grid);
    assert_eq!(entry.len(), WIDTH * WIDTH);
    let mut plan = CoupledRk3::new(&mut grid).unwrap();
    for interval in 1..=3 {
        let stop = STEP * interval as f64;
        plan.advance_to(stop).unwrap();
        assert_eq!(
            (plan.state().time, plan.state().iteration),
            (stop, interval)
        );
        assert_eq!(
            plan.counts(),
            PredictionCounts {
                predicted: interval,
                ..Default::default()
            }
        );
        let output = snapshot(plan.state());
        for slot in 0..8 {
            let mean_change = entry
                .iter()
                .zip(&output)
                .map(|(before, after)| f64::from(after[slot]) - f64::from(before[slot]))
                .sum::<f64>()
                / entry.len() as f64;
            // the largest initial component is energy, below four. allow
            // one rounding at that scale for each RK stage.
            assert!(
                mean_change.abs() <= 12.0 * interval as f64 * f64::from(f32::EPSILON),
                "{slot} {mean_change}"
            );
        }
        for slot in [0, 1, 5, 7] {
            assert!(
                entry
                    .iter()
                    .zip(&output)
                    .any(|(before, after)| before[slot] != after[slot]),
                "static channel {slot}"
            );
        }
    }
}

#[test]
fn gamma_is_checked_at_the_storage_precision() {
    let unsupported = GAMMA.next_up();
    let allocation = Grid::<f32>::build(Rmhd, IdealGas { gamma: unsupported }, Cartesian)
        .cells([WIDTH; 2])
        .ghosts(5)
        .spacing([1.0 / WIDTH as f64; 2])
        .boundaries(Boundaries::uniform(BoundaryType::Periodic))
        .cfl(0.3)
        .timestepping(Timestepping::Rk3)
        .allocate();
    assert!(matches!(
        allocation,
        Err(ConfigError::Rk3ConstrainedTransport)
    ));

    // the grid and the predictor each validate the EOS at their own entry.
    let mut grid = seed(GAMMA, 0.125);
    grid.physics.eos.gamma = unsupported;
    assert!(
        CoupledRk3::new(&mut grid)
            .err()
            .unwrap()
            .detail
            .contains("gamma")
    );
}

#[test]
fn one_sided_fan_uses_the_ordinary_single_precision_step() {
    let mut grid = seed(GAMMA, 0.94);
    let mut plan = CoupledRk3::new(&mut grid).unwrap();
    plan.advance_to(STEP).unwrap();
    assert_eq!(plan.state().time, STEP);
    assert_eq!(
        plan.counts(),
        PredictionCounts {
            ordinary: 1,
            ..Default::default()
        }
    );
    let mut reference = seed(GAMMA, 0.94);
    let kernels =
        symbi::regimes::substrate_rmhd::RmhdSubstrateKernelSet::<HostMemory, f32, 2>::new(
            f64::from(GAMMA),
            reference.cfl,
            1.5,
            &reference.geom.allocated,
        )
        .with_solver(symbi::prelude::Solver::Hlle)
        .unwrap()
        .ct_method(CtMethod::Contact)
        .with_poynting_energy_flux()
        .unwrap();
    symbi::sim::evolve::evolve(&mut reference, &kernels, STEP).unwrap();
    assert_eq!((reference.time, reference.iteration), (STEP, 1));
    for (cell, (observed, expected)) in snapshot(plan.state())
        .into_iter()
        .zip(snapshot(&reference))
        .enumerate()
    {
        assert_eq!(
            observed.map(f32::to_bits),
            expected.map(f32::to_bits),
            "cell {cell}"
        );
    }
}

#[test]
fn two_sided_entropy_wave_converges_in_both_sweeps() {
    use std::f64::consts::{PI, TAU};
    const SPEED: f64 = 0.25;
    const END: f64 = 1. / 16.;
    for dd in 0..2 {
        let errors = [16, 32, 64].map(|width| {
            let dx = 1. / width as f64;
            // the constant field and pressure leave a passive density wave.
            // integrating over the cell multiplies the sine by sinc(pi dx).
            let average = |coord: f64, time: f64| {
                1. + 0.25 * (TAU * (coord - SPEED * time)).sin() * (PI * dx).sin() / (PI * dx)
            };
            let mut speed = [0.0f32; 3];
            speed[dd] = SPEED as f32;
            let field = [0.25, 0.125, 0.0625];
            let mut grid = Grid::<f32>::build(Rmhd, IdealGas { gamma: GAMMA }, Cartesian)
                .cells([width; 2])
                .origin([-0.5; 2])
                .ghosts(5)
                .spacing([dx; 2])
                .boundaries(Boundaries::uniform(BoundaryType::Periodic))
                .cfl(0.3)
                .timestepping(Timestepping::Rk3)
                .allocate()
                .unwrap()
                .set_initial(|coord| {
                    MhdPrim::new(
                        Prim::adiabatic(
                            Density(average(coord[dd], 0.) as f32),
                            Tensor::new(speed),
                            Pressure(1.),
                        ),
                        Tensor::new(field),
                    )
                })
                .seed_faces_uniform([field[0], field[1]])
                .build();
            grid.max_dt = dx / 8.;
            let mut plan = CoupledRk3::new(&mut grid).unwrap();
            plan.advance_to(END).unwrap();
            let state = plan.state();
            let expected = width as u64 / 2;
            assert_eq!((state.time, state.iteration), (END, expected));
            assert_eq!(
                plan.counts(),
                PredictionCounts {
                    predicted: expected,
                    ..Default::default()
                }
            );
            let mut error = 0.;
            let mut displacement = 0.;
            for cell in state.geom.interior.iter() {
                let coord = state.geom.centroid(cell)[dd];
                let exact = average(coord, END);
                let actual = f64::from(*state.fields.prim.rho.at(cell));
                error += (actual - exact).abs() * dx * dx;
                displacement += (exact - average(coord, 0.)).abs() * dx * dx;
            }
            eprintln!("entropy axis {dd} width {width} displacement {displacement:e} L1 {error:e}");
            assert!(displacement > 0.01 && error > 0. && error < displacement);
            error
        });
        for pair in errors.windows(2) {
            // PLM gives second order away from the limited extrema.
            // require the same minimum order as the refined entropy wave.
            let order = (pair[0] / pair[1]).log2();
            assert!(order > 1.6, "axis {dd} L1 order {order}");
        }
    }
}
