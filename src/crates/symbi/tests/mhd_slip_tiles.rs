// =============================================================================
// mhd_slip_tiles.rs
//
// the implicit magnetic-slip midpoint solve and its commit over a level cut
// into tiles, in lockstep, reproduce the level held whole bit for bit. on
// periodic adiabatic grids whose slip body's shell the cuts cross, 2.5D on two
// and six tiles and 3D on two and eight, the tiles take the whole grid's
// iteration count and residual, and after the commit every face each tile
// owns, every closing face it shares at a cut, the cell field and the energy
// of every interior cell equal the whole grid's, and the heat receipt booked
// once equals the whole grid's. a worker holding no tile of the level performs
// the same sequence of face refreshes, cell exchanges and sums as the worker
// holding them, given the same global sums, so the two stay in lockstep.
//
// run: cargo test -p symbi --test mhd_slip_tiles
// =============================================================================

use symbi::sim::decomp::{LocalCopy, Partition, Schedule, TileCuts, Topology, exchange_grid, unflatten};
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_geometry::Cartesian;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::mhd_state::MhdPrim;
use symbi_hydro::newtonian_mhd::NewtonianMhd;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::state::Prim;
use symbi_ib::{Body, BodyCollection, MagneticSpec, SurfaceSpec};
use symbi_substrate::regimes::mhd_substrate::{
    magnetic_slip_mixed_dot, CutHalo, SlipHalo, SlipShape, magnetic_slip_commit, magnetic_slip_commit_tiles, magnetic_slip_solve, magnetic_slip_solve_tiles,
};
use symbi_exec::engine::device_sync;
use symbi_xpu::{CpuSpace, DefaultMemory, DefaultSpace, ExecutionSpace, HostMemory, MemorySpace};

type Sim = SimStateGeneric<NewtonianMhd, 2, 3, Cartesian, IdealGas<f64>, CpuSpace, HostMemory, f64>;
type Store<const D: usize> = FieldStore<D, 3, HostMemory, f64>;
type Sim3 = SimStateGeneric<NewtonianMhd, 3, 3, Cartesian, IdealGas<f64>, CpuSpace, HostMemory, f64>;
const N3: usize = 16;

const N: usize = 32;
const GAMMA: f64 = 5.0 / 3.0;
const BODY: [f64; 2] = [0.5, 0.5];
const R_BODY: f64 = 0.22;
// four times the fixture's explicit step, so the solve takes several iterations
const DT: f64 = 4e-3;

fn slip_spec() -> MagneticSpec {
    MagneticSpec::Slip { diffusivity_ratio: 2.0, shell_width: 0.12, slip_length_ratio: 1.5, field_regularization: 0.1, placement: 0.0 }
}

// the grid, or the tile of it whose first cell sits at `offset`, placed as production places a
// tile: the whole grid's origin and an index offset
fn build(cells: [usize; 2], offset: [usize; 2], boundaries: Boundaries<2>) -> Sim {
    build_in::<CpuSpace, HostMemory>(cells, offset, boundaries)
}

fn build_in<Space: ExecutionSpace, Mem: MemorySpace>(
    cells: [usize; 2],
    offset: [usize; 2],
    boundaries: Boundaries<2>,
) -> SimStateGeneric<NewtonianMhd, 2, 3, Cartesian, IdealGas<f64>, Space, Mem, f64> {
    let dx = 1.0 / N as f64;
    let k = 2.0 * std::f64::consts::PI;
    let (a0, b0) = (0.3, 0.2);
    let sim = SimStateGeneric::<NewtonianMhd, 2, 3, Cartesian, IdealGas<f64>, Space, Mem, f64>::build(NewtonianMhd, IdealGas { gamma: GAMMA }, Cartesian)
        .cells(cells)
        .origin([0.0, 0.0])
        .spacing([dx, dx])
        .index_offset([offset[0] as isize, offset[1] as isize])
        .boundaries(boundaries)
        .cfl(0.3)
        .allocate()
        .expect("2.5D sim")
        .set_initial(move |[x, y]| {
            let bx = |xf: f64| -a0 * (k * xf).cos() * (k * y).sin();
            let by = |yf: f64| a0 * (k * x).sin() * (k * yf).cos();
            MhdPrim::new(
                Prim::adiabatic(Density(1.0 + 0.2 * (k * x).sin()), Tensor::new([0.1, -0.05, 0.0]), Pressure(1.0)),
                Tensor::new([0.5 * (bx(x - 0.5 * dx) + bx(x + 0.5 * dx)), 0.5 * (by(y - 0.5 * dx) + by(y + 0.5 * dx)), b0 * (k * x).cos() * (k * y).cos()]),
            )
        })
        .seed_faces(move |axis, [x, y]| match axis {
            0 => -a0 * (k * x).cos() * (k * y).sin(),
            _ => a0 * (k * x).sin() * (k * y).cos(),
        })
        .build();
    sim.with_bodies(BodyCollection::new().add(
        Body::black_hole(0, Tensor::new(BODY), Tensor::zeros(), 1.0, R_BODY, 0.05, 1.0, 1.0, R_BODY)
            .with_surface(SurfaceSpec::Drain)
            .with_magnetic(slip_spec()),
    ))
}

fn heat<const D: usize>(sim: &Store<D>) -> Vec<u64> {
    sim.immersed.as_ref().unwrap().diagnostics.consolidate().iter().map(|d| d.slip_heat_delta.to_bits()).collect()
}

// a 3D grid, or the tile of it whose first cell sits at `offset`, with smooth faces and cells
fn build3(cells: [usize; 3], offset: [usize; 3], boundaries: Boundaries<3>) -> Sim3 {
    let dx = 1.0 / N3 as f64;
    let k = 2.0 * std::f64::consts::PI;
    let sim = Sim3::build(NewtonianMhd, IdealGas { gamma: GAMMA }, Cartesian)
        .cells(cells)
        .origin([0.0; 3])
        .spacing([dx; 3])
        .index_offset(std::array::from_fn(|a| offset[a] as isize))
        .boundaries(boundaries)
        .cfl(0.3)
        .allocate()
        .expect("3D sim")
        .set_initial(move |[x, y, z]| {
            MhdPrim::new(
                Prim::adiabatic(Density(1.0 + 0.2 * (k * x).sin()), Tensor::new([0.1, -0.05, 0.02]), Pressure(1.0)),
                Tensor::new([0.3 * (k * y).sin(), 0.3 * (k * z).sin(), 0.2 * (k * x).sin()]),
            )
        })
        .seed_faces(move |axis, [x, y, z]| match axis {
            0 => 0.3 * (k * y).sin(),
            1 => 0.3 * (k * z).sin(),
            _ => 0.2 * (k * x).sin(),
        })
        .build();
    sim.with_bodies(BodyCollection::new().add(
        Body::black_hole(0, Tensor::new([0.5; 3]), Tensor::zeros(), 1.0, R_BODY, 0.05, 1.0, 1.0, R_BODY)
            .with_surface(SurfaceSpec::Drain)
            .with_magnetic(slip_spec()),
    ))
}

// the slip midpoint on the whole grid and on its tiles; every tile's interior state against the
// whole grid's at the same cells
fn assert_tiles_match_whole<const D: usize>(n: usize, cuts: [Vec<usize>; D], whole: &Store<D>, tile: impl Fn([usize; D], [usize; D], Boundaries<D>) -> Store<D>) {
    let receipt = magnetic_slip_solve(whole, DT, GAMMA, 1e-10, 500);
    assert!(receipt.converged && receipt.iterations > 2, "the whole solve took {} iterations; the gate is weak", receipt.iterations);
    magnetic_slip_commit(whole, DT, GAMMA);
    let whole_heat = heat(whole);
    assert!(whole_heat.len() == 1 && f64::from_bits(whole_heat[0]) > 0.0, "the whole grid booked no heat");

    let partition = Partition::explicit([n; D], cuts.clone()).expect("cuts inside the grid");
    let counts = partition.counts();
    let n_tiles = partition.n_tiles();
    let extents: Vec<[(usize, usize); D]> = (0..n_tiles).map(|f| partition.tile_extents(unflatten(f, counts))).collect();
    let tiles: Vec<Store<D>> = extents
        .iter()
        .map(|ext| {
            let bnd = Boundaries(std::array::from_fn(|a| {
                let kind = if counts[a] > 1 { BoundaryType::CoarseFine } else { BoundaryType::Periodic };
                [kind, kind]
            }));
            tile(std::array::from_fn(|a| ext[a].1), std::array::from_fn(|a| ext[a].0), bnd)
        })
        .collect();
    let stores: Vec<&Store<D>> = tiles.iter().collect();
    let schedule = Schedule::derive(counts, stores[0].geom.ng, &Topology::wrapping([true; D]));
    let devices = vec![0i32; n_tiles];
    exchange_grid(&stores, &schedule, &devices, &LocalCopy);
    let tile_cuts = TileCuts { schedule: &schedule, devices: &devices, transport: &LocalCopy };
    let halo = CutHalo { cuts: &tile_cuts };
    let shape = SlipShape::of(stores[0]);
    let tiled = magnetic_slip_solve_tiles(&stores, &shape, DT, GAMMA, 1e-10, 500, &halo);
    assert_eq!(tiled.iterations, receipt.iterations, "{cuts:?}: iterations");
    assert_eq!(tiled.final_residual_norm.to_bits(), receipt.final_residual_norm.to_bits(), "{cuts:?}: final residual");
    magnetic_slip_commit_tiles(&stores, &shape, DT, GAMMA, &halo, true);
    assert_eq!(heat(stores[0]), whole_heat, "{cuts:?}: the booked heat");
    for s in &stores[1..] {
        assert!(heat(*s).iter().all(|h| *h == 0.0f64.to_bits()), "{cuts:?}: a second tile booked heat");
    }

    let wm = whole.fields.mhd.as_ref().unwrap();
    let wlo: [isize; D] = std::array::from_fn(|a| whole.geom.interior.spaces[a].lo);
    let mut compared = 0usize;
    for (s, ext) in stores.iter().zip(&extents) {
        let m = s.fields.mhd.as_ref().unwrap();
        let tlo: [isize; D] = std::array::from_fn(|a| s.geom.interior.spaces[a].lo);
        for c in s.geom.interior.iter() {
            let g: [isize; D] = std::array::from_fn(|a| c[a] - tlo[a] + ext[a].0 as isize + wlo[a]);
            for k in 0..3 {
                assert_eq!(m.bcell[k].at(c).to_bits(), wm.bcell[k].at(g).to_bits(), "{cuts:?}: bcell {k} at {g:?}");
            }
            assert_eq!(s.fields.cons.nrg_field().unwrap().at(c).to_bits(), whole.fields.cons.nrg_field().unwrap().at(g).to_bits(), "{cuts:?}: energy at {g:?}");
            for d in 0..D {
                assert_eq!(m.bface[d].at(c).to_bits(), wm.bface[d].at(g).to_bits(), "{cuts:?}: face {d} at {g:?}");
                // the closing face of the tile's last cell along d, shared at a cut
                if c[d] == s.geom.interior.spaces[d].hi - 1 {
                    let (mut cc, mut gg) = (c, g);
                    cc[d] += 1;
                    gg[d] += 1;
                    assert_eq!(m.bface[d].at(cc).to_bits(), wm.bface[d].at(gg).to_bits(), "{cuts:?}: closing face {d} at {gg:?}");
                }
            }
            compared += 1;
        }
    }
    assert_eq!(compared, n.pow(D as u32), "{cuts:?}: the tiles cover {compared} cells");
}

#[test]
fn two_tiles_cut_through_the_slip_shell_solve_and_commit_as_the_whole_grid() {
    let whole = build([N; 2], [0; 2], Boundaries::uniform(BoundaryType::Periodic));
    assert_tiles_match_whole::<2>(N, [vec![16], vec![]], &whole.store, |c, o, b| build(c, o, b).store);
}

#[test]
fn six_uneven_tiles_cut_through_the_slip_shell_solve_and_commit_as_the_whole_grid() {
    let whole = build([N; 2], [0; 2], Boundaries::uniform(BoundaryType::Periodic));
    assert_tiles_match_whole::<2>(N, [vec![11, 21], vec![13]], &whole.store, |c, o, b| build(c, o, b).store);
}

#[test]
fn three_dimensional_tiles_cut_through_the_slip_shell_solve_and_commit_as_the_whole_grid() {
    for cuts in [[vec![8], vec![], vec![]], [vec![7], vec![9], vec![6]]] {
        let whole = build3([N3; 3], [0; 3], Boundaries::uniform(BoundaryType::Periodic));
        assert_tiles_match_whole::<3>(N3, cuts, &whole.store, |c, o, b| build3(c, o, b).store);
    }
}

/// a halo that logs every operation in order, delegating to `inner` and keeping the global sums
struct Recording<'a> {
    inner: &'a dyn SlipHalo<2, 3, HostMemory, f64>,
    log: std::cell::RefCell<Vec<char>>,
    sums: std::cell::RefCell<Vec<symbi_algebra::ExactSum>>,
}

impl SlipHalo<2, 3, HostMemory, f64> for Recording<'_> {
    fn faces(&self, stores: &[&Store<2>]) {
        self.log.borrow_mut().push('F');
        self.inner.faces(stores);
    }
    fn cells(&self, stores: &[&Store<2>], fields: &[&symbi_grid::Field<f64, 2, HostMemory>]) {
        self.log.borrow_mut().push('C');
        self.inner.cells(stores, fields);
    }
    fn sum(&self, local: symbi_algebra::ExactSum) -> symbi_algebra::ExactSum {
        self.log.borrow_mut().push('S');
        let global = self.inner.sum(local);
        self.sums.borrow_mut().push(global.clone());
        global
    }
}

/// a halo standing for a worker that holds none of the level's tiles: it logs every operation
/// and answers each sum with the global one the full worker saw
struct Replay {
    log: std::cell::RefCell<Vec<char>>,
    sums: std::cell::RefCell<std::collections::VecDeque<symbi_algebra::ExactSum>>,
}

impl SlipHalo<2, 3, HostMemory, f64> for Replay {
    fn faces(&self, stores: &[&Store<2>]) {
        assert!(stores.is_empty());
        self.log.borrow_mut().push('F');
    }
    fn cells(&self, stores: &[&Store<2>], _fields: &[&symbi_grid::Field<f64, 2, HostMemory>]) {
        assert!(stores.is_empty());
        self.log.borrow_mut().push('C');
    }
    fn sum(&self, local: symbi_algebra::ExactSum) -> symbi_algebra::ExactSum {
        assert_eq!(local.value().to_bits(), 0.0f64.to_bits(), "a worker without tiles contributes zero");
        self.log.borrow_mut().push('S');
        self.sums.borrow_mut().pop_front().expect("the empty worker asks for more sums than the full one")
    }
}

#[test]
fn a_worker_holding_no_tile_of_the_level_performs_the_same_exchanges_and_sums() {
    let whole = build([N; 2], [0; 2], Boundaries::uniform(BoundaryType::Periodic));
    let stores = [&whole.store];
    let shape = SlipShape::of(stores[0]);
    let own = symbi_substrate::regimes::mhd_substrate::OwnHalo;
    let full = Recording { inner: &own, log: Default::default(), sums: Default::default() };
    let receipt = magnetic_slip_solve_tiles(&stores, &shape, DT, GAMMA, 1e-10, 500, &full);
    assert!(receipt.converged && receipt.iterations > 2, "the solve took {} iterations; the gate is weak", receipt.iterations);
    // the predictor deposits heat in cells. only the commit books one sum per slip body.
    let norms_and_products = 2 + 2 * receipt.iterations;
    assert_eq!(full.sums.borrow().len(), norms_and_products, "predictor reduced an unused heat receipt");
    assert_eq!(shape.bodies.len(), 1);
    magnetic_slip_commit_tiles(&stores, &shape, DT, GAMMA, &full, true);
    assert_eq!(full.sums.borrow().len(), norms_and_products + shape.bodies.len());
    let booked = f64::from_bits(heat(&whole.store)[shape.bodies[0]]);
    assert!(booked.is_finite() && booked > 0.0, "booked heat {booked}");
    let empty = Replay { log: Default::default(), sums: std::cell::RefCell::new(full.sums.borrow().clone().into()) };
    let replayed = magnetic_slip_solve_tiles::<2, 3, HostMemory, f64>(&[], &shape, DT, GAMMA, 1e-10, 500, &empty);
    magnetic_slip_commit_tiles::<2, 3, HostMemory, f64>(&[], &shape, DT, GAMMA, &empty, true);
    assert_eq!(replayed.iterations, receipt.iterations, "the empty worker stopped after another pass");
    assert_eq!(*empty.log.borrow(), *full.log.borrow(), "the empty worker's exchanges and sums differ");
    assert!(empty.sums.borrow().is_empty(), "the empty worker asked for fewer sums");
    let log: String = full.log.borrow().iter().collect();
    assert!(log.matches('S').count() >= 2 * receipt.iterations && log.contains('F') && log.contains('C'), "{log}");
}



#[test]
fn the_mixed_dot_rounds_once_across_faces_and_cells_on_the_selected_backend() {
    let sim = build_in::<DefaultSpace, DefaultMemory>(
        [N; 2], [0; 2], Boundaries::uniform(BoundaryType::Periodic),
    );
    device_sync::<DefaultMemory>();
    let workspace = sim.fields.mhd.as_ref().unwrap().magnetic_slip.as_ref().unwrap();
    let axial = workspace.z.as_ref().unwrap();
    // a rounded first face sum loses the unit term. every halo and closing face carries a sentinel.
    let large = 2.0_f64.powi(60);
    for (left, right) in workspace.iterate.b.iter().zip(&workspace.rhs.b)
        .chain([(&axial.iterate, &axial.rhs)])
    {
        for cell in left.domain().iter() {
            left.set(cell, 1.0);
            right.set(cell, f64::NAN);
        }
        for cell in sim.geom.interior.iter() {
            right.set(cell, 0.0);
        }
    }
    let mut cells = sim.geom.interior.iter();
    let first = cells.next().unwrap();
    let second = cells.next().unwrap();
    workspace.rhs.b[0].set(first, large);
    workspace.rhs.b[0].set(second, 1.0);
    workspace.rhs.b[1].set(first, -large);
    axial.rhs.set(first, 3.0);
    let dot = |with_cells: bool| magnetic_slip_mixed_dot(
        &sim.store, &workspace.iterate, with_cells.then_some(&axial.iterate),
        &workspace.rhs, with_cells.then_some(&axial.rhs),
    );
    assert_eq!(dot(true), 4.0);
    assert_eq!(dot(false), 1.0);
}

#[test]
fn the_selected_backend_restores_a_failed_mixed_solve_and_books_only_the_commit() {
    let sim = build_in::<DefaultSpace, DefaultMemory>(
        [N; 2], [0; 2], Boundaries::uniform(BoundaryType::Periodic),
    );
    let snapshot = || {
        device_sync::<DefaultMemory>();
        let magnetic = sim.fields.mhd.as_ref().unwrap();
        let mut values = Vec::new();
        for face in &magnetic.bface.b {
            values.extend(face.domain().iter().map(|cell| face.at(cell).to_bits()));
        }
        for field in [&magnetic.bcell[2], sim.fields.cons.nrg_field().unwrap()] {
            values.extend(sim.geom.interior.iter().map(|cell| field.at(cell).to_bits()));
        }
        values
    };
    let heat = || sim.immersed.as_ref().unwrap().diagnostics.consolidate()[0].slip_heat_delta;
    let before = snapshot();
    let failed = magnetic_slip_solve(&sim.store, DT, GAMMA, 1e-10, 1);
    assert!(!failed.converged && failed.iterations == 1);
    assert!(snapshot() == before, "failed solve changed faces, axial field or energy");
    assert_eq!(heat(), 0.0);
    let solved = magnetic_slip_solve(&sim.store, DT, GAMMA, 1e-10, 500);
    assert!(solved.converged && solved.iterations > 1);
    assert!(snapshot() == before, "candidate published before commit");
    assert_eq!(heat(), 0.0);
    magnetic_slip_commit(&sim.store, DT, GAMMA);
    assert!(snapshot() != before, "commit left the input unchanged");
    let booked = heat();
    assert!(booked.is_finite() && booked > 0.0, "booked heat {booked}");
}
