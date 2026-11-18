// =============================================================================
// viscous_recovery_freshness.rs
//
// the viscous transport writes the conserved momentum after the step's last
// recovery, so the stored primitives predate the conserved state until they
// are recovered, and the recovered primitives are stale in every cut halo
// until they are exchanged. the post-step recipe declares both requirements
// on the viscous phase and this gate holds them apart: the pass leaves the
// primitives inconsistent and the recovery does not touch the conserved
// fields; with the recipe as declared, two tiles cut through a viscous vortex
// array equal one tile bit for bit over several steps, and a run of eight
// steps equals four steps, a restart's recovery, and four more; a table
// without the halo refresh breaks the two-tile equality, and a table without
// the recovery breaks the restart equality. a cell the post-step recovery cannot land ends the
// fold with the tile and the cell that failed.
//
// the acceptance order on a device, held by a kernel set whose recovery queues its status writes
// the way a device queue does, landing them when the status reduction drains the tile's queue:
// each tile's recovery, status and ghost fill run inside that tile's device scope, the status
// follows the recovery, the failing cell is read in a later scope of the same tile, and a
// failure the queue still holds at the recovery's return ends the fold. a host scan right after
// the recovery reads the status before the writes land and accepts the step.
//
// run: cargo test -p symbi --test viscous_recovery_freshness
// =============================================================================
use std::cell::{Cell, RefCell};
use std::f64::consts::PI;
use symbi::regimes::substrate_newton::AdiabaticSubstrateKernelSet;
use symbi::sim::decomp::{LocalCopy, Partition, Schedule, Topology, exchange_grid, unflatten};
use symbi_sim::stage::{
    FieldSet, PostStepError, Recover, Refresh, RefreshAt, StepContext, StepOp, StepPhase, fold_post_step_with,
    fold_stage, StageArgs,
};
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_geometry::Cartesian;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::newtonian::Newtonian;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::state::Prim;
use symbi_sim::substrate_seam::{KernelSet, WithViscosity};
use symbi_xpu::{CpuSpace, HostMemory};

type Sim = SimState<Newtonian, 2, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>;
type Kern = AdiabaticSubstrateKernelSet<HostMemory, f64, 2>;
type Store = FieldStore<2, 2, HostMemory, f64>;

const N: usize = 32;
const H: f64 = 1.0 / N as f64;
const GAMMA: f64 = 1.4;
const NU: f64 = 0.02;
const STEPS: usize = 8;

/// the domain's boundary condition: periodic on every axis, or open (outflow) faces
#[derive(Clone, Copy)]
enum Outer {
    Periodic,
    Open,
}

impl Outer {
    fn topology(self) -> Topology<2> {
        match self {
            Outer::Periodic => Topology::wrapping([true; 2]),
            Outer::Open => Topology::open(),
        }
    }
}

/// a vortex array whose velocity varies along both axes, so the viscous stress reads across
/// every cut, in a density ripple. a cut face is `CoarseFine` (filled by the exchange); an
/// uncut periodic axis wraps within the tile; an open domain's outer faces are outflow
fn tile(partition: &Partition<2>, flat: usize, outer: Outer) -> (Sim, Kern) {
    let counts = partition.counts();
    let tc = unflatten(flat, counts);
    let ext = partition.tile_extents(tc);
    let bnd = Boundaries(std::array::from_fn(|a| {
        let face = |on_edge: bool| match (outer, on_edge) {
            (Outer::Periodic, _) if counts[a] > 1 => BoundaryType::CoarseFine,
            (Outer::Periodic, _) => BoundaryType::Periodic,
            (Outer::Open, true) => BoundaryType::Outflow,
            (Outer::Open, false) => BoundaryType::CoarseFine,
        };
        [face(tc[a] == 0), face(tc[a] + 1 == counts[a])]
    }));
    let sim = Sim::build(Newtonian, IdealGas { gamma: GAMMA }, Cartesian)
        .cells([ext[0].1, ext[1].1])
        .origin([0.0, 0.0])
        .spacing([H, H])
        .index_offset([ext[0].0 as isize, ext[1].0 as isize])
        .boundaries(bnd)
        .cfl(0.3)
        .timestepping(Timestepping::Euler)
        .allocate()
        .expect("sim")
        .set_initial(|[x, y]| {
            Prim::adiabatic(
                Density(1.0 + 0.1 * (2.0 * PI * x).cos() * (2.0 * PI * y).cos()),
                Tensor::new([0.3 * (2.0 * PI * y).sin() * (2.0 * PI * x).cos(), -0.3 * (2.0 * PI * x).sin() * (2.0 * PI * y).cos()]),
                Pressure(1.0),
            )
        })
        .build();
    let k = Kern::new(GAMMA, 0.3, &sim.geom.allocated).with_viscosity(NU);
    (sim, k)
}

/// the post-step context of the tiles in this process: work in place, the count its own
/// maximum, the halos refreshed through the schedule's exchange and the physical fill
struct TilesStep<'a> {
    schedule: &'a Schedule<2>,
    kernels: &'a [&'a Kern],
}

impl<'a> StepContext<2, 2, HostMemory> for TilesStep<'a> {
    fn on_tile(&self, _k: usize, f: &mut dyn FnMut()) {
        f()
    }
    fn combine_max(&mut self, local: usize) -> usize {
        local
    }
    fn refresh_halos(&mut self, stores: &[&Store], _at: RefreshAt) {
        let devices = vec![0i32; stores.len()];
        exchange_grid(stores, self.schedule, &devices, &LocalCopy);
        for (k, store) in stores.iter().enumerate() {
            self.kernels[k].ghost_fill(store);
        }
    }
}

/// the viscous phase under one declaration: the recipe's, or one with a requirement dropped
fn viscous_table(recover: Recover, refresh: Refresh) -> [StepPhase; 1] {
    [StepPhase {
        name: "viscous",
        op: StepOp::Viscous,
        reads: FieldSet::PRIM,
        writes: FieldSet::CONS,
        recover,
        refresh,
        property: "viscous transport",
    }]
}

/// prime every tile (recovery, physical fill, the cut halos) as the drivers do
fn prime(stores: &[&Store], kernels: &[&Kern], schedule: &Schedule<2>) {
    for (k, store) in stores.iter().enumerate() {
        kernels[k].c2p(store);
        kernels[k].ghost_fill(store);
    }
    exchange_grid(stores, schedule, &vec![0; stores.len()], &LocalCopy);
    for (k, store) in stores.iter().enumerate() {
        kernels[k].ghost_fill(store);
    }
}

/// `steps` forward-euler steps over the tiles: the stage fold per tile, the halo exchange,
/// then the post-step table
fn march(stores: &[&Store], kernels: &[&Kern], schedule: &Schedule<2>, table: &[StepPhase], steps: usize) -> Result<(), PostStepError> {
    let stages = Timestepping::Euler.stages();
    for _ in 0..steps {
        let dt = stores.iter().zip(kernels).map(|(s, k)| k.cfl(s)).fold(f64::INFINITY, f64::min);
        for (ii, &(a0, ac)) in stages.iter().enumerate() {
            for (k, store) in stores.iter().enumerate() {
                let args = StageArgs {
                    dt,
                    a0,
                    ac,
                    stage: ii,
                    n_stages: stages.len(),
                    injection_weight: symbi_sim::driver::downstream_injection_weight(stages, ii),
                    allow_elision: false,
                    exit_fraction: symbi_sim::driver::stage_exit_fraction(stages, ii),
                };
                let outcome = fold_stage(store, kernels[k], args, &mut |_| {});
                assert_eq!(outcome, symbi_sim::stage::StageOutcome::Accepted, "a stage of the vortex array asked for a retry");
            }
            exchange_grid(stores, schedule, &vec![0; stores.len()], &LocalCopy);
            for (k, store) in stores.iter().enumerate() {
                kernels[k].ghost_fill(store);
            }
        }
        let mut cx = TilesStep { schedule, kernels };
        fold_post_step_with(table, stores, kernels, dt, &mut cx, |_| true)?;
    }
    Ok(())
}

/// the conserved density and momentum of every cell on the whole grid
fn assembled(stores: &[&Store], partition: &Partition<2>) -> Vec<u64> {
    let counts = partition.counts();
    let mut out = vec![0u64; 3 * N * N];
    for (flat, store) in stores.iter().enumerate() {
        let ext = partition.tile_extents(unflatten(flat, counts));
        let lo = [store.geom.interior.spaces[0].lo, store.geom.interior.spaces[1].lo];
        let (den, m0, m1) = (store.fields.cons.den.view(), store.fields.cons.mom[0].view(), store.fields.cons.mom[1].view());
        for c in store.geom.interior.iter() {
            let g = (ext[0].0 + (c[0] - lo[0]) as usize) * N + ext[1].0 + (c[1] - lo[1]) as usize;
            out[3 * g] = den.at(c).to_bits();
            out[3 * g + 1] = m0.at(c).to_bits();
            out[3 * g + 2] = m1.at(c).to_bits();
        }
    }
    out
}

fn run(partition: &Partition<2>, table: &[StepPhase], steps: usize) -> Vec<u64> {
    run_with(partition, table, steps, Outer::Periodic)
}

fn run_with(partition: &Partition<2>, table: &[StepPhase], steps: usize, outer: Outer) -> Vec<u64> {
    let mut built: Vec<(Sim, Kern)> = (0..partition.n_tiles()).map(|f| tile(partition, f, outer)).collect();
    let schedule = Schedule::derive(partition.counts(), built[0].0.geom.ng, &outer.topology());
    let stores: Vec<&Store> = built.iter().map(|(s, _)| &**s).collect();
    let kernels: Vec<&Kern> = built.iter().map(|(_, k)| k).collect();
    prime(&stores, &kernels, &schedule);
    march(&stores, &kernels, &schedule, table, steps).expect("the accepted state recovered");
    let out = assembled(&stores, partition);
    drop(stores);
    drop(kernels);
    built.clear();
    out
}

/// a restart's recovery: the primitives rebuilt from the conserved fields, the physical
/// ghosts filled and the cut halos exchanged, as a resumed run does before its first step
fn restart(stores: &[&Store], kernels: &[&Kern], schedule: &Schedule<2>) {
    prime(stores, kernels, schedule);
}

fn one_tile() -> Partition<2> {
    Partition::explicit([N, N], [Vec::new(), Vec::new()]).unwrap()
}

fn two_tiles() -> Partition<2> {
    Partition::explicit([N, N], [vec![N / 2], Vec::new()]).unwrap()
}

/// the pass changes the conserved momentum and leaves the primitives inconsistent with it;
/// the recovery changes no conserved field
#[test]
fn the_viscous_pass_leaves_the_primitives_behind_and_the_recovery_keeps_the_conserved_state() {
    let partition = one_tile();
    let (sim, kern) = tile(&partition, 0, Outer::Periodic);
    let schedule = Schedule::derive([1, 1], sim.geom.ng, &Topology::wrapping([true; 2]));
    prime(&[&sim], &[&kern], &schedule);
    let dt = kern.cfl(&sim);
    let before: Vec<u64> = assembled(&[&sim], &partition);
    let vel_before: Vec<u64> = sim.geom.interior.iter().map(|c| sim.fields.prim.vel[0].view().at(c).to_bits()).collect();
    kern.viscous(&sim, dt);
    let after = assembled(&[&sim], &partition);
    assert_ne!(before, after, "the viscous pass changed no conserved field; the premise is vacuous");
    let vel_after: Vec<u64> = sim.geom.interior.iter().map(|c| sim.fields.prim.vel[0].view().at(c).to_bits()).collect();
    assert_eq!(vel_before, vel_after, "the pass rewrote the primitives itself");
    kern.c2p(&sim);
    let vel_recovered: Vec<u64> = sim.geom.interior.iter().map(|c| sim.fields.prim.vel[0].view().at(c).to_bits()).collect();
    assert_ne!(vel_after, vel_recovered, "the stored primitives already agreed with the conserved state; the premise is vacuous");
    assert_eq!(after, assembled(&[&sim], &partition), "the recovery changed a conserved field");
}

/// the recipe as declared: two tiles equal one tile over several steps, and eight steps equal
/// four, a restart's recovery, and four more
#[test]
fn the_declared_recipe_holds_across_a_cut_and_across_a_restart() {
    let table = viscous_table(Recover::Primitives, Refresh::Halos);
    let one = run(&one_tile(), &table, STEPS);
    let two = run(&two_tiles(), &table, STEPS);
    assert_eq!(one, two, "two tiles differ from one tile under the declared recipe");
    let partition = one_tile();
    let (sim, kern) = tile(&partition, 0, Outer::Periodic);
    let schedule = Schedule::derive([1, 1], sim.geom.ng, &Topology::wrapping([true; 2]));
    prime(&[&sim], &[&kern], &schedule);
    march(&[&sim], &[&kern], &schedule, &table, STEPS / 2).unwrap();
    restart(&[&sim], &[&kern], &schedule);
    march(&[&sim], &[&kern], &schedule, &table, STEPS / 2).unwrap();
    assert_eq!(assembled(&[&sim], &partition), one, "a restarted run differs from the uninterrupted one under the declared recipe");
}

/// a table without the halo refresh: the exchanged halos hold primitives that predate the
/// recovery, and two tiles depart from one
#[test]
fn without_the_halo_refresh_two_tiles_depart_from_one() {
    let table = viscous_table(Recover::Primitives, Refresh::None);
    let one = run(&one_tile(), &table, STEPS);
    let two = run(&two_tiles(), &table, STEPS);
    assert_ne!(one, two, "two tiles equal one tile without the halo refresh; the gate is vacuous");
}

/// a table without the recovery: the uninterrupted run carries stale primitives into the
/// next reconstruction and a restarted run recovers fresh ones, so they depart
#[test]
fn without_the_recovery_a_restart_departs_from_the_uninterrupted_run() {
    let table = viscous_table(Recover::None, Refresh::Halos);
    let uninterrupted = run(&one_tile(), &table, STEPS);
    let partition = one_tile();
    let (sim, kern) = tile(&partition, 0, Outer::Periodic);
    let schedule = Schedule::derive([1, 1], sim.geom.ng, &Topology::wrapping([true; 2]));
    prime(&[&sim], &[&kern], &schedule);
    march(&[&sim], &[&kern], &schedule, &table, STEPS / 2).unwrap();
    restart(&[&sim], &[&kern], &schedule);
    march(&[&sim], &[&kern], &schedule, &table, STEPS / 2).unwrap();
    assert_ne!(assembled(&[&sim], &partition), uninterrupted, "a restart equals the uninterrupted run without the recovery; the gate is vacuous");
}

/// the cut on the second axis and the two-axis cut, under periodic and open outer faces:
/// the viscous stress reads the cross derivative at every face, so a tile corner across two
/// cuts feeds the pass, and so does the corner beyond a cut side and an open outer face
#[test]
fn the_declared_recipe_holds_across_a_cut_on_each_axis() {
    let table = viscous_table(Recover::Primitives, Refresh::Halos);
    let y_cut = Partition::explicit([N, N], [Vec::new(), vec![N / 2]]).unwrap();
    let quad = Partition::explicit([N, N], [vec![N / 2], vec![N / 2]]).unwrap();
    for outer in [Outer::Periodic, Outer::Open] {
        let one = run_with(&one_tile(), &table, STEPS, outer);
        assert_eq!(one, run_with(&y_cut, &table, STEPS, outer), "a cut on the second axis departs from one tile");
        assert_eq!(one, run_with(&quad, &table, STEPS, outer), "the two-axis cut departs from one tile");
    }
}

/// a conserved state the recovery cannot land, planted in the second of two tiles after the
/// stages: the post-step fold ends at the viscous phase, naming that tile and that cell, and
/// leaves the conserved state the viscous pass wrote
#[test]
fn a_cell_the_post_step_recovery_cannot_land_ends_the_fold_with_its_tile_and_cell() {
    let partition = two_tiles();
    let built: Vec<(Sim, Kern)> = (0..partition.n_tiles()).map(|f| tile(&partition, f, Outer::Periodic)).collect();
    let schedule = Schedule::derive(partition.counts(), built[0].0.geom.ng, &Outer::Periodic.topology());
    let stores: Vec<&Store> = built.iter().map(|(s, _)| &**s).collect();
    let kernels: Vec<&Kern> = built.iter().map(|(_, k)| k).collect();
    prime(&stores, &kernels, &schedule);
    let interior = &stores[1].geom.interior;
    let cell = [interior.spaces[0].lo + 3, interior.spaces[1].lo + 4];
    // a total energy far below the cell's kinetic energy: no recovery lands it
    stores[1].fields.cons.nrg_field().expect("nrg").view_mut().set(cell, -1.0e3);
    let dt = stores.iter().zip(&kernels).map(|(s, k)| k.cfl(s)).fold(f64::INFINITY, f64::min);
    let table = viscous_table(Recover::Primitives, Refresh::Halos);
    let mut cx = TilesStep { schedule: &schedule, kernels: &kernels };
    let failure = fold_post_step_with(&table, &stores, &kernels, dt, &mut cx, |_| true).expect_err("the planted cell recovered");
    assert_eq!(failure.phase, "viscous", "{failure:?}");
    let named = format!("tile 1, cell {cell:?} code ");
    assert!(failure.detail.starts_with(&named), "the failure names {:?}, not {named:?}", failure.detail);
    assert!(*stores[1].fields.cons.nrg_field().expect("nrg").view().at(cell) < 0.0, "the planted energy left the conserved state");
}

/// a kernel set on tile `device` whose recovery queues its status writes, as a device queue
/// holds a kernel's writes until a synchronization drains it: `recovery_status` lands them,
/// then scans. every call checks it runs inside its own tile's scope and logs itself
struct QueuedRecovery<'a> {
    device: usize,
    current: &'a Cell<Option<usize>>,
    log: &'a RefCell<Vec<String>>,
    unrecoverable: Option<[isize; 2]>,
    queue: RefCell<Vec<([isize; 2], f64)>>,
}

impl QueuedRecovery<'_> {
    fn enter(&self, op: &str) {
        assert_eq!(self.current.get(), Some(self.device), "{op} of tile {} ran outside its device scope", self.device);
        self.log.borrow_mut().push(format!("{op} {}", self.device));
    }
}

impl KernelSet<2, 2, HostMemory, f64> for QueuedRecovery<'_> {
    fn flux(&self, _s: &Store, _dir: usize) {}
    fn c2p(&self, _s: &Store) {
        self.enter("c2p");
        if let Some(cell) = self.unrecoverable {
            self.queue.borrow_mut().push((cell, 2.0));
        }
    }
    fn recovery_status(&self, s: &Store) -> u8 {
        self.enter("status");
        for (cell, code) in self.queue.borrow_mut().drain(..) {
            s.fields.c2p_error.view_mut().set(cell, code);
        }
        symbi_sim::hydro_ops::scan_c2p_errors(s).0
    }
    fn godunov_stage(&self, _s: &Store, _dt: f64, _a0: f64, _ac: f64) {}
    fn cfl(&self, _s: &Store) -> f64 {
        1e-3
    }
    fn ghost_fill(&self, _s: &Store) {
        self.enter("ghost_fill");
        assert!(self.queue.borrow().is_empty(), "the ghost fill of tile {} ran before the recovery's writes landed", self.device);
    }
    fn snapshot(&self, _s: &Store) {}
    fn viscous(&self, _s: &Store, _dt: f64) {
        self.enter("viscous");
    }
    fn is_viscous(&self) -> bool {
        true
    }
}

/// a context that binds tile `k`'s device for the scope of each call and logs the scope
struct DeviceScopes<'a> {
    current: &'a Cell<Option<usize>>,
    log: &'a RefCell<Vec<String>>,
}

impl StepContext<2, 2, HostMemory> for DeviceScopes<'_> {
    fn on_tile(&self, k: usize, f: &mut dyn FnMut()) {
        self.log.borrow_mut().push(format!("on {k}"));
        self.current.set(Some(k));
        f();
        self.current.set(None);
    }
    fn combine_max(&mut self, local: usize) -> usize {
        local
    }
    fn refresh_halos(&mut self, _stores: &[&Store], _at: RefreshAt) {
        self.log.borrow_mut().push("refresh".to_string());
    }
}

/// the post-step fold over two tiles whose recoveries queue their status writes, the second
/// tile's recovery failing at `unrecoverable` when given: the fold's outcome and its log
fn queued_fold(unrecoverable: Option<[isize; 2]>) -> (Result<(), PostStepError>, Vec<String>) {
    let partition = two_tiles();
    let built: Vec<(Sim, Kern)> = (0..partition.n_tiles()).map(|f| tile(&partition, f, Outer::Periodic)).collect();
    let stores: Vec<&Store> = built.iter().map(|(s, _)| &**s).collect();
    let (current, log) = (Cell::new(None), RefCell::new(Vec::new()));
    let fakes: Vec<QueuedRecovery> = (0..2)
        .map(|device| QueuedRecovery { device, current: &current, log: &log, unrecoverable: unrecoverable.filter(|_| device == 1), queue: RefCell::new(Vec::new()) })
        .collect();
    let kernels: Vec<&QueuedRecovery> = fakes.iter().collect();
    let table = viscous_table(Recover::Primitives, Refresh::Halos);
    let mut cx = DeviceScopes { current: &current, log: &log };
    let outcome = fold_post_step_with(&table, &stores, &kernels, 1e-3, &mut cx, |_| true);
    assert!(fakes.iter().all(|f| f.queue.borrow().is_empty()), "a recovery's queued writes never landed");
    (outcome, log.into_inner())
}

/// every tile's recovery, status and ghost fill run in that tile's device scope, the status
/// after the recovery and the fill after the status
#[test]
fn the_post_step_recovery_is_accepted_through_its_status_on_the_tiles_device() {
    let (outcome, log) = queued_fold(None);
    outcome.expect("two recoverable tiles");
    let expected = [
        "on 0", "viscous 0", "on 1", "viscous 1", "on 0", "c2p 0", "status 0", "on 0", "ghost_fill 0", "on 1", "c2p 1", "status 1", "on 1", "ghost_fill 1",
        "refresh",
    ];
    assert_eq!(log, expected);
}

/// a failure the second tile's queue holds when its recovery returns ends the fold with that
/// tile and cell; the cell is read in a later scope of the same tile, and no ghost fill follows
#[test]
fn a_recovery_failure_still_queued_at_its_return_ends_the_fold_with_its_tile_and_cell() {
    let probe = tile(&two_tiles(), 1, Outer::Periodic).0;
    let cell = [probe.geom.interior.spaces[0].lo + 3, probe.geom.interior.spaces[1].lo + 4];
    let (outcome, log) = queued_fold(Some(cell));
    let failure = outcome.expect_err("a failure landed by the status reduction was accepted");
    assert_eq!(failure.phase, "viscous", "{failure:?}");
    assert_eq!(failure.detail, format!("tile 1, cell {cell:?} code {}", symbi_hydro::c2p_result::ErrorCode(2)));
    let expected = ["on 0", "viscous 0", "on 1", "viscous 1", "on 0", "c2p 0", "status 0", "on 0", "ghost_fill 0", "on 1", "c2p 1", "status 1", "on 1"];
    assert_eq!(log, expected);
}
