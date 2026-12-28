// =============================================================================
// worker_grid_precision_processes.rs
//
// the grid worker march across real processes with its fields in single and in
// double precision: ideal newtonian MHD on the periodic orszag-tang plane, cut
// unevenly along x (27 and 37 columns) between two workers, with the
// first-order correction fired on one cell against the cut at a named step and
// stage. the cell across the face is clean, so the worker holding it corrects
// on the flag that crosses the cut, and every worker audits the shared faces
// after every exchange point.
// - in double precision the grid march reproduces `evolve_worker` on the same
//   two workers bit for bit: one collective stage and one exchange serve both
// - in each precision the two workers reproduce the one-worker run under the
//   same flag bit for bit, cells and staggered faces, with the two copies of
//   every shared face equal, div B at round-off, one troubled cell on the
//   worker holding it and one clean-tile correction on its neighbor
// - the same strips cross the link at four bytes a value in single precision
//   and eight in double: the payload bytes of the halo frames halve, the
//   frames stand
// - two workers holding their fields in different precisions part at the
//   handshake by that name, before any field moves, and both exit failing
// - a march entered at a nonzero time that halts before accepting a step
//   reports no accepted step and the clock it entered at, on the grid march
//   in each precision and on `evolve_worker`
// - a rejection forced on worker 1 in the predictor or the corrector replays
//   the step on both workers from its entry: each counts the one rejection,
//   the accepted timestep is halved, and cells and faces equal the run that
//   takes the same timestep with no rejection, on the grid march in each
//   precision and on `evolve_worker`
// - a kernel set carrying an operator of the post-step recipe, the viscous
//   transport or the horizon excision, is refused by the grid march in each
//   precision by the operator's name before any step, and marched by
//   `evolve_worker`, which folds the recipe
//
// run: cargo test -p symbi --test worker_grid_precision_processes
// =============================================================================

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::io::Read;
use std::ops::ControlFlow;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};
use symbi::prelude::SimSubstrate;
use symbi::sim::decomp::{LocalCopy, Partition, Topology, stage_schema, unflatten};
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_fabric::rendezvous::{Identity, Rendezvous, connect};
use symbi_fabric::{Digest, HaloValue, WorkerId};
use symbi_geometry::Cartesian;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::mhd_state::MhdPrim;
use symbi_hydro::newtonian_mhd::NewtonianMhd;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::state::Prim;
use symbi_sim::atlas::{ExchangePlan, Placement, TileId};
use symbi_sim::phase_table::PhaseTable;
use symbi_sim::plan_exchange::PlanExchange;
use symbi_sim::substrate_seam::RegimeKind;
use symbi_sim::worker::{Injection, WorkerConfig, WorkerError, evolve_grid_worker, evolve_worker};
use symbi_xpu::{CpuSpace, HostMemory};

const ROLE: &str = "SYMBI_FABRIC_TEST_ROLE";
const N: usize = 64;
const H: f64 = 1.0 / N as f64;
/// the column the plane is cut at between the two workers
const CUT: usize = 27;
const GAMMA: f64 = 5.0 / 3.0;
const STEPS: u64 = 8;
const TROUBLE_STEP: u64 = 3;
/// the step a rejection arm rejects, and a capped arm caps
const REJECT_STEP: u64 = 5;
/// the viscosity and the excision radius of the arms whose sets carry a post-step operator
const RECIPE_NU: f64 = 1.0e-3;
const RECIPE_RADIUS: f64 = 0.1;
const TRANSFER_DEADLINE: Duration = Duration::from_secs(8);
const STARTUP_DEADLINE: Duration = Duration::from_secs(8);
const WATCHDOG: Duration = Duration::from_secs(120);

#[derive(Clone)]
struct Arm {
    cuts0: Vec<usize>,
    owner: Vec<u32>,
}

impl Arm {
    fn env(&self) -> Vec<(&'static str, String)> {
        let list = |v: &[usize]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",");
        vec![("W_CUTS0", list(&self.cuts0)), ("W_OWNER", self.owner.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","))]
    }

    fn from_env() -> Self {
        let list = |name: &str| -> Vec<usize> { std::env::var(name).unwrap_or_default().split(',').filter(|s| !s.is_empty()).map(|s| s.parse().unwrap()).collect() };
        Self { cuts0: list("W_CUTS0"), owner: list("W_OWNER").into_iter().map(|x| x as u32).collect() }
    }

    fn partition(&self) -> Partition<2> {
        Partition::explicit([N, N], [self.cuts0.clone(), vec![]]).unwrap()
    }

    fn workers(&self) -> u32 {
        self.owner.iter().max().unwrap() + 1
    }
}

fn env_u64(name: &str) -> Option<u64> {
    std::env::var(name).ok().and_then(|v| v.parse().ok())
}

macro_rules! precision {
    ($module:ident, $s:ty) => {
        pub mod $module {
            use super::*;

            type Sim = SimStateGeneric<NewtonianMhd, 2, 3, Cartesian, IdealGas<$s>, CpuSpace, HostMemory, $s>;

            /// the orszag-tang vortex: a periodic magnetized flow whose face field is one function
            /// of the whole-grid face position, so every tile seeds the same value on a shared face
            fn tile(arm: &Arm, flat: usize) -> Sim {
                let p = arm.partition();
                let counts = p.counts();
                let ext = p.tile_extents(unflatten(flat, counts));
                let bnd = Boundaries(std::array::from_fn(|a| {
                    let kind = if counts[a] > 1 { BoundaryType::CoarseFine } else { BoundaryType::Periodic };
                    [kind, kind]
                }));
                Sim::build(NewtonianMhd, IdealGas { gamma: GAMMA as $s }, Cartesian)
                    .cells([ext[0].1, ext[1].1])
                    .spacing([H, H])
                    .origin([0.0; 2])
                    .index_offset([ext[0].0 as isize, ext[1].0 as isize])
                    .boundaries(bnd)
                    .cfl(0.3)
                    .timestepping(Timestepping::Rk2)
                    .allocate()
                    .expect("sim")
                    .set_initial(|[x, y]| {
                        MhdPrim::new(
                            Prim::adiabatic(Density((GAMMA * GAMMA) as $s), Tensor::new([-(2.0 * PI * y).sin() as $s, (2.0 * PI * x).sin() as $s, 0.0]), Pressure(GAMMA as $s)),
                            Tensor::new([-(2.0 * PI * y).sin() as $s, (4.0 * PI * x).sin() as $s, 0.0]),
                        )
                    })
                    .seed_faces(|axis, [x, y]| match axis {
                        0 => -(2.0 * PI * y).sin() as $s,
                        _ => (4.0 * PI * x).sin() as $s,
                    })
                    .build()
            }

            /// a worker's record of what it holds: (kind, global i, global j, bits). kind 0 is the
            /// conserved density of an owned cell; kind 1 + d is a face of component d at the
            /// tile's own index, its closing copy on a cut included, so a shared face is recorded
            /// by both of its tiles. a value's bits are those of the value widened to f64
            fn dump(sims: &[Sim], mine: &[usize], partition: &Partition<2>) -> Vec<u8> {
                let mut out = Vec::new();
                let mut push = |kind: u64, g: [usize; 2], v: $s| {
                    for w in [kind, g[0] as u64, g[1] as u64, f64::from(v).to_bits()] {
                        out.extend_from_slice(&w.to_le_bytes());
                    }
                };
                for (sim, &flat) in sims.iter().zip(mine) {
                    let ext = partition.tile_extents(unflatten(flat, partition.counts()));
                    let lo = [sim.geom.interior.spaces[0].lo, sim.geom.interior.spaces[1].lo];
                    let den = sim.fields.cons.den.view();
                    for c in sim.geom.interior.iter() {
                        let g = [ext[0].0 + (c[0] - lo[0]) as usize, ext[1].0 + (c[1] - lo[1]) as usize];
                        push(0, g, *den.at(c));
                    }
                    let mhd = sim.fields.mhd.as_ref().unwrap();
                    for d in 0..2 {
                        let view = mhd.bface.b[d].view();
                        for i in 0..=ext[0].1 {
                            for j in 0..=ext[1].1 {
                                if (d == 0 && j == ext[1].1) || (d == 1 && i == ext[0].1) {
                                    continue;
                                }
                                let g = [(ext[0].0 + i) % N, (ext[1].0 + j) % N];
                                push(1 + d as u64, g, *view.at([lo[0] + i as isize, lo[1] + j as isize]));
                            }
                        }
                    }
                }
                out
            }

            /// the largest |div B| times the cell width over a tile's interior cells from that
            /// tile's own faces
            fn tile_div(sim: &Sim) -> f64 {
                let mhd = sim.fields.mhd.as_ref().unwrap();
                let (bx, by) = (mhd.bface.b[0].view(), mhd.bface.b[1].view());
                let mut worst = 0.0f64;
                for c in sim.geom.interior.iter() {
                    let div = (f64::from(*bx.at([c[0] + 1, c[1]])) - f64::from(*bx.at(c))) + (f64::from(*by.at([c[0], c[1] + 1])) - f64::from(*by.at(c)));
                    worst = worst.max(div.abs());
                }
                worst
            }

            #[test]
            fn a_local_grid_batches_the_ragged_magnetic_faces() {
                use symbi_sim::decomp::Schedule;
                use symbi::sim::grid_march::{march_tiles, prime_tiles};
                let run = |threads| {
                    rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(|| {
                        let arm = Arm { cuts0: vec![12, CUT, 48], owner: vec![0, 0, 0, 0] };
                        let partition = arm.partition();
                        let mine: Vec<_> = (0..partition.n_tiles()).collect();
                        let mut grid: Vec<_> = mine.iter().map(|&ii| tile(&arm, ii)).collect();
                        let schedule = Schedule::derive(partition.counts(), grid[0].geom.ng, &Topology::wrapping([true; 2]));
                        let devices = vec![0; grid.len()];
                        let kernels: Vec<_> = grid.iter().map(|s| s.substrate().ct_method(CtMethod::Uct)).collect();
                        let sets: Vec<_> = kernels.iter().collect();
                        let initial = dump(&grid, &mine, &partition);
                        let mut stores: Vec<_> = grid.iter_mut().collect();
                        prime_tiles(&stores, &sets, &schedule, &devices, &LocalCopy).unwrap();
                        let report = march_tiles(&mut stores, &sets, &schedule, &devices, &LocalCopy, 1.0, 1, |tiles| {
                            if tiles[0].iteration >= STEPS { ControlFlow::Break(()) } else { ControlFlow::Continue(()) }
                        });
                        assert!(report.halt.is_none(), "{:?}", report.halt);
                        assert!(grid.iter().all(|sim| sim.iteration == STEPS));
                        let mut state = dump(&grid, &mine, &partition);
                        assert!(state != initial);
                        for sim in &grid {
                            state.extend(sim.time.to_le_bytes());
                            let mhd = sim.fields.mhd.as_ref().unwrap();
                            for field in sim.fields.cons.mom.iter().chain(&sim.fields.cons.nrg).chain((0..3).map(|dd| &mhd.bcell[dd])) {
                                let view = field.view();
                                for cc in sim.geom.interior.iter() {
                                    state.extend(view.at(cc).to_le_bytes());
                                }
                            }
                        }
                        (state, report.tile_work)
                    })
                };
                let (ordered, serial) = run(1);
                let (parallel, work) = run(2);
                assert_eq!(serial.flux, 0);
                use symbi_sim::tile_schedule::{Request, request};
                let expected = if request() == Request::TileOrder { 0 } else { 2 * STEPS };
                assert_eq!((work.flux, work.update, work.recovery), (expected, 0, 0), "{work:?}");
                assert!(ordered == parallel, "a field or clock changed across tile schedules");
            }

            pub fn run_worker(arm: &Arm, me: WorkerId, out: PathBuf) -> Result<(), WorkerError> {
                let partition = arm.partition();
                let n = partition.n_tiles();
                let owner: Vec<WorkerId> = arm.owner.iter().map(|&w| WorkerId(w)).collect();
                let placement = Placement::new(arm.workers(), owner).expect("placement");
                let mine: Vec<usize> = (0..n).filter(|&f| placement.owner_of(TileId(f as u32)) == me).collect();
                let mut built: Vec<Sim> = mine.iter().map(|&f| tile(arm, f)).collect();
                // the arm's post-step operator, configured on every tile's set
                let kernels: Vec<_> = built
                    .iter()
                    .map(|s| {
                        use symbi_sim::substrate_seam::{WithExcision, WithViscosity};
                        match std::env::var("W_RECIPE").ok().as_deref() {
                            Some("viscous") => s.substrate().with_viscosity(RECIPE_NU),
                            Some("excise") => s.substrate().with_excision(RECIPE_RADIUS, 1.0, 1.0),
                            Some(other) => panic!("recipe {other}"),
                            None if env_u64("W_UCT") == Some(1) => s.substrate().ct_method(CtMethod::Uct),
                            None => s.substrate(),
                        }
                    })
                    .collect();
                let tiles: Vec<TileId> = mine.iter().map(|&f| TileId(f as u32)).collect();
                let schema = stage_schema(&built[0].store, &kernels[0]).expect("stage halo requirements");
                assert!(schema.entries.iter().all(|e| e.element == <$s as HaloValue>::ELEMENT), "the schema names another element than the fields hold");
                let plan = ExchangePlan::compile(&partition, &Topology::wrapping([true; 2]), &schema, built[0].geom.ng).expect("plan");
                let exchange = PlanExchange::new(&plan, &placement, me, PhaseTable::flat(2).unwrap());
                let devices = vec![0i32; n];
                let r = Rendezvous {
                    me,
                    coordinator: "127.0.0.1:0".parse().unwrap(),
                    announce: Some(PathBuf::from(std::env::var("W_COORD").unwrap())),
                    bind: None,
                    advertise: None,
                    identity: Identity {
                        credential: 0x0D7A,
                        build_id: "worker_grid_precision_processes".into(),
                        config_digest: Digest(1),
                        plan_digest: plan.digest,
                        placement_digest: placement.digest(),
                        phase_table_digest: PhaseTable::flat(2).unwrap().digest(),
                        ng: built[0].geom.ng as u32,
                        workers: arm.workers(),
                        block_credit: 4096,
                        field_element: <$s as HaloValue>::ELEMENT,
                    },
                    startup: STARTUP_DEADLINE,
                };
                let lens = exchange.lens();
                let max_payload = (lens.iter().max().copied().unwrap_or(0) * 8).max(64);
                let (link, session) = connect(&r, max_payload)?;
                let mut fabric = exchange.fabric(link, session);
                let mut injection = Injection::default();
                // a failed timestep estimate on this worker's first tile at the march's first step
                if env_u64("W_BAD_CFL_ON") == Some(me.0 as u64) {
                    injection.invalid_cfl_at = Some(0);
                }
                // a rejection forced on this worker at a stage of the rejected step, and on every
                // worker a cap of that step's timestep
                if env_u64("W_REJECT_ON") == Some(me.0 as u64) {
                    injection.reject_at = vec![(REJECT_STEP, env_u64("W_REJECT_STAGE").unwrap() as usize)];
                }
                if let Some(bits) = env_u64("W_CAP_BITS") {
                    injection.cap_dt_at = Some((REJECT_STEP, bits));
                }
                let start_time: f64 = std::env::var("W_START").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0);
                if let Some(stage) = env_u64("W_TROUBLE_STAGE") {
                    injection.trouble_at = Some((TROUBLE_STEP, stage as usize, [env_u64("W_TROUBLE_I").unwrap() as isize, env_u64("W_TROUBLE_J").unwrap() as isize, 0]));
                }
                let cfg = WorkerConfig {
                    regime: RegimeKind::of::<$s, 2, NewtonianMhd>(),
                    timestepping: Timestepping::Rk2,
                    start_time,
                    t_final: 10.0,
                    max_steps: STEPS,
                    deadline: TRANSFER_DEADLINE,
                    injection,
                    audit_every_point: true,
                };
                for sim in built.iter_mut() {
                    sim.time = start_time;
                    sim.iteration = env_u64("W_ENTRY_ITERATION").unwrap_or(0);
                }
                let mut stores: Vec<&mut FieldStore<2, 3, HostMemory, $s>> = built.iter_mut().map(|s| &mut **s).collect();
                let kernel_refs: Vec<_> = kernels.iter().collect();
                let report = march(&tiles, &mut stores, &kernel_refs, &devices, &exchange, &mut fabric, &cfg)?;
                let stats = fabric.stats();
                fabric.finish(TRANSFER_DEADLINE)?;
                if let Some(count) = env_u64("W_OVERLAP") {
                    assert_eq!(report.overlapped_flux_stages, count);
                    assert_eq!(report.overlapped_edge_stages, count);
                }
                drop(stores);
                std::fs::write(&out, dump(&built, &mine, &partition)).unwrap();
                let div = built.iter().map(tile_div).fold(0.0, f64::max);
                println!(
                    "REPORT steps={} exchanges={} neighbor={} troubled={} frozen={} audits={} div={} audit_faces={} audit_bytes={} audit_us={} exchange_us={} halo_frames={} halo_bytes={} time={} halted={} rejections={} dts={}",
                    report.steps,
                    report.troubled_exchanges,
                    report.neighbor_corrections,
                    report.troubled_cells,
                    report.frozen_cells,
                    report.audits,
                    div.to_bits(),
                    report.audit_cost.faces,
                    report.audit_cost.wire_bytes,
                    report.audit_cost.elapsed.as_micros(),
                    report.timing.exchange.as_micros(),
                    stats.halo_frames_sent,
                    stats.halo_payload_bytes_sent,
                    report.time.to_bits(),
                    u8::from(report.halt.is_some()),
                    report.rejections,
                    report.dt_sequence.iter().map(|dt| dt.to_bits().to_string()).collect::<Vec<_>>().join(",")
                );
                Ok(())
            }
        }
    };
}

/// the march a worker runs: the grid worker march in either precision, or under
/// `W_MARCH=reference` the march of `evolve_worker`, which holds double-precision fields
mod marches {
    use super::*;
    type Store<S> = FieldStore<2, 3, HostMemory, S>;
    type Net = symbi_fabric::Fabric<symbi_fabric::TcpLink>;

    /// the run's observer of an accepted step: it lets the march continue, ends it after the
    /// step `W_STOP_AT` names, or fails on worker `W_FAIL_ON` after the step `W_FAIL_AT` names
    fn observe(iter: u64) -> Result<ControlFlow<()>, WorkerError> {
        if env_u64("W_STOP_AT") == Some(iter) {
            return Ok(ControlFlow::Break(()));
        }
        if env_u64("W_FAIL_AT") == Some(iter) && env_u64("W_FAIL_ON") == env_u64("W_ME") {
            return Err(WorkerError::Refused("the observer refuses this step".to_string()));
        }
        Ok(ControlFlow::Continue(()))
    }

    pub fn single<K: symbi_sim::substrate_seam::KernelSet<2, 3, HostMemory, f32>>(tiles: &[TileId], stores: &mut [&mut Store<f32>], kernels: &[&K], devices: &[i32], exchange: &PlanExchange<'_, 2>, fabric: &mut Net, cfg: &WorkerConfig) -> Result<symbi_sim::worker::WorkerReport, WorkerError> {
        evolve_grid_worker(tiles, stores, kernels, devices, exchange, &LocalCopy, fabric, cfg, &mut |_, _| Ok(()), |iter, _, _, _| observe(iter))
    }

    pub fn double<K: symbi_sim::substrate_seam::KernelSet<2, 3, HostMemory, f64>>(tiles: &[TileId], stores: &mut [&mut Store<f64>], kernels: &[&K], devices: &[i32], exchange: &PlanExchange<'_, 2>, fabric: &mut Net, cfg: &WorkerConfig) -> Result<symbi_sim::worker::WorkerReport, WorkerError> {
        if std::env::var("W_MARCH").is_ok_and(|v| v == "reference") {
            return evolve_worker(tiles, stores, kernels, devices, exchange, &LocalCopy, fabric, cfg, |iter, _, _, _| observe(iter));
        }
        evolve_grid_worker(tiles, stores, kernels, devices, exchange, &LocalCopy, fabric, cfg, &mut |_, _| Ok(()), |iter, _, _, _| observe(iter))
    }
}
mod single {
    use super::marches::single as march;
    use super::*;
    precision!(held, f32);
}
mod double {
    use super::marches::double as march;
    use super::*;
    precision!(held, f64);
}

fn worker_main() -> ! {
    let arm = Arm::from_env();
    let me = WorkerId(env_u64("W_ME").unwrap() as u32);
    let out = PathBuf::from(std::env::var("W_OUT").unwrap());
    // the precision this worker holds: the arm's, or its own under W_PRECISION_<worker>
    let precision = std::env::var(format!("W_PRECISION_{}", me.0)).or_else(|_| std::env::var("W_PRECISION")).expect("a precision");
    let ran = match precision.as_str() {
        "f32" => single::held::run_worker(&arm, me, out),
        "f64" => double::held::run_worker(&arm, me, out),
        other => panic!("precision {other}"),
    };
    match ran {
        Ok(()) => std::process::exit(0),
        Err(e) => {
            eprintln!("worker {me:?}: {e}");
            std::process::exit(2);
        }
    }
}

fn in_worker_role() -> bool {
    std::env::var(ROLE).is_ok()
}

#[derive(Debug, Clone, PartialEq)]
struct Report {
    steps: u64,
    exchanges: u64,
    neighbor: u64,
    troubled: u64,
    frozen: u64,
    audits: u64,
    div: f64,
    audit_faces: u64,
    audit_bytes: u64,
    audit_us: u64,
    exchange_us: u64,
    /// the halo frames this worker sent and the bytes of their payloads, the headers apart
    halo_frames: u64,
    halo_bytes: u64,
    /// the physical time the march reports, and whether it halted
    time: f64,
    halted: bool,
    /// the attempts the march rejected, and the bits of every accepted timestep in order
    rejections: u64,
    dts: Vec<u64>,
}

struct Outcome {
    code: Option<i32>,
    stderr: String,
    report: Option<Report>,
    records: Vec<(u64, usize, usize, u64)>,
}

fn parse_report(stdout: &str) -> Option<Report> {
    let line = stdout.lines().find(|l| l.contains("REPORT "))?;
    let line = &line[line.find("REPORT ")?..];
    let field = |name: &str| -> Option<String> {
        line.split_whitespace().find_map(|kv| kv.strip_prefix(&format!("{name}=")).map(str::to_string))
    };
    Some(Report {
        steps: field("steps")?.parse().ok()?,
        exchanges: field("exchanges")?.parse().ok()?,
        neighbor: field("neighbor")?.parse().ok()?,
        troubled: field("troubled")?.parse().ok()?,
        frozen: field("frozen")?.parse().ok()?,
        audits: field("audits")?.parse().ok()?,
        div: f64::from_bits(field("div")?.parse().ok()?),
        audit_faces: field("audit_faces")?.parse().ok()?,
        audit_bytes: field("audit_bytes")?.parse().ok()?,
        audit_us: field("audit_us")?.parse().ok()?,
        exchange_us: field("exchange_us")?.parse().ok()?,
        halo_frames: field("halo_frames")?.parse().ok()?,
        halo_bytes: field("halo_bytes")?.parse().ok()?,
        time: f64::from_bits(field("time")?.parse().ok()?),
        halted: field("halted")? == "1",
        rejections: field("rejections")?.parse().ok()?,
        dts: field("dts")?.split(',').filter(|v| !v.is_empty()).map(|v| v.parse().ok()).collect::<Option<Vec<u64>>>()?,
    })
}

fn run_arm(test: &str, tag: &str, arm: &Arm, extra: &[(&str, String)]) -> Vec<Outcome> {
    let dir = std::env::temp_dir().join(format!("symbi_grid_precision_worker_{}_{test}_{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let coord = dir.join("rendezvous");
    let mut children: Vec<(Child, PathBuf)> = (0..arm.workers())
        .map(|w| {
            let out = dir.join(format!("worker_{w}.rec"));
            let mut cmd = Command::new(std::env::current_exe().unwrap());
            cmd.args([test, "--exact", "--nocapture", "--test-threads=1"])
                .env(ROLE, "worker")
                .env("W_ME", w.to_string())
                .env("W_COORD", &coord)
                .env("W_OUT", &out)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());
            for (k, v) in arm.env() {
                cmd.env(k, v);
            }
            for (k, v) in extra {
                cmd.env(k, v);
            }
            (cmd.spawn().unwrap(), out)
        })
        .collect();
    let start = Instant::now();
    while children.iter_mut().any(|(c, _)| c.try_wait().unwrap().is_none()) {
        if start.elapsed() > WATCHDOG {
            for (c, _) in children.iter_mut() {
                let _ = c.kill();
            }
            panic!("the watchdog had to intervene");
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    let outcomes = children
        .iter_mut()
        .map(|(c, out)| {
            let status = c.wait().unwrap();
            let (mut stdout, mut stderr) = (String::new(), String::new());
            c.stdout.take().unwrap().read_to_string(&mut stdout).unwrap();
            c.stderr.take().unwrap().read_to_string(&mut stderr).unwrap();
            let records = std::fs::read(out)
                .map(|bytes| {
                    bytes
                        .chunks_exact(32)
                        .map(|r| {
                            let word = |k: usize| u64::from_le_bytes(r[8 * k..8 * k + 8].try_into().unwrap());
                            (word(0), word(1) as usize, word(2) as usize, word(3))
                        })
                        .collect()
                })
                .unwrap_or_default();
            Outcome {
                code: status.code(),
                stderr,
                report: parse_report(&stdout),
                records,
            }
        })
        .collect();
    let _ = std::fs::remove_dir_all(&dir);
    outcomes
}

/// the assembled grid of an arm: density per cell and each face component per distinct
/// global face; every shared face's copies are asserted equal
struct Assembled {
    den: Vec<u64>,
    faces: [Vec<u64>; 2],
}

fn assemble(outcomes: &[Outcome], label: &str) -> Assembled {
    let mut den = vec![None; N * N];
    let mut faces: [Vec<Option<u64>>; 2] = [vec![None; N * N], vec![None; N * N]];
    let mut copies: BTreeMap<(u64, usize, usize), Vec<u64>> = BTreeMap::new();
    for o in outcomes {
        for &(kind, i, j, bits) in &o.records {
            match kind {
                0 => assert!(den[i * N + j].replace(bits).is_none(), "{label}: cell ({i},{j}) written twice"),
                d => copies.entry((d, i, j)).or_default().push(bits),
            }
        }
    }
    let mut shared = 0;
    for ((d, i, j), values) in &copies {
        if values.len() > 1 {
            shared += 1;
            assert!(
                values.iter().all(|v| v == &values[0]),
                "{label}: the copies of face {d} at ({i},{j}) differ: {values:?}"
            );
        }
        faces[*d as usize - 1][i * N + j] = Some(values[0]);
    }
    assert!(shared > 0, "{label}: no face was held by two tiles");
    Assembled {
        den: den.into_iter().map(|c| c.expect("a cell no worker wrote")).collect(),
        faces: faces.map(|f| f.into_iter().map(|v| v.expect("a face no worker wrote")).collect()),
    }
}

fn assembled_div(a: &Assembled) -> f64 {
    let at = |d: usize, i: usize, j: usize| f64::from_bits(a.faces[d][(i % N) * N + (j % N)]);
    let mut worst = 0.0f64;
    for i in 0..N {
        for j in 0..N {
            let div = (at(0, i + 1, j) - at(0, i, j)) / H + (at(1, i, j + 1) - at(1, i, j)) / H;
            worst = worst.max(div.abs());
        }
    }
    worst
}

fn assert_all_ok(outcomes: &[Outcome], label: &str) {
    for (w, o) in outcomes.iter().enumerate() {
        assert_eq!(o.code, Some(0), "{label}: worker {w} failed:\n{}", o.stderr);
    }
}

fn uncut() -> Arm {
    Arm { cuts0: vec![], owner: vec![0] }
}

fn two_workers() -> Arm {
    Arm { cuts0: vec![CUT], owner: vec![0, 1] }
}

/// the flag on the cell against the cut on worker 0, in `stage` of the trouble step
fn flagged(stage: usize) -> Vec<(&'static str, String)> {
    vec![("W_TROUBLE_STAGE", stage.to_string()), ("W_TROUBLE_I", (CUT - 1).to_string()), ("W_TROUBLE_J", "10".to_string())]
}

fn with(precision: &str, extra: &[(&'static str, String)]) -> Vec<(&'static str, String)> {
    let mut env = vec![("W_PRECISION", precision.to_string())];
    env.extend(extra.iter().cloned());
    env
}

fn differing(a: &Assembled, b: &Assembled) -> usize {
    a.den.iter().zip(&b.den).filter(|(x, y)| x != y).count() + (0..2).map(|d| a.faces[d].iter().zip(&b.faces[d]).filter(|(x, y)| x != y).count()).sum::<usize>()
}

/// two uneven workers against one under the same flag, in `precision`: the assembled grid of the
/// cut run and its workers' halo traffic
fn assert_cut_matches_uncut(test: &str, precision: &str, stage: usize) -> (Assembled, u64, u64) {
    let label = format!("{precision}, stage {stage}");
    let epsilon = if precision == "f32" { f64::from(f32::EPSILON) } else { f64::EPSILON };
    let clean = run_arm(test, &format!("clean_{precision}_{stage}"), &uncut(), &with(precision, &[]));
    assert_all_ok(&clean, "clean");
    let clean_report = clean[0].report.clone().expect("report");
    assert_eq!((clean_report.troubled, clean_report.exchanges), (0, 0), "{label}: the vortex corrected by itself");
    let reference = run_arm(test, &format!("uncut_{precision}_{stage}"), &uncut(), &with(precision, &flagged(stage)));
    assert_all_ok(&reference, "uncut");
    let want = assemble_uncut(&reference);
    assert!(differing(&want, &assemble_uncut(&clean)) > 0, "{label}: the flag left the one-worker run unchanged; the gate is vacuous");
    let reference_report = reference[0].report.clone().expect("report");
    assert_eq!((reference_report.troubled, reference_report.frozen), (1, 0), "{label}: the one-worker census");
    let outcomes = run_arm(test, &format!("cut_{precision}_{stage}"), &two_workers(), &with(precision, &flagged(stage)));
    assert_all_ok(&outcomes, &label);
    // a step rounds each of a cell's four face values once: four epsilon a step
    let bound = 4.0 * STEPS as f64 * epsilon * 2.0;
    for (w, o) in outcomes.iter().enumerate() {
        let r = o.report.as_ref().expect("report");
        assert_eq!(r.steps, STEPS, "{label}: worker {w} steps");
        assert_eq!(r.frozen, 0, "{label}: worker {w} froze a cell");
        assert_eq!(r.exchanges, 1, "{label}: worker {w} flag exchanges");
        assert_eq!(r.troubled, u64::from(w == 0), "{label}: worker {w} troubled cells");
        assert_eq!(r.neighbor, u64::from(w == 1), "{label}: worker {w} clean-tile corrections");
        assert_eq!(r.audits, 1 + 2 * STEPS, "{label}: worker {w} audits");
        assert!(r.div <= bound, "{label}: worker {w} tile-local div B {:e} over {bound:e}", r.div);
    }
    let got = assemble(&outcomes, &label);
    // the divergence of the assembled grid, each shared face taken once, in cell widths
    assert!(assembled_div(&got) * H <= bound, "{label}: assembled div B {:e} over {bound:e}", assembled_div(&got) * H);
    assert_eq!(differing(&got, &want), 0, "{label}: the two workers differ from the one-worker run");
    let (frames, bytes) = outcomes.iter().map(|o| o.report.as_ref().unwrap()).fold((0, 0), |(f, b), r| (f + r.halo_frames, b + r.halo_bytes));
    (got, frames, bytes)
}

/// the assembled grid of a one-worker run, whose faces no second tile holds
fn assemble_uncut(outcomes: &[Outcome]) -> Assembled {
    let mut den = vec![0u64; N * N];
    let mut faces = [vec![0u64; N * N], vec![0u64; N * N]];
    for &(kind, i, j, bits) in &outcomes[0].records {
        match kind {
            0 => den[i * N + j] = bits,
            d => faces[d as usize - 1][i * N + j] = bits,
        }
    }
    Assembled { den, faces }
}

#[test]
fn the_grid_march_reproduces_the_worker_march_in_double_precision() {
    if in_worker_role() {
        worker_main();
    }
    let test = "the_grid_march_reproduces_the_worker_march_in_double_precision";
    for stage in [0, 1] {
        let grid = run_arm(test, &format!("grid_{stage}"), &two_workers(), &with("f64", &flagged(stage)));
        assert_all_ok(&grid, "grid march");
        let mut reference_env = with("f64", &flagged(stage));
        reference_env.push(("W_MARCH", "reference".to_string()));
        let reference = run_arm(test, &format!("reference_{stage}"), &two_workers(), &reference_env);
        assert_all_ok(&reference, "worker march");
        let (got, want) = (assemble(&grid, "grid march"), assemble(&reference, "worker march"));
        assert_eq!(differing(&got, &want), 0, "stage {stage}: the grid march and the worker march part ways in double precision");
        for (a, b) in grid.iter().zip(&reference) {
            let (a, b) = (a.report.as_ref().unwrap(), b.report.as_ref().unwrap());
            assert_eq!((a.steps, a.exchanges, a.neighbor, a.troubled, a.frozen, a.audits), (b.steps, b.exchanges, b.neighbor, b.troubled, b.frozen, b.audits), "stage {stage}: the two marches report different stages");
            assert_eq!((a.halo_frames, a.halo_bytes), (b.halo_frames, b.halo_bytes), "stage {stage}: the two marches move different halo traffic");
        }
        assert!(grid[0].report.as_ref().unwrap().troubled == 1 && grid[1].report.as_ref().unwrap().neighbor == 1, "stage {stage}: no correction crossed the cut");
    }
}

#[test]
fn a_correction_crosses_a_worker_cut_in_each_precision_and_the_strips_take_their_fields_width() {
    if in_worker_role() {
        worker_main();
    }
    let test = "a_correction_crosses_a_worker_cut_in_each_precision_and_the_strips_take_their_fields_width";
    for stage in [0, 1] {
        let (wide, wide_frames, wide_bytes) = assert_cut_matches_uncut(test, "f64", stage);
        let (narrow, narrow_frames, narrow_bytes) = assert_cut_matches_uncut(test, "f32", stage);
        assert!(differing(&narrow, &wide) > 0, "stage {stage}: the single-precision workers hold the double-precision bits; they computed in double");
        // the same strips of the same fields: the frames stand and every value takes half the bytes
        assert!(wide_frames > 0 && wide_bytes > 0);
        assert_eq!(narrow_frames, wide_frames, "stage {stage}: the precisions move different numbers of halo frames");
        assert_eq!(wide_bytes % 8, 0);
        assert_eq!(narrow_bytes, wide_bytes / 2, "stage {stage}: {} f64 values crossed in {wide_bytes} bytes and the same f32 values in {narrow_bytes}", wide_bytes / 8);
    }
}

#[test]
fn workers_holding_different_precisions_part_at_the_handshake_by_name() {
    if in_worker_role() {
        worker_main();
    }
    let test = "workers_holding_different_precisions_part_at_the_handshake_by_name";
    let mut env = with("f32", &[]);
    env.push(("W_PRECISION_1", "f64".to_string()));
    let outcomes = run_arm(test, "mismatch", &two_workers(), &env);
    for (w, o) in outcomes.iter().enumerate() {
        assert!(o.code.is_some_and(|code| code != 0), "worker {w} of a mismatched pair exited {:?}:\n{}", o.code, o.stderr);
        assert!(o.report.is_none() && o.records.is_empty(), "worker {w} of a mismatched pair marched");
    }
    let said: String = outcomes.iter().map(|o| o.stderr.as_str()).collect::<Vec<_>>().join("\n");
    assert!(said.contains("field precision disagreement") && said.contains("f32") && said.contains("f64"), "the refusal names no precision:\n{said}");
}

#[test]
fn a_march_halted_before_its_first_step_reports_its_entry_clock() {
    if in_worker_role() {
        worker_main();
    }
    let test = "a_march_halted_before_its_first_step_reports_its_entry_clock";
    const START: f64 = 0.375;
    for (name, precision, reference) in [("grid f32", "f32", false), ("grid f64", "f64", false), ("worker march f64", "f64", true)] {
        // worker 1 holds the failed estimate; worker 0 learns of it through the vote
        let mut env = with(precision, &[("W_START", START.to_string()), ("W_BAD_CFL_ON", "1".to_string())]);
        if reference {
            env.push(("W_MARCH", "reference".to_string()));
        }
        let outcomes = run_arm(test, &name.replace(' ', "_"), &two_workers(), &env);
        assert_all_ok(&outcomes, name);
        for (w, o) in outcomes.iter().enumerate() {
            let r = o.report.as_ref().expect("report");
            assert!(r.halted, "{name}: worker {w} did not halt on the failed estimate");
            assert_eq!(r.steps, 0, "{name}: worker {w} reports accepted steps");
            assert_eq!(r.time.to_bits(), START.to_bits(), "{name}: worker {w} reports t = {} for a march entered at {START}", r.time);
        }
    }
    // premise: the same arms without the failed estimate march on from the entry clock
    let clean = run_arm(test, "clean", &two_workers(), &with("f32", &[("W_START", START.to_string())]));
    assert_all_ok(&clean, "clean");
    let r = clean[0].report.as_ref().expect("report");
    assert!(!r.halted && r.steps == STEPS && r.time > START, "the clean march from {START} reports {} steps to t = {}", r.steps, r.time);
}

/// the observer of an accepted step ends or fails the march, on the grid march in each precision
/// and on the worker march. an observer that asks to stop after step 3 leaves every worker with
/// three accepted steps, the clean march's first three timesteps and the clock they sum to, and
/// no halt. an observer that fails on worker 1 after step 3 ends that worker on the observer's
/// error and its peer on the abort it sent
#[test]
fn an_observer_that_stops_or_fails_ends_the_march_at_its_step_on_every_worker() {
    if in_worker_role() {
        worker_main();
    }
    let test = "an_observer_that_stops_or_fails_ends_the_march_at_its_step_on_every_worker";
    const AT: u64 = 3;
    for (name, precision, reference) in [("grid f32", "f32", false), ("grid f64", "f64", false), ("worker march f64", "f64", true)] {
        let arm = |tag: &str, extra: &[(&'static str, String)]| {
            let mut env = with(precision, extra);
            if reference {
                env.push(("W_MARCH", "reference".to_string()));
            }
            run_arm(test, &format!("{}_{tag}", name.replace(' ', "_")), &two_workers(), &env)
        };
        let clean = arm("clean", &[]);
        assert_all_ok(&clean, name);
        let whole = clean[0].report.as_ref().expect("report");
        assert!(whole.steps == STEPS && STEPS > AT && !whole.halted, "{name}: premise: the clean march takes {} steps", whole.steps);
        let stopped = arm("stopped", &[("W_STOP_AT", AT.to_string())]);
        assert_all_ok(&stopped, name);
        let clock = whole.dts[..AT as usize].iter().fold(0.0, |time, dt| time + f64::from_bits(*dt));
        for (w, o) in stopped.iter().enumerate() {
            let r = o.report.as_ref().expect("report");
            assert_eq!((r.steps, r.halted), (AT, false), "{name}: worker {w} of the stopped march");
            assert_eq!(r.dts, whole.dts[..AT as usize], "{name}: worker {w} took other timesteps than the clean march's first {AT}");
            assert_eq!(r.time.to_bits(), clock.to_bits(), "{name}: worker {w} stands at t = {} after timesteps summing to {clock}", r.time);
        }
        let failed = arm("failed", &[("W_FAIL_AT", AT.to_string()), ("W_FAIL_ON", "1".to_string())]);
        assert_eq!(failed[1].code, Some(2), "{name}: the worker whose observer failed exited {:?}:\n{}", failed[1].code, failed[1].stderr);
        assert!(failed[1].stderr.contains("the observer refuses this step"), "{name}: {}", failed[1].stderr);
        assert_eq!(failed[0].code, Some(2), "{name}: the peer of a failed observer exited {:?}:\n{}", failed[0].code, failed[0].stderr);
        assert!(failed[0].stderr.contains("the observer refuses this step") || failed[0].stderr.to_lowercase().contains("abort"), "{name}: the peer ends on {}", failed[0].stderr);
        assert!(failed.iter().all(|o| o.report.is_none()), "{name}: a worker of the failed march reported a finished run");
    }
}

/// the iteration cap counts restored steps. a retry on the final allowed
/// step publishes the same clock and fields as an explicit half-step cap.
#[test]
fn a_resumed_worker_counts_only_accepted_steps_against_the_remaining_budget() {
    if in_worker_role() {
        worker_main();
    }
    let test = "a_resumed_worker_counts_only_accepted_steps_against_the_remaining_budget";
    const START: f64 = 0.375;
    let budget = REJECT_STEP + 1;
    assert!(budget < STEPS);
    for (route, precision) in [("grid", "f32"), ("grid", "f64"), ("reference", "f64")] {
        let launch = |tag: &str, extra: &[(&'static str, String)]| {
            let mut env = with(precision, extra);
            env.push(("W_MARCH", route.to_string()));
            env.push(("W_START", START.to_string()));
            env.push(("W_ENTRY_ITERATION", (STEPS - budget).to_string()));
            let label = format!("{route}_{precision}_{tag}");
            let results = run_arm(test, &label, &two_workers(), &env);
            assert_all_ok(&results, &label);
            assert_eq!(results.len(), 2, "{label}");
            results
        };
        let clean = launch("clean", &[]);
        let retry = launch("retry", &[("W_REJECT_ON", "1".into()), ("W_REJECT_STAGE", "1".into())]);
        let full = &clean[0].report.as_ref().unwrap().dts;
        assert_eq!(full.len(), budget as usize);
        for outcome in &clean {
            let report = outcome.report.as_ref().unwrap();
            assert!(!report.halted && report.time > START);
            assert_eq!((report.steps, report.rejections), (budget, 0));
            assert_eq!(&report.dts, full);
        }
        let half = f64::from_bits(full[REJECT_STEP as usize]) * 0.5;
        assert!(half > 0.0 && half.is_finite());
        let capped = launch("capped", &[("W_CAP_BITS", half.to_bits().to_string())]);
        let mut expected = full.clone();
        expected[REJECT_STEP as usize] = half.to_bits();
        let clock = expected.iter().fold(START, |time, dt| time + f64::from_bits(*dt));
        for (outcomes, rejections) in [(&retry, 1), (&capped, 0)] {
            for outcome in outcomes {
                let report = outcome.report.as_ref().unwrap();
                assert!(!report.halted);
                assert_eq!((report.steps, report.rejections), (budget, rejections));
                assert_eq!(report.dts, expected);
                assert_eq!(report.time.to_bits(), clock.to_bits());
            }
        }
        let replayed = assemble(&retry, "retry");
        assert!(differing(&replayed, &assemble(&clean, "clean")) > 0);
        assert_eq!(differing(&replayed, &assemble(&capped, "capped")), 0);
    }
}

/// worker 1 rejects a stage of step 5 and both workers replay the step from its entry. the run
/// that takes the accepted timestep at that step with no rejection enters the step from a state
/// no rollback touched, so equal cells and faces establish that the replay started from the entry
#[test]
fn a_rejection_on_one_worker_replays_both_from_the_step_entry_in_each_precision() {
    if in_worker_role() {
        worker_main();
    }
    let test = "a_rejection_on_one_worker_replays_both_from_the_step_entry_in_each_precision";
    let at = REJECT_STEP as usize;
    for (name, precision, reference) in [("grid f32", "f32", false), ("grid f64", "f64", false), ("worker march f64", "f64", true)] {
        let arm = |tag: &str, extra: &[(&'static str, String)]| {
            let mut env = with(precision, extra);
            if reference {
                env.push(("W_MARCH", "reference".to_string()));
            }
            let outcomes = run_arm(test, &format!("{}_{tag}", name.replace(' ', "_")), &two_workers(), &env);
            assert_all_ok(&outcomes, &format!("{name}, {tag}"));
            outcomes
        };
        let reports = |outcomes: &[Outcome]| -> Vec<Report> { outcomes.iter().map(|o| o.report.clone().expect("report")).collect() };
        let clean = arm("clean", &[]);
        let clean_reports = reports(&clean);
        assert!(clean_reports.iter().all(|r| r.rejections == 0 && r.steps == STEPS), "{name}: the clean run rejected a step");
        for stage in [0, 1] {
            let label = format!("{name}, stage {stage}");
            let rejecting = arm(&format!("rejecting_{stage}"), &[("W_REJECT_ON", "1".to_string()), ("W_REJECT_STAGE", stage.to_string())]);
            let rejecting_reports = reports(&rejecting);
            for (w, r) in rejecting_reports.iter().enumerate() {
                assert_eq!((r.steps, r.rejections), (STEPS, 1), "{label}: worker {w} steps and rejections");
                assert_eq!(r.dts, rejecting_reports[0].dts, "{label}: worker {w} took other timesteps than worker 0");
            }
            let accepted = rejecting_reports[0].dts[at];
            assert!(f64::from_bits(accepted) < 0.75 * f64::from_bits(clean_reports[0].dts[at]), "{label}: the timestep of the rejected step was not halved; the replay is never exercised");
            let got = assemble(&rejecting, &label);
            assert!(differing(&got, &assemble(&clean, "clean")) > 0, "{label}: the rejection left the run unchanged; the gate is vacuous");
            let capped = arm(&format!("capped_{stage}"), &[("W_CAP_BITS", accepted.to_string())]);
            let capped_reports = reports(&capped);
            assert!(capped_reports.iter().all(|r| r.rejections == 0), "{label}: the capped control rejected a step");
            assert_eq!(capped_reports[0].dts, rejecting_reports[0].dts, "{label}: the capped control took other timesteps than the rejecting run");
            assert_eq!(differing(&got, &assemble(&capped, "capped")), 0, "{label}: the replayed run differs from the run capped to its accepted timestep");
        }
    }
}

#[test]
fn the_grid_march_refuses_a_set_with_a_post_step_operator_by_name_in_each_precision() {
    if in_worker_role() {
        worker_main();
    }
    let test = "the_grid_march_refuses_a_set_with_a_post_step_operator_by_name_in_each_precision";
    for (recipe, named) in [("viscous", "viscous transport"), ("excise", "horizon excision")] {
        // the premise: the march that folds the recipe applies this set's operator. it takes the
        // viscous set through every step, and it reaches the excision's dispatch, which names
        // the kerr-schild chart the fill is built for and ends the march on this flat plane
        let mut env = with("f64", &[("W_RECIPE", recipe.to_string())]);
        env.push(("W_MARCH", "reference".to_string()));
        let folded = run_arm(test, &format!("{recipe}_reference"), &two_workers(), &env);
        if recipe == "viscous" {
            assert_all_ok(&folded, recipe);
            assert!(folded.iter().all(|o| o.report.as_ref().is_some_and(|r| r.steps == STEPS)), "{recipe}: the worker march stopped short of {STEPS} steps");
        } else {
            let said: String = folded.iter().map(|o| o.stderr.as_str()).collect::<Vec<_>>().join("\n");
            assert!(said.contains("excision requires a horizon-penetrating kerr-schild chart"), "{recipe}: the worker march never reached the excision:\n{said}");
        }
        for precision in ["f32", "f64"] {
            let outcomes = run_arm(test, &format!("{recipe}_{precision}"), &two_workers(), &with(precision, &[("W_RECIPE", recipe.to_string())]));
            for (ww, o) in outcomes.iter().enumerate() {
                let steps = o.report.as_ref().map(|r| r.steps);
                assert!(o.code.is_some_and(|code| code != 0) && o.report.is_none() && o.records.is_empty(), "{recipe} {precision}: worker {ww} exited {:?} after {steps:?} steps:\n{}", o.code, o.stderr);
            }
            let said: String = outcomes.iter().map(|o| o.stderr.as_str()).collect::<Vec<_>>().join("\n");
            assert!(said.contains(named) && said.contains("no post-step recipe"), "{recipe} {precision}: the refusal names no operator:\n{said}");
        }
    }
}

#[test]
fn nonconsecutive_magnetic_tiles_keep_the_same_face_bits_and_traffic_in_each_precision() {
    if in_worker_role() {
        worker_main();
    }
    check_nonconsecutive("nonconsecutive_magnetic_tiles_keep_the_same_face_bits_and_traffic_in_each_precision", false);
}

#[test]
fn uct_keeps_face_bits_and_traffic_across_nonconsecutive_tiles_in_each_precision() {
    if in_worker_role() {
        worker_main();
    }
    check_nonconsecutive("uct_keeps_face_bits_and_traffic_across_nonconsecutive_tiles_in_each_precision", true);
}

fn check_nonconsecutive(test: &str, uct: bool) {
    let arm = Arm { cuts0: vec![12, CUT, 48], owner: vec![0, 1, 0, 1] };
    for precision in ["f32", "f64"] {
        let run = |mode: &str, expected: u64| {
            let mut env = with(precision, &flagged(1));
            env.extend([
                ("W_UCT", u8::from(uct).to_string()),
                ("RAYON_NUM_THREADS", "2".into()),
                ("SYMBI_TILE_SCHEDULE", mode.into()),
                ("W_OVERLAP", expected.to_string()),
            ]);
            let outcomes = run_arm(test, mode, &arm, &env);
            assert_all_ok(&outcomes, mode);
            assert_eq!(outcomes.len(), 2);
            assert_eq!(outcomes[1].report.as_ref().unwrap().troubled, 1);
            assert!(outcomes[0].report.as_ref().unwrap().neighbor > 0);
            outcomes
        };
        let ordered = run("order", 0);
        let overlapped = run("auto", STEPS);
        assert_eq!(differing(&assemble(&ordered, "order"), &assemble(&overlapped, "auto")), 0);
        for (aa, bb) in ordered.iter().zip(&overlapped) {
            let (aa, bb) = (aa.report.as_ref().unwrap(), bb.report.as_ref().unwrap());
            assert_eq!((bb.steps, bb.rejections, bb.frozen), (STEPS, 0, 0));
            assert_eq!(aa.dts, bb.dts);
            assert!(bb.halo_bytes > 0 && bb.audit_faces > 0);
            assert_eq!((aa.halo_frames, aa.halo_bytes, aa.audits), (bb.halo_frames, bb.halo_bytes, bb.audits));
        }
    }
}
