// =============================================================================
// worker_processes.rs
//
// the distributed evolution loop across real processes on the seed fixture:
// each worker process builds the tiles it holds, evolves them with the fabric
// carrying the timestep minimum, the rejection vote, and the halo plan, and
// writes every cell of every field. the parent evolves the whole tile set in
// one process with the decomposed loop and compares each worker's tiles
// bitwise. a rejection forced on one worker rolls every worker back to the
// same halved timestep, and the result equals a single worker driven through
// the same rejection. an invalid timestep candidate on one worker ends every
// worker within the deadline.
//
// run: cargo test -p symbi --test worker_processes
// =============================================================================

use std::io::Read;
use std::ops::ControlFlow;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};
use symbi::regimes::substrate_newton::AdiabaticSubstrateKernelSet;
use symbi::sim::decomp::{
    LocalCopy, Partition, Schedule, Topology, evolve_scheduled, plan_fields, stage_schema, unflatten,
};
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_fabric::rendezvous::{Identity, Rendezvous, connect};
use symbi_fabric::{Digest, WorkerId};
use symbi_geometry::Cartesian;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::newtonian::Newtonian;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::state::Prim;
use symbi_sim::atlas::{ExchangePlan, Placement, TileId};
use symbi_sim::phase_table::PhaseTable;
use symbi_sim::plan_exchange::PlanExchange;
use symbi_sim::substrate_seam::RegimeKind;
use symbi_sim::substrate_seam::WithViscosity;
use symbi_sim::worker::{Injection, WorkerConfig, WorkerError, evolve_worker};
use symbi_xpu::{CpuSpace, HostMemory};

type Sim = SimState<Newtonian, 2, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>;
type Kern = AdiabaticSubstrateKernelSet<HostMemory, f64, 2>;
type Store = FieldStore<2, 2, HostMemory, f64>;

const ROLE: &str = "SYMBI_FABRIC_TEST_ROLE";
const N: usize = 64;
const DX: f64 = 1.0 / N as f64;
const GAMMA: f64 = 1.4;
const CFL: f64 = 0.4;
const STEPS: u64 = 12;
const T_FINAL: f64 = 10.0;
const TRANSFER_DEADLINE: Duration = Duration::from_secs(8);
const STARTUP_DEADLINE: Duration = Duration::from_secs(8);
const WATCHDOG: Duration = Duration::from_secs(60);

fn seed(x: f64, y: f64) -> f64 {
    1.0 + 0.3 * (7.0 * x).sin() * (5.0 * y).cos() + 0.1 * x * y
}

#[derive(Clone)]
struct Arm {
    cuts0: Vec<usize>,
    cuts1: Vec<usize>,
    periodic: [bool; 2],
    owner: Vec<u32>,
}

impl Arm {
    fn env(&self) -> Vec<(&'static str, String)> {
        let list = |v: &[usize]| {
            v.iter()
                .map(|x| x.to_string())
                .collect::<Vec<_>>()
                .join(",")
        };
        vec![
            ("W_CUTS0", list(&self.cuts0)),
            ("W_CUTS1", list(&self.cuts1)),
            (
                "W_PERIODIC",
                format!(
                    "{},{}",
                    u8::from(self.periodic[0]),
                    u8::from(self.periodic[1])
                ),
            ),
            (
                "W_OWNER",
                self.owner
                    .iter()
                    .map(|x| x.to_string())
                    .collect::<Vec<_>>()
                    .join(","),
            ),
        ]
    }

    fn from_env() -> Self {
        let list = |name: &str| -> Vec<usize> {
            let v = std::env::var(name).unwrap_or_default();
            v.split(',')
                .filter(|s| !s.is_empty())
                .map(|s| s.parse().unwrap())
                .collect()
        };
        let periodic = list("W_PERIODIC");
        Self {
            cuts0: list("W_CUTS0"),
            cuts1: list("W_CUTS1"),
            periodic: [periodic[0] == 1, periodic[1] == 1],
            owner: list("W_OWNER").into_iter().map(|x| x as u32).collect(),
        }
    }

    fn partition(&self) -> Partition<2> {
        Partition::explicit([N, N], [self.cuts0.clone(), self.cuts1.clone()]).unwrap()
    }

    fn topology(&self) -> Topology<2> {
        Topology::wrapping(self.periodic)
    }

    fn workers(&self) -> u32 {
        self.owner.iter().max().unwrap() + 1
    }
}

#[path = "worker_processes/planned_dye.rs"]
mod planned_dye;

fn tile(arm: &Arm, flat: usize) -> (Sim, Kern) {
    let p = arm.partition();
    let counts = p.counts();
    let tc = unflatten(flat, counts);
    let ext = p.tile_extents(tc);
    // a cut face is filled by the exchange; a domain face on a wrapped axis is a cut too when
    // the axis is cut, and the tile's own periodic fill when it is not
    let bnd = Boundaries(std::array::from_fn(|a| {
        let edge = |at_edge: bool| {
            if at_edge && !arm.periodic[a] {
                BoundaryType::Outflow
            } else if arm.periodic[a] && counts[a] == 1 {
                BoundaryType::Periodic
            } else {
                BoundaryType::CoarseFine
            }
        };
        [edge(tc[a] == 0), edge(tc[a] == counts[a] - 1)]
    }));
    let sim = Sim::build(Newtonian, IdealGas { gamma: GAMMA }, Cartesian)
        .cells([ext[0].1, ext[1].1])
        .spacing([DX; 2])
        .origin([0.0; 2])
        .index_offset([ext[0].0 as isize, ext[1].0 as isize])
        .boundaries(bnd)
        .timestepping(Timestepping::Rk2)
        .allocate()
        .expect("sim construction failed")
        .set_initial(|[x, y]| {
            Prim::adiabatic(
                Density(seed(x, y)),
                Tensor::new([0.3 * seed(x, y), -0.2 * seed(y, x)]),
                Pressure(0.5 + 0.25 * seed(y, x)),
            )
        })
        .build();
    // the constant-nu viscous transport under W_NU: a post-step operation whose stencil reads
    // the exchanged halo and whose diffusion limit tightens every tile's time step
    let nu: f64 = std::env::var("W_NU").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0);
    let k = Kern::new(GAMMA, CFL, &sim.geom.allocated).with_viscosity(nu);
    (sim, k)
}

/// every primitive over the allocated domain, since the stencil reads the halos, and every
/// conserved field over the interior, since conserved ghosts are never exchanged or read.
fn tile_values(store: &Store) -> Vec<f64> {
    let mut out = Vec::new();
    for field in plan_fields(store) {
        let view = field.view();
        for c in field.domain().iter() {
            out.push(*view.at(c));
        }
    }
    for field in store.fields.cons.exchange_fields() {
        let view = field.view();
        for c in store.geom.interior.iter() {
            out.push(*view.at(c));
        }
    }
    out
}

fn env_u64(name: &str) -> Option<u64> {
    std::env::var(name).ok().and_then(|v| v.parse().ok())
}

fn injection_from_env(me: WorkerId) -> Injection {
    let mut injection = Injection::default();
    // W_REJECT_STEP and W_REJECT_STAGE list the (step, stage) pairs, comma separated
    if env_u64("W_REJECT_WORKER") == Some(u64::from(me.0)) {
        let list = |name: &str| -> Vec<u64> {
            std::env::var(name)
                .unwrap()
                .split(',')
                .map(|s| s.parse().unwrap())
                .collect()
        };
        injection.reject_at = list("W_REJECT_STEP")
            .into_iter()
            .zip(list("W_REJECT_STAGE"))
            .map(|(s, g)| (s, g as usize))
            .collect();
    }
    if let (Some(step), Some(bits)) = (env_u64("W_CAP_DT_STEP"), env_u64("W_CAP_DT_BITS")) {
        injection.cap_dt_at = Some((step, bits));
    }
    if env_u64("W_BAD_CFL_WORKER") == Some(u64::from(me.0)) {
        injection.invalid_cfl_at = env_u64("W_BAD_CFL_STEP");
    }
    // every worker carries the troubled cell; the one holding it raises the flag
    if let Some(step) = env_u64("W_TROUBLE_STEP") {
        injection.trouble_at = Some((
            step,
            env_u64("W_TROUBLE_STAGE").unwrap() as usize,
            [
                env_u64("W_TROUBLE_I").unwrap() as isize,
                env_u64("W_TROUBLE_J").unwrap() as isize,
                0,
            ],
        ));
    }
    injection
}

fn run_worker(arm: &Arm, me: WorkerId, out: PathBuf) -> Result<(), WorkerError> {
    let partition = arm.partition();
    let n = partition.n_tiles();
    let owner: Vec<WorkerId> = arm.owner.iter().map(|&w| WorkerId(w)).collect();
    let placement = Placement::new(arm.workers(), owner).expect("placement");
    let mine: Vec<usize> = (0..n)
        .filter(|&f| placement.owner_of(TileId(f as u32)) == me)
        .collect();
    let mut built: Vec<(Sim, Kern)> = mine.iter().map(|&f| tile(arm, f)).collect();
    let dye = env_u64("W_DYE_PLAN");
    if let Some(mode) = dye {
        planned_dye::prepare(&mut built, mode == 1);
    }
    let tiles: Vec<TileId> = mine.iter().map(|&f| TileId(f as u32)).collect();
    let schema = stage_schema(&*built[0].0, &built[0].1).expect("stage halo requirements");
    let plan = ExchangePlan::compile(&partition, &arm.topology(), &schema, built[0].0.geom.ng)
        .expect("plan");
    let exchange = PlanExchange::new(&plan, &placement, me, PhaseTable::flat(2).unwrap());
    let devices = vec![0i32; n];
    let r = Rendezvous {
        me,
        coordinator: "127.0.0.1:0".parse().unwrap(),
        announce: Some(PathBuf::from(std::env::var("W_COORD").unwrap())),
        bind: None,
        advertise: None,
        identity: Identity {
            credential: 0xBEEF,
            build_id: "worker_processes".into(),
            config_digest: Digest(1),
            plan_digest: plan.digest,
            placement_digest: placement.digest(),
            phase_table_digest: PhaseTable::flat(2).unwrap().digest(),
            ng: built[0].0.geom.ng as u32,
            workers: arm.workers(),
            block_credit: 4096,
            field_element: symbi_fabric::Element::F64,
        },
        startup: STARTUP_DEADLINE,
    };
    let lens = exchange.lens();
    let max_payload = lens.iter().max().copied().unwrap_or(0) * 8;
    let (link, session) = connect(&r, max_payload.max(64))?;
    let mut fabric = exchange.fabric(link, session);
    let cfg = WorkerConfig {
        regime: RegimeKind::of::<f64, 2, Newtonian>(),
        timestepping: Timestepping::Rk2,
        start_time: 0.0,
        t_final: T_FINAL,
        max_steps: STEPS,
        deadline: TRANSFER_DEADLINE,
        injection: injection_from_env(me),
        audit_every_point: false,
    };
    let mut stores: Vec<&mut Store> = Vec::new();
    let mut kernels: Vec<&Kern> = Vec::new();
    for (s, k) in built.iter_mut() {
        stores.push(&mut **s);
        kernels.push(&*k);
    }
    let report = if env_u64("W_GRID_DRIVER") == Some(1) {
        symbi_sim::worker::evolve_grid_worker(
            &tiles, &mut stores, &kernels, &devices, &exchange, &LocalCopy, &mut fabric,
            &cfg, &mut |_, _| Ok(()), |_, _, _, _| Ok(ControlFlow::Continue(())),
        )
    } else {
        evolve_worker(
            &tiles, &mut stores, &kernels, &devices, &exchange, &LocalCopy, &mut fabric,
            &cfg, |_, _, _, _| Ok(ControlFlow::Continue(())),
        )
    }?;
    fabric.finish(TRANSFER_DEADLINE)?;
    if env_u64("W_TRACE_CORRECTION").is_some() {
        drop(fabric);
        assert_eq!((report.steps, report.rejections), (STEPS, 1));
        let path = out.with_file_name(format!("votes.w{}.tsv", me.0));
        let trace = std::fs::read_to_string(path).unwrap();
        assert!(trace.lines().next().unwrap().contains(" dropped=0 "));
        let votes = trace.lines()
            .filter(|line| line.starts_with("begin\t"))
            .map(|line| line.split_whitespace().nth(3).unwrap().parse::<u8>().unwrap())
            .filter(|&kind| kind == symbi_fabric::OpKind::BitOr as u8)
            .count();
        // the rejected predictor contributes one more correction boundary.
        assert_eq!(votes as u64, 2 * STEPS + 1);
    }
    if dye.is_some() {
        let together = std::env::var("SYMBI_TILE_SCHEDULE").unwrap() == "together";
        assert_eq!(report.tile_work.recovery, if together { 2 * STEPS } else { 0 });
        eprintln!("launches={}", symbi_exec::policy::report_dispatch_profile().0);
    }
    if let Some(expected) = env_u64("W_EXPECT_OVERLAP") {
        assert_eq!(report.overlapped_flux_stages, expected);
    }
    if let Some(prefix) = env_u64("W_EXPECT_PREFIX") {
        let plan = report.tile_work.plan.expect("the worker reached a stage");
        assert!(plan.facts.host);
        assert_eq!((plan.facts.tiles, plan.facts.pool_threads), (2, 2));
        assert_eq!([plan.flux, plan.update, plan.recovery], [prefix >= 1, prefix >= 2, prefix >= 3]);
        assert_eq!((report.steps, report.rejections), (STEPS, 1));
        // every accepted step ran both RK stages. the rejected predictor ran once.
        let stages = 2 * STEPS + 1;
        let actual = [report.tile_work.flux, report.tile_work.update, report.tile_work.recovery];
        assert_eq!(actual, [1, 2, 3].map(|limit| if prefix >= limit { stages } else { 0 }));
    }
    let mut bytes = Vec::new();
    for (flat, (sim, _)) in mine.iter().zip(&built) {
        bytes.extend_from_slice(&(*flat as u64).to_le_bytes());
        let values = tile_values(sim);
        bytes.extend_from_slice(&(values.len() as u64).to_le_bytes());
        for v in values {
            bytes.extend_from_slice(&v.to_bits().to_le_bytes());
        }
    }
    std::fs::write(&out, bytes).unwrap();
    // the conserved density of every owned cell under its global index, so the parent can
    // assemble one grid from any partition
    let mut den = Vec::new();
    for (flat, (sim, _)) in mine.iter().zip(&built) {
        let ext = partition.tile_extents(unflatten(*flat, partition.counts()));
        let lo: [isize; 2] = std::array::from_fn(|a| sim.geom.interior.spaces[a].lo);
        let view = sim.fields.cons.den.view();
        for c in sim.geom.interior.iter() {
            let g: [u64; 2] = std::array::from_fn(|a| (ext[a].0 as isize + c[a] - lo[a]) as u64);
            den.extend_from_slice(&g[0].to_le_bytes());
            den.extend_from_slice(&g[1].to_le_bytes());
            den.extend_from_slice(&view.at(c).to_bits().to_le_bytes());
        }
    }
    std::fs::write(out.with_extension("den"), den).unwrap();
    println!(
        "REPORT steps={} rejections={} time={} exchanges={} neighbor={} troubled={} frozen={} dts={}",
        report.steps,
        report.rejections,
        report.time.to_bits(),
        report.troubled_exchanges,
        report.neighbor_corrections,
        report.troubled_cells,
        report.frozen_cells,
        report
            .dt_sequence
            .iter()
            .map(|d| d.to_bits().to_string())
            .collect::<Vec<_>>()
            .join(",")
    );
    // a march every worker agreed to halt ends the worker failing, its state the step entry
    match report.halt {
        Some(cause) => Err(WorkerError::Numerics(format!("halted: {cause}"))),
        None => Ok(()),
    }
}

fn worker_main() -> ! {
    let arm = Arm::from_env();
    let me = WorkerId(env_u64("W_ME").unwrap() as u32);
    let out = PathBuf::from(std::env::var("W_OUT").unwrap());
    match run_worker(&arm, me, out) {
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

struct Spawned {
    child: Child,
    stderr: std::process::ChildStderr,
    stdout: std::process::ChildStdout,
    out: PathBuf,
}

fn spawn(
    test: &str,
    me: u32,
    arm: &Arm,
    coord: &std::path::Path,
    dir: &std::path::Path,
    extra: &[(&str, String)],
) -> Spawned {
    let out = dir.join(format!("worker_{me}.f64"));
    let mut cmd = Command::new(std::env::current_exe().unwrap());
    cmd.args([test, "--exact", "--nocapture", "--test-threads=1"])
        .env(ROLE, "worker")
        .env("W_ME", me.to_string())
        .env("W_COORD", coord)
        .env("W_OUT", &out)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for (k, v) in arm.env() {
        cmd.env(k, v);
    }
    for (k, v) in extra {
        cmd.env(k, v);
    }
    if extra.iter().any(|(key, _)| *key == "W_TRACE_CORRECTION") {
        cmd.env("SIMBI_FABRIC_TRACE", dir.join("votes"));
    }
    let mut child = cmd.spawn().unwrap();
    let stderr = child.stderr.take().unwrap();
    let stdout = child.stdout.take().unwrap();
    Spawned {
        child,
        stderr,
        stdout,
        out,
    }
}

#[derive(Debug, Clone, PartialEq)]
struct Report {
    steps: u64,
    rejections: u64,
    time: u64,
    /// stages whose flags crossed the cuts
    exchanges: u64,
    /// corrections run on a clean tile because a neighbor's trouble reached its cut ghosts
    neighbor: u64,
    troubled: u64,
    frozen: u64,
    dts: Vec<u64>,
}

struct Outcome {
    code: Option<i32>,
    stderr: String,
    report: Option<Report>,
    tiles: Vec<(usize, Vec<f64>)>,
    /// (global i, global j, conserved density bits) of every cell this worker holds
    density: Vec<(usize, usize, u64)>,
}

fn parse_report(stdout: &str) -> Option<Report> {
    let line = stdout.lines().find(|l| l.contains("REPORT "))?;
    let line = &line[line.find("REPORT ")?..];
    let field = |name: &str| -> Option<String> {
        line.split_whitespace()
            .find_map(|kv| kv.strip_prefix(&format!("{name}=")).map(str::to_string))
    };
    Some(Report {
        steps: field("steps")?.parse().ok()?,
        rejections: field("rejections")?.parse().ok()?,
        time: field("time")?.parse().ok()?,
        exchanges: field("exchanges")?.parse().ok()?,
        neighbor: field("neighbor")?.parse().ok()?,
        troubled: field("troubled")?.parse().ok()?,
        frozen: field("frozen")?.parse().ok()?,
        dts: field("dts")?
            .split(',')
            .filter(|s| !s.is_empty())
            .map(|s| s.parse().unwrap())
            .collect(),
    })
}

/// run every worker of an arm under the watchdog and gather exit codes, reports, and tiles.
fn run_arm(test: &str, tag: &str, arm: &Arm, extra: &[(&str, String)]) -> Vec<Outcome> {
    let dir =
        std::env::temp_dir().join(format!("symbi_worker_{}_{test}_{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let coord = dir.join("rendezvous");
    let mut spawned: Vec<Spawned> = (0..arm.workers())
        .map(|w| spawn(test, w, arm, &coord, &dir, extra))
        .collect();
    let start = Instant::now();
    loop {
        if spawned
            .iter_mut()
            .all(|s| s.child.try_wait().unwrap().is_some())
        {
            break;
        }
        if start.elapsed() > WATCHDOG {
            for s in spawned.iter_mut() {
                let _ = s.child.kill();
            }
            panic!("the watchdog had to intervene");
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    let outcomes = spawned
        .iter_mut()
        .map(|s| {
            let status = s.child.wait().unwrap();
            let mut stderr = String::new();
            s.stderr.read_to_string(&mut stderr).unwrap();
            let mut stdout = String::new();
            s.stdout.read_to_string(&mut stdout).unwrap();
            let mut tiles = Vec::new();
            if let Ok(bytes) = std::fs::read(&s.out) {
                let mut pos = 0;
                while pos < bytes.len() {
                    let flat = u64::from_le_bytes(bytes[pos..pos + 8].try_into().unwrap()) as usize;
                    let len =
                        u64::from_le_bytes(bytes[pos + 8..pos + 16].try_into().unwrap()) as usize;
                    pos += 16;
                    let values = (0..len)
                        .map(|i| {
                            f64::from_bits(u64::from_le_bytes(
                                bytes[pos + 8 * i..pos + 8 * i + 8].try_into().unwrap(),
                            ))
                        })
                        .collect();
                    pos += 8 * len;
                    tiles.push((flat, values));
                }
            }
            let density = std::fs::read(s.out.with_extension("den"))
                .map(|bytes| {
                    bytes
                        .chunks_exact(24)
                        .map(|c| {
                            let word = |k: usize| {
                                u64::from_le_bytes(c[8 * k..8 * k + 8].try_into().unwrap())
                            };
                            (word(0) as usize, word(1) as usize, word(2))
                        })
                        .collect()
                })
                .unwrap_or_default();
            Outcome {
                code: status.code(),
                stderr,
                report: parse_report(&stdout),
                tiles,
                density,
            }
        })
        .collect();
    let _ = std::fs::remove_dir_all(&dir);
    outcomes
}

/// the single-process reference: every tile evolved by the decomposed loop for `STEPS`.
fn reference(arm: &Arm) -> Vec<Vec<f64>> {
    reference_after(arm, STEPS)
}

/// the single-process reference after `steps` accepted steps
fn reference_after(arm: &Arm, steps: u64) -> Vec<Vec<f64>> {
    let partition = arm.partition();
    let n = partition.n_tiles();
    let mut built: Vec<(Sim, Kern)> = (0..n).map(|f| tile(arm, f)).collect();
    march_tiles(arm, steps, &mut built);
    built.iter().map(|(s, _)| tile_values(s)).collect()
}

fn march_tiles(arm: &Arm, steps: u64, built: &mut [(Sim, Kern)]) -> symbi_sim::run_diagnostics::RunDiagnostics {
    let partition = arm.partition();
    let n = partition.n_tiles();
    let mut stores: Vec<&mut Store> = Vec::new();
    let mut kernels: Vec<&Kern> = Vec::new();
    for (s, k) in built.iter_mut() {
        stores.push(&mut **s);
        kernels.push(&*k);
    }
    let schedule = Schedule::derive(partition.counts(), stores[0].geom.ng, &arm.topology());
    evolve_scheduled(
        &mut stores,
        &kernels,
        &schedule,
        &vec![0; n],
        Timestepping::Rk2,
        0.0,
        T_FINAL,
        1,
        &LocalCopy,
        |iter, _, _| {
            if iter >= steps {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        },
    )
}

fn assert_all_ok(outcomes: &[Outcome]) {
    for (i, o) in outcomes.iter().enumerate() {
        assert_eq!(o.code, Some(0), "worker {i} failed:\n{}", o.stderr);
    }
}

fn assert_tiles_match(outcomes: &[Outcome], want: &[Vec<f64>], label: &str) {
    let mut compared = 0;
    for o in outcomes {
        for (flat, got) in &o.tiles {
            assert_eq!(
                got.len(),
                want[*flat].len(),
                "{label}: tile {flat} value count"
            );
            for (i, (g, w)) in got.iter().zip(&want[*flat]).enumerate() {
                assert!(
                    g.to_bits() == w.to_bits(),
                    "{label}: tile {flat} value {i}: worker {g:e} != reference {w:e}"
                );
            }
            compared += 1;
        }
    }
    assert_eq!(compared, want.len(), "{label}: every tile compared once");
}

fn even() -> Arm {
    Arm {
        cuts0: vec![32],
        cuts1: vec![32],
        periodic: [false, false],
        owner: vec![0, 0, 1, 1],
    }
}

#[test]
fn two_workers_match_the_single_process_reference() {
    if in_worker_role() {
        worker_main();
    }
    let test = "two_workers_match_the_single_process_reference";
    let arm = even();
    let outcomes = run_arm(test, "even", &arm, &[]);
    assert_all_ok(&outcomes);
    assert_tiles_match(&outcomes, &reference(&arm), "even");
    let ragged = Arm {
        cuts0: vec![19, 37],
        cuts1: vec![27],
        periodic: [false, false],
        owner: vec![0, 1, 0, 1, 1, 0],
    };
    let outcomes = run_arm(test, "ragged", &ragged, &[]);
    assert_all_ok(&outcomes);
    assert_tiles_match(&outcomes, &reference(&ragged), "ragged");
    for o in &outcomes {
        let r = o.report.as_ref().expect("report");
        assert_eq!(r.steps, STEPS);
        assert_eq!(r.rejections, 0);
    }
}

#[test]
fn four_workers_with_distinct_neighbors_match_the_reference() {
    if in_worker_role() {
        worker_main();
    }
    let test = "four_workers_with_distinct_neighbors_match_the_reference";
    let arm = Arm {
        cuts0: vec![32],
        cuts1: vec![32],
        periodic: [true, false],
        owner: vec![0, 1, 2, 3],
    };
    let outcomes = run_arm(test, "grid", &arm, &[]);
    assert_all_ok(&outcomes);
    assert_tiles_match(&outcomes, &reference(&arm), "grid");
    let reports: Vec<Report> = outcomes
        .iter()
        .map(|o| o.report.clone().expect("report"))
        .collect();
    assert!(
        reports.iter().all(|r| *r == reports[0]),
        "every worker reports the same clock and dt sequence"
    );
}

/// a rejection forced on one worker at step 5, stage 1: every worker rolls back, halves the
/// step, and lands on the state a single worker reaches through the same rejection.
/// a rejection on one worker rolls every worker back to the step entry and replays at the
/// halved timestep: the result equals a single worker driven through the same rejection,
/// and equals a clean single worker that merely takes the accepted timestep at that step,
/// which is the statement that the replay started from the entry. arms: the rejection in
/// the predictor, in the corrector, and twice in one run; two even workers, four with
/// distinct neighbors, and three tiles unevenly owned by two workers, once with the two tiles
/// of one worker side by side and once with them apart, the other worker's tile between them.
#[test]
fn a_rejection_on_one_worker_rolls_back_all() {
    if in_worker_role() {
        worker_main();
    }
    let test = "a_rejection_on_one_worker_rolls_back_all";
    let one_tile = Arm {
        cuts0: vec![],
        cuts1: vec![],
        periodic: [false, false],
        owner: vec![0],
    };
    let clean = run_arm(test, "clean", &one_tile, &[]);
    assert_all_ok(&clean);
    let clean_report = clean[0].report.clone().expect("report");
    for (label, steps, stages) in [
        ("predictor", "5", "0"),
        ("corrector", "5", "1"),
        ("repeated", "3,7", "0,1"),
    ] {
        let inject = |worker: u32| {
            vec![
                ("W_REJECT_STEP", steps.to_string()),
                ("W_REJECT_STAGE", stages.to_string()),
                ("W_REJECT_WORKER", worker.to_string()),
            ]
        };
        let single = run_arm(test, &format!("single_{label}"), &one_tile, &inject(0));
        assert_all_ok(&single);
        let want = global_density(&single);
        let single_report = single[0].report.clone().expect("report");
        let expected: u64 = steps.split(',').count() as u64;
        assert_eq!(single_report.rejections, expected, "{label}: the injected rejections fired");
        assert_eq!(single_report.steps, STEPS);
        for at in steps.split(',').map(|s| s.parse::<usize>().unwrap()) {
            // the halved step: the accepted dt at the rejected step is half its candidate
            assert!(
                f64::from_bits(single_report.dts[at]) < f64::from_bits(clean_report.dts[at]) * 0.75,
                "{label}: the timestep at step {at} was not halved"
            );
        }
        assert_ne!(global_density(&clean), want, "{label}: the rejection left the run unchanged");
        // the clean reference on the accepted timestep sequence: a run that never rejected
        // but takes the same dt at the rejected step reaches the same state bit for bit,
        // which holds only if the replay started from the step entry
        let capped_env: Vec<(&str, String)> = {
            let first: usize = steps.split(',').next().unwrap().parse().unwrap();
            vec![("W_CAP_DT_STEP", first.to_string()), ("W_CAP_DT_BITS", single_report.dts[first].to_string())]
        };
        if label != "repeated" {
            let capped = run_arm(test, &format!("capped_{label}"), &one_tile, &capped_env);
            assert_all_ok(&capped);
            let capped_report = capped[0].report.clone().expect("report");
            assert_eq!(capped_report.rejections, 0);
            assert_eq!(capped_report.dts, single_report.dts, "{label}: the capped run took other timesteps");
            assert_eq!(global_density(&capped), want, "{label}: the replay did not start from the step entry");
        }
        for (workers, arm, injected) in [
            (2u32, even(), 1u32),
            (
                4,
                Arm {
                    cuts0: vec![32],
                    cuts1: vec![32],
                    periodic: [false, false],
                    owner: vec![0, 1, 2, 3],
                },
                2,
            ),
            (
                2,
                Arm {
                    cuts0: vec![20, 44],
                    cuts1: vec![],
                    periodic: [false, false],
                    owner: vec![0, 0, 1],
                },
                1,
            ),
            (
                2,
                Arm {
                    cuts0: vec![20, 44],
                    cuts1: vec![],
                    periodic: [false, false],
                    owner: vec![0, 1, 0],
                },
                1,
            ),
        ] {
            let owners: String = arm.owner.iter().map(|w| w.to_string()).collect();
            let outcomes = run_arm(test, &format!("{label}_w{workers}_{owners}"), &arm, &inject(injected));
            assert_all_ok(&outcomes);
            assert_eq!(global_density(&outcomes), want, "{label}, owners {owners}: density");
            for o in &outcomes {
                assert_eq!(o.report.as_ref().expect("report"), &single_report, "{label}, owners {owners}: report");
            }
        }
    }
}

/// the conserved density of an arm on the global grid, every cell written exactly once.
fn global_density(outcomes: &[Outcome]) -> Vec<u64> {
    let mut grid = vec![None; N * N];
    for o in outcomes {
        for &(i, j, bits) in &o.density {
            assert!(grid[i * N + j].replace(bits).is_none(), "cell ({i},{j}) written twice");
        }
    }
    grid.into_iter()
        .map(|c| c.expect("a cell no worker wrote"))
        .collect()
}

fn total_mass(density: &[u64]) -> f64 {
    density.iter().map(|b| f64::from_bits(*b)).sum()
}

/// a troubled cell against a cut, with the neighbor across the cut clean: the corrected
/// face on the cut takes the first-order flux on both workers, so the run equals the uncut
/// one-worker run bitwise and conserves mass. the corner arm puts the cell in a tile corner
/// of a four-worker layout, where the diagonal tile learns of it through the second axis.
#[test]
fn trouble_on_one_side_of_a_cut_matches_the_uncut_run() {
    if in_worker_role() {
        worker_main();
    }
    let test = "trouble_on_one_side_of_a_cut_matches_the_uncut_run";
    let uncut = Arm {
        cuts0: vec![],
        cuts1: vec![],
        periodic: [true, true],
        owner: vec![0],
    };
    let initial_mass: f64 = {
        let (sim, _) = tile(&uncut, 0);
        let view = sim.fields.cons.den.view();
        sim.geom.interior.iter().map(|c| *view.at(c)).sum()
    };
    let clean = run_arm(test, "clean", &uncut, &[]);
    assert_all_ok(&clean);
    let clean_density = global_density(&clean);
    // `neighbors` lists the workers that hold no troubled cell and must still correct: the
    // one across the cut, and in the corner arm the two across either cut plus the diagonal
    // one, which learns of the cell through the second axis of the flag exchange.
    for (label, cell, neighbors, arm) in [
        (
            "two workers, cell against the cut",
            (31u64, 10u64),
            vec![1usize],
            Arm {
                cuts0: vec![32],
                cuts1: vec![],
                periodic: [true, true],
                owner: vec![0, 1],
            },
        ),
        (
            "four workers, cell in a tile corner",
            (31, 31),
            vec![1, 2, 3],
            Arm {
                cuts0: vec![32],
                cuts1: vec![32],
                periodic: [true, true],
                owner: vec![0, 1, 2, 3],
            },
        ),
    ] {
        let inject = vec![
            ("W_TROUBLE_STEP", "3".to_string()),
            ("W_TROUBLE_STAGE", "0".to_string()),
            ("W_TROUBLE_I", cell.0.to_string()),
            ("W_TROUBLE_J", cell.1.to_string()),
        ];
        let tag = format!("c{}_{}", cell.0, cell.1);
        let reference = run_arm(test, &format!("uncut_{tag}"), &uncut, &inject);
        assert_all_ok(&reference);
        let want = global_density(&reference);
        let changed = want.iter().zip(&clean_density).filter(|(a, b)| a != b).count();
        assert!(
            changed > 0,
            "{label}: the troubled cell left the uncut run unchanged; the gate is vacuous"
        );
        let drift = |d: &[u64]| ((total_mass(d) - initial_mass) / initial_mass).abs();
        assert!(drift(&want) < 1e-13, "{label}: uncut mass drift {:e}", drift(&want));

        let outcomes = run_arm(test, &format!("cut_{tag}"), &arm, &inject);
        assert_all_ok(&outcomes);
        // the premises: one troubled cell in the whole run, on worker 0; the freeze tier
        // silent everywhere, so the corrected update is conservative by construction; and
        // every listed neighbor ran exactly one correction on a clean tile.
        let reports: Vec<&Report> =
            outcomes.iter().map(|o| o.report.as_ref().expect("report")).collect();
        let uncut_report = reference[0].report.as_ref().expect("report");
        assert_eq!((uncut_report.troubled, uncut_report.frozen), (1, 0), "{label}: uncut census");
        for (w, r) in reports.iter().enumerate() {
            assert_eq!(r.frozen, 0, "{label}: worker {w} froze a cell");
            assert_eq!(r.exchanges, 1, "{label}: worker {w} flag exchanges");
            assert_eq!(r.troubled, u64::from(w == 0), "{label}: worker {w} troubled cells");
            assert_eq!(
                r.neighbor,
                u64::from(neighbors.contains(&w)),
                "{label}: worker {w} corrections on a clean tile"
            );
        }
        let got = global_density(&outcomes);
        assert!(
            drift(&got) < 1e-13,
            "{label}: mass drift {:e}; a cut face carried two different fluxes",
            drift(&got)
        );
        let differing = got.iter().zip(&want).filter(|(a, b)| a != b).count();
        assert_eq!(differing, 0, "{label}: {differing} cells differ from the uncut run");
    }
}

/// a NaN timestep candidate on one worker at the entry of step 3: every worker learns of it in the
/// same reduction and halts there, the worker holding it naming the candidate and every other
/// worker the peer's, each holding the state after the three accepted steps and exiting failing
/// within the deadline
#[test]
fn an_invalid_candidate_halts_every_worker_at_the_step_entry() {
    if in_worker_role() {
        worker_main();
    }
    let test = "an_invalid_candidate_halts_every_worker_at_the_step_entry";
    let arm = Arm {
        cuts0: vec![32],
        cuts1: vec![32],
        periodic: [false, false],
        owner: vec![0, 1, 2, 3],
    };
    let started = Instant::now();
    let outcomes = run_arm(
        test,
        "nan",
        &arm,
        &[
            ("W_BAD_CFL_STEP", "3".to_string()),
            ("W_BAD_CFL_WORKER", "2".to_string()),
        ],
    );
    assert!(
        started.elapsed() < TRANSFER_DEADLINE * 3,
        "termination took {:?}",
        started.elapsed()
    );
    for (i, o) in outcomes.iter().enumerate() {
        assert_ne!(o.code, Some(0), "worker {i} exited zero");
        let r = o.report.as_ref().unwrap_or_else(|| panic!("worker {i} published no report:\n{}", o.stderr));
        assert_eq!(r.steps, 3, "worker {i} halted after {} steps", r.steps);
        let named = if i == 2 { "halted: invalid CFL candidate" } else { "halted: an invalid CFL candidate on another worker at iter 3" };
        assert!(o.stderr.contains(named), "worker {i}:\n{}", o.stderr);
    }
    assert_tiles_match(&outcomes, &reference_after(&arm, 3), "the halted step entry");
}

/// a worker holding two tiles, one of which reports a NaN candidate while the other is
/// finite: the bad tile is caught before the fold, named, and every worker halts
#[test]
fn a_bad_tile_behind_a_good_one_still_halts() {
    if in_worker_role() {
        worker_main();
    }
    let test = "a_bad_tile_behind_a_good_one_still_halts";
    let arm = even();
    let outcomes = run_arm(
        test,
        "two_tiles",
        &arm,
        &[
            ("W_BAD_CFL_STEP", "3".to_string()),
            ("W_BAD_CFL_WORKER", "1".to_string()),
        ],
    );
    for (i, o) in outcomes.iter().enumerate() {
        assert_ne!(o.code, Some(0), "worker {i} exited zero");
    }
    assert!(
        outcomes[1].stderr.contains("halted: invalid CFL candidate") && outcomes[1].stderr.contains("TileId(2)"),
        "the first held tile is named:\n{}",
        outcomes[1].stderr
    );
    assert!(
        outcomes[0].stderr.contains("halted: an invalid CFL candidate on another worker"),
        "{}",
        outcomes[0].stderr
    );
    assert_tiles_match(&outcomes, &reference_after(&arm, 3), "the halted step entry");
}

/// the viscous transport across workers: the post-step pass on every tile reads the neighbor's
/// exchanged edge and its diffusion limit reaches the collective time step, so two workers and
/// three unevenly owned tiles equal one worker bit for bit under the same nu, and nu changes the
/// one-worker run
#[test]
fn a_viscous_run_matches_one_worker() {
    if in_worker_role() {
        worker_main();
    }
    let test = "a_viscous_run_matches_one_worker";
    let uncut = Arm { cuts0: vec![], cuts1: vec![], periodic: [true, true], owner: vec![0] };
    let viscous = [("W_NU", "0.02".to_string())];
    let inviscid = run_arm(test, "inviscid", &uncut, &[]);
    assert_all_ok(&inviscid);
    let one = run_arm(test, "one", &uncut, &viscous);
    assert_all_ok(&one);
    let want = global_density(&one);
    assert_ne!(global_density(&inviscid), want, "the viscosity left the one-worker run unchanged; the gate is vacuous");
    let one_report = one[0].report.as_ref().expect("report");
    for (label, arm) in [
        ("two workers", Arm { cuts0: vec![32], cuts1: vec![], periodic: [true, true], owner: vec![0, 1] }),
        ("three tiles on two workers", Arm { cuts0: vec![20, 32], cuts1: vec![], periodic: [true, true], owner: vec![0, 0, 1] }),
    ] {
        let outcomes = run_arm(test, label.split(' ').next().unwrap(), &arm, &viscous);
        assert_all_ok(&outcomes);
        for (w, o) in outcomes.iter().enumerate() {
            let r = o.report.as_ref().expect("report");
            assert_eq!(r.dts, one_report.dts, "{label}: worker {w} took other timesteps; the viscous limit did not reach the collective");
        }
        assert_eq!(global_density(&outcomes), want, "{label}: density differs from one worker under the same viscosity");
    }
}

/// the first step sets a positive time. on the second agreement every
/// worker sees a positive cap too small to change that clock.
#[test]
fn a_stalled_clock_halts_both_workers_on_the_last_accepted_state() {
    if in_worker_role() {
        worker_main();
    }
    let test = "a_stalled_clock_halts_both_workers_on_the_last_accepted_state";
    let arm = even();
    let cap = f64::MIN_POSITIVE;
    let outcomes = run_arm(
        test, "stalled", &arm,
        &[("W_CAP_DT_STEP", "1".to_string()), ("W_CAP_DT_BITS", cap.to_bits().to_string())],
    );
    assert_eq!(outcomes.len(), 2);
    for (ii, outcome) in outcomes.iter().enumerate() {
        let report = outcome.report.as_ref().unwrap_or_else(|| panic!("worker {ii}: {}", outcome.stderr));
        let time = f64::from_bits(report.time);
        assert!(time > 0.0 && time.is_finite());
        assert_eq!(time + cap, time, "the positive cap rounds away at the first accepted clock");
        assert_eq!(report.dts, [report.time]);
        assert_eq!((report.steps, report.rejections), (1, 0));
        assert_ne!(outcome.code, Some(0));
        assert!(outcome.stderr.contains("leaves the clock unchanged"), "worker {ii}: {}", outcome.stderr);
    }
    assert_eq!(outcomes[0].report.as_ref().unwrap().time, outcomes[1].report.as_ref().unwrap().time);
    assert_tiles_match(&outcomes, &reference_after(&arm, 1), "the step before the clock stall");
}

#[test]
fn each_placement_counts_the_rejected_predictor_and_replays_the_same_tiles() {
    if in_worker_role() {
        worker_main();
    }
    let test = "each_placement_counts_the_rejected_predictor_and_replays_the_same_tiles";
    let arm = even();
    let run = |mode: &str, prefix: u64| {
        let outcomes = run_arm(test, mode, &arm, &[
            ("W_REJECT_STEP", "5".to_owned()),
            ("W_REJECT_STAGE", "0".to_owned()),
            ("W_REJECT_WORKER", "1".to_owned()),
            ("RAYON_NUM_THREADS", "2".to_owned()),
            ("SYMBI_TILE_SCHEDULE", mode.to_owned()),
            ("W_EXPECT_PREFIX", prefix.to_string()),
            ("W_EXPECT_OVERLAP", if prefix == 0 { 0 } else { STEPS }.to_string()),
        ]);
        assert_all_ok(&outcomes);
        assert_eq!(outcomes.len(), 2);
        outcomes
    };
    let ordered = run("order", 0);
    let mut want = vec![Vec::new(); 4];
    for outcome in &ordered {
        for (tile, values) in &outcome.tiles {
            want[*tile] = values.clone();
        }
    }
    assert!(want.iter().all(|values| !values.is_empty()));
    // the gathered ledger leaves the correction word on its own transport.
    let gathered = run_arm(test, "gathered", &arm, &[
        ("W_REJECT_STEP", "5".to_owned()),
        ("W_REJECT_STAGE", "0".to_owned()),
        ("W_REJECT_WORKER", "1".to_owned()),
        ("SYMBI_RECEIPT_MERGE", "gather".to_owned()),
        ("W_TRACE_CORRECTION", "1".to_owned()),
    ]);
    assert_all_ok(&gathered);
    assert_tiles_match(&gathered, &want, "gathered");
    for (got, expected) in gathered.iter().zip(&ordered) {
        assert_eq!(got.report.as_ref().unwrap(), expected.report.as_ref().unwrap());
    }
    for (mode, prefix) in [("flux", 1), ("flux+update", 2), ("together", 3), ("auto", 3)] {
        let together = run(mode, prefix);
        assert_tiles_match(&together, &want, mode);
        for (got, expected) in together.iter().zip(&ordered) {
            assert_eq!(got.report.as_ref().unwrap(), expected.report.as_ref().unwrap(), "{mode}");
        }
    }
}

#[test]
fn overlapped_faces_survive_a_cut_correction_and_a_rejected_corrector() {
    if in_worker_role() {
        worker_main();
    }
    let test = "overlapped_faces_survive_a_cut_correction_and_a_rejected_corrector";
    let arm = Arm {
        cuts0: vec![29],
        cuts1: vec![35],
        periodic: [true, true],
        owner: vec![0, 0, 1, 1],
    };
    let run = |mode: &str, grid: bool, expected: u64| {
        let outcomes = run_arm(test, mode, &arm, &[
            ("W_TROUBLE_STEP", "3".to_owned()),
            ("W_TROUBLE_STAGE", "1".to_owned()),
            ("W_TROUBLE_I", "28".to_owned()),
            ("W_TROUBLE_J", "34".to_owned()),
            ("W_REJECT_STEP", "5".to_owned()),
            ("W_REJECT_STAGE", "1".to_owned()),
            ("W_REJECT_WORKER", "1".to_owned()),
            ("RAYON_NUM_THREADS", "2".to_owned()),
            ("SYMBI_TILE_SCHEDULE", mode.to_owned()),
            ("W_GRID_DRIVER", u8::from(grid).to_string()),
            ("W_EXPECT_OVERLAP", expected.to_string()),
        ]);
        assert_all_ok(&outcomes);
        assert_eq!(outcomes.len(), 2);
        for outcome in &outcomes {
            let report = outcome.report.as_ref().expect("worker report");
            assert_eq!((report.steps, report.rejections, report.frozen), (STEPS, 1, 0));
        }
        assert!(outcomes[1].report.as_ref().unwrap().neighbor > 0);
        outcomes
    };
    let ordered = run("order", false, 0);
    let mut want = vec![Vec::new(); 4];
    for outcome in &ordered {
        for (tile, values) in &outcome.tiles {
            want[*tile] = values.clone();
        }
    }
    assert!(want.iter().all(|values| !values.is_empty()));
    // the failed corrector consumes a sweep. the replay computes a fresh one.
    for grid in [false, true] {
        let overlapped = run("auto", grid, STEPS + 1);
        for (reference, got) in ordered.iter().zip(&overlapped) {
            assert_eq!(reference.report, got.report);
        }
        assert_tiles_match(&overlapped, &want, "corrected and replayed");
    }
}

#[path = "worker_processes/local.rs"]
mod local;
