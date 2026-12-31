// =============================================================================
// checkpoint_processes.rs
//
// the distributed checkpoint across real processes on the seed fixture: two
// workers write one file through the coordinator at a named step, and the
// file equals the single-process partitioned writer's file for the reference
// state at that step, attribute for attribute and value for value. a restart
// from that file onto three ragged tiles continues to the same final state as
// the uninterrupted reference. a withheld block leaves the ledger incomplete
// and no file published; a repeated block is a protocol error; a worker killed
// mid-write leaves no published file.
//
// run: cargo test -p symbi --test checkpoint_processes
// =============================================================================

use std::io::{BufRead, BufReader, Read};
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};
use symbi::regimes::substrate_newton::AdiabaticSubstrateKernelSet;
use symbi::sim::decomp::{
    LocalCopy, Partition, Schedule, Topology, evolve_scheduled, plan_fields, plan_schema, unflatten,
};
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_fabric::rendezvous::{Identity, Rendezvous, connect};
use symbi_fabric::{Digest, OpKind, WorkerId};
use symbi_geometry::Cartesian;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::newtonian::Newtonian;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::state::Prim;
use symbi_io::{Hdf5Backend, IoBackend, Metadata, TreeBuf};
use symbi_sim::atlas::{ExchangePlan, Placement, TileId};
use symbi_sim::checkpoint::{
    GlobalGrid, LevelTiles, PhysicsIdentity, TileView, load_partitioned_level, owned_blocks,
    read_checkpoint_meta, write_partitioned_checkpoint_with_budget,
};
use symbi_sim::distributed_checkpoint::{
    CheckpointRequest, CheckpointWriters, block_credit_for, distributed_checkpoint,
};
use symbi_sim::phase_table::PhaseTable;
use symbi_sim::plan_exchange::PlanExchange;
use symbi_sim::substrate_seam::RegimeKind;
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
const CKPT_STEP: u64 = 6;
const BUDGET: usize = 300;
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
        Self {
            cuts0: list("W_CUTS0"),
            cuts1: list("W_CUTS1"),
            owner: list("W_OWNER").into_iter().map(|x| x as u32).collect(),
        }
    }

    fn partition(&self) -> Partition<2> {
        Partition::explicit([N, N], [self.cuts0.clone(), self.cuts1.clone()]).unwrap()
    }

    fn workers(&self) -> u32 {
        self.owner.iter().max().unwrap() + 1
    }
}

fn tile(p: &Partition<2>, flat: usize) -> (Sim, Kern) {
    let counts = p.counts();
    let tc = unflatten(flat, counts);
    let ext = p.tile_extents(tc);
    let bnd = Boundaries(std::array::from_fn(|a| {
        let edge = |at_edge: bool| {
            if at_edge {
                BoundaryType::Outflow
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
    let k = Kern::new(GAMMA, CFL, &sim.geom.allocated);
    (sim, k)
}

fn whole_grid() -> GlobalGrid<2> {
    let p = Partition::uniform([N, N], [1, 1]).unwrap();
    let (sim, _) = tile(&p, 0);
    GlobalGrid::of_state(&sim)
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

fn run_worker(arm: &Arm, me: WorkerId, out: PathBuf) -> Result<(), WorkerError> {
    let partition = arm.partition();
    let n = partition.n_tiles();
    let owner: Vec<WorkerId> = arm.owner.iter().map(|&w| WorkerId(w)).collect();
    let placement = Placement::new(arm.workers(), owner).expect("placement");
    let mine: Vec<usize> = (0..n)
        .filter(|&f| placement.owner_of(TileId(f as u32)) == me)
        .collect();
    let mut built: Vec<(Sim, Kern)> = mine.iter().map(|&f| tile(&partition, f)).collect();
    let tiles: Vec<TileId> = mine.iter().map(|&f| TileId(f as u32)).collect();
    let offsets: Vec<[isize; 2]> = mine
        .iter()
        .map(|&f| {
            let ext = partition.tile_extents(unflatten(f, partition.counts()));
            [ext[0].0 as isize, ext[1].0 as isize]
        })
        .collect();
    let grid = whole_grid();
    let mut start_time = 0.0;
    // the cap is the absolute root iteration, the same for a fresh run and its resumption
    let max_steps = STEPS;
    if let Ok(from) = std::env::var("W_RESTART_FROM") {
        let meta =
            read_checkpoint_meta(&from).map_err(|e| WorkerError::Checkpoint(e.to_string()))?;
        for ((sim, _), offset) in built.iter_mut().zip(&offsets) {
            load_partitioned_level(sim, &from, 0, *offset, &grid)
                .map_err(|e| WorkerError::Checkpoint(e.to_string()))?;
        }
        start_time = meta.time;
    }
    let identity = PhysicsIdentity::of(&built[0].0);
    let schema = plan_schema(&*built[0].0);
    let plan = ExchangePlan::compile(&partition, &Topology::open(), &schema, built[0].0.geom.ng)
        .expect("plan");
    let exchange = PlanExchange::new(&plan, &placement, me, PhaseTable::flat(2).unwrap());
    let devices = vec![0i32; n];
    let credit = block_credit_for(BUDGET, 2);
    let r = Rendezvous {
        me,
        coordinator: "127.0.0.1:0".parse().unwrap(),
        announce: Some(PathBuf::from(std::env::var("W_COORD").unwrap())),
        bind: None,
        advertise: None,
        identity: Identity {
            credential: 0xC4EC,
            build_id: "checkpoint_processes".into(),
            config_digest: Digest(1),
            plan_digest: plan.digest,
            placement_digest: placement.digest(),
            phase_table_digest: PhaseTable::flat(2).unwrap().digest(),
            ng: built[0].0.geom.ng as u32,
            workers: arm.workers(),
            block_credit: credit,
            field_element: symbi_fabric::Element::F64,
        },
        startup: STARTUP_DEADLINE,
    };
    let lens = exchange.lens();
    let max_payload = (lens.iter().max().copied().unwrap_or(0) * 8).max(credit as usize);
    let (link, session) = connect(&r, max_payload)?;
    let mut fabric = exchange.fabric(link, session)
    .with_block_credit(credit);
    let cfg = WorkerConfig {
        regime: RegimeKind::of::<f64, 2, Newtonian>(),
        timestepping: Timestepping::Rk2,
        start_time,
        t_final: T_FINAL,
        max_steps,
        deadline: TRANSFER_DEADLINE,
        injection: Injection::default(),
        audit_every_point: false,
    };
    let ckpt_step = env_u64("W_CKPT_STEP");
    let ckpt_path = std::env::var("W_CKPT_PATH").unwrap_or_default();
    let ckpt_deadline = Duration::from_millis(env_u64("W_CKPT_DEADLINE_MS").unwrap_or(8000));
    let drop_block = if env_u64("W_DROP_WORKER") == Some(u64::from(me.0)) {
        env_u64("W_DROP_BLOCK").map(|b| b as usize)
    } else {
        None
    };
    let duplicate = env_u64("W_DUP_WORKER") == Some(u64::from(me.0));
    let vote_no = env_u64("W_VOTE_NO_WORKER") == Some(u64::from(me.0));
    let hold_close = Duration::from_millis(env_u64("W_HOLD_CLOSE_MS").unwrap_or(0));
    let stall = env_u64("W_STALL_WORKER") == Some(u64::from(me.0));
    let partial = if env_u64("W_PARTIAL_WORKER") == Some(u64::from(me.0)) {
        env_u64("W_PARTIAL_BOXES").map(|b| b as usize)
    } else {
        None
    };
    let writers = if env_u64("W_CKPT_OWNERS") == Some(1) { CheckpointWriters::Owners } else { CheckpointWriters::Coordinator };
    let mut stores: Vec<&mut Store> = Vec::new();
    let mut kernels: Vec<&Kern> = Vec::new();
    for (s, k) in built.iter_mut() {
        stores.push(&mut **s);
        kernels.push(&*k);
    }
    let extras = Metadata::new();
    let report = evolve_worker(
        &tiles,
        &mut stores,
        &kernels,
        &devices,
        &exchange,
        &LocalCopy,
        &mut fabric,
        &cfg,
        |iter, _, sh, fabric| {
            if Some(iter) != ckpt_step {
                return Ok(ControlFlow::Continue(()));
            }
            if stall {
                println!("CKPT");
                std::thread::sleep(Duration::from_millis(env_u64("W_STALL_MS").unwrap_or(60_000)));
            }
            let level = LevelTiles {
                tiles: sh
                    .iter()
                    .zip(&offsets)
                    .map(|(s, &offset)| TileView { state: *s, offset })
                    .collect(),
                grid: grid.clone(),
                header: None,
            };
            if let Some(boxes) = partial {
                // this worker joins the open vote, writes the first `boxes` boxes of its own
                // tiles into the sealed file, forces them to storage, and holds short of its
                // close vote
                let opened = fabric
                    .collective(OpKind::CheckpointOpen, 1, ckpt_deadline)
                    .map_err(|e| WorkerError::Checkpoint(e.to_string()))?;
                assert_eq!(opened, 1, "the coordinator sealed no file");
                let sealed = symbi_io::shared_temporary_name(Path::new(&ckpt_path)).unwrap();
                let mut writer = symbi_io::OwnerWriter::open(&sealed).unwrap();
                let mut walked = 0usize;
                for view in &level.tiles {
                    owned_blocks::<Newtonian, 2, 2, HostMemory, _>(0, view, &level.grid, BUDGET, &mut |path, start, count, data| {
                        if walked < boxes {
                            writer.write_slab(path, start, count, data)?;
                        }
                        walked += 1;
                        Ok(())
                    })
                    .unwrap();
                }
                writer.sync().unwrap();
                println!("PARTIAL boxes={} of={walked} bytes={}", boxes.min(walked), writer.bytes_written());
                std::thread::sleep(Duration::from_secs(60));
            }
            let req = CheckpointRequest {
                path: &ckpt_path,
                extras: &extras,
                budget: BUDGET,
                deadline: ckpt_deadline,
                drop_block,
                duplicate_first_block: duplicate,
                vote_no,
                hold_close,
                writers,
            };
            let before = fabric.buffer_bytes();
            if let Some(history) = env_u64("W_STEP_HISTORY") {
                use symbi_sim::checkpoint::owned_block_count;
                use symbi_sim::distributed_checkpoint::{LevelPlan, StepField, distributed_checkpoint_with_step};
                let mut req = req;
                let plans = [LevelPlan { plan: &plan, placement: &placement, origin: [0; 2], tile_ids: &tiles }];
                let step = StepField {
                    name: "history",
                    width: 6,
                    read: &|_level, [xx, yy], row: &mut [f64]| {
                        for (ii, value) in row.iter_mut().enumerate() {
                            *value = ((yy * N as isize + xx) as usize * 6 + ii) as f64;
                        }
                    },
                };
                if history == 2 && me == WorkerId(1) {
                    // each tile sends its first history box after all its ordinary fields.
                    req.drop_block = Some(owned_block_count::<Newtonian, 2, 2, HostMemory, _>(
                        &level.tiles[0], &level.grid, BUDGET,
                    ));
                }
                distributed_checkpoint_with_step::<Newtonian, 2, 2, HostMemory, _, _>(
                    fabric, &plans, &identity, &[level], Some(&step), &req,
                )
            } else {
                distributed_checkpoint::<Newtonian, 2, 2, HostMemory, _, _>(
                    fabric, &plan, &placement, &identity, &level, &tiles, &req,
                )
            }
            .map_err(|e| WorkerError::Checkpoint(e.to_string()))?;
            if fabric.buffer_bytes() != before {
                return Err(WorkerError::Checkpoint(
                    "buffers grew during the checkpoint".into(),
                ));
            }
            Ok(ControlFlow::Continue(()))
        },
    )?;
    fabric.finish(TRANSFER_DEADLINE)?;
    let mut bytes = Vec::new();
    for (flat, (sim, _)) in mine.iter().zip(&built) {
        bytes.extend_from_slice(&(*flat as u64).to_le_bytes());
        let values = tile_values(sim);
        bytes.extend_from_slice(&(values.len() as u64).to_le_bytes());
        for v in values {
            bytes.extend_from_slice(&v.to_bits().to_le_bytes());
        }
    }
    std::fs::write(out, bytes).unwrap();
    println!(
        "REPORT steps={} time={}",
        report.steps,
        report.time.to_bits()
    );
    Ok(())
}

fn worker_main(test: &str) -> ! {
    std::fs::write(std::env::var("W_RAN").unwrap(), test).unwrap();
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

/// the name libtest gives the test function `func`: its module path below the test crate's
/// root, then the function. the root module is the crate itself, so a test file built as its
/// own target names `func` bare and the same file built as a module of a larger target
/// prefixes the module path.
fn exact_name(func: &str) -> String {
    match module_path!().split_once("::") {
        Some((_, below_root)) => format!("{below_root}::{func}"),
        None => func.to_string(),
    }
}

/// the record a worker child writes on entering its test: a sibling of the scratch directory,
/// so the directory holds only what the protocol publishes.
fn ran_record(dir: &Path, me: u32) -> PathBuf {
    PathBuf::from(format!("{}.ran{me}", dir.display()))
}

/// the child ran the test function `test`: its record names it. a child whose filter matched
/// no test exits zero without a record.
fn assert_ran(record: &Path, test: &str, me: u32) {
    let ran = std::fs::read_to_string(record).unwrap_or_default();
    let _ = std::fs::remove_file(record);
    assert_eq!(
        ran, test,
        "worker {me} was launched for {test} but ran {ran:?}; its test filter {} selects a \
         different test or none",
        exact_name(test)
    );
}

fn in_worker_role() -> bool {
    std::env::var(ROLE).is_ok()
}

/// held while this process has a checkpoint open for writing and while it starts a child. a
/// child started in that window would inherit the open file and hold its lock for the child's
/// whole life, against this process's next read of the file.
static OPEN_FOR_WRITING: std::sync::Mutex<()> = std::sync::Mutex::new(());

struct Spawned {
    child: Child,
    stderr: std::process::ChildStderr,
    stdout: BufReader<std::process::ChildStdout>,
    out: PathBuf,
    me: u32,
    test: String,
    ran: PathBuf,
}

fn spawn(
    test: &str,
    me: u32,
    arm: &Arm,
    coord: &Path,
    dir: &Path,
    extra: &[(&str, String)],
) -> Spawned {
    let out = dir.join(format!("worker_{me}.f64"));
    let ran = ran_record(dir, me);
    let _ = std::fs::remove_file(&ran);
    let mut cmd = Command::new(std::env::current_exe().unwrap());
    cmd.args([exact_name(test).as_str(), "--exact", "--nocapture", "--test-threads=1"])
        .env(ROLE, "worker")
        .env("W_RAN", &ran)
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
    let mut child = {
        let _alone = OPEN_FOR_WRITING.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        cmd.spawn().unwrap()
    };
    let stderr = child.stderr.take().unwrap();
    let stdout = BufReader::new(child.stdout.take().unwrap());
    Spawned {
        child,
        stderr,
        stdout,
        out,
        me,
        test: test.to_string(),
        ran,
    }
}

struct Outcome {
    code: Option<i32>,
    stderr: String,
    tiles: Vec<(usize, Vec<f64>)>,
}

fn collect(mut spawned: Vec<Spawned>) -> Vec<Outcome> {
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
    spawned
        .iter_mut()
        .map(|s| {
            let status = s.child.wait().unwrap();
            assert_ran(&s.ran, &s.test, s.me);
            let mut stderr = String::new();
            s.stderr.read_to_string(&mut stderr).unwrap();
            let mut rest = String::new();
            s.stdout.read_to_string(&mut rest).unwrap();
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
            Outcome {
                code: status.code(),
                stderr,
                tiles,
            }
        })
        .collect()
}

fn scratch(test: &str, tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("symbi_ckpt_{}_{test}_{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn run_arm(test: &str, dir: &Path, arm: &Arm, extra: &[(&str, String)]) -> Vec<Outcome> {
    let coord = dir.join("rendezvous");
    let _ = std::fs::remove_file(&coord);
    let spawned: Vec<Spawned> = (0..arm.workers())
        .map(|w| spawn(test, w, arm, &coord, dir, extra))
        .collect();
    collect(spawned)
}

/// the reference: every tile of `arm` evolved for `steps` in one process.
fn reference(arm: &Arm, steps: u64) -> Vec<(Sim, Kern)> {
    let partition = arm.partition();
    let n = partition.n_tiles();
    let mut built: Vec<(Sim, Kern)> = (0..n).map(|f| tile(&partition, f)).collect();
    let mut stores: Vec<&mut Store> = Vec::new();
    let mut kernels: Vec<&Kern> = Vec::new();
    for (s, k) in built.iter_mut() {
        stores.push(&mut **s);
        kernels.push(&*k);
    }
    let schedule = Schedule::derive(partition.counts(), stores[0].geom.ng, &Topology::open());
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
    );
    built
}

fn assert_trees_equal(a: &TreeBuf, b: &TreeBuf, path: &str) {
    assert_eq!(a.attrs.len(), b.attrs.len(), "{path}: attribute count");
    for (x, y) in a.attrs.iter().zip(&b.attrs) {
        assert_eq!(x.0, y.0, "{path}: attribute name");
        assert_eq!(
            format!("{:?}", x.1),
            format!("{:?}", y.1),
            "{path}: attribute {}",
            x.0
        );
    }
    assert_eq!(a.datasets.len(), b.datasets.len(), "{path}: dataset count");
    for (x, y) in a.datasets.iter().zip(&b.datasets) {
        assert_eq!(x.name, y.name, "{path}: dataset name");
        assert_eq!(x.shape, y.shape, "{path}/{}: shape", x.name);
        match (x.data.as_f64(), y.data.as_f64()) {
            (Some(p), Some(q)) => {
                assert_eq!(p.len(), q.len(), "{path}/{}: length", x.name);
                for (i, (u, v)) in p.iter().zip(q).enumerate() {
                    assert_eq!(
                        u.to_bits(),
                        v.to_bits(),
                        "{path}/{}[{i}]: {u} vs {v}",
                        x.name
                    );
                }
            }
            _ => assert_eq!(
                format!("{:?}", x.data),
                format!("{:?}", y.data),
                "{path}/{}",
                x.name
            ),
        }
    }
    assert_eq!(
        a.groups.iter().map(|g| g.name.clone()).collect::<Vec<_>>(),
        b.groups.iter().map(|g| g.name.clone()).collect::<Vec<_>>(),
        "{path}: groups"
    );
    for (x, y) in a.groups.iter().zip(&b.groups) {
        assert_trees_equal(x, y, &format!("{path}/{}", x.name));
    }
}

fn assert_all_ok(outcomes: &[Outcome]) {
    for (i, o) in outcomes.iter().enumerate() {
        assert_eq!(o.code, Some(0), "worker {i} failed:\n{}", o.stderr);
    }
}

fn assert_tiles_match(outcomes: &[Outcome], want: &[(Sim, Kern)], label: &str) {
    let mut compared = 0;
    for o in outcomes {
        for (flat, got) in &o.tiles {
            let w = tile_values(&want[*flat].0);
            assert_eq!(got.len(), w.len(), "{label}: tile {flat} value count");
            for (i, (g, w)) in got.iter().zip(&w).enumerate() {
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
        owner: vec![0, 0, 1, 1],
    }
}

fn ragged_three() -> Arm {
    Arm {
        cuts0: vec![21, 43],
        cuts1: vec![32],
        owner: vec![0, 1, 2, 0, 1, 2],
    }
}

fn ckpt_env(dir: &Path) -> Vec<(&'static str, String)> {
    vec![
        ("W_CKPT_STEP", CKPT_STEP.to_string()),
        (
            "W_CKPT_PATH",
            dir.join("ckpt.h5").to_string_lossy().into_owned(),
        ),
    ]
}

/// two workers write the checkpoint at step 6; it equals the partitioned writer's file for
/// the reference state, and the workers finish the run bitwise against the reference.
#[test]
fn two_workers_write_the_reference_checkpoint() {
    if in_worker_role() {
        worker_main("two_workers_write_the_reference_checkpoint");
    }
    let test = "two_workers_write_the_reference_checkpoint";
    let dir = scratch(test, "write");
    let arm = even();
    let outcomes = run_arm(test, &dir, &arm, &ckpt_env(&dir));
    assert_all_ok(&outcomes);
    let at_six = reference(&arm, CKPT_STEP);
    let partition = arm.partition();
    let level = LevelTiles {
        tiles: (0..partition.n_tiles())
            .map(|f| {
                let ext = partition.tile_extents(unflatten(f, partition.counts()));
                TileView {
                    state: &*at_six[f].0,
                    offset: [ext[0].0 as isize, ext[1].0 as isize],
                }
            })
            .collect(),
        grid: whole_grid(),
        header: None,
    };
    let ref_path = dir.join("reference.h5");
    {
        let _alone = OPEN_FOR_WRITING.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        write_partitioned_checkpoint_with_budget::<Newtonian, 2, 2, HostMemory, _>(
            &PhysicsIdentity::of(&at_six[0].0),
            &[level],
            ref_path.to_str().unwrap(),
            &Metadata::new(),
            BUDGET,
        )
        .unwrap();
    }
    let got = Hdf5Backend.read(&dir.join("ckpt.h5")).unwrap();
    let want = Hdf5Backend.read(&ref_path).unwrap();
    assert_trees_equal(&got, &want, "");
    assert_tiles_match(&outcomes, &reference(&arm, STEPS), "after the checkpoint");
    let _ = std::fs::remove_dir_all(&dir);
}

/// the two-worker file restarted onto three ragged tiles continues to the state the
/// uninterrupted reference reaches at step 12.
#[test]
fn restart_onto_a_new_partition_continues_bitwise() {
    if in_worker_role() {
        worker_main("restart_onto_a_new_partition_continues_bitwise");
    }
    let test = "restart_onto_a_new_partition_continues_bitwise";
    let dir = scratch(test, "restart");
    let writers = run_arm(test, &dir, &even(), &ckpt_env(&dir));
    assert_all_ok(&writers);
    let file = dir.join("ckpt.h5");
    assert!(file.exists());
    let restarted = run_arm(
        test,
        &dir,
        &ragged_three(),
        &[
            ("W_RESTART_FROM", file.to_string_lossy().into_owned()),
        ],
    );
    assert_all_ok(&restarted);
    assert_tiles_match(&restarted, &reference(&ragged_three(), STEPS), "restarted");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_missing_block_leaves_no_file() {
    if in_worker_role() {
        worker_main("a_missing_block_leaves_no_file");
    }
    let test = "a_missing_block_leaves_no_file";
    let dir = scratch(test, "drop");
    let mut env = ckpt_env(&dir);
    env.push(("W_DROP_WORKER", "1".into()));
    env.push(("W_DROP_BLOCK", "2".into()));
    let outcomes = run_arm(test, &dir, &even(), &env);
    for (i, o) in outcomes.iter().enumerate() {
        assert_ne!(o.code, Some(0), "worker {i} exited zero:\n{}", o.stderr);
    }
    assert!(
        outcomes[0].stderr.contains("ledger is incomplete"),
        "{}",
        outcomes[0].stderr
    );
    assert!(!dir.join("ckpt.h5").exists(), "a file was published");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn an_overlapping_block_is_a_protocol_error() {
    if in_worker_role() {
        worker_main("an_overlapping_block_is_a_protocol_error");
    }
    let test = "an_overlapping_block_is_a_protocol_error";
    let dir = scratch(test, "dup");
    let mut env = ckpt_env(&dir);
    env.push(("W_DUP_WORKER", "1".into()));
    let outcomes = run_arm(test, &dir, &even(), &env);
    for (i, o) in outcomes.iter().enumerate() {
        assert_ne!(o.code, Some(0), "worker {i} exited zero:\n{}", o.stderr);
    }
    assert!(
        outcomes[0].stderr.contains("overlaps"),
        "{}",
        outcomes[0].stderr
    );
    assert!(!dir.join("ckpt.h5").exists(), "a file was published");
    let _ = std::fs::remove_dir_all(&dir);
}

/// worker 1 is killed once it reaches the checkpoint step; the coordinator's write hits the
/// checkpoint deadline and publishes nothing.
#[test]
fn a_worker_killed_during_the_write_publishes_nothing() {
    if in_worker_role() {
        worker_main("a_worker_killed_during_the_write_publishes_nothing");
    }
    let test = "a_worker_killed_during_the_write_publishes_nothing";
    let dir = scratch(test, "kill");
    let mut env = ckpt_env(&dir);
    env.push(("W_STALL_WORKER", "1".into()));
    env.push(("W_CKPT_DEADLINE_MS", "2000".into()));
    let arm = even();
    let coord = dir.join("rendezvous");
    let a = spawn(test, 0, &arm, &coord, &dir, &env);
    let mut b = spawn(test, 1, &arm, &coord, &dir, &env);
    let mut line = String::new();
    loop {
        line.clear();
        let n = b.stdout.read_line(&mut line).unwrap();
        if n == 0 || line.trim_end().ends_with("CKPT") {
            break;
        }
    }
    b.child.kill().unwrap();
    let outcomes = collect(vec![a, b]);
    assert_ne!(
        outcomes[0].code,
        Some(0),
        "the coordinator exited zero:\n{}",
        outcomes[0].stderr
    );
    assert!(!dir.join("ckpt.h5").exists(), "a file was published");
    let _ = std::fs::remove_dir_all(&dir);
}

/// every block arrives, then worker 1 votes against the close: the coordinator publishes
/// nothing and every worker reports the refusal.
#[test]
fn a_negative_close_vote_after_complete_data_publishes_nothing() {
    if in_worker_role() {
        worker_main("a_negative_close_vote_after_complete_data_publishes_nothing");
    }
    let test = "a_negative_close_vote_after_complete_data_publishes_nothing";
    let dir = scratch(test, "vote");
    let mut env = ckpt_env(&dir);
    env.push(("W_VOTE_NO_WORKER", "1".into()));
    let outcomes = run_arm(test, &dir, &even(), &env);
    for (i, o) in outcomes.iter().enumerate() {
        assert_ne!(o.code, Some(0), "worker {i} exited zero:\n{}", o.stderr);
    }
    assert!(
        outcomes[0]
            .stderr
            .contains("a worker reported a failed write"),
        "{}",
        outcomes[0].stderr
    );
    assert!(!dir.join("ckpt.h5").exists(), "a file was published");
    let _ = std::fs::remove_dir_all(&dir);
}

/// a second run writes a later step's checkpoint over the name of the first run's, through
/// the coordinator or by its owners. worker 1 votes against its close, and the coordinator
/// reads the session only after that worker has learned of the refusal and ended it. the
/// coordinator names the failed write beside the worker's abort, every worker exits on an
/// error of its own, the first checkpoint keeps its bytes, and a run restarted from it onto
/// three ragged tiles reaches the reference state
#[test]
fn a_worker_that_ends_the_session_before_the_close_returns_leaves_the_refusals_cause_and_the_earlier_checkpoint() {
    let test = "a_worker_that_ends_the_session_before_the_close_returns_leaves_the_refusals_cause_and_the_earlier_checkpoint";
    if in_worker_role() {
        worker_main(test);
    }
    for owners in [false, true] {
        let dir = scratch(test, if owners { "close_after_abort_owners" } else { "close_after_abort" });
        let first = run_arm(test, &dir, &even(), &ckpt_env(&dir));
        assert_all_ok(&first);
        let file = dir.join("ckpt.h5");
        let earlier = std::fs::read(&file).expect("the first checkpoint");
        let later = CKPT_STEP + 3;
        assert!(later < STEPS, "the second checkpoint falls past the run's last step");
        let mut env = vec![
            ("W_CKPT_STEP", later.to_string()),
            ("W_CKPT_PATH", file.to_string_lossy().into_owned()),
            ("W_VOTE_NO_WORKER", "1".to_string()),
            ("W_HOLD_CLOSE_MS", "1500".to_string()),
        ];
        if owners {
            env.push(("W_CKPT_OWNERS", "1".to_string()));
        }
        let outcomes = run_arm(test, &dir, &even(), &env);
        for (ii, o) in outcomes.iter().enumerate() {
            assert_eq!(o.code, Some(2), "owners {owners}: worker {ii} left without an error of its own:\n{}", o.stderr);
        }
        let said = &outcomes[0].stderr;
        assert!(said.contains("WorkerId(1) aborted"), "owners {owners}: the coordinator read the close ahead of the worker's abort, so the ordering under test never formed:\n{said}");
        assert!(said.contains("a worker reported a failed write; no file was published; the session ended before the close"), "owners {owners}: {said}");
        assert!(outcomes[1].stderr.contains("the checkpoint was not published"), "owners {owners}: {}", outcomes[1].stderr);
        assert_eq!(std::fs::read(&file).expect("the first checkpoint after the refusal"), earlier, "owners {owners}: the refused checkpoint changed the earlier file");
        let beside: Vec<String> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|name| name.contains("ckpt") && name != "ckpt.h5")
            .collect();
        assert!(beside.is_empty(), "owners {owners}: the refused checkpoint left {beside:?} beside the earlier file");
        let restarted = run_arm(test, &dir, &ragged_three(), &[("W_RESTART_FROM", file.to_string_lossy().into_owned())]);
        assert_all_ok(&restarted);
        assert_tiles_match(&restarted, &reference(&ragged_three(), STEPS), "restarted from the earlier checkpoint");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// the checkpoint environment of a run whose workers each write their own tiles' boxes
fn owners_env(dir: &Path) -> Vec<(&'static str, String)> {
    let mut env = ckpt_env(dir);
    env.push(("W_CKPT_OWNERS", "1".into()));
    env
}

/// the temporary the workers of an owner-written checkpoint share
fn owners_temporary(dir: &Path) -> PathBuf {
    symbi_io::shared_temporary_name(&dir.join("ckpt.h5")).unwrap()
}

/// the reference state at the checkpoint step written by the one-process partitioned writer
fn reference_file(dir: &Path, arm: &Arm) -> PathBuf {
    let at_six = reference(arm, CKPT_STEP);
    let partition = arm.partition();
    let level = LevelTiles {
        tiles: (0..partition.n_tiles())
            .map(|f| {
                let ext = partition.tile_extents(unflatten(f, partition.counts()));
                TileView { state: &*at_six[f].0, offset: [ext[0].0 as isize, ext[1].0 as isize] }
            })
            .collect(),
        grid: whole_grid(),
        header: None,
    };
    let ref_path = dir.join("reference.h5");
    {
        let _alone = OPEN_FOR_WRITING.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        write_partitioned_checkpoint_with_budget::<Newtonian, 2, 2, HostMemory, _>(
            &PhysicsIdentity::of(&at_six[0].0),
            &[level],
            ref_path.to_str().unwrap(),
            &Metadata::new(),
            BUDGET,
        )
        .unwrap();
    }
    ref_path
}

/// three workers of two ragged tiles each write their own boxes into the one file at step 6:
/// it equals the partitioned writer's file for the reference state, group by group and value by
/// value, the shared temporary is gone, and the workers finish the run bitwise against the
/// reference.
#[test]
fn three_workers_each_write_their_own_tiles_into_the_reference_checkpoint() {
    let test = "three_workers_each_write_their_own_tiles_into_the_reference_checkpoint";
    if in_worker_role() {
        worker_main(test);
    }
    let dir = scratch(test, "owners");
    let arm = ragged_three();
    let outcomes = run_arm(test, &dir, &arm, &owners_env(&dir));
    assert_all_ok(&outcomes);
    assert!(!owners_temporary(&dir).exists(), "the shared temporary outlived the publication");
    let got = Hdf5Backend.read(&dir.join("ckpt.h5")).unwrap();
    let want = Hdf5Backend.read(&reference_file(&dir, &arm)).unwrap();
    assert_trees_equal(&got, &want, "");
    assert_tiles_match(&outcomes, &reference(&arm, STEPS), "after the checkpoint");
    let _ = std::fs::remove_dir_all(&dir);
}

/// the file three workers wrote box by box, restarted onto two workers of an even partition,
/// continues to the state the uninterrupted reference reaches at step 12.
#[test]
fn an_owner_written_file_restarts_onto_another_partition_bitwise() {
    let test = "an_owner_written_file_restarts_onto_another_partition_bitwise";
    if in_worker_role() {
        worker_main(test);
    }
    let dir = scratch(test, "owners_restart");
    let writers = run_arm(test, &dir, &ragged_three(), &owners_env(&dir));
    assert_all_ok(&writers);
    let file = dir.join("ckpt.h5");
    assert!(file.exists());
    let restarted = run_arm(test, &dir, &even(), &[("W_RESTART_FROM", file.to_string_lossy().into_owned())]);
    assert_all_ok(&restarted);
    assert_tiles_match(&restarted, &reference(&even(), STEPS), "restarted");
    let _ = std::fs::remove_dir_all(&dir);
}

/// worker 1 withholds one of its own boxes: its ledger is incomplete, it votes against the
/// close, and neither the file nor the temporary remains.
#[test]
fn an_owner_that_withholds_a_box_leaves_no_file() {
    let test = "an_owner_that_withholds_a_box_leaves_no_file";
    if in_worker_role() {
        worker_main(test);
    }
    let dir = scratch(test, "owners_drop");
    let mut env = owners_env(&dir);
    env.push(("W_DROP_WORKER", "1".into()));
    env.push(("W_DROP_BLOCK", "2".into()));
    let outcomes = run_arm(test, &dir, &ragged_three(), &env);
    for (ii, o) in outcomes.iter().enumerate() {
        assert_ne!(o.code, Some(0), "worker {ii} exited zero:\n{}", o.stderr);
    }
    assert!(outcomes[0].stderr.contains("a worker reported a failed write"), "{}", outcomes[0].stderr);
    assert!(!dir.join("ckpt.h5").exists(), "a file was published");
    assert!(!owners_temporary(&dir).exists(), "the temporary outlived the refusal");
    let _ = std::fs::remove_dir_all(&dir);
}

/// worker 1 writes its first box twice: the second is refused by its own ledger before any
/// byte of it is written, and nothing is published.
#[test]
fn an_owner_that_repeats_a_box_is_refused_by_its_own_ledger() {
    let test = "an_owner_that_repeats_a_box_is_refused_by_its_own_ledger";
    if in_worker_role() {
        worker_main(test);
    }
    let dir = scratch(test, "owners_dup");
    let mut env = owners_env(&dir);
    env.push(("W_DUP_WORKER", "1".into()));
    let outcomes = run_arm(test, &dir, &ragged_three(), &env);
    for (ii, o) in outcomes.iter().enumerate() {
        assert_ne!(o.code, Some(0), "worker {ii} exited zero:\n{}", o.stderr);
    }
    assert!(outcomes[1].stderr.contains("overlaps one already written"), "{}", outcomes[1].stderr);
    assert!(!dir.join("ckpt.h5").exists(), "a file was published");
    assert!(!owners_temporary(&dir).exists(), "the temporary outlived the refusal");
    let _ = std::fs::remove_dir_all(&dir);
}

/// every box is written, then worker 1 votes against the close: nothing is published.
#[test]
fn an_owner_voting_against_the_close_publishes_nothing() {
    let test = "an_owner_voting_against_the_close_publishes_nothing";
    if in_worker_role() {
        worker_main(test);
    }
    let dir = scratch(test, "owners_vote");
    let mut env = owners_env(&dir);
    env.push(("W_VOTE_NO_WORKER", "1".into()));
    let outcomes = run_arm(test, &dir, &ragged_three(), &env);
    for (ii, o) in outcomes.iter().enumerate() {
        assert_ne!(o.code, Some(0), "worker {ii} exited zero:\n{}", o.stderr);
    }
    assert!(outcomes[0].stderr.contains("a worker reported a failed write"), "{}", outcomes[0].stderr);
    assert!(!dir.join("ckpt.h5").exists(), "a file was published");
    assert!(!owners_temporary(&dir).exists(), "the temporary outlived the refusal");
    let _ = std::fs::remove_dir_all(&dir);
}

/// worker 1 is killed at the checkpoint step, before it writes a box. the coordinator has
/// sealed the file and filled its own boxes; it ends on the lost worker, publishes nothing and
/// removes the partly filled temporary.
#[test]
fn an_owner_killed_at_the_checkpoint_leaves_the_partly_filled_file_unnamed() {
    let test = "an_owner_killed_at_the_checkpoint_leaves_the_partly_filled_file_unnamed";
    if in_worker_role() {
        worker_main(test);
    }
    let dir = scratch(test, "owners_kill");
    let mut env = owners_env(&dir);
    env.push(("W_STALL_WORKER", "1".into()));
    env.push(("W_CKPT_DEADLINE_MS", "2000".into()));
    let arm = even();
    let coord = dir.join("rendezvous");
    let a = spawn(test, 0, &arm, &coord, &dir, &env);
    let mut b = spawn(test, 1, &arm, &coord, &dir, &env);
    let mut line = String::new();
    loop {
        line.clear();
        let n = b.stdout.read_line(&mut line).unwrap();
        if n == 0 || line.trim_end().ends_with("CKPT") {
            break;
        }
    }
    b.child.kill().unwrap();
    let outcomes = collect(vec![a, b]);
    assert_ne!(outcomes[0].code, Some(0), "the coordinator exited zero:\n{}", outcomes[0].stderr);
    assert!(!dir.join("ckpt.h5").exists(), "a file was published");
    assert!(!owners_temporary(&dir).exists(), "the temporary outlived the coordinator's failure");
    let _ = std::fs::remove_dir_all(&dir);
}

/// the coordinator is killed after it sealed the file, while worker 1 has yet to write: the
/// file is on disk with its headers and unfilled field regions, under the temporary's name
/// alone, which carries no checkpoint extension. worker 1 ends on the lost coordinator. a
/// later run in the same directory replaces the stale temporary and publishes the reference
/// file.
#[test]
fn a_coordinator_killed_after_sealing_leaves_only_the_temporary_and_a_later_run_replaces_it() {
    let test = "a_coordinator_killed_after_sealing_leaves_only_the_temporary_and_a_later_run_replaces_it";
    if in_worker_role() {
        worker_main(test);
    }
    let dir = scratch(test, "owners_kill_coordinator");
    let mut env = owners_env(&dir);
    env.push(("W_STALL_WORKER", "1".into()));
    // worker 1 holds off its write long enough for the coordinator to seal and be killed
    env.push(("W_STALL_MS", "4000".into()));
    env.push(("W_CKPT_DEADLINE_MS", "2000".into()));
    let arm = even();
    let coord = dir.join("rendezvous");
    let mut a = spawn(test, 0, &arm, &coord, &dir, &env);
    let b = spawn(test, 1, &arm, &coord, &dir, &env);
    let temporary = owners_temporary(&dir);
    let start = Instant::now();
    // the sealed file is closed once its headers read back. the coordinator takes the file's
    // lock as it creates it and writes the format signature under that lock, so a read attempted
    // once the signature is on disk leaves the creation undisturbed
    loop {
        let mut signature = [0u8; 8];
        let signed = std::fs::File::open(&temporary).and_then(|mut f| f.read_exact(&mut signature)).is_ok() && signature == *b"\x89HDF\r\n\x1a\n";
        let unread = match signed.then(|| symbi_io::read_attrs(&temporary, "")) {
            Some(Ok(_)) => break,
            Some(Err(e)) => e.to_string(),
            None => "the format signature is absent".into(),
        };
        assert!(start.elapsed() < WATCHDOG, "the coordinator never sealed the file: {unread}; on disk: {}", temporary.exists());
        std::thread::sleep(Duration::from_millis(5));
    }
    a.child.kill().unwrap();
    let outcomes = collect(vec![a, b]);
    assert_ne!(outcomes[1].code, Some(0), "worker 1 exited zero:\n{}", outcomes[1].stderr);
    assert!(!dir.join("ckpt.h5").exists(), "a file was published");
    assert!(temporary.exists(), "the killed coordinator's temporary is the premise of this gate");
    assert_ne!(temporary.extension().and_then(|e| e.to_str()), Some("h5"));
    assert!(temporary.file_name().unwrap().to_string_lossy().starts_with('.'));

    let _ = std::fs::remove_file(&coord);
    let outcomes = run_arm(test, &dir, &arm, &owners_env(&dir));
    assert_all_ok(&outcomes);
    assert!(!temporary.exists());
    let got = Hdf5Backend.read(&dir.join("ckpt.h5")).unwrap();
    let want = Hdf5Backend.read(&reference_file(&dir, &arm)).unwrap();
    assert_trees_equal(&got, &want, "");
    let _ = std::fs::remove_dir_all(&dir);
}

/// a worker interrupted between two of its own boxes leaves the scientist the checkpoint they
/// had. a checkpoint of step 3 is published under the name; the checkpoint of step 6 then
/// starts under the same name, worker 1 joins the open vote, writes three of its boxes into the
/// sealed file, forces them to storage and is killed before its close vote. the published file
/// keeps every byte, reads, and restarts onto three ragged tiles to the reference end state;
/// the shared temporary is gone. the retried checkpoint of step 6 replaces the file with the
/// reference one, which restarts to the same end state.
#[test]
fn an_owner_killed_between_two_of_its_boxes_leaves_the_published_checkpoint_whole() {
    let test = "an_owner_killed_between_two_of_its_boxes_leaves_the_published_checkpoint_whole";
    if in_worker_role() {
        worker_main(test);
    }
    let dir = scratch(test, "owners_kill_between_boxes");
    let arm = even();
    let file = dir.join("ckpt.h5");
    let temporary = owners_temporary(&dir);
    let end_state = reference(&ragged_three(), STEPS);
    let restart = [("W_RESTART_FROM", file.to_string_lossy().into_owned())];

    let mut early = owners_env(&dir);
    early.retain(|(name, _)| *name != "W_CKPT_STEP");
    early.push(("W_CKPT_STEP", "3".into()));
    assert_all_ok(&run_arm(test, &dir, &arm, &early));
    let published = std::fs::read(&file).unwrap();
    let published_tree = Hdf5Backend.read(&file).unwrap();

    let mut env = owners_env(&dir);
    env.push(("W_PARTIAL_WORKER", "1".into()));
    env.push(("W_PARTIAL_BOXES", "3".into()));
    env.push(("W_CKPT_DEADLINE_MS", "4000".into()));
    let coord = dir.join("rendezvous");
    let _ = std::fs::remove_file(&coord);
    let a = spawn(test, 0, &arm, &coord, &dir, &env);
    let mut b = spawn(test, 1, &arm, &coord, &dir, &env);
    let mut line = String::new();
    loop {
        line.clear();
        let n = b.stdout.read_line(&mut line).unwrap();
        assert!(n != 0, "worker 1 ended before it wrote a box");
        // the harness's own text shares the line
        if line.contains("PARTIAL boxes=") {
            break;
        }
    }
    let field = |key: &str| -> u64 {
        line.split_whitespace().find_map(|word| word.strip_prefix(key)).and_then(|v| v.parse().ok()).unwrap_or_else(|| panic!("{key} in {line:?}"))
    };
    let (boxes, of, bytes) = (field("boxes="), field("of="), field("bytes="));
    assert!(boxes == 3 && of > boxes && bytes > 0, "worker 1 wrote {boxes} of {of} boxes, {bytes} bytes: the interruption falls outside its payload");
    assert!(temporary.exists(), "the sealed file is gone before the interruption");
    b.child.kill().unwrap();
    let outcomes = collect(vec![a, b]);
    assert_ne!(outcomes[0].code, Some(0), "the coordinator exited zero:\n{}", outcomes[0].stderr);
    assert!(!temporary.exists(), "the temporary outlived the coordinator's failure");
    assert!(std::fs::read(&file).unwrap() == published, "the published checkpoint changed under the interrupted one");
    assert_trees_equal(&Hdf5Backend.read(&file).unwrap(), &published_tree, "");
    let survivors = run_arm(test, &dir, &ragged_three(), &restart);
    assert_all_ok(&survivors);
    assert_tiles_match(&survivors, &end_state, "restarted from the checkpoint the interruption left");

    let retried = run_arm(test, &dir, &arm, &owners_env(&dir));
    assert_all_ok(&retried);
    assert!(!temporary.exists());
    assert!(std::fs::read(&file).unwrap() != published, "the retry left the earlier checkpoint in place");
    assert_trees_equal(&Hdf5Backend.read(&file).unwrap(), &Hdf5Backend.read(&reference_file(&dir, &arm)).unwrap(), "");
    let resumed = run_arm(test, &dir, &ragged_three(), &restart);
    assert_all_ok(&resumed);
    assert_tiles_match(&resumed, &end_state, "restarted from the replacement");
    let _ = std::fs::remove_dir_all(&dir);
}


#[test]
fn step_history_must_be_complete_before_either_writer_publishes() {
    let test = "step_history_must_be_complete_before_either_writer_publishes";
    if in_worker_role() {
        worker_main(test);
    }
    for owners in [false, true] {
        for history in [1, 2] {
            let dir = scratch(test, &format!("history_{owners}_{history}"));
            let mut env = if owners { owners_env(&dir) } else { ckpt_env(&dir) };
            env.push(("W_STEP_HISTORY", history.to_string()));
            let outcomes = run_arm(test, &dir, &ragged_three(), &env);
            let path = dir.join("ckpt.h5");
            if history == 1 {
                assert_all_ok(&outcomes);
                let data = symbi_sim::checkpoint::read_step_array::<f64>(
                    path.to_str().unwrap(), "level_0/history", &[N, N, 6],
                ).unwrap();
                assert_eq!(data.len(), N * N * 6);
                for (ii, value) in data.into_iter().enumerate() {
                    assert_eq!(value, ii as f64);
                }
            } else {
                assert!(outcomes.iter().all(|result| result.code != Some(0)));
                let reason = if owners { "a worker reported a failed write" } else { "ledger is incomplete" };
                assert!(outcomes[0].stderr.contains(reason), "{}", outcomes[0].stderr);
                assert!(!path.exists());
            }
            assert!(!owners_temporary(&dir).exists());
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}
