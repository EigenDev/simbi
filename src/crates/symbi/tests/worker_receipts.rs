// =============================================================================
// worker_receipts.rs
//
// the conservation receipts of launched workers against one grid's, across real processes, on
// the spherical (r, theta) plane and the cylindrical (R, z) plane with the azimuthal velocity,
// a point mass, open walls and an inflow, so mass, angular momentum and energy cross the walls
// and every interior face. the grid is cut unevenly into 2 x 2 tiles spread over worker
// processes; each worker books its tiles' parts of every stage, the workers merge the parts
// exactly, and every worker reports the totals it holds. the references are the production
// single-hierarchy driver and the tiled march of one process over the same cuts.
// - every worker holds the reference's accepted totals (the 41 ledger values, bit for bit) and
//   per-cell correction counts, on two workers and on three, and the workers' state equals the
//   tiles'
// - with a cell made unrecoverable on a worker other than the coordinator, which writes the
//   checkpoints, every worker's attempted totals count the rejected stages, its accepted totals
//   leave them out, and they equal the references' under the same rejection
// - with a cell raised troubled on one worker, the corrected cells reach every worker's counts
// - with the azimuthal shear acting through continued radial walls, every worker holds the
//   reference's viscous torque, work, heating and changes
// - on the cylindrical plane, independently of the references, mass and angular momentum close:
//   the change of each volume total over every worker's tiles plus its wall outflow
//
// run: cargo test -p symbi --test worker_receipts
// =============================================================================
use std::f64::consts::PI;
use std::io::Read;
use std::ops::ControlFlow;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use symbi::prelude::SimSubstrate;
use symbi::sim::decomp::{LocalCopy, Partition, Schedule, Topology, evolve_scheduled, plan_schema, unflatten};
use symbi::sim::refinement::Hierarchy;
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_fabric::rendezvous::{Identity, Rendezvous, connect};
use symbi_fabric::{Digest, WorkerId};
use symbi_geometry::{Cylindrical, Spherical};
use symbi_hydro::eos::IdealGas;
use symbi_hydro::newtonian::Newtonian;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::state::Prim;
use symbi_hydro::viscous::{AzimuthalShear, DynamicViscosityLaw, ViscousFace};
use symbi_ib::{Body, BodyCollection, SofteningKind};
use symbi_sim::atlas::{ExchangePlan, Placement, TileId};
use symbi_sim::conservation_ledger::{ConservationLedger, corrections_report, from_values, ledger_report, to_values};
use symbi_sim::phase_table::PhaseTable;
use symbi_sim::plan_exchange::PlanExchange;
use symbi_sim::substrate_seam::{RegimeKind, WithViscosity};
use symbi_sim::worker::{Injection, WorkerConfig, WorkerError, evolve_worker};
use symbi_xpu::{CpuSpace, HostMemory};

type Store = FieldStore<2, 3, HostMemory, f64>;

const ROLE: &str = "SYMBI_RECEIPTS_TEST_ROLE";
const NI: usize = 16;
const NJ: usize = 8;
const CUTS: [usize; 2] = [10, 3];
const STEPS: u64 = 4;
const U: f64 = 1.1102230246251565e-16;
/// the last cell below the first-axis cut in the first row above the second-axis cut, by
/// whole-grid index
const BESIDE_THE_CUTS: [isize; 2] = [9, 3];
const DEADLINE: Duration = Duration::from_secs(8);
const WATCHDOG: Duration = Duration::from_secs(120);

#[derive(Clone, Copy, PartialEq, Debug)]
enum Arm {
    Clean,
    /// `BESIDE_THE_CUTS` raised troubled at root step 2's first stage
    Corrected,
    /// `BESIDE_THE_CUTS` made unrecoverable in the first attempt of root step 2
    Rejected,
    /// the azimuthal shear through continued first-axis walls
    Viscous,
}

impl Arm {
    fn parse(name: &str) -> Self {
        [Arm::Clean, Arm::Corrected, Arm::Rejected, Arm::Viscous].into_iter().find(|arm| format!("{arm:?}") == name).expect("an arm")
    }
}

fn point_mass() -> BodyCollection<f64, 2> {
    BodyCollection::new().add(Body::gravitational(0, Tensor::zeros(), Tensor::zeros(), 1.0, 0.0, 0.1).with_softening_kind(SofteningKind::Compact))
}

fn uneven() -> Partition<2> {
    Partition::explicit([NI, NJ], [vec![CUTS[0]], vec![CUTS[1]]]).unwrap()
}

/// the flat index of the tile of `uneven` owning `BESIDE_THE_CUTS`
fn tile_beside_the_cuts() -> usize {
    let partition = uneven();
    (0..partition.n_tiles())
        .find(|&flat| {
            let ext = partition.tile_extents(unflatten(flat, partition.counts()));
            (0..2).all(|a| (ext[a].0..ext[a].0 + ext[a].1).contains(&(BESIDE_THE_CUTS[a] as usize)))
        })
        .expect("a tile owns the cell")
}

/// what a run left: its receipts and its conserved state on the whole grid by cell
#[derive(Clone)]
struct Receipts {
    accepted: ConservationLedger,
    attempted: ConservationLedger,
    corrections: Vec<([isize; 3], u64)>,
    state: Vec<u64>,
    /// the volume totals (mass, angular momentum) before and after, where the run measured them
    totals: Option<([f64; 2], [f64; 2])>,
}

fn bits(ledger: &ConservationLedger) -> Vec<u64> {
    to_values(ledger).iter().map(|v| v.to_bits()).collect()
}

/// run `work` on a thread of its own, as the frontend runs each simulation: the receipts are the
/// thread's
fn on_a_run_thread<T: Send + 'static>(work: impl FnOnce() -> T + Send + 'static) -> T {
    std::thread::Builder::new().stack_size(256 << 20).spawn(work).expect("a run thread").join().expect("the run")
}

/// the five conserved fields of every interior cell of `sims` at its whole-grid cell
fn state_into<S: std::ops::Deref<Target = Store>>(partition: &Partition<2>, flats: &[usize], sims: &[S], state: &mut [u64]) {
    for (flat, sim) in flats.iter().zip(sims) {
        let ext = partition.tile_extents(unflatten(*flat, partition.counts()));
        let lo = [sim.geom.interior.spaces[0].lo, sim.geom.interior.spaces[1].lo];
        let c = &sim.fields.cons;
        for (k, field) in [&c.den, c.nrg_field().expect("nrg"), &c.mom[0], &c.mom[1], &c.mom[2]].into_iter().enumerate() {
            let view = field.view();
            for x in sim.geom.interior.iter() {
                let g = (ext[0].0 + (x[0] - lo[0]) as usize) * NJ + ext[1].0 + (x[1] - lo[1]) as usize;
                state[5 * g + k] = view.at(x).to_bits();
            }
        }
    }
}

macro_rules! plane_suite {
    ($module:ident, $chart:ident, $origin:expr, $extent:expr, $second_axis_wall:expr, $velocity:expr) => {
        mod $module {
            use super::*;

            pub type Sim = SimStateGeneric<Newtonian, 2, 3, $chart, IdealGas<f64>, CpuSpace, HostMemory>;

            /// the tile at flat index `flat` of `partition`: open first-axis walls, the plane's
            /// second-axis wall, cut faces filled by the exchange, and the arm's hook armed on
            /// the tile owning its cell
            macro_rules! tile {
                ($partition:expr, $flat:expr, $arm:expr) => {{
                    let counts = $partition.counts();
                    let tc = unflatten($flat, counts);
                    let ext = $partition.tile_extents(tc);
                    let outer = [BoundaryType::Outflow, $second_axis_wall];
                    let bnd = Boundaries(std::array::from_fn(|a| {
                        let face = |on_edge: bool| if on_edge { outer[a] } else { BoundaryType::CoarseFine };
                        [face(tc[a] == 0), face(tc[a] + 1 == counts[a])]
                    }));
                    let (origin, extent): ([f64; 2], [f64; 2]) = ($origin, $extent);
                    let mut sim = Sim::build(Newtonian, IdealGas { gamma: 5.0 / 3.0 }, $chart)
                        .cells([ext[0].1, ext[1].1])
                        .origin(origin)
                        .spacing([extent[0] / NI as f64, extent[1] / NJ as f64])
                        .index_offset([ext[0].0 as isize, ext[1].0 as isize])
                        .boundaries(bnd)
                        .cfl(0.2)
                        .timestepping(Timestepping::Rk2)
                        .allocate()
                        .expect("the plane")
                        .set_initial(|x: [f64; 2]| Prim::adiabatic(Density(1.0 + 0.2 * x[1].sin()), Tensor::new($velocity(x)), Pressure(0.5)))
                        .build();
                    // the whole grid's interior in the frame of a tile's own index plus its
                    // offset: a tile face at its end is a domain wall, any other a cut
                    let low = [sim.geom.interior.spaces[0].lo, sim.geom.interior.spaces[1].lo];
                    sim.geom.whole_span = Some([(low[0], low[0] + NI as isize), (low[1], low[1] + NJ as isize)]);
                    let interior = &sim.geom.interior;
                    let local = [interior.spaces[0].lo + BESIDE_THE_CUTS[0] - ext[0].0 as isize, interior.spaces[1].lo + BESIDE_THE_CUTS[1] - ext[1].0 as isize];
                    if interior.contains(local) {
                        match $arm {
                            Arm::Corrected => *sim.workspace.troubled_once.lock().unwrap() = Some((1, 0, local, false)),
                            Arm::Rejected => *sim.workspace.unrecoverable_once.lock().unwrap() = vec![(1, 0, local, false)],
                            Arm::Clean | Arm::Viscous => {}
                        }
                    }
                    let kernels = sim.substrate();
                    let kernels = if $arm == Arm::Viscous {
                        let continued = [ViscousFace::ContinuedShear, ViscousFace::ContinuedShear];
                        let free = [ViscousFace::ZeroTorque, ViscousFace::ZeroTorque];
                        let model = AzimuthalShear { law: DynamicViscosityLaw::kinematic(0.02, 1.0, 0.0, 1.0, 0.0), faces: [continued, free] };
                        kernels.with_viscosity(1.0).with_azimuthal_shear(Some(model))
                    } else {
                        kernels
                    };
                    sim.attach_bodies(point_mass());
                    (sim, kernels)
                }};
            }

            /// `STEPS` steps of the production single-hierarchy driver
            pub fn hierarchy(arm: Arm) -> Receipts {
                on_a_run_thread(move || {
                    let whole = Partition::explicit([NI, NJ], [Vec::new(), Vec::new()]).unwrap();
                    let (mut sim, kernels) = tile!(&whole, 0, arm);
                    sim.immersed = None;
                    let mut hier = Hierarchy::single(sim, kernels).with_bodies(point_mass());
                    hier.prime();
                    hier.evolve_with_callback(10.0, 1, |h| if h.levels[0].state.iteration >= STEPS { ControlFlow::Break(()) } else { ControlFlow::Continue(()) })
                        .expect("the single hierarchy");
                    assert!(hier.crash.is_none(), "{arm:?}: the single hierarchy stopped: {:?}", hier.crash);
                    let (attempted, accepted) = ledger_report();
                    let mut state = vec![0u64; 5 * NI * NJ];
                    state_into(&whole, &[0], &[&*hier.levels[0].state], &mut state);
                    Receipts { accepted, attempted, corrections: corrections_report(), state, totals: None }
                })
            }

            /// `STEPS` steps of the production tiled march of one process over the uneven cuts
            pub fn tiled(arm: Arm, totals: fn(&Store) -> [f64; 2]) -> Receipts {
                on_a_run_thread(move || {
                    let partition = uneven();
                    let n = partition.n_tiles();
                    let (mut sims, kernel_sets): (Vec<_>, Vec<_>) = (0..n).map(|flat| tile!(&partition, flat, arm)).unzip();
                    let schedule = Schedule::open(partition.counts(), sims[0].geom.ng);
                    let devices: Vec<i32> = (0..n as i32).collect();
                    let sum = |sims: &[Sim]| sims.iter().map(|s| totals(s)).fold([0.0; 2], |a, b| [a[0] + b[0], a[1] + b[1]]);
                    let start = sum(&sims);
                    let kernels: Vec<_> = kernel_sets.iter().collect();
                    let mut steps = 0;
                    {
                        let mut stores: Vec<&mut Store> = sims.iter_mut().map(|s| &mut **s).collect();
                        evolve_scheduled(&mut stores, &kernels, &schedule, &devices, Timestepping::Rk2, 0.0, 10.0, 1, &LocalCopy, |iteration, _, _| {
                            steps = iteration;
                            if iteration >= STEPS { ControlFlow::Break(()) } else { ControlFlow::Continue(()) }
                        });
                    }
                    assert_eq!(steps, STEPS, "{arm:?}: the tiled march stopped after {steps} steps");
                    let (attempted, accepted) = ledger_report();
                    let mut state = vec![0u64; 5 * NI * NJ];
                    let flats: Vec<usize> = (0..n).collect();
                    let stores: Vec<&Store> = sims.iter().map(|s| &**s).collect();
                    state_into(&partition, &flats, &stores, &mut state);
                    Receipts { accepted, attempted, corrections: corrections_report(), state, totals: Some((start, sum(&sims))) }
                })
            }

            /// one worker process of the uneven tiles under `owner`: the march, then the totals
            /// this worker holds on stdout and its tiles' state in `out`
            pub fn worker(arm: Arm, owner: &[u32], me: WorkerId, out: PathBuf) -> Result<(), WorkerError> {
                let partition = uneven();
                let n = partition.n_tiles();
                let workers = owner.iter().max().unwrap() + 1;
                let placement = Placement::new(workers, owner.iter().map(|&w| WorkerId(w)).collect()).expect("placement");
                let mine: Vec<usize> = (0..n).filter(|&f| placement.owner_of(TileId(f as u32)) == me).collect();
                let mut built: Vec<_> = mine.iter().map(|&flat| tile!(&partition, flat, arm)).collect();
                let tiles: Vec<TileId> = mine.iter().map(|&f| TileId(f as u32)).collect();
                let schema = plan_schema(&*built[0].0);
                let plan = ExchangePlan::compile(&partition, &Topology::wrapping([false, false]), &schema, built[0].0.geom.ng).expect("plan");
                let table = PhaseTable::flat(2).unwrap();
                let exchange = PlanExchange::new(&plan, &placement, me, table.clone());
                let devices = vec![0i32; n];
                let r = Rendezvous {
                    me,
                    coordinator: "127.0.0.1:0".parse().unwrap(),
                    announce: Some(PathBuf::from(std::env::var("W_COORD").unwrap())),
                    bind: None,
                    advertise: None,
                    identity: Identity {
                        credential: 0xBEEF,
                        build_id: "worker_receipts".into(),
                        config_digest: Digest(1),
                        plan_digest: plan.digest,
                        placement_digest: placement.digest(),
                        phase_table_digest: table.digest(),
                        ng: built[0].0.geom.ng as u32,
                        workers,
                        block_credit: 4096,
                    },
                    startup: DEADLINE,
                };
                let max_payload = exchange.lens().iter().max().copied().unwrap_or(0) * 8;
                let (link, session) = connect(&r, max_payload.max(64))?;
                let mut fabric = exchange.fabric(link, session);
                let cfg = WorkerConfig {
                    regime: RegimeKind::of::<f64, 2, Newtonian>(),
                    timestepping: Timestepping::Rk2,
                    start_time: 0.0,
                    t_final: 10.0,
                    max_steps: STEPS,
                    deadline: DEADLINE,
                    injection: Injection::default(),
                    audit_every_point: false,
                };
                let report = {
                    let mut stores: Vec<&mut Store> = Vec::new();
                    let mut kernels = Vec::new();
                    for (s, k) in built.iter_mut() {
                        stores.push(&mut **s);
                        kernels.push(&*k);
                    }
                    evolve_worker(&tiles, &mut stores, &kernels, &devices, &exchange, &LocalCopy, &mut fabric, &cfg, |_, _, _, _| Ok(ControlFlow::Continue(())))?
                };
                fabric.finish(DEADLINE)?;
                let mut state = vec![0u64; 5 * NI * NJ];
                let stores: Vec<&Store> = built.iter().map(|(s, _)| &**s).collect();
                state_into(&partition, &mine, &stores, &mut state);
                let mut bytes = Vec::new();
                for flat in &mine {
                    bytes.extend_from_slice(&(*flat as u64).to_le_bytes());
                }
                bytes.extend_from_slice(&u64::MAX.to_le_bytes());
                state.iter().for_each(|w| bytes.extend_from_slice(&w.to_le_bytes()));
                std::fs::write(&out, bytes).unwrap();
                let (attempted, accepted) = ledger_report();
                let hex = |l: &ConservationLedger| bits(l).iter().map(|w| format!("{w:016x}")).collect::<Vec<_>>().join(",");
                let cells: Vec<String> = corrections_report().iter().map(|(c, count)| format!("{}:{}:{}:{count}", c[0], c[1], c[2])).collect();
                println!(
                    "RECEIPTS steps={} rejections={} accepted={} attempted={} corrections={}",
                    report.steps,
                    report.rejections,
                    hex(&accepted),
                    hex(&attempted),
                    cells.join(";")
                );
                match report.halt {
                    Some(cause) => Err(WorkerError::Numerics(format!("halted: {cause}"))),
                    None => Ok(()),
                }
            }
        }
    };
}

// the velocity slots follow each chart's coordinates: (r, theta, phi) on the sphere and
// (R, phi, z) on the cylinder, whose plane spans R and z
plane_suite!(sphere, Spherical, [1.0, 0.0], [1.0, PI], BoundaryType::Axis, |x: [f64; 2]| [-0.05, 0.02, 0.4 / x[0]]);
plane_suite!(cylinder, Cylindrical, [0.5, -1.0], [1.0, 2.0], BoundaryType::Outflow, |x: [f64; 2]| [-0.05, 0.4 / x[0], 0.02]);

/// (mass, angular momentum about the axis) over a cylindrical store's interior, at the
/// volume-weighted centroid radii; the azimuthal momentum is the chart's second component
fn cylinder_totals(store: &Store) -> [f64; 2] {
    let g = &store.geom;
    let c = &store.fields.cons;
    let face = |ax: usize, i: isize| g.x_lo[ax] + (i - g.interior.spaces[ax].lo + g.index_offset[ax]) as f64 * g.dx[ax];
    let mut out = [0.0; 2];
    for x in g.interior.iter() {
        let (a0, b0, a1, b1) = (face(0, x[0]), face(0, x[0] + 1), face(1, x[1]), face(1, x[1] + 1));
        let volume = PI * (b0 * b0 - a0 * a0) * (b1 - a1);
        let r_c = 2.0 / 3.0 * (b0.powi(3) - a0.powi(3)) / (b0 * b0 - a0 * a0);
        out[0] += *c.den.view().at(x) * volume;
        out[1] += *c.mom[1].view().at(x) * r_c * volume;
    }
    out
}

fn no_totals(_: &Store) -> [f64; 2] {
    [0.0; 2]
}

fn in_worker_role() -> bool {
    std::env::var(ROLE).is_ok()
}

fn worker_main() -> ! {
    let arm = Arm::parse(&std::env::var("W_ARM").unwrap());
    let owner: Vec<u32> = std::env::var("W_OWNER").unwrap().split(',').map(|w| w.parse().unwrap()).collect();
    let me = WorkerId(std::env::var("W_ME").unwrap().parse().unwrap());
    let out = PathBuf::from(std::env::var("W_OUT").unwrap());
    let run = match std::env::var("W_PLANE").unwrap().as_str() {
        "sphere" => sphere::worker(arm, &owner, me, out),
        "cylinder" => cylinder::worker(arm, &owner, me, out),
        other => panic!("plane {other}"),
    };
    match run {
        Ok(()) => std::process::exit(0),
        Err(e) => {
            eprintln!("worker {me:?}: {e}");
            std::process::exit(2);
        }
    }
}

/// every worker of `owner` as a process of this test binary, under the watchdog: the totals each
/// holds, with the state of all of them on one grid
fn launch(test: &str, plane: &str, arm: Arm, owner: &[u32]) -> Vec<Receipts> {
    let workers = owner.iter().max().unwrap() + 1;
    let dir = std::env::temp_dir().join(format!("symbi_receipts_{}_{test}_{plane}_{arm:?}_{workers}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut children: Vec<_> = (0..workers)
        .map(|me| {
            let out = dir.join(format!("worker_{me}.state"));
            let child = Command::new(std::env::current_exe().unwrap())
                .args([test, "--exact", "--nocapture", "--test-threads=1"])
                .env(ROLE, "worker")
                .env("W_ME", me.to_string())
                .env("W_COORD", dir.join("rendezvous"))
                .env("W_OUT", &out)
                .env("W_PLANE", plane)
                .env("W_ARM", format!("{arm:?}"))
                .env("W_OWNER", owner.iter().map(|w| w.to_string()).collect::<Vec<_>>().join(","))
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap();
            (child, out)
        })
        .collect();
    let start = Instant::now();
    while !children.iter_mut().all(|(child, _)| child.try_wait().unwrap().is_some()) {
        if start.elapsed() > WATCHDOG {
            children.iter_mut().for_each(|(child, _)| {
                let _ = child.kill();
            });
            panic!("{plane} {arm:?}: the watchdog had to end the workers");
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    let mut state = vec![0u64; 5 * NI * NJ];
    let mut held = Vec::new();
    for (me, (child, out)) in children.iter_mut().enumerate() {
        let status = child.wait().unwrap();
        let (mut stdout, mut stderr) = (String::new(), String::new());
        child.stdout.take().unwrap().read_to_string(&mut stdout).unwrap();
        child.stderr.take().unwrap().read_to_string(&mut stderr).unwrap();
        assert_eq!(status.code(), Some(0), "{plane} {arm:?}: worker {me} failed:\n{stderr}");
        let line = stdout.lines().find_map(|l| l.find("RECEIPTS ").map(|at| &l[at..])).unwrap_or_else(|| panic!("worker {me} reported no receipts:\n{stdout}"));
        let field = |name: &str| line.split_whitespace().find_map(|kv| kv.strip_prefix(&format!("{name}="))).unwrap_or_else(|| panic!("no {name} in {line}"));
        assert_eq!(field("steps"), STEPS.to_string(), "{plane} {arm:?}: worker {me}'s steps");
        let ledger = |name: &str| from_values(&field(name).split(',').map(|w| f64::from_bits(u64::from_str_radix(w, 16).unwrap())).collect::<Vec<_>>());
        let corrections = field("corrections")
            .split(';')
            .filter(|entry| !entry.is_empty())
            .map(|entry| {
                let v: Vec<i64> = entry.split(':').map(|x| x.parse().unwrap()).collect();
                ([v[0] as isize, v[1] as isize, v[2] as isize], v[3] as u64)
            })
            .collect();
        // the worker's tiles, then its state on the whole grid's cells: its own cells are set
        let bytes = std::fs::read(&*out).unwrap();
        let words: Vec<u64> = bytes.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
        let end = words.iter().position(|w| *w == u64::MAX).expect("the tile list ends");
        let partition = uneven();
        for flat in &words[..end] {
            let ext = partition.tile_extents(unflatten(*flat as usize, partition.counts()));
            for i in ext[0].0..ext[0].0 + ext[0].1 {
                for j in ext[1].0..ext[1].0 + ext[1].1 {
                    let g = 5 * (i * NJ + j);
                    state[g..g + 5].copy_from_slice(&words[end + 1 + g..end + 1 + g + 5]);
                }
            }
        }
        held.push(Receipts { accepted: ledger("accepted"), attempted: ledger("attempted"), corrections, state: Vec::new(), totals: None });
    }
    let _ = std::fs::remove_dir_all(&dir);
    held.iter_mut().for_each(|receipts| receipts.state = state.clone());
    held
}

/// two workers with the tile beside the cuts away from the coordinator, and three workers
fn placements() -> [Vec<u32>; 2] {
    let beside = tile_beside_the_cuts();
    let two: Vec<u32> = (0..4).map(|flat| u32::from(flat == beside || flat == (beside + 2) % 4)).collect();
    let three: Vec<u32> = (0..4).map(|flat| if flat == beside { 2 } else { (flat % 2) as u32 }).collect();
    assert!(two[beside] == 1 && three[beside] == 2 && two.contains(&0) && three.contains(&0) && three.contains(&1));
    [two, three]
}

/// every worker of every placement holds the references' accepted totals and correction counts,
/// the workers' state equals the tiles', and the walls passed every quantity
fn assert_workers_book_the_references(test: &str, plane: &str, arm: Arm, production: &Receipts, tiles: &Receipts) -> Vec<Receipts> {
    assert_eq!(bits(&tiles.accepted), bits(&production.accepted), "{plane} {arm:?}: the tiles of one process book other receipts than the single hierarchy");
    assert_eq!(tiles.state, production.state, "{plane} {arm:?}: the tiles' state differs from the single hierarchy's");
    let out = production.accepted.total_outflow();
    assert!(out.mass != 0.0 && out.angular_momentum != 0.0 && out.energy != 0.0, "{plane} {arm:?}: a quantity crossed no wall: {out:?}");
    assert_eq!(production.accepted.stages, 2 * STEPS);
    let mut last = Vec::new();
    for owner in placements() {
        let held = launch(test, plane, arm, &owner);
        for (me, worker) in held.iter().enumerate() {
            assert_eq!(
                bits(&worker.accepted),
                bits(&production.accepted),
                "{plane} {arm:?}, placement {owner:?}: worker {me} holds other accepted receipts than the single hierarchy\n worker {:?}\n single {:?}",
                worker.accepted,
                production.accepted
            );
            assert_eq!(bits(&worker.attempted), bits(&tiles.attempted), "{plane} {arm:?}, placement {owner:?}: worker {me}'s attempted receipts differ from the tiles'");
            assert_eq!(worker.corrections, production.corrections, "{plane} {arm:?}, placement {owner:?}: worker {me}'s per-cell correction counts");
            assert_eq!(worker.state, tiles.state, "{plane} {arm:?}, placement {owner:?}: the workers' state differs from the tiles'");
        }
        last = held;
    }
    last
}

#[test]
fn launched_workers_book_the_single_grids_receipts_on_the_spherical_plane() {
    if in_worker_role() {
        worker_main();
    }
    let test = "launched_workers_book_the_single_grids_receipts_on_the_spherical_plane";
    let clean = assert_workers_book_the_references(test, "sphere", Arm::Clean, &sphere::hierarchy(Arm::Clean), &sphere::tiled(Arm::Clean, no_totals));
    assert!(clean.iter().all(|w| w.accepted.corrected_cell_stages == 0 && w.attempted.stages == w.accepted.stages));
    let viscous = assert_workers_book_the_references(test, "sphere", Arm::Viscous, &sphere::hierarchy(Arm::Viscous), &sphere::tiled(Arm::Viscous, no_totals));
    for worker in &viscous {
        assert_eq!(worker.accepted.viscous_steps, STEPS, "the viscous operator's receipts per step");
        assert!(worker.accepted.viscous_torque_in != 0.0 && worker.accepted.viscous_work_in != 0.0 && worker.accepted.viscous_heating != 0.0, "{:?}", worker.accepted);
    }
}

#[test]
fn a_rejection_away_from_the_coordinator_leaves_every_workers_accepted_receipts() {
    if in_worker_role() {
        worker_main();
    }
    let test = "a_rejection_away_from_the_coordinator_leaves_every_workers_accepted_receipts";
    for plane in ["sphere", "cylinder"] {
        let (production, tiles) = match plane {
            "sphere" => (sphere::hierarchy(Arm::Rejected), sphere::tiled(Arm::Rejected, no_totals)),
            _ => (cylinder::hierarchy(Arm::Rejected), cylinder::tiled(Arm::Rejected, no_totals)),
        };
        let held = assert_workers_book_the_references(test, plane, Arm::Rejected, &production, &tiles);
        // the coordinator, worker 0, holds none of the rejected cell's tile and the same totals
        for (me, worker) in held.iter().enumerate() {
            assert!(worker.attempted.stages > worker.accepted.stages, "{plane}: worker {me} saw no rejected attempt: {} attempted and {} accepted stages", worker.attempted.stages, worker.accepted.stages);
            let (attempted, accepted) = (worker.attempted.total_outflow(), worker.accepted.total_outflow());
            assert_ne!(attempted.mass.to_bits(), accepted.mass.to_bits(), "{plane}: worker {me}'s rejected attempt booked no wall mass of its own");
        }
    }
}

#[test]
fn a_correction_on_one_worker_reaches_every_workers_counts() {
    if in_worker_role() {
        worker_main();
    }
    let test = "a_correction_on_one_worker_reaches_every_workers_counts";
    let production = sphere::hierarchy(Arm::Corrected);
    assert!(production.accepted.corrected_cell_stages > 0, "the correction never fired");
    assert!(production.corrections.iter().any(|(c, _)| c[..2] == BESIDE_THE_CUTS), "the raised cell is missing from the correction map {:?}", production.corrections);
    let clean = sphere::hierarchy(Arm::Clean);
    assert_ne!(production.state, clean.state, "the correction left the state unchanged; it never acted");
    assert_workers_book_the_references(test, "sphere", Arm::Corrected, &production, &sphere::tiled(Arm::Corrected, no_totals));
}

#[test]
fn launched_workers_book_the_single_grids_receipts_on_the_cylindrical_plane() {
    if in_worker_role() {
        worker_main();
    }
    let test = "launched_workers_book_the_single_grids_receipts_on_the_cylindrical_plane";
    let tiles = cylinder::tiled(Arm::Clean, cylinder_totals);
    let held = assert_workers_book_the_references(test, "cylinder", Arm::Clean, &cylinder::hierarchy(Arm::Clean), &tiles);
    // all four walls are open on this plane: each passes mass
    for wall in [[0, 0], [0, 1], [1, 0], [1, 1]] {
        assert!(held[0].accepted.outflow[wall[0]][wall[1]].mass != 0.0, "no mass crossed the wall {wall:?}");
    }
    // the closure, independent of the references: the change of each volume total plus its wall
    // outflow, at the roundoff of summing the totals
    let (start, end) = tiles.totals.expect("the tiles measured their totals");
    let out = held[0].accepted.total_outflow();
    let n = (NI * NJ) as f64 * STEPS as f64;
    for (k, (name, outflow)) in [("mass", out.mass), ("angular momentum", out.angular_momentum)].into_iter().enumerate() {
        let residual = end[k] - start[k] + outflow;
        let bound = 4.0 * n * U * start[k].abs();
        assert!(residual.abs() <= bound, "{name} residual {residual:e} beyond {bound:e}");
    }
}
