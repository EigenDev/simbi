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
// - the coordinator holds the reference's accepted and attempted totals (the 41 ledger values,
//   bit for bit) and per-cell correction counts, on two workers and on three, and the workers'
//   state equals the tiles'. under the reduction, the production merge, every worker leaves its
//   part with the coordinator on the stage's retry vote and the other workers hold no totals;
//   under the gathered reference (SYMBI_RECEIPT_MERGE=gather) every worker holds them. both
//   merges give the same ledgers
// - with a cell made unrecoverable on a worker other than the coordinator, which writes the
//   checkpoints, the attempted totals count the rejected stages, the accepted totals leave them
//   out, and they equal the references' under the same rejection
// - the rejection is read from the step transaction: one rejected attempt on every worker and a
//   halved second timestep. the attempted totals hold the wall parts of the tiles that finished
//   the rejected stage: none on one grid, the other tiles' on tiles and workers
// - with a cell raised troubled on one worker, the corrected cells reach the coordinator's
//   counts, and that worker alone sends cell words; a clean run sends none
// - with the azimuthal shear acting through continued radial walls, the coordinator holds the
//   reference's viscous torque, work, heating and changes
// - with a stage's minima held at the same value by three workers at cells of their own, the
//   totals name the cells one grid's reduction names, under both merges
// - on the cylindrical plane, independently of the references, mass and angular momentum close:
//   the change of each volume total over every worker's tiles plus its wall outflow
// - on 2, 4 and 9 workers of one tile each, the reduction's largest payload per worker stays
//   within the two-worker one, every worker receives one word per operation, the stage takes no
//   operation beyond its retry vote, and a worker whose tile touches no wall sends its head and
//   minima alone; the coordinator's decoded storage stays one stage's sums whatever the number
//   of parts; the gathered reference delivers 2148 words per worker to every worker. frames
//   of 64 bytes spread a part over several operations and leave the ledgers unchanged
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
    /// no march: every worker books one stage part whose minima equal the other workers' at
    /// other cells, the workers merge the parts, and the stage closes
    Tied,
}

impl Arm {
    fn parse(name: &str) -> Self {
        [Arm::Clean, Arm::Corrected, Arm::Rejected, Arm::Viscous, Arm::Tied].into_iter().find(|arm| format!("{arm:?}") == name).expect("an arm")
    }
}

fn point_mass() -> BodyCollection<f64, 2> {
    BodyCollection::new().add(Body::gravitational(0, Tensor::zeros(), Tensor::zeros(), 1.0, 0.0, 0.1).with_softening_kind(SofteningKind::Compact))
}

/// the cuts of the grid and the worker owning each tile, by flat index
#[derive(Clone, Debug)]
struct Layout {
    cuts: [Vec<usize>; 2],
    owner: Vec<u32>,
}

impl Layout {
    fn partition(&self) -> Partition<2> {
        Partition::explicit([NI, NJ], self.cuts.clone()).unwrap()
    }

    fn workers(&self) -> u32 {
        self.owner.iter().max().unwrap() + 1
    }

    /// one tile per worker over `cuts`
    fn one_each(cuts: [Vec<usize>; 2]) -> Self {
        let tiles = (cuts[0].len() + 1) * (cuts[1].len() + 1);
        Self { cuts, owner: (0..tiles as u32).collect() }
    }

    fn text(&self) -> String {
        let list = |v: &[usize]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",");
        format!("{}/{}/{}", list(&self.cuts[0]), list(&self.cuts[1]), self.owner.iter().map(|w| w.to_string()).collect::<Vec<_>>().join(","))
    }

    fn parse(text: &str) -> Self {
        let parts: Vec<Vec<usize>> = text.split('/').map(|part| part.split(',').filter(|x| !x.is_empty()).map(|x| x.parse().unwrap()).collect()).collect();
        Self { cuts: [parts[0].clone(), parts[1].clone()], owner: parts[2].iter().map(|w| *w as u32).collect() }
    }
}

fn uneven() -> Partition<2> {
    Partition::explicit([NI, NJ], [vec![10], vec![3]]).unwrap()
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
    /// a worker's receipt traffic: operations, those issued for the receipts alone, words sent,
    /// words received, the most payload words held at once, the largest payload, the cell words
    /// sent and the most decoded words held at once
    traffic: [u64; 8],
    /// a worker's time in collectives, in nanoseconds
    collectives: u64,
    /// the timestep of every accepted step, in order
    timesteps: Vec<f64>,
    /// the attempts the step transaction rejected, where the driver reports them
    rejections: Option<u64>,
}

fn ledger_hex(ledger: &ConservationLedger) -> String {
    bits(ledger).iter().map(|w| format!("{w:016x}")).collect::<Vec<_>>().join(",")
}

/// the cells at which the three participants of the tied stage hold the stage's lowest density
/// and its lowest specific internal energy: one grid's reduction names the cell lowest along the
/// last axis, then the one before it, which the last participant holds for the density and the
/// middle one for the energy
const TIED_DENSITY: [[isize; 3]; 3] = [[12, 1, 0], [3, 2, 0], [9, 1, 0]];
const TIED_ENERGY: [[isize; 3]; 3] = [[5, 4, 0], [2, 1, 0], [7, 1, 0]];

/// book participant `part`'s share of the tied stage on this thread's open scope
fn book_tied_part(part: usize) {
    use symbi_sim::conservation_ledger::{Extreme, StageWalls, book_stage_extremes, book_stage_walls};
    book_stage_walls(StageWalls::Sums(Vec::new()), 0.125);
    book_stage_extremes(Extreme { value: 0.5, cell: TIED_DENSITY[part] }, Extreme { value: 0.25, cell: TIED_ENERGY[part] });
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
                            Arm::Clean | Arm::Viscous | Arm::Tied => {}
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
                    let mut timesteps = Vec::new();
                    hier.evolve_with_callback(10.0, 1, |h| {
                        timesteps.push(h.levels[0].state.dt);
                        if h.levels[0].state.iteration >= STEPS { ControlFlow::Break(()) } else { ControlFlow::Continue(()) }
                    })
                    .expect("the single hierarchy");
                    assert!(hier.crash.is_none(), "{arm:?}: the single hierarchy stopped: {:?}", hier.crash);
                    let (attempted, accepted) = ledger_report();
                    let mut state = vec![0u64; 5 * NI * NJ];
                    state_into(&whole, &[0], &[&*hier.levels[0].state], &mut state);
                    Receipts { accepted, attempted, corrections: corrections_report(), state, totals: None, traffic: [0; 8], collectives: 0, timesteps, rejections: None }
                })
            }

            /// `STEPS` steps of the production tiled march of one process over the uneven cuts
            pub fn tiled(arm: Arm, totals: fn(&Store) -> [f64; 2]) -> Receipts {
                tiled_over(uneven(), arm, totals)
            }

            /// `STEPS` steps of the production tiled march of one process over `partition`
            pub fn tiled_over(partition: Partition<2>, arm: Arm, totals: fn(&Store) -> [f64; 2]) -> Receipts {
                on_a_run_thread(move || {
                    let n = partition.n_tiles();
                    let (mut sims, kernel_sets): (Vec<_>, Vec<_>) = (0..n).map(|flat| tile!(&partition, flat, arm)).unzip();
                    let schedule = Schedule::open(partition.counts(), sims[0].geom.ng);
                    let devices: Vec<i32> = (0..n as i32).collect();
                    let sum = |sims: &[Sim]| sims.iter().map(|s| totals(s)).fold([0.0; 2], |a, b| [a[0] + b[0], a[1] + b[1]]);
                    let start = sum(&sims);
                    let kernels: Vec<_> = kernel_sets.iter().collect();
                    let mut steps = 0;
                    let mut timesteps = Vec::new();
                    {
                        let mut stores: Vec<&mut Store> = sims.iter_mut().map(|s| &mut **s).collect();
                        evolve_scheduled(&mut stores, &kernels, &schedule, &devices, Timestepping::Rk2, 0.0, 10.0, 1, &LocalCopy, |iteration, _, stores| {
                            if iteration > steps {
                                timesteps.push(stores[0].dt);
                            }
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
                    Receipts { accepted, attempted, corrections: corrections_report(), state, totals: Some((start, sum(&sims))), traffic: [0; 8], collectives: 0, timesteps, rejections: None }
                })
            }

            /// one worker process of `layout`: the march over frames of at least `frame` bytes,
            /// then the totals this worker holds on stdout and its tiles' state in `out`
            pub fn worker(arm: Arm, layout: &Layout, frame: usize, me: WorkerId, out: PathBuf) -> Result<(), WorkerError> {
                let partition = layout.partition();
                let n = partition.n_tiles();
                let workers = layout.workers();
                let placement = Placement::new(workers, layout.owner.iter().map(|&w| WorkerId(w)).collect()).expect("placement");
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
                        field_element: symbi_fabric::Element::F64,
                    },
                    startup: DEADLINE,
                };
                let max_payload = exchange.lens().iter().max().copied().unwrap_or(0) * 8;
                let (link, session) = connect(&r, max_payload.max(frame))?;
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
                if arm == Arm::Tied {
                    // the workers' own merge of one synthetic stage, in place of the march
                    let scope = symbi_sim::conservation_ledger::open_scope();
                    book_tied_part(me.0 as usize);
                    if std::env::var("SYMBI_RECEIPT_MERGE").as_deref() == Ok("gather") {
                        symbi_sim::worker::combine_stage_receipts(&mut fabric, workers as usize, DEADLINE)?;
                    } else {
                        symbi_sim::worker::reduce_stage_receipts(&mut fabric, false, DEADLINE)?;
                    }
                    symbi_sim::conservation_ledger::close_stage();
                    symbi_sim::conservation_ledger::step_commit();
                    drop(scope);
                    fabric.finish(DEADLINE)?;
                    let mut bytes = Vec::new();
                    bytes.extend_from_slice(&u64::MAX.to_le_bytes());
                    std::fs::write(&out, bytes).unwrap();
                    println!("RECEIPTS steps={STEPS} rejections=0 accepted={} attempted={} corrections= traffic=0,0,0,0,0,0,0,0 collectives=0 dts=", ledger_hex(&ledger_report().1), ledger_hex(&ledger_report().0));
                    return Ok(());
                }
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
                let cells: Vec<String> = corrections_report().iter().map(|(c, count)| format!("{}:{}:{}:{count}", c[0], c[1], c[2])).collect();
                let t = report.receipts;
                println!(
                    "RECEIPTS steps={} rejections={} accepted={} attempted={} corrections={} traffic={},{},{},{},{},{},{},{} collectives={} dts={}",
                    report.steps,
                    report.rejections,
                    ledger_hex(&accepted),
                    ledger_hex(&attempted),
                    cells.join(";"),
                    t.rounds,
                    t.added_rounds,
                    t.words_sent,
                    t.words_received,
                    t.peak_payload_words,
                    t.largest_payload,
                    t.cell_words_sent,
                    t.peak_decoded_words,
                    report.timing.collectives.as_nanos(),
                    report.dt_sequence.iter().map(|dt| format!("{:016x}", dt.to_bits())).collect::<Vec<_>>().join(",")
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
    let layout = Layout::parse(&std::env::var("W_LAYOUT").unwrap());
    let frame: usize = std::env::var("W_FRAME").unwrap().parse().unwrap();
    let me = WorkerId(std::env::var("W_ME").unwrap().parse().unwrap());
    let out = PathBuf::from(std::env::var("W_OUT").unwrap());
    let run = match std::env::var("W_PLANE").unwrap().as_str() {
        "sphere" => sphere::worker(arm, &layout, frame, me, out),
        "cylinder" => cylinder::worker(arm, &layout, frame, me, out),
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

/// the merge of the workers' receipts, as `SYMBI_RECEIPT_MERGE` names it
#[derive(Clone, Copy, PartialEq, Debug)]
enum Merge {
    Reduce,
    Gather,
}

/// frames wide enough for any part of these runs, and frames of six deposited words
const WIDE: usize = 1 << 16;
const NARROW: usize = 64;

/// every worker of `layout` as a process of this test binary, under the watchdog: the totals each
/// holds, with the state of all of them on one grid
fn launch(test: &str, plane: &str, arm: Arm, layout: &Layout, merge: Merge, frame: usize) -> Vec<Receipts> {
    let workers = layout.workers();
    let dir = std::env::temp_dir().join(format!("symbi_receipts_{}_{test}_{plane}_{arm:?}_{workers}_{merge:?}_{frame}", std::process::id()));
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
                .env("W_LAYOUT", layout.text())
                .env("W_FRAME", frame.to_string())
                .env("SYMBI_RECEIPT_MERGE", if merge == Merge::Gather { "gather" } else { "reduce" })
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
    let partition = layout.partition();
    let mut state = vec![0u64; 5 * NI * NJ];
    let mut held = Vec::new();
    for (me, (child, out)) in children.iter_mut().enumerate() {
        let status = child.wait().unwrap();
        let (mut stdout, mut stderr) = (String::new(), String::new());
        child.stdout.take().unwrap().read_to_string(&mut stdout).unwrap();
        child.stderr.take().unwrap().read_to_string(&mut stderr).unwrap();
        assert_eq!(status.code(), Some(0), "{plane} {arm:?} {merge:?}: worker {me} failed:\n{stderr}");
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
        let counts: Vec<u64> = field("traffic").split(',').map(|x| x.parse().unwrap()).collect();
        // the worker's tiles, then its state on the whole grid's cells: its own cells are set
        let bytes = std::fs::read(&*out).unwrap();
        let words: Vec<u64> = bytes.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
        let end = words.iter().position(|w| *w == u64::MAX).expect("the tile list ends");
        for flat in &words[..end] {
            let ext = partition.tile_extents(unflatten(*flat as usize, partition.counts()));
            for i in ext[0].0..ext[0].0 + ext[0].1 {
                for j in ext[1].0..ext[1].0 + ext[1].1 {
                    let g = 5 * (i * NJ + j);
                    state[g..g + 5].copy_from_slice(&words[end + 1 + g..end + 1 + g + 5]);
                }
            }
        }
        held.push(Receipts {
            accepted: ledger("accepted"),
            attempted: ledger("attempted"),
            corrections,
            state: Vec::new(),
            totals: None,
            traffic: counts.try_into().expect("eight counts"),
            collectives: field("collectives").parse().unwrap(),
            timesteps: field("dts").split(',').filter(|w| !w.is_empty()).map(|w| f64::from_bits(u64::from_str_radix(w, 16).unwrap())).collect(),
            rejections: Some(field("rejections").parse().unwrap()),
        });
    }
    let _ = std::fs::remove_dir_all(&dir);
    held.iter_mut().for_each(|receipts| receipts.state = state.clone());
    held
}

/// the uneven 2 x 2 tiles on two workers with the tile beside the cuts away from the
/// coordinator, and on three workers
fn placements() -> [Layout; 2] {
    let beside = tile_beside_the_cuts();
    let two: Vec<u32> = (0..4).map(|flat| u32::from(flat == beside || flat == (beside + 2) % 4)).collect();
    let three: Vec<u32> = (0..4).map(|flat| if flat == beside { 2 } else { (flat % 2) as u32 }).collect();
    assert!(two[beside] == 1 && three[beside] == 2 && two.contains(&0) && three.contains(&0) && three.contains(&1));
    [two, three].map(|owner| Layout { cuts: [vec![10], vec![3]], owner })
}

/// the coordinator of every placement holds the references' accepted and attempted totals and
/// correction counts under both merges, every worker holds them under the gathered reference,
/// the other workers hold none under the reduction, the workers' state equals the tiles', and
/// the walls passed every quantity. the reduction's outcomes on the last placement
fn assert_workers_book_the_references(test: &str, plane: &str, arm: Arm, production: &Receipts, tiles: &Receipts) -> Vec<Receipts> {
    assert_eq!(bits(&tiles.accepted), bits(&production.accepted), "{plane} {arm:?}: the tiles of one process book other receipts than the single hierarchy");
    assert_eq!(tiles.state, production.state, "{plane} {arm:?}: the tiles' state differs from the single hierarchy's");
    let out = production.accepted.total_outflow();
    assert!(out.mass != 0.0 && out.angular_momentum != 0.0 && out.energy != 0.0, "{plane} {arm:?}: a quantity crossed no wall: {out:?}");
    assert_eq!(production.accepted.stages, 2 * STEPS);
    let mut last = Vec::new();
    for layout in placements() {
        for (merge, frame) in [(Merge::Gather, WIDE), (Merge::Reduce, WIDE), (Merge::Reduce, NARROW)] {
            let held = launch(test, plane, arm, &layout, merge, frame);
            let label = format!("{plane} {arm:?}, placement {:?}, {merge:?}, frames of {frame} bytes", layout.owner);
            for (me, worker) in held.iter().enumerate() {
                assert_eq!(worker.state, tiles.state, "{label}: the workers' state differs from the tiles'");
                if merge == Merge::Reduce && me > 0 {
                    assert!(worker.accepted.stages == 0 && worker.attempted.stages == 0 && worker.corrections.is_empty(), "{label}: worker {me} holds totals the coordinator books: {:?}", worker.accepted);
                    assert_eq!(bits(&worker.accepted), bits(&ConservationLedger::default()));
                    continue;
                }
                assert_eq!(
                    bits(&worker.accepted),
                    bits(&production.accepted),
                    "{label}: worker {me} holds other accepted receipts than the single hierarchy\n worker {:?}\n single {:?}",
                    worker.accepted,
                    production.accepted
                );
                assert_eq!(bits(&worker.attempted), bits(&tiles.attempted), "{label}: worker {me}'s attempted receipts differ from the tiles'");
                assert_eq!(worker.corrections, production.corrections, "{label}: worker {me}'s per-cell correction counts");
            }
            if merge == Merge::Reduce {
                // narrow frames spread a part over several operations; wide ones add none to the vote
                let added: u64 = held.iter().map(|w| w.traffic[1]).max().unwrap();
                let viscous_rounds = if arm == Arm::Viscous { 2 * STEPS } else { 0 };
                if frame == WIDE {
                    assert_eq!(added, viscous_rounds, "{label}: operations issued for the receipts alone");
                    last = held;
                } else {
                    assert!(added > viscous_rounds + 2 * STEPS, "{label}: {added} added operations; the frames never split a part");
                }
            }
        }
    }
    last
}

#[test]
fn launched_workers_book_the_single_grids_receipts_on_the_spherical_plane() {
    if in_worker_role() {
        worker_main();
    }
    let test = "launched_workers_book_the_single_grids_receipts_on_the_spherical_plane";
    let production = sphere::hierarchy(Arm::Clean);
    let clean = assert_workers_book_the_references(test, "sphere", Arm::Clean, &production, &sphere::tiled(Arm::Clean, no_totals));
    assert!(clean[0].accepted.corrected_cell_stages == 0 && clean[0].attempted.stages == clean[0].accepted.stages);
    assert!(clean.iter().all(|w| w.traffic[6] == 0), "a run without corrections sent cell words: {:?}", clean.iter().map(|w| w.traffic).collect::<Vec<_>>());
    let viscous = assert_workers_book_the_references(test, "sphere", Arm::Viscous, &sphere::hierarchy(Arm::Viscous), &sphere::tiled(Arm::Viscous, no_totals));
    assert_eq!(viscous[0].accepted.viscous_steps, STEPS, "the viscous operator's receipts per step");
    assert!(viscous[0].accepted.viscous_torque_in != 0.0 && viscous[0].accepted.viscous_work_in != 0.0 && viscous[0].accepted.viscous_heating != 0.0, "{:?}", viscous[0].accepted);
}

// three workers each hold the stage's lowest density and lowest specific internal energy at a
// cell of their own, bit for bit the same values: whichever way the parts travel, the totals
// name the cells one participant holding all three parts names
#[test]
fn minima_shared_across_workers_name_the_cells_one_grid_names() {
    if in_worker_role() {
        worker_main();
    }
    let test = "minima_shared_across_workers_name_the_cells_one_grid_names";
    let together = on_a_run_thread(|| {
        let _scope = symbi_sim::conservation_ledger::open_scope();
        [1, 2, 0].into_iter().for_each(book_tied_part);
        symbi_sim::conservation_ledger::close_stage();
        symbi_sim::conservation_ledger::step_commit();
        ledger_report().1
    });
    assert_eq!((together.lowest_density.cell, together.lowest_specific_internal.cell), (TIED_DENSITY[2], TIED_ENERGY[1]));
    assert_eq!((together.lowest_density.value, together.lowest_specific_internal.value, together.stages), (0.5, 0.25, 1));
    let layout = Layout::one_each([vec![5, 11], vec![]]);
    for (merge, frame) in [(Merge::Gather, WIDE), (Merge::Reduce, WIDE), (Merge::Reduce, NARROW)] {
        let held = launch(test, "sphere", Arm::Tied, &layout, merge, frame);
        assert_eq!(bits(&held[0].accepted), bits(&together), "{merge:?}, frames of {frame} bytes: the coordinator names {:?} and {:?}", held[0].accepted.lowest_density, held[0].accepted.lowest_specific_internal);
        if merge == Merge::Gather {
            assert!(held.iter().all(|worker| bits(&worker.accepted) == bits(&together)), "a worker of the gathered reference names another cell");
        }
    }
}

#[test]
fn a_rejection_away_from_the_coordinator_leaves_the_accepted_receipts() {
    if in_worker_role() {
        worker_main();
    }
    let test = "a_rejection_away_from_the_coordinator_leaves_the_accepted_receipts";
    for plane in ["sphere", "cylinder"] {
        let (production, tiles) = match plane {
            "sphere" => (sphere::hierarchy(Arm::Rejected), sphere::tiled(Arm::Rejected, no_totals)),
            _ => (cylinder::hierarchy(Arm::Rejected), cylinder::tiled(Arm::Rejected, no_totals)),
        };
        // the coordinator, worker 0, holds none of the rejected cell's tile. the step transaction
        // rejected one attempt on every worker, and the retried second step took half the clean
        // run's timestep
        let held = assert_workers_book_the_references(test, plane, Arm::Rejected, &production, &tiles);
        let clean = match plane {
            "sphere" => sphere::hierarchy(Arm::Clean),
            _ => cylinder::hierarchy(Arm::Clean),
        };
        assert!(held.iter().all(|worker| worker.rejections == Some(1)), "{plane}: the workers report the rejections {:?}", held.iter().map(|w| w.rejections).collect::<Vec<_>>());
        for run in [&production, &tiles, &held[0]] {
            assert_eq!(run.timesteps[0].to_bits(), clean.timesteps[0].to_bits(), "{plane}: the first step");
            assert_eq!(run.timesteps[1].to_bits(), (0.5 * clean.timesteps[1]).to_bits(), "{plane}: the second step took {:e} against the clean run's {:e}", run.timesteps[1], clean.timesteps[1]);
        }
    }
}

/// the outward wall mass the rejected attempts booked, by wall: the attempted totals less the
/// accepted ones
fn rejected_wall_mass(run: &Receipts) -> [[f64; 2]; 2] {
    std::array::from_fn(|axis| std::array::from_fn(|side| run.attempted.outflow[axis][side].mass - run.accepted.outflow[axis][side].mass))
}

// one physical rejection, the cell `BESIDE_THE_CUTS` made unrecoverable in the first attempt of
// the second step, on one grid, on tiles and on launched workers. the step transaction rejects
// exactly one attempt in each, and the accepted totals agree bit for bit. the attempted totals
// hold what the tiles that finished the rejected stage booked: a tile that asks for the retry
// stops ahead of its wall transport, so one grid books nothing of the stage and counts no stage
// for it, and tiles book the walls of the tiles away from the cell and count one stage. the
// rejecting tile's minima, booked ahead of its recovery, enter the attempted totals everywhere.
// the attempted stage count therefore says how many stages booked some wall part, and the count
// of retries is the transaction's
#[test]
fn a_rejected_stage_books_the_walls_of_the_tiles_that_finished_it() {
    if in_worker_role() {
        worker_main();
    }
    let test = "a_rejected_stage_books_the_walls_of_the_tiles_that_finished_it";
    let one = sphere::hierarchy(Arm::Rejected);
    let clean = sphere::hierarchy(Arm::Clean);
    let retried = |run: &Receipts| run.timesteps[1].to_bits() == (0.5 * clean.timesteps[1]).to_bits() && run.timesteps[0].to_bits() == clean.timesteps[0].to_bits();
    assert!(retried(&one), "one grid took the timesteps {:?} against the clean run's {:?}; no attempt was rejected", one.timesteps, clean.timesteps);
    // the attempted and the accepted wall totals of the same stages agree to the roundoff of
    // their different orders of accumulation, stage by stage against step by step
    let within_roundoff = |run: &Receipts, axis: usize, side: usize| {
        let (attempted, accepted) = (run.attempted.outflow[axis][side].mass, run.accepted.outflow[axis][side].mass);
        (attempted - accepted).abs() <= 8.0 * STEPS as f64 * U * accepted.abs()
    };
    // one grid: the rejecting grid is the whole stage. it stops ahead of its wall transport, so
    // the attempted totals count no stage for it and hold the accepted wall transport; its
    // minima, booked ahead of the recovery, record the unrecoverable state
    assert_eq!(one.attempted.stages, 2 * STEPS, "one grid counted the stage it rejected");
    assert!(within_roundoff(&one, 0, 0) && within_roundoff(&one, 0, 1), "one grid booked wall transport of the stage it rejected: {:?}", rejected_wall_mass(&one));
    assert!(one.accepted.lowest_specific_internal.value > 0.0);
    assert!(one.attempted.lowest_specific_internal.value < 0.0 && one.attempted.lowest_specific_internal.cell[..2] == BESIDE_THE_CUTS, "the attempted minima {:?}", one.attempted.lowest_specific_internal);

    // the uneven 2 x 2 tiles: the cell's tile owns the low radial wall above the polar cut. the
    // three tiles that finished book the high radial wall whole and the low one below the cut
    let tiles = sphere::tiled(Arm::Rejected, no_totals);
    assert!(retried(&tiles));
    assert_eq!(bits(&tiles.accepted), bits(&one.accepted), "the tiles' accepted receipts under the rejection");
    assert_eq!(tiles.attempted.stages, 2 * STEPS + 1, "the rejected stage counts once: {} attempted stages", tiles.attempted.stages);
    let on_tiles = rejected_wall_mass(&tiles);
    assert!(!within_roundoff(&tiles, 0, 0) && !within_roundoff(&tiles, 0, 1), "the tiles that finished booked no radial wall mass in the rejected stage: {on_tiles:?}");
    assert_eq!(tiles.attempted.lowest_specific_internal, one.attempted.lowest_specific_internal, "the rejecting tile's minima");

    // two tiles cut radially, the cell's tile owning the whole low radial wall: the rejected
    // stage books the high radial wall and nothing of the low one, and still counts one stage
    let radial = Partition::explicit([NI, NJ], [vec![10], Vec::new()]).unwrap();
    let split = sphere::tiled_over(radial, Arm::Rejected, no_totals);
    assert!(retried(&split));
    assert_eq!(bits(&split.accepted), bits(&one.accepted), "the radial tiles' accepted receipts under the rejection");
    assert_eq!(split.attempted.stages, 2 * STEPS + 1);
    let on_split = rejected_wall_mass(&split);
    assert!(within_roundoff(&split, 0, 0), "the rejecting tile booked its wall: {on_split:?}");
    assert_eq!(split.attempted.outflow[0][1].mass.to_bits(), tiles.attempted.outflow[0][1].mass.to_bits(), "the high radial wall of the rejected stage, booked whole in both layouts");
    assert_ne!(split.attempted.outflow[0][0].mass.to_bits(), tiles.attempted.outflow[0][0].mass.to_bits(), "the low radial wall, booked in part by the 2 x 2 tiles alone");

    // launched workers, the cell's tile away from the coordinator: one rejection on every worker,
    // the tiles' accepted and attempted totals on the coordinator under both merges
    for layout in placements() {
        for merge in [Merge::Reduce, Merge::Gather] {
            let held = launch(test, "sphere", Arm::Rejected, &layout, merge, WIDE);
            assert!(held.iter().all(|worker| worker.rejections == Some(1)), "{merge:?}: the workers report the rejections {:?}", held.iter().map(|w| w.rejections).collect::<Vec<_>>());
            assert!(retried(&held[0]));
            assert_eq!(bits(&held[0].accepted), bits(&one.accepted), "{merge:?}, placement {:?}: the coordinator's accepted receipts", layout.owner);
            assert_eq!(bits(&held[0].attempted), bits(&tiles.attempted), "{merge:?}, placement {:?}: the coordinator's attempted receipts", layout.owner);
        }
    }
    eprintln!(
        "REJECTED STAGE sphere: retry votes one grid 1 (timestep halved), tiles 1, workers 1; attempted stages one grid {}, 2 x 2 tiles {}, radial tiles {} of {} accepted; rejected-stage wall mass (r low, r high): one grid [0, 0], 2 x 2 tiles [{:e}, {:e}], radial tiles [{:e}, {:e}]",
        one.attempted.stages,
        tiles.attempted.stages,
        split.attempted.stages,
        one.accepted.stages,
        on_tiles[0][0],
        on_tiles[0][1],
        on_split[0][0],
        on_split[0][1],
    );
}

#[test]
fn a_correction_on_one_worker_reaches_the_coordinators_counts() {
    if in_worker_role() {
        worker_main();
    }
    let test = "a_correction_on_one_worker_reaches_the_coordinators_counts";
    let production = sphere::hierarchy(Arm::Corrected);
    assert!(production.accepted.corrected_cell_stages > 0, "the correction never fired");
    assert!(production.corrections.iter().any(|(c, _)| c[..2] == BESIDE_THE_CUTS), "the raised cell is missing from the correction map {:?}", production.corrections);
    let clean = sphere::hierarchy(Arm::Clean);
    assert_ne!(production.state, clean.state, "the correction left the state unchanged; it never acted");
    let held = assert_workers_book_the_references(test, "sphere", Arm::Corrected, &production, &sphere::tiled(Arm::Corrected, no_totals));
    // the corrected cells travel from the workers whose tiles corrected them, three words each
    // per stage, and from no other: the last placement holds the raised cell's tile on worker 2
    let cells: Vec<u64> = held.iter().map(|w| w.traffic[6]).collect();
    assert!(cells[2] > 0 && cells[2] % 3 == 0, "the worker holding the raised cell sent {cells:?} cell words");
    assert_eq!(cells.iter().sum::<u64>(), 3 * production.accepted.corrected_cell_stages, "every corrected cell of every stage travels once: {cells:?}");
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

// the reduction's payload per worker follows the walls of the worker's own tile, whatever the
// number of workers; the gathered reference's grows with it
#[test]
fn the_reductions_payload_per_worker_holds_as_the_workers_grow() {
    if in_worker_role() {
        worker_main();
    }
    let test = "the_reductions_payload_per_worker_holds_as_the_workers_grow";
    let production = cylinder::hierarchy(Arm::Clean);
    let stages = 2 * STEPS;
    let mut largest = Vec::new();
    for cuts in [[vec![8], vec![]], [vec![10], vec![3]], [vec![5, 11], vec![3, 6]]] {
        let layout = Layout::one_each(cuts);
        let workers = layout.workers() as u64;
        let reduced = launch(test, "cylinder", Arm::Clean, &layout, Merge::Reduce, WIDE);
        let gathered = launch(test, "cylinder", Arm::Clean, &layout, Merge::Gather, WIDE);
        assert_eq!(bits(&reduced[0].accepted), bits(&production.accepted), "{workers} workers: the coordinator's receipts under the reduction");
        assert_eq!(bits(&gathered[0].accepted), bits(&production.accepted), "{workers} workers: the coordinator's receipts under the gathered reference");
        assert_eq!(bits(&reduced[0].attempted), bits(&gathered[0].attempted));
        assert_eq!(reduced[0].state, production.state, "{workers} workers: the state");
        for (me, worker) in reduced.iter().enumerate() {
            let [rounds, added, sent, received, peak, payload, cells, decoded] = worker.traffic;
            assert_eq!((rounds, added, cells), (stages, 0, 0), "{workers} workers: worker {me} took operations beyond the retry votes or sent cells");
            assert!(sent <= stages * payload && peak <= reduced.iter().map(|w| w.traffic[5]).sum::<u64>());
            if me > 0 {
                assert_eq!(received, stages, "{workers} workers: worker {me} received more than the vote's word per stage");
                assert_eq!(peak, payload - 1, "{workers} workers: worker {me} held more than its own part");
                assert_eq!(decoded, 0, "{workers} workers: worker {me} decoded parts it leaves with the coordinator");
            } else {
                // the coordinator's merge holds the stage's head and minima, five full sums for
                // each of the four walls and the one sum being read, whatever the number of parts
                assert!(decoded > 0 && decoded <= 12 + (4 * 5 + 1) * 71, "{workers} workers: the coordinator held {decoded} decoded words");
            }
        }
        // the coordinator holds every compact part of a stage at once, and no more
        assert!(reduced[0].traffic[4] <= reduced.iter().map(|w| w.traffic[5]).sum::<u64>());
        for (me, worker) in gathered.iter().enumerate() {
            let [_, _, _, received, peak, _, _, decoded] = worker.traffic;
            assert_eq!(received, stages * workers * 2148, "{workers} workers: worker {me} under the gathered reference");
            assert_eq!(peak, (workers + 1) * 2148, "{workers} workers: worker {me} holds every part and its own");
            assert!(decoded <= 12 + (4 * 5 + 1) * 71);
        }
        if workers == 9 {
            // the middle tile touches no wall: its part is the head and the minima, behind the vote
            assert_eq!(reduced[4].traffic[5], 14, "the worker without a wall sent {} words in a stage", reduced[4].traffic[5]);
            assert!(reduced.iter().enumerate().all(|(me, w)| me == 4 || w.traffic[5] > 14), "a worker with a wall sent a part without sums");
        }
        let per_step = |held: &[Receipts]| held.iter().map(|w| w.collectives).max().unwrap() as f64 / 1e6 / STEPS as f64;
        eprintln!(
            "RECEIPT TRAFFIC cylinder clean, {workers} workers: reduction largest payload {} words, coordinator peak payload {} words and decoded {} words, words sent per worker per stage {:?}, collectives {:.3} ms per step; gathered received {} words per worker per stage, collectives {:.3} ms per step",
            reduced.iter().map(|w| w.traffic[5]).max().unwrap(),
            reduced[0].traffic[4],
            reduced[0].traffic[7],
            reduced.iter().map(|w| w.traffic[2] / stages).collect::<Vec<_>>(),
            per_step(&reduced),
            workers * 2148,
            per_step(&gathered),
        );
        largest.push(reduced.iter().map(|w| w.traffic[5]).max().unwrap());
    }
    assert!(largest[1] <= largest[0] && largest[2] <= largest[0], "the largest payload per worker grew with the workers: {largest:?} words on 2, 4 and 9");
}
