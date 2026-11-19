// =============================================================================
// conservation_ledger_tiles.rs
//
// the conservation receipts of flat tiles against one grid's, on the spherical (r, theta) plane
// with the azimuthal velocity, a point mass, open radial walls and a radial inflow, so mass,
// angular momentum and energy cross the walls and every interior radial face. the grid is cut
// unevenly into 2 x 2 tiles through the production tiled march; the references are one tile
// through the same march and the production single-hierarchy driver.
// - every accepted total (the 41 ledger values, bit for bit) and the per-cell correction counts
//   equal the references': a cut between tiles books nothing although the mass flux through it
//   is as large as through the wall, and the state equals one tile's
// - with a cell beside both cuts raised troubled, the correction fires and the receipts book
//   the corrected fluxes: the totals differ from the clean run's and equal the references'
// - with one attempt of a step made unrecoverable, the retried step takes half the clean run's
//   timestep; the attempted radial wall mass holds what the tiles that finished the rejected
//   stage booked, far beyond the roundoff that separates it from the accepted mass in a clean
//   run; the attempted totals count that stage once; and the accepted totals equal the
//   references' under the same rejection
// - with the azimuthal shear acting through continued radial walls, the viscous torque, work,
//   heating and changes equal the references', booked once per step
// - independently of the references, mass, angular momentum and E + rho Phi close: the change
//   of each volume total over the tiles plus its wall outflow, less the viscous torque or work
//   that entered, at the roundoff of summing the totals
//
// run: cargo test -p symbi --test conservation_ledger_tiles
// =============================================================================
use std::f64::consts::PI;
use std::ops::ControlFlow;

use symbi::prelude::SimSubstrate;
use symbi::sim::decomp::{LocalCopy, Partition, Schedule, evolve_scheduled, unflatten};
use symbi::sim::refinement::Hierarchy;
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_geometry::Spherical;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::newtonian::Newtonian;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::state::Prim;
use symbi_hydro::viscous::{AzimuthalShear, DynamicViscosityLaw, ViscousFace};
use symbi_ib::{Body, BodyCollection, SofteningKind};
use symbi_sim::conservation_ledger::{ConservationLedger, corrections_report, ledger_report, to_values};
use symbi_sim::substrate_seam::WithViscosity;
use symbi_xpu::{CpuSpace, HostMemory};

type Sim = SimStateGeneric<Newtonian, 2, 3, Spherical, IdealGas<f64>, CpuSpace, HostMemory>;
type Store = FieldStore<2, 3, HostMemory, f64>;

const NI: usize = 16;
const NJ: usize = 8;
const CUTS: [usize; 2] = [10, 3];
const STEPS: u64 = 4;
const U: f64 = 1.1102230246251565e-16;
/// the last cell below the radial cut in the first row above the polar cut, by whole-grid index
const BESIDE_THE_CUTS: [isize; 2] = [9, 3];

#[derive(Clone, Copy, PartialEq, Debug)]
enum Arm {
    Clean,
    /// `BESIDE_THE_CUTS` raised troubled at root step 2's first stage
    Corrected,
    /// `BESIDE_THE_CUTS` made unrecoverable in the first attempt of root step 2
    Rejected,
    /// the azimuthal shear through continued radial walls
    Viscous,
}

fn point_mass() -> BodyCollection<f64, 2> {
    BodyCollection::new().add(Body::gravitational(0, Tensor::zeros(), Tensor::zeros(), 1.0, 0.0, 0.1).with_softening_kind(SofteningKind::Compact))
}

/// the tile at flat index `flat` of `partition`: open radial walls, the polar axis at both ends of
/// theta, cut faces filled by the exchange, and the arm's hook armed on the tile owning its cell
macro_rules! tile {
    ($partition:expr, $flat:expr, $arm:expr) => {{
        let counts = $partition.counts();
        let tc = unflatten($flat, counts);
        let ext = $partition.tile_extents(tc);
        let outer = [BoundaryType::Outflow, BoundaryType::Axis];
        let bnd = Boundaries(std::array::from_fn(|a| {
            let face = |on_edge: bool| if on_edge { outer[a] } else { BoundaryType::CoarseFine };
            [face(tc[a] == 0), face(tc[a] + 1 == counts[a])]
        }));
        let mut sim = Sim::build(Newtonian, IdealGas { gamma: 5.0 / 3.0 }, Spherical)
            .cells([ext[0].1, ext[1].1])
            .origin([1.0, 0.0])
            .spacing([1.0 / NI as f64, PI / NJ as f64])
            .index_offset([ext[0].0 as isize, ext[1].0 as isize])
            .boundaries(bnd)
            .cfl(0.2)
            .timestepping(Timestepping::Rk2)
            .allocate()
            .expect("the plane")
            .set_initial(|x: [f64; 2]| Prim::adiabatic(Density(1.0 + 0.2 * x[1].sin()), Tensor::new([-0.05, 0.02, 0.4 / x[0]]), Pressure(0.5)))
            .build();
        // the whole grid's interior in the frame of a tile's own index plus its offset, as the
        // frontend records it on every tile: a tile face at its end is a domain wall, any other a cut
        let low = [sim.geom.interior.spaces[0].lo, sim.geom.interior.spaces[1].lo];
        sim.geom.whole_span = Some([(low[0], low[0] + NI as isize), (low[1], low[1] + NJ as isize)]);
        // the hook's cell by this tile's own index, armed where the tile owns it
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

/// (mass, angular momentum, E + rho Phi) over a store's interior, at the volume-weighted centroids
fn totals(store: &Store) -> [f64; 3] {
    let g = &store.geom;
    let c = &store.fields.cons;
    let face = |ax: usize, i: isize| g.x_lo[ax] + (i - g.interior.spaces[ax].lo + g.index_offset[ax]) as f64 * g.dx[ax];
    let mut out = [0.0; 3];
    for x in g.interior.iter() {
        let (a0, b0, a1, b1) = (face(0, x[0]), face(0, x[0] + 1), face(1, x[1]), face(1, x[1] + 1));
        let r_c = (b0.powi(4) - a0.powi(4)) / 4.0 / ((b0.powi(3) - a0.powi(3)) / 3.0);
        let t_c = ((b1.sin() - b1 * b1.cos()) - (a1.sin() - a1 * a1.cos())) / (a1.cos() - b1.cos());
        let volume = 2.0 * PI * (b0.powi(3) - a0.powi(3)) / 3.0 * (a1.cos() - b1.cos());
        let rho = *c.den.view().at(x);
        out[0] += rho * volume;
        out[1] += *c.mom[2].view().at(x) * r_c * t_c.sin() * volume;
        out[2] += (*c.nrg_field().expect("nrg").view().at(x) - rho / r_c) * volume;
    }
    out
}

/// what a run left: its receipts, its state on the whole grid, and its volume totals
struct Outcome {
    accepted: ConservationLedger,
    attempted: ConservationLedger,
    corrections: Vec<([isize; 3], u64)>,
    state: Vec<u64>,
    start: [f64; 3],
    end: [f64; 3],
    /// the summed magnitude of the mass flux through the first tile's high radial face and through
    /// its low one, the domain wall
    radial_flux: [f64; 2],
    /// the timestep of every accepted step, in order
    timesteps: Vec<f64>,
}

impl Outcome {
    fn ledger_bits(&self) -> Vec<u64> {
        to_values(&self.accepted).iter().map(|v| v.to_bits()).collect()
    }
}

fn sum3(parts: impl Iterator<Item = [f64; 3]>) -> [f64; 3] {
    parts.fold([0.0; 3], |sum, part| [sum[0] + part[0], sum[1] + part[1], sum[2] + part[2]])
}

/// run `work` on a thread of its own, as the frontend runs each simulation: the receipts are the
/// thread's, so a run starts from an empty book and an empty correction map
fn on_a_run_thread<T: Send + 'static>(work: impl FnOnce() -> T + Send + 'static) -> T {
    std::thread::Builder::new().stack_size(256 << 20).spawn(work).expect("a run thread").join().expect("the run")
}

/// `STEPS` steps of the production tiled march over `partition`
fn tiled(partition: &Partition<2>, arm: Arm) -> Outcome {
    let partition = partition.clone();
    on_a_run_thread(move || tiled_here(&partition, arm))
}

fn tiled_here(partition: &Partition<2>, arm: Arm) -> Outcome {
    let n = partition.n_tiles();
    let (mut sims, kernel_sets): (Vec<_>, Vec<_>) = (0..n).map(|flat| tile!(partition, flat, arm)).unzip();
    let schedule = Schedule::open(partition.counts(), sims[0].geom.ng);
    let devices: Vec<i32> = (0..n as i32).collect();
    let start = sum3(sims.iter().map(|s| totals(s)));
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
    let counts = partition.counts();
    let mut state = vec![0u64; 5 * NI * NJ];
    for (flat, sim) in sims.iter().enumerate() {
        let ext = partition.tile_extents(unflatten(flat, counts));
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
    let first = &sims[0];
    let mass_flux = first.fields.flux[0].den.view();
    let radial_flux = [first.geom.interior.spaces[0].hi, first.geom.interior.spaces[0].lo]
        .map(|i| (first.geom.interior.spaces[1].lo..first.geom.interior.spaces[1].hi).map(|j| mass_flux.at([i, j]).abs()).sum::<f64>());
    Outcome { accepted, attempted, corrections: corrections_report(), state, start, end: sum3(sims.iter().map(|s| totals(s))), radial_flux, timesteps }
}

/// `STEPS` steps of the production single-hierarchy driver: its accepted receipts and corrections
fn hierarchy(arm: Arm) -> (ConservationLedger, Vec<([isize; 3], u64)>) {
    on_a_run_thread(move || hierarchy_here(arm))
}

fn hierarchy_here(arm: Arm) -> (ConservationLedger, Vec<([isize; 3], u64)>) {
    let whole = Partition::explicit([NI, NJ], [Vec::new(), Vec::new()]).unwrap();
    let (mut sim, kernels) = tile!(&whole, 0, arm);
    sim.immersed = None;
    let mut hier = Hierarchy::single(sim, kernels).with_bodies(point_mass());
    hier.prime();
    hier.evolve_with_callback(10.0, 1, |h| if h.levels[0].state.iteration >= STEPS { ControlFlow::Break(()) } else { ControlFlow::Continue(()) }).expect("the single hierarchy");
    assert!(hier.crash.is_none(), "{arm:?}: the single hierarchy stopped: {:?}", hier.crash);
    (ledger_report().1, corrections_report())
}

fn uneven() -> Partition<2> {
    Partition::explicit([NI, NJ], [vec![CUTS[0]], vec![CUTS[1]]]).unwrap()
}

fn one() -> Partition<2> {
    Partition::explicit([NI, NJ], [Vec::new(), Vec::new()]).unwrap()
}

/// the tiles' receipts equal one tile's and the single hierarchy's, their state equals one
/// tile's, wall transport is nonzero, and the totals close against the receipts
fn assert_partition_independent(arm: Arm) -> Outcome {
    let tiles = tiled(&uneven(), arm);
    let single = tiled(&one(), arm);
    let (production, production_corrections) = hierarchy(arm);
    let bits = |l: &ConservationLedger| to_values(l).iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&single.accepted), bits(&production), "{arm:?}: one tile through the tiled march books other receipts than the single hierarchy");
    assert_eq!(tiles.ledger_bits(), bits(&production), "{arm:?}: the uneven tiles book other receipts than the single hierarchy\n tiles {:?}\n one {:?}", tiles.accepted, production);
    assert_eq!(tiles.corrections, production_corrections, "{arm:?}: the per-cell correction counts");
    assert_eq!(tiles.state, single.state, "{arm:?}: the tiles' state differs from one tile's");
    let out = tiles.accepted.total_outflow();
    assert!(out.mass != 0.0 && out.angular_momentum != 0.0 && out.energy != 0.0, "{arm:?}: a quantity crossed no wall: {out:?}");
    assert!(tiles.accepted.stages == 2 * STEPS, "{arm:?}: {} accepted stages over {STEPS} RK2 steps", tiles.accepted.stages);
    // the first tile's high radial face is a cut: as much mass crosses it as crosses the wall
    assert!(tiles.radial_flux[0] > 0.5 * tiles.radial_flux[1] && tiles.radial_flux[1] > 0.0, "the mass flux through the cut {:e} is small beside the wall's {:e}; the cut's absence from the receipts is untested", tiles.radial_flux[0], tiles.radial_flux[1]);
    // the closure, independent of the references: change + outflow - what the viscous operator
    // passed in, at the roundoff of summing the totals
    let entered = [0.0, tiles.accepted.viscous_torque_in, tiles.accepted.viscous_work_in];
    let n = (NI * NJ) as f64 * STEPS as f64;
    for (k, (name, outflow)) in [("mass", out.mass), ("angular momentum", out.angular_momentum), ("E + rho Phi", out.energy)].into_iter().enumerate() {
        let residual = tiles.end[k] - tiles.start[k] + outflow - entered[k];
        let bound = 4.0 * n * U * tiles.start[k].abs();
        assert!(residual.abs() <= bound, "{arm:?}: {name} residual {residual:e} beyond {bound:e}");
    }
    tiles
}

#[test]
fn uneven_tiles_book_the_single_grids_wall_receipts() {
    let tiles = assert_partition_independent(Arm::Clean);
    assert_eq!(tiles.accepted.corrected_cell_stages, 0, "the clean run corrected a cell");
    assert_eq!(tiles.attempted.stages, tiles.accepted.stages, "the clean run rejected an attempt");
}

#[test]
fn the_correction_beside_the_cuts_books_the_corrected_fluxes() {
    let corrected = assert_partition_independent(Arm::Corrected);
    assert!(corrected.accepted.corrected_cell_stages > 0, "the correction never fired");
    assert!(corrected.corrections.iter().any(|(c, _)| c[..2] == BESIDE_THE_CUTS), "the raised cell is missing from the correction map {:?}", corrected.corrections);
    let clean = tiled(&uneven(), Arm::Clean);
    assert_ne!(corrected.state, clean.state, "the correction left the state unchanged; it never acted");
}

/// whether the attempted and the accepted mass through the radial wall on `side` agree to the
/// roundoff of their orders of accumulation, the attempted totals adding each stage as it closes
/// and the accepted ones each step as it commits
fn radial_wall_within_roundoff(run: &Outcome, side: usize) -> bool {
    let (attempted, accepted) = (run.attempted.outflow[0][side].mass, run.accepted.outflow[0][side].mass);
    (attempted - accepted).abs() <= 8.0 * STEPS as f64 * U * accepted.abs()
}

#[test]
fn a_rejected_attempt_books_nothing_into_the_accepted_totals() {
    let rejected = assert_partition_independent(Arm::Rejected);
    // the step transaction rejected an attempt of the second step: over the same cuts the clean
    // run takes the same first timestep, and the retried second step takes half the clean one's
    let clean = tiled(&uneven(), Arm::Clean);
    assert_eq!(rejected.timesteps[0].to_bits(), clean.timesteps[0].to_bits(), "the first timestep");
    assert_eq!(rejected.timesteps[1].to_bits(), (0.5 * clean.timesteps[1]).to_bits(), "the second step took {:e} against the clean run's {:e}; no attempt was rejected", rejected.timesteps[1], clean.timesteps[1]);
    // the three tiles away from the unrecoverable cell finished the rejected stage and booked
    // their wall parts into the attempted totals: the high radial wall whole and the low one
    // below the polar cut, each far beyond the roundoff that separates the two totals of a clean run
    assert!(radial_wall_within_roundoff(&clean, 0) && radial_wall_within_roundoff(&clean, 1), "the clean run's attempted and accepted radial wall mass differ beyond roundoff");
    for side in 0..2 {
        assert!(
            !radial_wall_within_roundoff(&rejected, side),
            "the rejected stage booked no mass through the radial wall {side}: {:e} attempted, {:e} accepted",
            rejected.attempted.outflow[0][side].mass,
            rejected.accepted.outflow[0][side].mass
        );
    }
    // and the attempted totals count that stage once
    assert_eq!(rejected.attempted.stages, rejected.accepted.stages + 1, "the tiles that finished the rejected stage booked {} attempted against {} accepted stages", rejected.attempted.stages, rejected.accepted.stages);
}

#[test]
fn the_viscous_receipt_merges_across_the_tiles() {
    let viscous = assert_partition_independent(Arm::Viscous);
    assert_eq!(viscous.accepted.viscous_steps, STEPS, "the viscous operator's receipts per step");
    assert!(viscous.accepted.viscous_torque_in != 0.0 && viscous.accepted.viscous_work_in != 0.0, "no torque or work entered through the continued walls: {:?}", viscous.accepted);
    assert!(viscous.accepted.viscous_heating != 0.0, "the viscous operator created no internal energy");
}
