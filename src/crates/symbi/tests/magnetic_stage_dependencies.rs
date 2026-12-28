// =============================================================================
// magnetic_stage_dependencies.rs
//
// what the magnetized stage's operators declare they consume, checked against
// what their kernels do, on three kinds of store:
// - a curved background (relativistic MHD on the cartesian kerr-schild box):
//   the HLL flux fan reads the per-cell wave speeds and its declaration names
//   them as the speed pass leaves them, so the flux is declined at the stage's
//   opening and admitted at its place; the HLLD flux computes its own fan,
//   declares the opening state alone, and its bits are the same with the pass
//   run or left out. the pass then runs only where the upwind edge electric
//   field takes the speeds
// - a flat background (relativistic and newtonian MHD on a cartesian box): the
//   same declarations from the same kernel set
// - a gas store: no speed pass, no constrained-transport phase, no magnetic
//   storage, no axis ring
// and on a polar ring whose copies lie on two tiles: each tile's curl declares
// the reconciled edge field, the readiness decision holds it until the ring is
// reconciled across the tiles, the curl of the reconciled field reproduces the
// undivided grid's faces bit for bit, and the curl of the unreconciled field
// changes a pole cell's magnetic flux. the stage's own spans carry the same
// law: the reconciliation across the tiles returns the evidence the span that
// opens at the curl takes, the spans of a reconciled stage reproduce the
// undivided grid's stage on every magnetic face, the curl is refused ahead of
// its dispatch under the evidence of a reconciliation over other stores, and a
// tile holding part of a ring is refused where it would fold its stage whole.
// the stage of a gas store enters no ring operation. the flat control: the
// cartesian box holds no axis edge, its plan runs no ring phase, and its stage
// divided at the curl under evidence that names other stores is the stage
// folded whole on every magnetic face.
//
// run: cargo test -p symbi --test magnetic_stage_dependencies
// =============================================================================
use std::f64::consts::PI;
use symbi::regimes::substrate_kernels::Solver;
use symbi::regimes::substrate_newton::AdiabaticSubstrateKernelSet;
use symbi::regimes::substrate_rmhd::RmhdSubstrateKernelSet3D;
use symbi::sim::decomp::{LocalCopy, PolarSeam, Schedule, Topology, exchange_grid};
use symbi::sim::state::*;
use symbi::sim::substrate_seam::KernelSet;
use symbi_algebra::Tensor;
use symbi_geometry::{Cartesian, KerrKSCartesian, Spherical};
use symbi_grid::Field;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::mhd_state::MhdPrim;
use symbi_hydro::newtonian::Newtonian;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::rmhd::Rmhd;
use symbi_hydro::state::Prim;
use symbi_sim::axis_ring::{axis_rings, derive_pole_faces_across, holds_whole_rings, reconcile_across, reconcile_whole_rings, ring_operations};
use symbi_sim::stage::{FieldSet, PhaseKind, STAGE_PIPELINE, StageArgs, fold_stage, fold_stage_after_curl_through_mark, fold_stage_curl, fold_stage_through_emf, fold_stage_through_mark};
use symbi_sim::stage_readiness::{
    Declined, Gates, Part, StageInput, StoreFacts, Version, explain, gates_of, holds_reconciled_rings, performed_phases, producers, ready_at_its_place,
    ready_at_stage_open,
};
use symbi_xpu::{CpuSpace, HostMemory};

type Store = FieldStore<3, 3, HostMemory, f64>;
type Kern = RmhdSubstrateKernelSet3D<HostMemory, f64>;
type KerrSim = SimState<Rmhd, 3, KerrKSCartesian<f64>, IdealGas<f64>, CpuSpace, HostMemory>;
type FlatSim = SimState<Rmhd, 3, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>;
type PoleSim = SimState<Rmhd, 3, Spherical, IdealGas<f64>, CpuSpace, HostMemory>;
type GasSim = SimState<Newtonian, 3, Spherical, IdealGas<f64>, CpuSpace, HostMemory>;

const GAMMA: f64 = 4.0 / 3.0;
const CFL: f64 = 0.3;
const B0: f64 = 0.1;
const MAGNETIC: [&str; 5] = ["wave_speeds", "efield", "stage_emf", "axis_emf", "stage_curl"];
const READY: StoreFacts = StoreFacts { interior_recovered: true, halo_current: true };
const SPEEDS: StageInput = StageInput { field: FieldSet::WAVE_SPEEDS, part: Part::Interior, version: Version::After(PhaseKind::WaveSpeeds), reach: 0 };

fn swirl(x: f64, y: f64, z: f64) -> MhdPrim<f64, 3> {
    let s = 2.0 * PI;
    MhdPrim::new(
        Prim::adiabatic(Density(1.0 + 0.2 * (s * x).sin()), Tensor::new([0.1 * (s * y).sin(), 0.1 * (s * z).sin(), 0.1 * (s * x).sin()]), Pressure(0.5)),
        Tensor::new([B0, 0.0, 0.0]),
    )
}

fn kerr() -> Box<KerrSim> {
    let metric = KerrKSCartesian { mass: 0.2, spin: 0.5 };
    let sim = KerrSim::build(Rmhd, IdealGas { gamma: GAMMA }, metric)
        .cells([6; 3])
        .origin([1.2; 3])
        .spacing([1.0 / 6.0; 3])
        .boundaries(Boundaries::uniform(BoundaryType::Outflow))
        .cfl(CFL)
        .allocate()
        .expect("kerr-schild box")
        .set_initial(|[x, y, z]| swirl(x, y, z))
        .seed_faces(|axis, [x, y, z]| if axis == 0 { B0 / symbi_geometry::Metric::<f64, 3>::sqrt_det_gamma(&metric, Tensor::new([x, y, z])) } else { 0.0 })
        .build();
    Box::new(sim)
}

fn flat() -> Box<FlatSim> {
    let sim = FlatSim::build(Rmhd, IdealGas { gamma: GAMMA }, Cartesian)
        .cells([6; 3])
        .origin([0.0; 3])
        .spacing([1.0 / 6.0; 3])
        .boundaries(Boundaries::uniform(BoundaryType::Outflow))
        .cfl(CFL)
        .allocate()
        .expect("flat box")
        .set_initial(|[x, y, z]| swirl(x, y, z))
        .seed_faces(|axis, _| if axis == 0 { B0 } else { 0.0 })
        .build();
    Box::new(sim)
}

fn kernels(store: &Store, solver: Solver, ct: CtMethod) -> Kern {
    Kern::new(GAMMA, CFL, 1.0, &store.geom.allocated).with_solver(solver).expect("solver").ct_method(ct)
}

fn bits(field: &Field<f64, 3, HostMemory>, out: &mut Vec<u64>) {
    let view = field.view();
    out.extend(field.domain().iter().map(|c| view.at(c).to_bits()));
}

/// the gas face fluxes of every sweep direction, bit for bit
fn flux_bits(store: &Store) -> Vec<u64> {
    let mut out = Vec::new();
    for dir in 0..3 {
        let flux = &store.fields.flux[dir];
        bits(&flux.den, &mut out);
        for comp in 0..3 {
            bits(&flux.mom[comp], &mut out);
        }
        bits(flux.nrg_field().expect("an energy regime"), &mut out);
    }
    out
}

/// the stage's face fluxes on a fresh store, with the speed pass run ahead of them or left out
fn fluxes(store: &Store, k: &Kern, pass: bool) -> Vec<u64> {
    k.c2p(store);
    k.ghost_fill(store);
    if pass {
        k.wave_speeds(store);
    }
    for dir in 0..3 {
        k.flux(store, dir);
    }
    flux_bits(store)
}

fn declares(inputs: &[StageInput], field: FieldSet) -> bool {
    inputs.iter().any(|input| input.field == field)
}

/// one background under one solver and one edge-field method: the declarations against the
/// kernels' behavior. returns (the flux declares the speeds, the speed pass runs)
fn check_background(label: &str, build: &dyn Fn() -> Box<dyn std::ops::Deref<Target = Store>>, solver: Solver, ct: CtMethod) -> (bool, bool) {
    let (with_pass, without_pass) = (build(), build());
    let (store, bare): (&Store, &Store) = (&with_pass, &without_pass);
    let k = kernels(store, solver, ct);
    let inputs = k.flux_inputs(store).unwrap_or_else(|| panic!("{label}: the magnetized set declares its flux inputs"));
    let gates = gates_of(store, &k);
    assert!(gates.magnetic && !gates.rings, "{label}: a magnetized cartesian box: {gates:?}");
    assert!(declares(&inputs, FieldSet::PRIM) && declares(&inputs, FieldSet::MAG), "{label}: the flux declares {inputs:?}");
    let declared = inputs.contains(&SPEEDS);
    assert_eq!(declares(&inputs, FieldSet::WAVE_SPEEDS), declared, "{label}: the speeds are declared as the pass leaves them: {inputs:?}");
    // the kernels' behavior: the flux bits with the pass run against the pass left out
    let depends = fluxes(store, &k, true) != fluxes(bare, &kernels(bare, solver, ct), false);
    assert_eq!(declared, depends, "{label}: the flux declares the speeds ({declared}) and its bits follow the pass ({depends})");
    // a flux that reads the speeds has a pass to read them from
    assert!(!declared || gates.speeds, "{label}: the flux reads speeds no pass produces");
    assert_eq!(performed_phases(STAGE_PIPELINE, gates).contains(&"wave_speeds"), gates.speeds);
    // at its place the flux holds every version it declares, at both stages of a two-stage scheme
    for stage in 0..2 {
        assert_eq!(ready_at_its_place(STAGE_PIPELINE, gates, PhaseKind::Flux, &inputs, stage), Ok(()), "{label}");
    }
    let opening = ready_at_stage_open(STAGE_PIPELINE, gates, PhaseKind::Flux, &inputs, READY);
    if declared {
        assert_eq!(opening, Err(Declined::ProducedInStage(SPEEDS)), "{label}: a fan that reads the speeds waits for the pass");
        assert_eq!(producers(STAGE_PIPELINE, gates, PhaseKind::Flux, FieldSet::WAVE_SPEEDS, Part::Interior), vec!["wave_speeds"]);
        assert!(explain(STAGE_PIPELINE, gates, PhaseKind::Flux, &inputs).contains(&"flux consumes the wave speeds after wave_speeds".to_string()));
    } else {
        assert_eq!(opening, Ok(()), "{label}: a flux with its own fan consumes the opening state alone");
    }
    // the edge field: the upwind method's coefficients take the speeds, the contact method's none
    let edge = k.efield_inputs(store).expect("the magnetized set declares its edge-field inputs");
    assert!(edge.contains(&StageInput { field: FieldSet::FLUX, part: Part::Interior, version: Version::After(PhaseKind::Flux), reach: 0 }));
    assert!(!edge.contains(&SPEEDS) || gates.speeds, "{label}: the edge field reads speeds no pass produces");
    for stage in 0..2 {
        assert_eq!(ready_at_its_place(STAGE_PIPELINE, gates, PhaseKind::Efield, &edge, stage), Ok(()), "{label}");
    }
    // the curl: the completed edge field, the box holding no axis edge
    let curl = k.curl_inputs(store).expect("the magnetized set declares its curl inputs");
    assert!(curl.contains(&StageInput { field: FieldSet::EMF, part: Part::Interior, version: Version::After(PhaseKind::StageEmf), reach: 0 }), "{label}: {curl:?}");
    for stage in 0..2 {
        assert_eq!(ready_at_its_place(STAGE_PIPELINE, gates, PhaseKind::StageCurl, &curl, stage), Ok(()), "{label}");
    }
    assert_eq!(holds_reconciled_rings(&curl, None), Ok(()), "{label}: a store with no ring waits for none");
    assert_eq!(producers(STAGE_PIPELINE, gates, PhaseKind::StageCurl, FieldSet::EMF, Part::Interior), vec!["efield", "stage_emf"]);
    (declared, gates.speeds)
}

#[test]
fn on_a_curved_background_the_hll_fan_waits_for_the_speeds_and_the_hlld_fan_opens_the_stage() {
    let build = || -> Box<dyn std::ops::Deref<Target = Store>> { kerr() };
    // the HLL fan reads the speeds of the two cells sharing each face
    assert_eq!(check_background("kerr hlle contact", &build, Solver::Hlle, CtMethod::Contact), (true, true));
    assert_eq!(check_background("kerr hlle uct", &build, Solver::Hlle, CtMethod::Uct), (true, true));
    // the five-wave fan is the solver's own: no pass runs for it
    assert_eq!(check_background("kerr hlld contact", &build, Solver::Hlld, CtMethod::Contact), (false, false));
    // the upwind edge field takes the speeds: the pass runs, and the flux still opens the stage
    assert_eq!(check_background("kerr hlld uct", &build, Solver::Hlld, CtMethod::Uct), (false, true));
    let sim = kerr();
    let k = kernels(&sim, Solver::Hlld, CtMethod::Uct);
    assert!(k.efield_inputs(&sim).expect("declared").contains(&SPEEDS), "the upwind edge field declares the speeds");
    let k = kernels(&sim, Solver::Hlld, CtMethod::Contact);
    assert!(!k.efield_inputs(&sim).expect("declared").contains(&SPEEDS), "the contact edge field leaves the speeds unread");
}

#[test]
fn on_a_flat_background_the_same_set_declares_what_its_flat_kernels_read() {
    let build = || -> Box<dyn std::ops::Deref<Target = Store>> { flat() };
    for solver in [Solver::Hlle, Solver::Hlld] {
        for ct in [CtMethod::Contact, CtMethod::Uct] {
            // the flat relativistic set materializes its speeds under every solver
            let (_, pass) = check_background(&format!("flat {solver:?} {ct:?}"), &build, solver, ct);
            assert!(pass, "flat {solver:?} {ct:?}: the relativistic set runs its speed pass");
        }
    }
}

#[test]
fn a_gas_store_holds_no_magnetic_scratch_and_runs_no_magnetic_phase_or_reconciliation() {
    let sim = GasSim::build(Newtonian, IdealGas { gamma: 5.0 / 3.0 }, Spherical)
        .cells([6, 8, 8])
        .spacing([1.0 / 6.0, PI / 8.0, 2.0 * PI / 8.0])
        .origin([1.0, 0.0, 0.0])
        .boundaries(Boundaries::per_axis([
            [BoundaryType::Outflow, BoundaryType::Outflow],
            [BoundaryType::Axis, BoundaryType::Axis],
            [BoundaryType::Periodic, BoundaryType::Periodic],
        ]))
        .cfl(CFL)
        .allocate()
        .expect("spherical gas shell")
        .set_initial(|[r, th, _]| Prim::adiabatic(Density(1.0 + 0.1 * r), Tensor::new([0.0, 0.01 * th.sin(), 0.0]), Pressure(1.0)))
        .build();
    let store: &Store = &sim;
    let k = AdiabaticSubstrateKernelSet::<HostMemory, f64, 3>::new(5.0 / 3.0, CFL, &store.geom.allocated);
    // the shell reaches both poles, where a magnetized store would hold axis rings
    assert!(store.fields.mhd.is_none(), "a gas store allocated magnetic fields");
    assert!(axis_rings(store).is_empty() && holds_whole_rings(store), "a gas store holds an axis ring");
    let gates = gates_of(store, &k);
    assert_eq!((gates.speeds, gates.magnetic, gates.rings), (false, false, false));
    assert_eq!(gates, Gates::gas(gates.additive, gates.bodies, gates.fofc, gates.chi));
    let run = performed_phases(STAGE_PIPELINE, gates);
    assert!(MAGNETIC.iter().all(|name| !run.contains(name)), "a gas store runs {run:?}");
    let inputs = KernelSet::<3, 3, HostMemory, f64>::flux_inputs(&k, store).expect("the adiabatic set declares its flux inputs");
    assert!(inputs.iter().all(|input| input.field == FieldSet::PRIM && input.version == Version::StageEntry), "the gas flux declares {inputs:?}");
    assert_eq!(ready_at_stage_open(STAGE_PIPELINE, gates, PhaseKind::Flux, &inputs, READY), Ok(()));
    assert!(KernelSet::<3, 3, HostMemory, f64>::efield_inputs(&k, store).is_none() && KernelSet::<3, 3, HostMemory, f64>::curl_inputs(&k, store).is_none());
    for field in [FieldSet::WAVE_SPEEDS, FieldSet::EMF, FieldSet::MAG] {
        assert!(producers(STAGE_PIPELINE, gates, PhaseKind::GhostFill, field, Part::Interior).is_empty());
    }
}

// ---- a polar ring whose copies lie on two tiles ----

const N: [usize; 3] = [6, 8, 8];
const V0: [f64; 3] = [0.03, 0.02, 0.01];
const BV: [f64; 3] = [0.1, 0.07, 0.05];

fn spherical_of(v: [f64; 3], th: f64, ph: f64) -> [f64; 3] {
    let (st, ct, sp, cp) = (th.sin(), th.cos(), ph.sin(), ph.cos());
    [v[0] * st * cp + v[1] * st * sp + v[2] * ct, v[0] * ct * cp + v[1] * ct * sp - v[2] * st, -v[0] * sp + v[1] * cp]
}

fn probe(r: f64, th: f64, ph: f64) -> MhdPrim<f64, 3> {
    MhdPrim::new(
        Prim::adiabatic(
            Density(1.0 + 0.1 * r + 0.05 * th.cos() + 0.02 * th.sin() * ph.cos()),
            Tensor::new(spherical_of(V0, th, ph)),
            Pressure(1.0 + 0.03 * th.sin() * ph.sin()),
        ),
        Tensor::new(spherical_of(BV, th, ph)),
    )
}

/// one tile of the shell: `cells` per axis, its azimuth slab starting at global cell `phi0`
fn tile(cells: [usize; 3], phi0: usize, bnd: Boundaries<3>) -> (Box<PoleSim>, Kern) {
    let dphi = 2.0 * PI / N[2] as f64;
    let sim = PoleSim::build(Rmhd, IdealGas { gamma: 5.0 / 3.0 }, Spherical)
        .cells(cells)
        .spacing([1.0 / N[0] as f64, PI / N[1] as f64, dphi])
        .origin([1.0, 0.0, phi0 as f64 * dphi])
        .boundaries(bnd)
        .cfl(CFL)
        .allocate()
        .expect("spherical shell tile")
        .set_initial(|[r, th, ph]| probe(r, th, ph))
        .seed_faces(|axis, [_r, th, ph]| spherical_of(BV, th, ph)[axis])
        .build();
    let k = Kern::new(5.0 / 3.0, CFL, 1.0, &sim.geom.allocated);
    (Box::new(sim), k)
}

/// the stage through its complete edge field, at the phases' places
fn through_emf(store: &Store, k: &Kern, dt: f64) {
    store.mark_stage_input_captured();
    k.snapshot_stage(store);
    k.wave_speeds(store);
    for dir in 0..3 {
        k.flux(store, dir);
    }
    k.efield(store);
    k.godunov_stage(store, dt, 0.0, 1.0);
    k.stage_emf(store, symbi_sim::state::Timestepping::Euler.stage_args(0, dt));
}

/// the unnormalized discrete magnetic flux out of every interior cell with the CT face weights
fn cell_flux(sim: &PoleSim) -> Vec<([isize; 3], f64)> {
    let bg = sim.geom.block_geometry(sim.physics.metric);
    let m = sim.fields.mhd.as_ref().expect("mhd fields");
    sim.geom
        .interior
        .iter()
        .map(|c| {
            let mut flux = 0.0;
            for d in 0..3 {
                let mut hi = c;
                hi[d] += 1;
                flux += bg.ct_face_weight(hi, d) * *m.bface[d].view().at(hi) - bg.ct_face_weight(c, d) * *m.bface[d].view().at(c);
            }
            (c, flux)
        })
        .collect()
}

fn flux_scale(sim: &PoleSim) -> f64 {
    let bg = sim.geom.block_geometry(sim.physics.metric);
    let m = sim.fields.mhd.as_ref().expect("mhd fields");
    sim.geom.interior.iter().flat_map(|c| (0..3).map(move |d| (c, d))).map(|(c, d)| (bg.ct_face_weight(c, d) * *m.bface[d].view().at(c)).abs()).fold(0.0, f64::max)
}

/// the largest change of a pole cell's flux between two measurements
fn pole_change(a: &[([isize; 3], f64)], b: &[([isize; 3], f64)]) -> f64 {
    let last = (N[1] - 1) as isize;
    a.iter().zip(b).filter(|((c, _), _)| c[1] == 0 || c[1] == last).map(|((_, x), (_, y))| (y - x).abs()).fold(0.0, f64::max)
}

/// the shell cut in azimuth at global cell 3, primed as a decomposed run primes it, and the
/// stage of every tile folded through its complete edge field
fn split_shell(dt: f64) -> Vec<(Box<PoleSim>, Kern)> {
    let tiles = primed_shell();
    for (sim, k) in &tiles {
        through_emf(sim, k, dt);
    }
    tiles
}

/// the shell cut in azimuth at global cell 3, primed as a decomposed run primes it
fn primed_shell() -> Vec<(Box<PoleSim>, Kern)> {
    let widths = [3usize, N[2] - 3];
    let cut = Boundaries::per_axis([
        [BoundaryType::Outflow, BoundaryType::Outflow],
        [BoundaryType::CoarseFine, BoundaryType::CoarseFine],
        [BoundaryType::CoarseFine, BoundaryType::CoarseFine],
    ]);
    let tiles: Vec<(Box<PoleSim>, Kern)> = vec![tile([N[0], N[1], widths[0]], 0, cut.clone()), tile([N[0], N[1], widths[1]], widths[0], cut)];
    let seam = PolarSeam { mirror: 1, sides: [true, true], azimuth: 2, slabs: widths.to_vec() };
    let schedule = Schedule::derive_with_seam([1, 1, 2], tiles[0].0.geom.ng, &Topology::wrapping([false, false, true]), Some(seam));
    let stores: Vec<&Store> = tiles.iter().map(|(sim, _)| -> &Store { sim }).collect();
    // the pole faces derived across the tiles, as the decomposed run's priming derives them
    derive_pole_faces_across(&stores);
    for (sim, k) in &tiles {
        k.c2p(sim);
        k.ghost_fill(sim);
    }
    exchange_grid(&stores, &schedule, &[0, 0], &LocalCopy);
    for (at, side) in schedule.polar_bands() {
        tiles[at].1.flip_polar_band(&tiles[at].0, 1, side, schedule.reach());
    }
    for (sim, k) in &tiles {
        k.ghost_fill(sim);
    }
    tiles
}

#[test]
fn a_tile_sharing_a_polar_ring_curls_the_field_reconciled_across_the_tiles() {
    // the undivided shell: its stage with the ring reconciled on the one store
    let whole = Boundaries::per_axis([
        [BoundaryType::Outflow, BoundaryType::Outflow],
        [BoundaryType::Axis, BoundaryType::Axis],
        [BoundaryType::Periodic, BoundaryType::Periodic],
    ]);
    let (single, k) = tile(N, 0, whole);
    k.c2p(&single);
    k.ghost_fill(&single);
    let dt = k.cfl(&single);
    through_emf(&single, &k, dt);
    assert!(holds_whole_rings(&single));
    reconcile_whole_rings::<3, 3, HostMemory, f64>(&single);
    k.stage_curl(&single, symbi_sim::state::Timestepping::Euler.stage_args(0, dt));

    // what each tile declares and what the decision says of it before and after the reconciliation
    let tiles = split_shell(dt);
    let before: Vec<_> = tiles.iter().map(|(sim, _)| cell_flux(sim)).collect();
    let scale = flux_scale(&tiles[0].0);
    let reconciled = StageInput { field: FieldSet::EMF, part: Part::Interior, version: Version::After(PhaseKind::AxisEmf), reach: 0 };
    for (sim, k) in &tiles {
        let store: &Store = sim;
        let gates = gates_of(store, k);
        assert!(gates.magnetic && gates.rings, "a tile of the polar shell: {gates:?}");
        assert!(!axis_rings(store).is_empty() && !holds_whole_rings(store), "the fixture's tiles each hold part of a ring");
        let curl = k.curl_inputs(store).expect("the magnetized set declares its curl inputs");
        assert!(curl.contains(&reconciled), "a tile touching a ring declares the reconciled edge field: {curl:?}");
        assert_eq!(ready_at_its_place(STAGE_PIPELINE, gates, PhaseKind::StageCurl, &curl, 0), Ok(()));
        assert_eq!(producers(STAGE_PIPELINE, gates, PhaseKind::StageCurl, FieldSet::EMF, Part::Interior), vec!["efield", "stage_emf", "axis_emf"]);
        assert!(explain(STAGE_PIPELINE, gates, PhaseKind::StageCurl, &curl).contains(&"stage_curl consumes the edge electric field after efield -> stage_emf -> axis_emf".to_string()));
        // the ring's copies lie on both tiles: the curl waits for the reconciliation across them
        assert_eq!(holds_reconciled_rings(&curl, None), Err(Declined::RingUnreconciled(reconciled)));
    }
    // the reconciliation across the tiles is what answers the decision
    {
        let apart = split_shell(dt);
        let stores: Vec<&Store> = apart.iter().map(|(sim, _)| -> &Store { sim }).collect();
        let evidence = reconcile_across(&stores);
        for (sim, k) in &apart {
            assert!(evidence.covers::<3, 3, HostMemory, f64>(sim), "the reconciliation names every tile it ran over");
            let curl = k.curl_inputs(sim).expect("the magnetized set declares its curl inputs");
            assert_eq!(holds_reconciled_rings(&curl, Some(&evidence)), Ok(()));
        }
    }

    // the curl taken before the reconciliation changes a pole cell's flux
    for (sim, k) in &tiles {
        k.stage_curl(sim, symbi_sim::state::Timestepping::Euler.stage_args(0, dt));
    }
    let leak = tiles.iter().zip(&before).map(|((sim, _), was)| pole_change(was, &cell_flux(sim))).fold(0.0, f64::max);
    assert!(leak > 1.0e-9 * scale, "the unreconciled curl left the pole flux within {leak:e} of a scale {scale:e}; the fixture exercises no ring");

    // the curl taken after it keeps every pole cell's flux and, with the pole faces derived
    // across the tiles from the faces it leaves, reproduces the undivided faces
    let tiles = split_shell(dt);
    let stores: Vec<&Store> = tiles.iter().map(|(sim, _)| -> &Store { sim }).collect();
    reconcile_across(&stores);
    for (sim, k) in &tiles {
        k.stage_curl(sim, symbi_sim::state::Timestepping::Euler.stage_args(0, dt));
    }
    derive_pole_faces_across(&stores);
    let kept = tiles.iter().zip(&before).map(|((sim, _), was)| pole_change(was, &cell_flux(sim))).fold(0.0, f64::max);
    assert!(kept <= 1.0e-12 * scale, "the reconciled curl changed a pole cell's flux by {kept:e}");
    let reference = single.fields.mhd.as_ref().expect("mhd fields");
    let mut compared = 0;
    for ((sim, _), phi0) in tiles.iter().zip([0isize, 3]) {
        let m = sim.fields.mhd.as_ref().expect("mhd fields");
        for c in sim.geom.interior.iter() {
            for d in 0..3 {
                for step in 0..2 {
                    let mut face = c;
                    face[d] += step;
                    let mut global = face;
                    global[2] += phi0;
                    assert_eq!(m.bface[d].view().at(face).to_bits(), reference.bface[d].view().at(global).to_bits(), "face {d} at {global:?}");
                    compared += 1;
                }
            }
        }
    }
    assert!(compared > 0);
}

// ---- the stage's own spans ----

/// one forward-euler stage
fn one_stage(dt: f64) -> StageArgs {
    StageArgs { dt, a0: 0.0, ac: 1.0, stage: 0, n_stages: 1, injection_weight: 1.0, allow_elision: false, exit_fraction: 1.0 }
}

/// the undivided shell primed, and the timestep the fixture's stages take
fn undivided_shell() -> (Box<PoleSim>, Kern, f64) {
    let whole = Boundaries::per_axis([
        [BoundaryType::Outflow, BoundaryType::Outflow],
        [BoundaryType::Axis, BoundaryType::Axis],
        [BoundaryType::Periodic, BoundaryType::Periodic],
    ]);
    let (single, k) = tile(N, 0, whole);
    k.c2p(&single);
    k.ghost_fill(&single);
    let dt = k.cfl(&single);
    (single, k, dt)
}

fn face_bits(sim: &Store) -> Vec<u64> {
    let m = sim.fields.mhd.as_ref().expect("mhd fields");
    let mut out = Vec::new();
    for d in 0..3 {
        bits(&m.bface[d], &mut out);
    }
    out
}

/// the panic message of `act`
fn refusal(act: impl FnOnce() + std::panic::UnwindSafe) -> String {
    let caught = std::panic::catch_unwind(act).expect_err("the act was admitted");
    caught.downcast_ref::<String>().cloned().or_else(|| caught.downcast_ref::<&str>().map(|text| text.to_string())).unwrap_or_default()
}

#[test]
fn the_spans_of_a_reconciled_stage_reproduce_the_undivided_grids_magnetic_faces() {
    let (single, k, dt) = undivided_shell();
    let args = one_stage(dt);
    fold_stage_through_mark::<3, 3, HostMemory, f64, Kern>(&single, &k, args, &mut |_| {});
    let reference = single.fields.mhd.as_ref().expect("mhd fields");

    // the stage as the collective folds it: every tile through its complete edge field, the
    // rings reconciled across the tiles, every tile's curl under that evidence, the pole faces
    // derived across the tiles with each tile's cell field from them, and every tile from the
    // phase after the curl on
    let tiles = primed_shell();
    let entry: Vec<Vec<u64>> = tiles.iter().map(|(sim, _)| face_bits(sim)).collect();
    for (sim, k) in &tiles {
        assert!(!axis_rings::<3, 3, HostMemory, f64>(sim).is_empty() && !holds_whole_rings::<3, 3, HostMemory, f64>(sim), "the fixture's tiles each hold part of a ring");
        fold_stage_through_emf::<3, 3, HostMemory, f64, Kern>(sim, k, args, &mut |_| {});
    }
    let stores: Vec<&Store> = tiles.iter().map(|(sim, _)| -> &Store { sim }).collect();
    let reconciled = reconcile_across(&stores);
    for (sim, k) in &tiles {
        fold_stage_curl::<3, 3, HostMemory, f64, Kern>(sim, k, args, &reconciled, &mut |_| {});
    }
    derive_pole_faces_across(&stores);
    for (sim, k) in &tiles {
        k.cell_field_from_faces(sim);
        fold_stage_after_curl_through_mark::<3, 3, HostMemory, f64, Kern>(sim, k, args, &mut |_| {});
    }
    let mut compared = 0;
    for ((sim, _), phi0) in tiles.iter().zip([0isize, 3]) {
        let m = sim.fields.mhd.as_ref().expect("mhd fields");
        for c in sim.geom.interior.iter() {
            for d in 0..3 {
                for step in 0..2 {
                    let mut face = c;
                    face[d] += step;
                    let mut global = face;
                    global[2] += phi0;
                    assert_eq!(m.bface[d].view().at(face).to_bits(), reference.bface[d].view().at(global).to_bits(), "face {d} at {global:?}");
                    compared += 1;
                }
            }
        }
    }
    assert!(compared > 0);
    assert!(tiles.iter().zip(&entry).all(|((sim, _), was)| face_bits(sim) != *was), "the stage left a tile's faces at their entry values");
}

#[test]
fn the_curl_is_refused_ahead_of_its_dispatch_without_this_stages_reconciliation() {
    let (_, _, dt) = undivided_shell();
    let args = one_stage(dt);
    // the evidence of a reconciliation over another shell's tiles
    let other = split_shell(dt);
    let others: Vec<&Store> = other.iter().map(|(sim, _)| -> &Store { sim }).collect();
    let foreign = reconcile_across(&others);

    let tiles = primed_shell();
    for (sim, k) in &tiles {
        fold_stage_through_emf::<3, 3, HostMemory, f64, Kern>(sim, k, args, &mut |_| {});
    }
    for (sim, k) in &tiles {
        assert!(!foreign.covers::<3, 3, HostMemory, f64>(sim));
        let before = face_bits(sim);
        let said = refusal(std::panic::AssertUnwindSafe(|| {
            fold_stage_curl::<3, 3, HostMemory, f64, Kern>(sim, k, args, &foreign, &mut |_| {});
        }));
        assert!(said.contains("the stage's curl is refused") && said.contains(Declined::RingUnreconciled(StageInput { field: FieldSet::EMF, part: Part::Interior, version: Version::After(PhaseKind::AxisEmf), reach: 0 }).reason()), "the refusal reads {said:?}");
        assert_eq!(face_bits(sim), before, "the refused curl wrote a magnetic face");
    }

    // a tile holding part of a ring, folded whole: refused at the ring phase, ahead of the curl
    let tiles = primed_shell();
    let (sim, k) = &tiles[0];
    let before = face_bits(sim);
    let said = refusal(std::panic::AssertUnwindSafe(|| {
        fold_stage_through_mark::<3, 3, HostMemory, f64, Kern>(sim, k, args, &mut |_| {});
    }));
    assert!(said.contains("a tile holding part of an axis ring reconciles it only across tiles"), "the refusal reads {said:?}");
    assert_eq!(face_bits(sim), before, "the refused stage wrote a magnetic face");
}

/// a reconciliation's evidence names the edge field it reconciled on each tile: once the tiles
/// produce a new edge field, as the replay of a stage does, the earlier evidence authorizes no
/// curl of theirs, and the reconciliation of the new field does
#[test]
fn the_evidence_of_an_earlier_edge_field_authorizes_no_curl_of_a_new_one_on_the_same_tiles() {
    let (_, _, dt) = undivided_shell();
    let args = one_stage(dt);
    let tiles = primed_shell();
    let stores: Vec<&Store> = tiles.iter().map(|(sim, _)| -> &Store { sim }).collect();
    for (sim, k) in &tiles {
        fold_stage_through_emf::<3, 3, HostMemory, f64, Kern>(sim, k, args, &mut |_| {});
    }
    let earlier = reconcile_across(&stores);
    assert!(stores.iter().all(|store| earlier.covers::<3, 3, HostMemory, f64>(store)), "the evidence covers the tiles it reconciled");

    // the same tiles produce a new edge field
    for (sim, k) in &tiles {
        fold_stage_through_emf::<3, 3, HostMemory, f64, Kern>(sim, k, args, &mut |_| {});
    }
    for (sim, k) in &tiles {
        assert!(!earlier.covers::<3, 3, HostMemory, f64>(sim), "the earlier evidence still covers a tile holding a new edge field");
        let before = face_bits(sim);
        let said = refusal(std::panic::AssertUnwindSafe(|| {
            fold_stage_curl::<3, 3, HostMemory, f64, Kern>(sim, k, args, &earlier, &mut |_| {});
        }));
        assert!(said.contains("the stage's curl is refused"), "the refusal reads {said:?}");
        assert_eq!(face_bits(sim), before, "the refused curl wrote a magnetic face");
    }

    // the reconciliation of the new field authorizes its curl
    let current = reconcile_across(&stores);
    for (sim, k) in &tiles {
        let before = face_bits(sim);
        fold_stage_curl::<3, 3, HostMemory, f64, Kern>(sim, k, args, &current, &mut |_| {});
        fold_stage_after_curl_through_mark::<3, 3, HostMemory, f64, Kern>(sim, k, args, &mut |_| {});
        assert!(face_bits(sim) != before, "the admitted curl left the tile's faces as they were");
    }
}

#[test]
fn the_stage_of_a_gas_store_enters_no_ring_operation() {
    let sim = GasSim::build(Newtonian, IdealGas { gamma: 5.0 / 3.0 }, Spherical)
        .cells([6, 8, 8])
        .spacing([1.0 / 6.0, PI / 8.0, 2.0 * PI / 8.0])
        .origin([1.0, 0.0, 0.0])
        .boundaries(Boundaries::per_axis([
            [BoundaryType::Outflow, BoundaryType::Outflow],
            [BoundaryType::Axis, BoundaryType::Axis],
            [BoundaryType::Periodic, BoundaryType::Periodic],
        ]))
        .cfl(CFL)
        .allocate()
        .expect("spherical gas shell")
        .set_initial(|[r, th, _]| Prim::adiabatic(Density(1.0 + 0.1 * r), Tensor::new([0.0, 0.01 * th.sin(), 0.0]), Pressure(1.0)))
        .build();
    let store: &Store = &sim;
    let k = AdiabaticSubstrateKernelSet::<HostMemory, f64, 3>::new(5.0 / 3.0, CFL, &store.geom.allocated);
    k.c2p(store);
    k.ghost_fill(store);
    let dt = k.cfl(store);
    let entry: Vec<u64> = {
        let mut out = Vec::new();
        bits(&store.fields.cons.den, &mut out);
        out
    };
    let before = ring_operations();
    let outcome = fold_stage::<3, 3, HostMemory, f64, _>(store, &k, one_stage(dt), &mut |_| {});
    assert!(matches!(outcome, symbi_sim::stage::StageOutcome::Accepted), "the gas stage was rejected");
    assert_eq!(ring_operations() - before, 0, "the gas stage entered a ring operation");
    let exit: Vec<u64> = {
        let mut out = Vec::new();
        bits(&store.fields.cons.den, &mut out);
        out
    };
    assert!(exit != entry, "the gas stage left the conserved state at its entry values");

    // the counter sees the magnetized shell's stage, which reconciles its rings
    let (single, k, dt) = undivided_shell();
    let before = ring_operations();
    let outcome = fold_stage::<3, 3, HostMemory, f64, Kern>(&single, &k, one_stage(dt), &mut |_| {});
    assert!(matches!(outcome, symbi_sim::stage::StageOutcome::Accepted), "the magnetized stage was rejected");
    assert!(ring_operations() > before, "the magnetized stage entered no ring operation; the count is blind");
}

/// the flat control of the split ring: a magnetized cartesian box holds no axis edge, its plan
/// runs no ring phase and its curl declares the edge field the stage completes. the evidence of
/// a reconciliation over other stores, which the curl of a polar tile is refused under, leaves
/// the box's curl as the whole fold makes it
#[test]
fn the_stage_of_a_flat_magnetized_store_divides_at_the_curl_under_evidence_naming_other_stores() {
    let primed = || {
        let sim = flat();
        let k = kernels(&sim, Solver::Hlle, CtMethod::Contact);
        k.c2p(&sim);
        k.ghost_fill(&sim);
        (sim, k)
    };
    let (whole, k) = primed();
    let store: &Store = &whole;
    let gates = gates_of(store, &k);
    assert!(gates.magnetic && !gates.rings && axis_rings(store).is_empty(), "the box holds an axis edge: {gates:?}");
    assert!(!performed_phases(STAGE_PIPELINE, gates).contains(&"axis_emf"), "the box's plan runs a ring phase");
    let curl = k.curl_inputs(store).expect("the magnetized set declares its curl inputs");
    assert!(curl.iter().all(|input| input.version != Version::After(PhaseKind::AxisEmf)), "the box's curl declares a reconciled ring field: {curl:?}");
    let args = one_stage(k.cfl(store));
    let entry = face_bits(store);
    fold_stage_through_mark::<3, 3, HostMemory, f64, Kern>(store, &k, args, &mut |_| {});
    let reference = face_bits(store);
    assert!(reference != entry, "the stage left the box's faces at their entry values");

    // the evidence of a reconciliation over a polar shell's tiles
    let (_, _, shell_dt) = undivided_shell();
    let shell = split_shell(shell_dt);
    let others: Vec<&Store> = shell.iter().map(|(sim, _)| -> &Store { sim }).collect();
    let foreign = reconcile_across(&others);

    let (parted, k) = primed();
    let store: &Store = &parted;
    assert!(!foreign.covers::<3, 3, HostMemory, f64>(store));
    assert_eq!(face_bits(store), entry, "the two boxes open on different faces");
    fold_stage_through_emf::<3, 3, HostMemory, f64, Kern>(store, &k, args, &mut |_| {});
    fold_stage_curl::<3, 3, HostMemory, f64, Kern>(store, &k, args, &foreign, &mut |_| {});
    fold_stage_after_curl_through_mark::<3, 3, HostMemory, f64, Kern>(store, &k, args, &mut |_| {});
    assert_eq!(face_bits(store), reference, "the divided stage of the box differs from the stage folded whole");
}
