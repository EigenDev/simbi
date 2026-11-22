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
// changes a pole cell's magnetic flux.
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
use symbi_sim::axis_ring::{axis_rings, holds_whole_rings, reconcile_across, reconcile_whole_rings};
use symbi_sim::stage::{FieldSet, PhaseKind, STAGE_PIPELINE};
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
const READY: StoreFacts = StoreFacts { interior_recovered: true, halo_current: true, rings_reconciled: false };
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
    assert_eq!(holds_reconciled_rings(&curl, READY), Ok(()), "{label}: a store with no ring waits for none");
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
    k.stage_emf(store, dt, 0);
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
    let widths = [3usize, N[2] - 3];
    let cut = Boundaries::per_axis([
        [BoundaryType::Outflow, BoundaryType::Outflow],
        [BoundaryType::CoarseFine, BoundaryType::CoarseFine],
        [BoundaryType::CoarseFine, BoundaryType::CoarseFine],
    ]);
    let tiles: Vec<(Box<PoleSim>, Kern)> = vec![tile([N[0], N[1], widths[0]], 0, cut.clone()), tile([N[0], N[1], widths[1]], widths[0], cut)];
    let seam = PolarSeam { mirror: 1, sides: [true, true], azimuth: 2, slabs: widths.to_vec() };
    let schedule = Schedule::derive_with_seam([1, 1, 2], tiles[0].0.geom.ng, &Topology::wrapping([false, false, true]), Some(seam));
    for (sim, k) in &tiles {
        k.c2p(sim);
        k.ghost_fill(sim);
    }
    let stores: Vec<&Store> = tiles.iter().map(|(sim, _)| -> &Store { sim }).collect();
    exchange_grid(&stores, &schedule, &[0, 0], &LocalCopy);
    for (at, side) in schedule.polar_bands() {
        tiles[at].1.flip_polar_band(&tiles[at].0, 1, side, schedule.reach());
    }
    for (sim, k) in &tiles {
        k.ghost_fill(sim);
        through_emf(sim, k, dt);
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
    k.stage_curl(&single, dt, 0);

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
        assert_eq!(holds_reconciled_rings(&curl, StoreFacts { rings_reconciled: false, ..READY }), Err(Declined::RingUnreconciled(reconciled)));
        assert_eq!(holds_reconciled_rings(&curl, StoreFacts { rings_reconciled: true, ..READY }), Ok(()));
    }

    // the curl taken before the reconciliation changes a pole cell's flux
    for (sim, k) in &tiles {
        k.stage_curl(sim, dt, 0);
    }
    let leak = tiles.iter().zip(&before).map(|((sim, _), was)| pole_change(was, &cell_flux(sim))).fold(0.0, f64::max);
    assert!(leak > 1.0e-9 * scale, "the unreconciled curl left the pole flux within {leak:e} of a scale {scale:e}; the fixture exercises no ring");

    // the curl taken after it keeps every pole cell's flux and reproduces the undivided faces
    let tiles = split_shell(dt);
    let stores: Vec<&Store> = tiles.iter().map(|(sim, _)| -> &Store { sim }).collect();
    reconcile_across(&stores);
    for (sim, k) in &tiles {
        k.stage_curl(sim, dt, 0);
    }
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
