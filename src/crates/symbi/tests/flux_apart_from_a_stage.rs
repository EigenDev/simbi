// =============================================================================
// flux_apart_from_a_stage.rs
//
// a face flux asked for apart from a stage (the equilibrium probe of a
// stationary target) is the flux the stage's own flux phase computes on the
// same state: `fold_flux_with_its_operands` runs every phase the canonical
// order places ahead of the flux whose product the flux reads, then the flux.
// on a relativistic magnetized box, whose fan reads the per-cell wave speeds:
// - the flux depends on the speeds: with the speeds overwritten and the flux
//   kernel run alone, the fluxes differ from the stage's
// - the fold over the same overwritten speeds returns the stage's fluxes, bit
//   for bit
// - the list of producing phases is read from the pipeline: a pipeline with
//   a second producer ahead of its flux names both, and the fold refuses the
//   one it has no dispatch for by its name and its product
// - a producer that reads the product of an earlier phase the flux leaves
//   unread is a chain the direct selection cuts: the fold refuses it, naming
//   both phases
// - each refusal comes ahead of every dispatch: the store's wave speeds stand
//   as they were
//
// run: cargo test -p symbi --test flux_apart_from_a_stage
// =============================================================================
use std::f64::consts::PI;
use symbi::regimes::substrate_rmhd::RmhdSubstrateKernelSet3D;
use symbi::sim::evolve::KernelSet;
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_geometry::Cartesian;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::mhd_state::MhdPrim;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::rmhd::Rmhd;
use symbi_hydro::state::Prim;
use symbi_sim::stage::{
    FieldSet, Gate, HookPoint, Phase, PhaseKind, STAGE_PIPELINE, StageArgs, flux_operand_phases, flux_operand_unmet, fold_flux_with_its_operands,
    fold_flux_with_its_operands_of, fold_stage,
};
use symbi_xpu::{CpuSpace, HostMemory};

const N: [usize; 3] = [12, 12, 4];
const GAMMA: f64 = 5.0 / 3.0;

type Sim = SimState<Rmhd, 3, Cartesian, IdealGas<f64>, CpuSpace, HostMemory, f64>;
type Kernels = RmhdSubstrateKernelSet3D<HostMemory, f64>;

fn field(x: f64, y: f64) -> [f64; 3] {
    [0.3 + 0.1 * (2.0 * PI * y).sin(), 0.2 + 0.1 * (2.0 * PI * x).sin(), 0.1]
}

/// a periodic box of a sheared, magnetized relativistic gas, recovered and ghost-filled
fn primed() -> (Sim, Kernels) {
    let dx = [1.0 / N[0] as f64, 1.0 / N[1] as f64, 1.0 / N[2] as f64];
    let sim = Sim::build(Rmhd, IdealGas { gamma: GAMMA }, Cartesian)
        .cells(N)
        .spacing(dx)
        .boundaries(Boundaries::uniform(BoundaryType::Periodic))
        .cfl(0.3)
        .allocate()
        .expect("a periodic box")
        .set_initial(|[x, y, _z]| {
            let b = field(x, y);
            MhdPrim::new(
                Prim::adiabatic(
                    Density(1.0 + 0.2 * (2.0 * PI * x).sin()),
                    Tensor::new([0.1 * (2.0 * PI * y).cos(), 0.1 * (2.0 * PI * x).sin(), 0.05]),
                    Pressure(1.0 + 0.1 * (2.0 * PI * y).sin()),
                ),
                Tensor::new(b),
            )
        })
        .seed_faces(|axis, [x, y, _z]| field(x, y)[axis])
        .build();
    let kernels = Kernels::new(GAMMA, 0.3, 1.0, &sim.geom.allocated);
    kernels.c2p(&sim);
    kernels.ghost_fill(&sim);
    kernels.snapshot(&sim);
    (sim, kernels)
}

/// the density and energy fluxes along every axis over the interior, as bits
fn flux_bits(sim: &Sim) -> Vec<u64> {
    (0..3)
        .flat_map(|dd| [&sim.fields.flux[dd].den, sim.fields.flux[dd].nrg.as_ref().expect("flux.nrg")])
        .flat_map(|held| sim.geom.interior.iter().map(|cc| held.view().at(cc).to_bits()).collect::<Vec<_>>())
        .collect()
}

/// every per-cell wave speed of the store set to `value`, ghosts included
fn overwrite_speeds(sim: &Sim, value: f64) {
    let mhd = sim.fields.mhd.as_ref().expect("a magnetized store");
    for held in mhd.wave_speed_l.iter().chain(mhd.wave_speed_r.iter()) {
        for cc in sim.geom.allocated.iter() {
            held.set(cc, value);
        }
    }
}

/// every per-cell wave speed the store holds, ghosts included, as bits
fn speed_bits(sim: &Sim) -> Vec<u64> {
    let mhd = sim.fields.mhd.as_ref().expect("a magnetized store");
    mhd.wave_speed_l
        .iter()
        .chain(mhd.wave_speed_r.iter())
        .flat_map(|held| sim.geom.allocated.iter().map(|cc| held.view().at(cc).to_bits()).collect::<Vec<_>>())
        .collect()
}

/// the words of the refusal `act` ends in
fn refusal(act: impl FnOnce()) -> String {
    let refused = std::panic::catch_unwind(std::panic::AssertUnwindSafe(act));
    refused.expect_err("the fold ran").downcast_ref::<String>().cloned().unwrap_or_default()
}

/// the fluxes the flux phase of a stage opened on the primed state holds as its hook fires
fn the_stages_fluxes() -> Vec<u64> {
    let (sim, kernels) = primed();
    let args = StageArgs { dt: 0.2 / N[0] as f64, a0: 0.0, ac: 1.0, stage: 0, n_stages: 1, injection_weight: 1.0, allow_elision: true, exit_fraction: 1.0 };
    let mut seen = None;
    let _ = fold_stage(&*sim, &kernels, args, &mut |point: HookPoint| {
        if point == HookPoint::AfterFlux {
            seen = Some(flux_bits(&sim));
        }
    });
    seen.expect("the stage fired its hook after the flux")
}

#[test]
fn a_flux_apart_from_a_stage_is_the_stages_flux_whatever_its_operands_held() {
    let stage = the_stages_fluxes();
    assert!(stage.iter().any(|bits| f64::from_bits(*bits) != 0.0), "the stage's fluxes are all zero; the comparison is empty");

    // the premise: this flux reads the wave speeds, so the kernel run alone over other speeds
    // computes other fluxes
    let (sim, kernels) = primed();
    overwrite_speeds(&sim, 0.0);
    for dd in 0..3 {
        kernels.flux(&sim, dd);
    }
    let alone = flux_bits(&sim);
    let unlike = alone.iter().zip(&stage).filter(|(a, b)| a != b).count();
    assert!(unlike > stage.len() / 4, "the flux run alone over zeroed speeds differs from the stage's in {unlike} of {} values; the flux does not depend on them here", stage.len());

    for value in [0.0, f64::NAN] {
        let (sim, kernels) = primed();
        overwrite_speeds(&sim, value);
        fold_flux_with_its_operands(&*sim, &kernels);
        let apart = flux_bits(&sim);
        let unlike = apart.iter().zip(&stage).filter(|(a, b)| a != b).count();
        assert_eq!(unlike, 0, "over speeds overwritten with {value}, the flux apart from a stage differs from the stage's in {unlike} of {} values", stage.len());
    }
}

#[test]
fn the_producers_of_a_flux_operand_are_read_from_the_pipeline_and_an_unknown_one_is_refused_by_name() {
    let names = |pipeline: &[Phase]| flux_operand_phases(pipeline).iter().map(|ph| ph.name).collect::<Vec<_>>();
    assert_eq!(names(STAGE_PIPELINE), vec!["wave_speeds"]);

    // a second producer ahead of the flux: a phase that writes the magnetic field the flux reads
    let at = STAGE_PIPELINE.iter().position(|ph| ph.kind == PhaseKind::Flux).unwrap();
    let canonical = || STAGE_PIPELINE.iter().map(|ph| Phase { name: ph.name, kind: ph.kind, reads: ph.reads, writes: ph.writes, gate: ph.gate }).collect::<Vec<_>>();
    let mut longer = canonical();
    longer.insert(at, Phase { name: "field_average", kind: PhaseKind::AxisEmf, reads: FieldSet::MAG, writes: FieldSet::MAG, gate: Gate::Always });
    assert_eq!(names(&longer), vec!["wave_speeds", "field_average"]);
    // a phase behind the flux, or one whose product the flux leaves unread, is no producer
    let mut behind = canonical();
    behind.insert(at + 1, Phase { name: "late_average", kind: PhaseKind::AxisEmf, reads: FieldSet::MAG, writes: FieldSet::MAG, gate: Gate::Always });
    behind.insert(at, Phase { name: "status_pass", kind: PhaseKind::AxisEmf, reads: FieldSet::PRIM, writes: FieldSet::STATUS, gate: Gate::Always });
    assert_eq!(names(&behind), vec!["wave_speeds"]);

    let (sim, kernels) = primed();
    overwrite_speeds(&sim, SENTINEL);
    let held = speed_bits(&sim);
    let said = refusal(|| fold_flux_with_its_operands_of(&longer, &*sim, &kernels));
    assert!(said.contains("'field_average'") && said.contains("the magnetic field"), "the refusal names neither the phase nor its product: {said:?}");
    // the speed pass, listed ahead of the refused producer, was left undispatched
    assert_eq!(speed_bits(&sim), held, "a producer ran ahead of the refusal");
    // the premise of that comparison: the canonical fold rewrites the speeds
    fold_flux_with_its_operands(&*sim, &kernels);
    assert_ne!(speed_bits(&sim), held, "the speed pass leaves the sentinel speeds; the comparison is empty");
}

/// a wave speed no state of the fixture produces
const SENTINEL: f64 = 7.0;

#[test]
fn a_producer_that_needs_an_earlier_producer_the_flux_leaves_unread_is_refused_by_name_ahead_of_dispatch() {
    // the canonical order holds no such chain: its one producer reads the recovered state
    assert!(flux_operand_unmet(STAGE_PIPELINE).is_none());

    // a speed pass that reads a recovery status, and a pass ahead of it that writes the status:
    // the flux reads the speeds and leaves the status unread
    let mut chained: Vec<Phase> = STAGE_PIPELINE.iter().map(|ph| Phase { name: ph.name, kind: ph.kind, reads: ph.reads, writes: ph.writes, gate: ph.gate }).collect();
    let speeds = chained.iter().position(|ph| ph.kind == PhaseKind::WaveSpeeds).unwrap();
    chained[speeds].reads = chained[speeds].reads.or(FieldSet::STATUS);
    chained.insert(speeds, Phase { name: "status_pass", kind: PhaseKind::AxisEmf, reads: FieldSet::PRIM, writes: FieldSet::STATUS, gate: Gate::Always });
    // the direct rule lists the speed pass alone, and the chain is named beside it
    assert_eq!(flux_operand_phases(&chained).iter().map(|ph| ph.name).collect::<Vec<_>>(), vec!["wave_speeds"]);
    let (producer, earlier) = flux_operand_unmet(&chained).expect("the speed pass reads what the status pass writes");
    assert_eq!((producer.name, earlier.name), ("wave_speeds", "status_pass"));

    let (sim, kernels) = primed();
    overwrite_speeds(&sim, SENTINEL);
    let held = speed_bits(&sim);
    let said = refusal(|| fold_flux_with_its_operands_of(&chained, &*sim, &kernels));
    assert!(said.contains("'wave_speeds'") && said.contains("'status_pass'"), "the refusal names the chain's two phases: {said:?}");
    assert_eq!(speed_bits(&sim), held, "the speed pass ran over a status its producer never wrote");

    // the status pass placed behind the speed pass is no producer of it
    let mut behind: Vec<Phase> = STAGE_PIPELINE.iter().map(|ph| Phase { name: ph.name, kind: ph.kind, reads: ph.reads, writes: ph.writes, gate: ph.gate }).collect();
    behind[speeds].reads = behind[speeds].reads.or(FieldSet::STATUS);
    behind.insert(speeds + 1, Phase { name: "status_pass", kind: PhaseKind::AxisEmf, reads: FieldSet::PRIM, writes: FieldSet::STATUS, gate: Gate::Always });
    assert!(flux_operand_unmet(&behind).is_none());
}
