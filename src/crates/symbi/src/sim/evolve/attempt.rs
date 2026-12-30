// =============================================================================
// attempt.rs
//
// execute a single trial step.
//
// usage:
//   cargo check -p symbi
// =============================================================================

use symbi_algebra::OrderedNumeric;
use symbi_carrier::Scalar;
use super::{
    Eos, ExecutionSpace, FieldStore, KernelSet, MemoryStorage, Metric, Regime, SimStateGeneric,
    StageFreezes, StageStorage, StepPlan, bind_stage_motion, prof,
};

use symbi_sim::stage::{StageArgs, StageOutcome, fold_stage};

// stage-local scratch becomes persistent only after the root guard
// accepts the whole step. an abandoned attempt can reuse the scratch.
pub(super) trait Stages<const D: usize, const DOF: usize, Mem: MemoryStorage, K, Sc: Scalar + OrderedNumeric> {
    fn run(
        &mut self,
        store: &FieldStore<D, DOF, Mem, Sc>,
        kernels: &K,
        args: StageArgs,
    ) -> symbi_xpu::Result<StageOutcome>;
    fn accept(&mut self) {}
}

pub(super) struct Ordinary;

impl<const D: usize, const DOF: usize, Mem: MemoryStorage, Sc: Scalar + OrderedNumeric, K: KernelSet<D, DOF, Mem, Sc>>
    Stages<D, DOF, Mem, K, Sc> for Ordinary
{
    fn run(
        &mut self,
        store: &FieldStore<D, DOF, Mem, Sc>,
        kernels: &K,
        args: StageArgs,
    ) -> symbi_xpu::Result<StageOutcome> {
        Ok(fold_stage(store, kernels, args, &mut |_| {}))
    }
}

pub(super) fn step<R, const D: usize, const DOF: usize, M, E, S, Mem, Sc, K>(
    sim: &mut SimStateGeneric<R, D, DOF, M, E, S, Mem, Sc>,
    k: &K,
    mut freezes: Option<&mut StageFreezes>,
    stages: &mut impl Stages<D, DOF, Mem, K, Sc>,
) -> symbi_xpu::Result<bool>
where
    Sc: Scalar + OrderedNumeric,
    R: Regime<Sc, D>,
    M: Metric<Sc, D> + Copy,
    E: Eos<Sc>,
    S: ExecutionSpace,
    Mem: MemoryStorage,
    K: KernelSet<D, DOF, Mem, Sc>,
{
    let plan = StepPlan::new(sim.timestepping.stages(), StageStorage::ReuseStepEntry);
    // snapshot u^n once for multi-stage schemes (RK2/RK3 corrector reads it with a0>0).
    // forward-Euler (n=1, a0=0) reads u_n only at zero weight, so the snapshot
    // write is pure bandwidth waste. RMHD additionally saves bcell -> bcell_n for the
    // CT magnetic-energy correction in the corrector — same logic applies (Euler skips
    // the corrector and the bcell_n read entirely). regime kernel-sets stay branch-free
    // internally; the evolve loop is the single place to gate this.
    if plan.needs_step_snapshot() {
        prof("snapshot", || k.snapshot(sim));
    }
    if sim.has_tracers() {
        symbi_sim::tracers::snapshot_transport_state(sim.host_mut_only("tracer transport"));
    }
    if sim.continuous_tracers.is_some() {
        let sim = sim.host_mut_only("continuous tracer transport");
        let geometry = sim.geom.block_geometry_at::<Sc, _>(sim.physics.metric);
        symbi_sim::tracers::begin_ito_transport_store(&mut sim.store, &geometry)
            .unwrap_or_else(|detail| panic!("ito transport initialization: {detail}"));
    }
    // homologous mesh motion: each stage's dispatches bind geometry / grid-velocity
    // scalars from sim.motion, so a stage must see a(t) at its shu-osher entry time
    // (the time of its input state — the same clock the amr cf ghosts use). a is
    // restored afterward; the canonical step advance lives in the caller. on a
    // static mesh the restore assigns a_n back to itself, a no-op.
    let motion_n = sim.motion;
    let a_n = motion_n.a;
    let mut injection_ledger = std::collections::BTreeMap::new();
    for planned in plan.stages(sim.dt) {
        let stage = planned.spec();
        bind_stage_motion(sim, planned, a_n);
        // fold the stage pipeline. each phase's semantics, in execution order:
        //  - snapshot_stage: cons captured before godunov overwrites it, so the additive source pass
        //    evaluates S at the stage input (the state the fused stage uses).
        //  - wave_speeds: materialize per-cell speeds on the current prim (RMHD quartic ->
        //    wave_speed_l/r) so flux reads them; no-op for inline-speed regimes.
        //  - godunov/source_apply/body_source share the SSP stage weight `ac*dt` (Euler ac=1
        //    -> dt; RK2 corrector ac=0.5 -> 0.5*dt, the RK2-consistent 0.5*dt*(S^n + S*)).
        // stage entry: cons + prim are current (init c2p+ghost, or the prior stage's tail).
        //
        // at the first stage of a multi-stage scheme the `snapshot` above wrote `cons -> u_n` and
        // nothing has touched cons since, so u_n already holds the stage input. flag it and skip the
        // `snapshot_stage` copy — `stage_input()` binds u_n for this stage. forward-Euler (n == 1)
        // takes no snapshot, so u_n is stale there and the copy stands.
        let outcome = stages.run(&sim.store, k, planned.args)?;
        if outcome == symbi_sim::stage::StageOutcome::RetryStep {
            sim.motion = motion_n;
            return Ok(true);
        }
        if let Some(freezes) = freezes.as_deref_mut() {
            freezes.stage(stage.index);
        }
        symbi_sim::stage::fold_stage_excision(&[&*sim], &[k], &mut symbi_sim::stage::SingleGridStep)
            .unwrap_or_else(|e| panic!("{e}"));
        if sim.has_tracers() {
            crate::regimes::substrate_gpu::device_sync::<Mem>();
            let sim = sim.host_mut_only("tracer transport");
            if sim.continuous_tracers.is_some() {
                let geometry = sim.geom.block_geometry_at::<Sc, _>(sim.physics.metric);
                symbi_sim::tracers::accumulate_ito_transport_stage_store(
                    &mut sim.store,
                    &geometry,
                    stage.ac,
                )
                .unwrap_or_else(|detail| panic!("ito transport accumulation: {detail}"));
            }
            let mut injections = symbi_sim::tracers::boundary_injection_transfers(sim);
            injections.extend(symbi_sim::tracers::source_injection_transfers(
                sim, stage.a0, stage.ac,
            ));
            symbi_sim::tracers::fold_injection_ledger(&mut injection_ledger, injections, stage.ac);
            if sim.tracers.is_some() {
                prof("tracers", || {
                    symbi_sim::tracers::advance_stage_mass_transport(
                        sim,
                        stage.a0,
                        stage.ac,
                        stage.index,
                    )
                    .unwrap_or_else(|detail| panic!("tracer transport: {detail}"))
                });
            }
        }
    }
    if sim.tracers.is_some() {
        symbi_sim::tracers::spawn_boundary_injection(sim.host_mut_only("tracer transport"), injection_ledger.clone())
            .unwrap_or_else(|detail| panic!("tracer boundary injection: {detail}"));
    }
    if sim.continuous_tracers.is_some() {
        let sim = sim.host_mut_only("continuous tracer transport");
        let geometry = sim.geom.block_geometry_at::<Sc, _>(sim.physics.metric);
        let layout = symbi_sim::tracers::TransportLayout::single(&sim.geom.interior);
        symbi_sim::tracers::materialize_ito_coefficients_store(&mut sim.store, &geometry)
            .unwrap_or_else(|detail| panic!("ito coefficient materialization: {detail}"));
        symbi_sim::tracers::fill_ito_coefficient_boundaries_host(
            sim.ito_coefficients
                .as_ref()
                .expect("ito coefficients were materialized"),
            &sim.geom,
            sim.boundaries,
        )
        .unwrap_or_else(|detail| panic!("ito coefficient boundaries: {detail}"));
        let mut tracers = sim
            .continuous_tracers
            .take()
            .expect("continuous tracers remain attached through the hydro step");
        let coefficients = sim
            .ito_coefficients
            .as_ref()
            .expect("ito coefficients were materialized");
        let (scale_start, scale_end, offset_start, offset_end) =
            symbi_sim::tracers::continuous_tracer_mesh_step(&sim.store, sim.dt);
        symbi_sim::tracers::advance_continuous_tracers(
            &mut tracers,
            coefficients,
            &sim.geom,
            scale_start,
            scale_end,
            offset_start,
            offset_end,
            sim.dt,
        )
        .unwrap_or_else(|detail| panic!("ito tracer advancement: {detail}"));
        let bounds = symbi_sim::tracers::map_continuous_tracer_bounds(
            symbi_sim::tracers::partition_physical_bounds(&sim.geom),
            scale_end,
            offset_end,
        );
        symbi_sim::tracers::apply_continuous_boundaries_host(&mut tracers, bounds, sim.boundaries)
            .unwrap_or_else(|detail| panic!("ito tracer boundaries: {detail}"));
        sim.continuous_tracers = Some(tracers);
        symbi_sim::tracers::spawn_continuous_boundary_injection_store(
            &mut sim.store,
            &geometry,
            layout,
            injection_ledger,
        )
        .unwrap_or_else(|detail| panic!("continuous tracer boundary injection: {detail}"));
    }
    sim.motion = motion_n;
    Ok(false)
}
