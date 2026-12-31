// =============================================================================
// evolve.rs
//
// kernel-native evolution driver. the entire timestep is sequenced through
// KernelSet trait methods — zero direct field access from the driver.
//
// all source terms (gravity, geometric) are fused into the godunov kernels.
// no separate source passes. no source fields. one kernel per operation.
//
// usage:
//   let kernels = IsoSubstrateKernelSet::<HostMemory, f64, 1>::new(cs, 0.4, &alloc);
//   evolve(&mut sim, &kernels, t_final)?;
// =============================================================================

mod coupled;
pub use coupled::admission as coupled_admission;
pub use coupled::{CoupledHierarchy, CoupledLaunch, CoupledRk3, CoupledSample, CoupledTiles, CoupledWorker, PredictionCounts, evolve_coupled};

mod attempt;
use symbi_algebra::OrderedNumeric;
use symbi_carrier::Scalar;
use attempt::{Ordinary, Stages, step};

mod diagnostics;
pub(crate) use diagnostics::c2p_status;
use diagnostics::{report_first_nonfinite_cell, emit_trace_neighborhood};

mod record;
use record::{StageFreezes, Recording, policy_error};
pub use record::DepletionPolicy;

use crate::sim::state::*;

use symbi_geometry::Metric;

use symbi_hydro::eos::Eos;

use symbi_hydro::regime::Regime;

use symbi_xpu::{ExecutionSpace, MemorySpace, MemoryStorage};

// the KernelSet trait lives at the sim<->substrate seam; the driver only consumes
// the contract. re-exported so the `sim::evolve::KernelSet` path
// resolves for downstream callers.
pub use crate::sim::substrate_seam::KernelSet;

// shared driver primitives (dt guard, stage bookkeeping, profiler, body coupling) live in the
// sim-state core so the AMR driver shares them dry. the public profiler API is
// re-exported at the `sim::evolve::` path for the bench examples.
use crate::sim::driver::{
    Publication, advance_state_clock, book_horizon_receipt, evolve_bodies, horizon_request,
    StageStorage, StepPlan, bind_stage_motion, local_timestep, march_local, prof,
};

use symbi_sim::step_transaction::{RootAttempt, take_root_step_report};

use symbi_sim::timestep_record::{
    CANDIDATE_CAPACITY, Depletion, DepletionSource, NoDepletion, ReservoirConditions, STAGE_CAPACITY, StageCondition, StepLimit, StepRecord,
    TimestepCandidates, TimestepRecord,
};

pub use crate::sim::driver::{
    check_dt, report_covered, report_halo_scratch_allocated_peak, report_halo_scratch_peak, report_halo_startup, report_halo_traffic, report_halo_transfers, report_phase_calls, report_profile, reset_profile,
};

// =============================================================================
// evolution driver
// =============================================================================

pub fn evolve<R, const D: usize, const DOF: usize, M, E, S, Mem, Sc>(
    sim: &mut SimStateGeneric<R, D, DOF, M, E, S, Mem, Sc>,
    kernels: &impl KernelSet<D, DOF, Mem, Sc>,
    t_final: f64,
) -> symbi_xpu::Result<()>
where
    Sc: Scalar + OrderedNumeric,
    R: Regime<Sc, D>,
    M: Metric<Sc, D> + Copy + Send + Sync,
    E: Eos<Sc> + Send + Sync,
    S: ExecutionSpace,
    Mem: MemoryStorage + Sync,
{
    evolve_with_callback(sim, kernels, t_final, u64::MAX, |_| {})
}

// advance the sim by a single step at a caller-supplied dt. `evolve` hides the per-step
// sequence inside its run-to-completion loop; the decomposition / spmd drivers need
// per-step control so a shared dt + inter-subdomain halo exchange can be interleaved
// between steps. prim + cons must be current at entry (prime with
// c2p + ghost_fill once before the first call), same contract as the internal stage loop.
pub fn step_once<R, const D: usize, const DOF: usize, M, E, S, Mem, Sc>(
    sim: &mut SimStateGeneric<R, D, DOF, M, E, S, Mem, Sc>,
    kernels: &impl KernelSet<D, DOF, Mem, Sc>,
    dt: f64,
) where
    Sc: Scalar + OrderedNumeric,
    R: Regime<Sc, D>,
    M: Metric<Sc, D> + Copy,
    E: Eos<Sc>,
    S: ExecutionSpace,
    Mem: MemoryStorage,
{
    // the per-step driver opens no projection-ledger scope; its callers advance
    // the clock and own the step boundary, so a projection here books nothing.
    let (guard, time) = (sim.retry_guard, sim.time);
    let mut attempt = GridAttempt {
        sim,
        kernels,
        restorable: false,
        freezes: None,
        stage: &mut Ordinary,
    };
    if let Err(halt) = take_root_step_report(&mut attempt, &guard, dt, time).expect("ordinary stages").into_result() {
        panic!("{}", halt.detail());
    }
}

/// the attempts of one standalone single-grid step: the retry snapshot when the step can end in
/// a restore, the stage sequence, and the restore of the fields, clock and tracer transport
struct GridAttempt<'s, 'k, R, const D: usize, const DOF: usize, M, E, S, Mem, Sc, K, F>
where
    Sc: Scalar + OrderedNumeric,
    R: Regime<Sc, D>,
    M: Metric<Sc, D> + Copy,
    E: Eos<Sc>,
    S: ExecutionSpace,
    Mem: MemoryStorage,
    K: KernelSet<D, DOF, Mem, Sc>,
    F: Stages<D, DOF, Mem, K, Sc>,
{
    sim: &'s mut SimStateGeneric<R, D, DOF, M, E, S, Mem, Sc>,
    kernels: &'k K,
    stage: &'s mut F,
    restorable: bool,
    freezes: Option<&'s mut StageFreezes>,
}

impl<R, const D: usize, const DOF: usize, M, E, S, Mem, Sc, K, F> RootAttempt for GridAttempt<'_, '_, R, D, DOF, M, E, S, Mem, Sc, K, F>
where
    Sc: Scalar + OrderedNumeric,
    R: Regime<Sc, D>,
    M: Metric<Sc, D> + Copy,
    E: Eos<Sc>,
    S: ExecutionSpace,
    Mem: MemoryStorage,
    K: KernelSet<D, DOF, Mem, Sc>,
    F: Stages<D, DOF, Mem, K, Sc>,
{
    type Error = symbi_xpu::XpuError;

    fn rejectable(&mut self) -> bool {
        self.kernels.fofc_active()
    }

    fn capture(&mut self, dt: f64, restorable: bool) -> Result<(), Self::Error> {
        self.sim.dt = dt;
        self.restorable = restorable;
        if let Some(freezes) = self.freezes.as_deref_mut() {
            freezes.attempt();
        }
        if restorable {
            prof("snapshot_retry", || self.kernels.snapshot_retry(self.sim));
        }
        Ok(())
    }

    fn run(&mut self, _dt: f64) -> Result<bool, Self::Error> {
        match step(self.sim, self.kernels, self.freezes.as_deref_mut(), self.stage) {
            Ok(retry) => Ok(!retry),
            Err(error) => {
                if self.restorable {
                    self.restore()?;
                }
                Err(error)
            }
        }
    }

    fn evidence(&mut self, rejections: u32) -> Vec<String> {
        symbi_sim::retry_guard::take_evidence(self.sim, "grid", rejections)
    }

    fn restore(&mut self) -> Result<(), Self::Error> {
        assert!(self.restorable, "a step restored from an incomplete capture");
        self.kernels.restore_step(self.sim);
        self.sim.reset_state_clock();
        symbi_sim::tracers::restore_transport_state(&mut self.sim.store);
        Ok(())
    }

    fn contains_panics(&self) -> bool {
        // the single grid restores fields and tracer transport alone, so a panicked attempt ends
        // at its restored entry only where the snapshot covers the store's whole state
        self.kernels.rollback_snapshot_is_complete(self.sim)
    }

    fn severe_streak(&mut self) -> u32 {
        self.sim.severe_streak
    }

    fn set_severe_streak(&mut self, streak: u32) {
        self.sim.severe_streak = streak;
    }
}

pub fn evolve_with_callback<R, const D: usize, const DOF: usize, M, E, S, Mem, Sc>(
    sim: &mut SimStateGeneric<R, D, DOF, M, E, S, Mem, Sc>,
    kernels: &impl KernelSet<D, DOF, Mem, Sc>,
    t_final: f64,
    interval: u64,
    mut callback: impl FnMut(&SimStateGeneric<R, D, DOF, M, E, S, Mem, Sc>),
) -> symbi_xpu::Result<()>
where
    Sc: Scalar + OrderedNumeric,
    R: Regime<Sc, D>,
    M: Metric<Sc, D> + Copy + Send + Sync,
    E: Eos<Sc> + Send + Sync,
    S: ExecutionSpace,
    Mem: MemoryStorage + Sync,
{
    march(
        sim, kernels, t_final, interval, |sim, _, _| {
            callback(sim);
            std::ops::ControlFlow::Continue(())
        },
        None::<Recording<'_, NoDepletion>>, &mut Ordinary,
    )
}

/// book each accepted step and its depletion conditions using the ordinary CFL step.
pub fn evolve_recorded<R, const D: usize, const DOF: usize, M, E, S, Mem, Sc, P>(
    sim: &mut SimStateGeneric<R, D, DOF, M, E, S, Mem, Sc>,
    kernels: &impl KernelSet<D, DOF, Mem, Sc>,
    t_final: f64,
    drains: &P,
    record: &mut TimestepRecord,
) -> symbi_xpu::Result<()>
where
    Sc: Scalar + OrderedNumeric,
    R: Regime<Sc, D>,
    M: Metric<Sc, D> + Copy + Send + Sync,
    E: Eos<Sc> + Send + Sync,
    S: ExecutionSpace,
    Mem: MemoryStorage + Sync,
    P: DepletionSource<D, DOF, Mem, Sc>,
{
    evolve_with_depletion_policy(sim, kernels, t_final, drains, DepletionPolicy::Record, record)
}

/// march to `t_final` as `evolve` does and book every accepted step into the run's `record`: its
/// size and limit, the labeled cfl limits it was chosen from, the stage condition of each
/// reservoir `drains` depletes, the cells each stage of the accepted attempt froze, and the
/// attempts rejected before it. under `DepletionPolicy::Record` the step is chosen from the cfl
/// limits alone, so the march takes the steps `evolve` takes, bit for bit, and the reservoir
/// conditions are recorded beside them; under `DepletionPolicy::Limit` each scaled bound joins
/// the cfl limits. the freeze acts book into a guard scope this call opens on its thread for the
/// duration of the march.
pub fn evolve_with_depletion_policy<R, const D: usize, const DOF: usize, M, E, S, Mem, Sc, P>(
    sim: &mut SimStateGeneric<R, D, DOF, M, E, S, Mem, Sc>,
    kernels: &impl KernelSet<D, DOF, Mem, Sc>,
    t_final: f64,
    drains: &P,
    policy: DepletionPolicy,
    record: &mut TimestepRecord,
) -> symbi_xpu::Result<()>
where
    Sc: Scalar + OrderedNumeric,
    R: Regime<Sc, D>,
    M: Metric<Sc, D> + Copy + Send + Sync,
    E: Eos<Sc> + Send + Sync,
    S: ExecutionSpace,
    Mem: MemoryStorage + Sync,
    P: DepletionSource<D, DOF, Mem, Sc>,
{
    if let DepletionPolicy::Limit { fraction, .. } = policy
        && !(fraction > 0.0 && fraction < 1.0)
    {
        return Err(policy_error(format!("the depletion step fraction {fraction:e} lies outside (0, 1)")));
    }
    let _guards = symbi_sim::guard_ledger::open_scope();
    let recording = Recording { record, drains, policy, taken: 0, freezes: StageFreezes::default() };
    march(sim, kernels, t_final, u64::MAX, |_, _, _| std::ops::ControlFlow::Continue(()), Some(recording), &mut Ordinary)
}

fn march<R, const D: usize, const DOF: usize, M, E, S, Mem, Sc, P, K, T>(
    sim: &mut SimStateGeneric<R, D, DOF, M, E, S, Mem, Sc>,
    kernels: &K,
    t_final: f64,
    interval: u64,
    mut callback: impl FnMut(&SimStateGeneric<R, D, DOF, M, E, S, Mem, Sc>, &T, Publication) -> std::ops::ControlFlow<()>,
    mut recording: Option<Recording<'_, P>>,
    stage: &mut T,
) -> symbi_xpu::Result<()>
where
    Sc: Scalar + OrderedNumeric,
    R: Regime<Sc, D>,
    M: Metric<Sc, D> + Copy + Send + Sync,
    E: Eos<Sc> + Send + Sync,
    S: ExecutionSpace,
    Mem: MemoryStorage + Sync,
    P: DepletionSource<D, DOF, Mem, Sc>,
    K: KernelSet<D, DOF, Mem, Sc>,
    T: Stages<D, DOF, Mem, K, Sc>,
{
    kernels.prepare_standalone(sim)?;
    // mesh motion is supported for single-grid hydro: homologous expansion on any geometry
    // (curvilinear scales the radial axis), and uniform translation on cartesian axis 0 (`a` is
    // unused there and must stay 1). immersed bodies and the mhd substrates need a comoving-
    // field convention still pending in the kernels.
    if sim.motion.a_dot != 0.0 || sim.motion.a != 1.0 {
        // homologous expansion multiplies every coordinate by one a(t), so a graded axis stays
        // graded with its ratios untouched -- `kernel_geom` scales the axis's face-0 start and
        // leaves its shape parameter comoving, which for a log axis maps
        // face(i) = start 10^(i s) -> a face(i). uniform translation is a different motion: it
        // shifts the axis while scaling multiplies it; a shifted graded axis takes on a shape
        // distinct from any rescaling of itself, so the comoving shape parameter applies only
        // under scaling.
        assert!(
            sim.motion.homologous || sim.geom.maps.is_none(),
            "mesh motion: uniform translation needs uniform spacing (a translated graded axis is \
             not a rescaling of itself)"
        );
        if !sim.motion.homologous {
            assert!(
                sim.motion.a == 1.0,
                "mesh motion: uniform translation does not scale (keep a = 1)"
            );
            assert!(
                sim.geom.coords == symbi_geometry::Geometry::Cartesian,
                "mesh motion: uniform translation is cartesian-only"
            );
        }
        assert!(
            !sim.has_bodies(),
            "mesh motion: immersed bodies are not wired"
        );
        assert!(
            sim.fields.mhd.is_none(),
            "mesh motion: the mhd substrates are not wired (comoving-field convention pending)"
        );
    }

    // MHD setup guardrail: constrained transport evolves the staggered face B (`bface`) as the
    // divergence-free ground truth, so an unseeded run leaves the CT integrating garbage faces —
    // the classic first-MHD-run mistake (seeding cell-centered B via seed_cell/seed_cells alone
    // leaves the faces uninitialized). fail early + actionably here; otherwise the run marches to
    // a deep c2p/dt panic. one-time check at entry (zero per-step cost); every real MHD IC sets
    // the flag via seed_face.
    if let Some(mhd) = sim.fields.mhd.as_ref() {
        assert!(
            mhd.bface_initialized
                .load(std::sync::atomic::Ordering::Relaxed),
            "evolve: this MHD sim's staggered face B is un-seeded (bface_initialized = false). \
             seed the face-normal B before evolve — `sim.seed_face(d, b0)` or \
             `sim.seed_face_with(d, |x| ..)` for each face axis d (these set the flag) — so the \
             constrained transport has a div-free ground truth. seed_cell/seed_cells set only the \
             CELL-centered B; for a genuinely zero-field run call `sim.seed_face(d, 0.0)` explicitly."
        );
    }

    kernels.c2p(sim);
    kernels.ghost_fill(sim);

    // every c2p step is a
    // sum-reduction over per-cell error codes; nonzero means at least one
    // cell failed inversion. on failure, panic with the decoded error code:
    // this check stops NaN cons at the source, before it can spread silently
    // through the run and land in a checkpoint as invalid state.
    let initial_err = c2p_status(sim);
    if initial_err.is_err() {
        return Err(symbi_xpu::XpuError {
            operation: "evolve",
            code: -1,
            detail: format!(
                "c2p failed on initial conditions at iter {} (time {:.4e}): {}",
                sim.iteration, sim.time, initial_err
            ),
        });
    }

    // optional per-iter trace of a single cell to localize CPU-vs-GPU
    // numerical divergence. set SYMBI_TRACE_CELL="i,j" (2D) or "i,j,k" (3D).
    // each iter writes one line to stderr: iter,time,den,mom0,mom1[,mom2],
    // nrg,bcell0,bcell1[,bcell2]. redirect stderr to file on both backends
    // and `diff` to find the first iter that disagrees.
    let trace_coord: Option<[isize; D]> = std::env::var("SYMBI_TRACE_CELL").ok().and_then(|s| {
        let parts: Vec<isize> = s.split(',').filter_map(|x| x.trim().parse().ok()).collect();
        if parts.len() == D {
            Some(std::array::from_fn(|i| parts[i]))
        } else {
            eprintln!(
                "SYMBI_TRACE_CELL: expected {} comma-separated ints, got {:?}",
                D, parts
            );
            None
        }
    });
    if let Some(c) = trace_coord {
        eprintln!("SYMBI_TRACE: tracing cell {:?} +/- 1 neighborhood", c);
        emit_trace_neighborhood(sim.host_only("the cell trace"), c);
    }

    // the projection ledger opens its scope on the backend's tile driver, not
    // this standalone single-grid driver; a run here books no ledger evidence.
    let limiting = matches!(recording.as_ref().map(|r| r.policy), Some(DepletionPolicy::Limit { .. }));
    // the observer sees the committed integrator state at the same clock as
    // the fields, including the compensation used by the next corrector.
    let advance = |state: &mut (&mut SimStateGeneric<R, D, DOF, M, E, S, Mem, Sc>, &mut T), remaining: f64| {
        let (sim, stage) = (&mut *state.0, &mut *state.1);
        // a recording march states the cfl limits with their labels and folds them as `cfl` does,
        // and evaluates the stage condition of each depleted reservoir beside them
        let (cfl, selected, limits) = match recording.as_ref() {
            None => (prof("cfl", || kernels.cfl(sim)), None, None),
            Some(recording) => {
                if let DepletionPolicy::Limit { max_steps, .. } = recording.policy
                    && recording.taken >= max_steps
                {
                    return Err(policy_error(format!(
                        "the limited march spent its budget of {max_steps} steps at iter {} (time {:.4e}) before its final time {t_final:.4e}",
                        sim.iteration, sim.time
                    )));
                }
                let mut candidates = prof("cfl", || kernels.cfl_candidates(sim));
                let cfl = candidates.folded().expect("a kernel set states at least one cfl limit");
                let (conditions, selected) = prof("depletion", || recording.limits(sim, &mut candidates))?;
                (cfl, selected, Some((candidates, conditions)))
            }
        };
        let chosen = std::iter::once(cfl).chain(selected);
        let agreed = match local_timestep(chosen, sim.max_dt, remaining) {
            Ok(agreed) => agreed,
            Err(bad) => {
                let (iter, time) = (sim.iteration, sim.time);
                let err = symbi_xpu::XpuError {
                    operation: "evolve",
                    code: -1,
                    detail: format!(
                        "evolve: invalid CFL candidate {} = {:e} at iter {iter} (time {time:.4e}); state went NaN/inf",
                        bad.index, bad.value
                    ),
                };
                // terminal NaN/inf cascade only: name the first bad cell before returning. one-time
                // host scan confined to the failure boundary, off the happy path entirely (see report fn).
                crate::regimes::substrate_gpu::device_sync::<Mem>();
                if let Some(host) = sim.host() {
                    let _ = report_first_nonfinite_cell(host);
                }
                return Err(err);
            }
        };
        // the step transaction, its sustained-reduction guard decided before the step is published
        // to the callback
        let (guard, time) = (sim.retry_guard, sim.time);
        let freezes = recording.as_mut().map(|recording| &mut recording.freezes);
        let mut attempt = GridAttempt {
            sim: &mut *sim,
            kernels,
            restorable: false,
            freezes,
            stage: &mut *stage,
        };
        let report = take_root_step_report(&mut attempt, &guard, agreed.dt, time)?;
        let rejected = report.rejected;
        let dt = report.into_result().map_err(|halt| {
            let detail = if limiting && matches!(halt, symbi_sim::step_transaction::StepHalt::Timestep { .. }) {
                format!("{} at iter {}", halt.detail(), sim.iteration)
            } else {
                halt.detail().to_string()
            };
            symbi_xpu::XpuError { operation: "evolve", code: -1, detail }
        })?;
        stage.accept();
        if let (Some(recording), Some((candidates, conditions))) = (recording.as_mut(), limits) {
            let stages = sim.timestepping.stages().len();
            recording.record.book(StepRecord {
                time,
                dt,
                limit: StepLimit::from_agreement(agreed, remaining, rejected, &candidates),
                candidates,
                conditions,
                frozen: recording.freezes.counts,
                stages,
                rejected,
            });
            recording.taken += 1;
        }
        // no per-step host-side scans: the `if !dt.is_finite()` check
        // above catches NaN/Inf cascades on the very next iteration
        // (NaN cons -> NaN wave speeds -> NaN dt -> panic). a per-cell host
        // scan of c2p_error + cons.den costs ~1.3 ms/step on unified memory
        // via page-faults, which dominates step time.
        //
        // the cfl scalar readback is the sole GPU->CPU roundtrip during
        // computation; all per-cell validation either runs on device or is
        // skipped entirely.

        // the scale factor advances for homologous expansion only; uniform
        // translation keeps a = 1 (the offset is a_dot * time, derivable).
        advance_state_clock(sim, dt);
        if sim.has_tracers() {
            let sim = sim.host_mut_only("tracer transport");
            let geometry = sim.geom.block_geometry_at::<Sc, _>(sim.physics.metric);
            let layout = symbi_sim::tracers::TransportLayout::single(&sim.geom.interior);
            symbi_sim::tracers::refresh_derived_positions_store(&mut sim.store, &geometry, layout);
        }

        if let Some(c) = trace_coord {
            crate::regimes::substrate_gpu::device_sync::<Mem>();
            emit_trace_neighborhood(sim.host_only("the cell trace"), c);
        }

        // the post-step recipe once per step after the RK combination: the viscous
        // transport (the primitive velocity is current, each stage ends with c2p; inert when
        // inviscid), then horizon excision (the causally disconnected cells inside the excision
        // sphere overwritten with a zero-gradient outward primitive copy and a local conserved
        // rebuild, so the next step's stencils read bounded values at the rim; inert at zero
        // radius). one grid folds it in place.
        symbi_sim::stage::fold_post_step(
            &[&**sim],
            &[kernels],
            sim.dt,
            &mut symbi_sim::stage::SingleGridStep,
            |_| true,
        )
        .unwrap_or_else(|e| panic!("{e}"));
        // the post-step operators act on the accepted step, after its transaction committed: the
        // receipts they book become durable here, ahead of the step's callback, of the driver's
        // return and of the next attempt, whose rejection discards what is pending
        if symbi_sim::conservation_ledger::scope_is_open() {
            symbi_sim::conservation_ledger::step_commit();
        }

        // the GR horizon shell-flux accretion, once per step: the mass_flux / nrg_flux fields still
        // hold the last stage's flux, so a GPU Add-reduction of the boundary flux through the
        // diagnostic shell gives (mdot, edot) into the hole, booked onto the horizon body's ledger.
        if let Some((index, diagnostic_radius)) = horizon_request(sim) {
            let dt = sim.dt;
            let (mdot, edot) = symbi_sim::driver::horizon_partial_of(kernels, sim, diagnostic_radius).rates();
            book_horizon_receipt(sim, index, mdot, edot, dt);
        }

        if sim.has_bodies() {
            let accretion_density = if sim.has_tracers() {
                crate::regimes::substrate_gpu::device_sync::<Mem>();
                Some(symbi_sim::tracers::snapshot_accretion_density(sim.host_only("tracer accretion transport")))
            } else {
                None
            };
            // the IBM surface physics, once per step after the
            // full RK combination: applied inside the stage blend, a stage's
            // exponential removal is partially undone by the SSP convex
            // combination, but the receipt stays at its full pre-blend value —
            // the ledger then over-counts (RK2: 3/2x). post-step, receipt == removal exactly.
            prof("penalize", || kernels.penalize(sim, sim.dt));
            // a surface stack rescales the conserved state after the last stage's recovery, so
            // the stored primitives are recovered again from the penalized state: the next step's
            // reconstruction and a checkpoint at the step boundary read the drained gas.
            if sim.immersed.as_ref().is_some_and(|im| im.bodies.penalizes()) {
                prof("c2p", || kernels.c2p(sim));
                prof("ghost_fill", || kernels.ghost_fill(sim));
            }
            if symbi_sim::state::positivity_trace_enabled() {
                crate::regimes::substrate_gpu::device_sync::<Mem>();
                sim.host_only("the positivity trace").positivity_trace("step phase=penalize");
            }
            if let Some(density_before) = accretion_density.as_deref() {
                crate::regimes::substrate_gpu::device_sync::<Mem>();
                let sim = sim.host_mut_only("tracer accretion transport");
                symbi_sim::tracers::advance_accretion_transport(sim, density_before)
                    .unwrap_or_else(|detail| panic!("tracer accretion transport: {detail}"));
                if sim.continuous_tracers.is_some() {
                    let geometry = sim.geom.block_geometry_at::<Sc, _>(sim.physics.metric);
                    let layout = symbi_sim::tracers::TransportLayout::single(&sim.geom.interior);
                    let crossing_time = sim.time;
                    symbi_sim::tracers::advance_continuous_accretion_transport_store(
                        &mut sim.store,
                        &geometry,
                        layout,
                        density_before,
                        crossing_time,
                    )
                    .unwrap_or_else(|detail| {
                        panic!("continuous tracer accretion transport: {detail}")
                    });
                }
            }
            // backward feedback: reduce per-body force/torque/accreted-mass from the fluid into
            // the side-car diagnostics, then evolve_bodies consolidates + applies it
            // + advances the (prescribed) binary, and resets the accumulator for the next step.
            // only bodies whose dynamics consume the reduction pay for it (two-way
            // or accreting); a one-way fixed mass skips the full-domain sweep —
            // the same gate the hierarchy driver applies.
            let needs_fb = sim
                .immersed
                .as_ref()
                .is_some_and(|im| im.bodies.needs_feedback());
            if needs_fb {
                prof("body_feedback", || kernels.body_feedback(sim, sim.dt));
            }
            prof("body_motion", || evolve_bodies(sim));
        }

        // the registered binned reductions, at the tail of the accepted step: the stage
        // sequence has finished and the last stage ended in a conserved-to-primitive
        // recovery, so the primitives every census reads are the ones belonging to the
        // state at `sim.time`. sampling mid-stage would bin a partially advanced state.
        if !sim.censuses.is_empty() {
            symbi_substrate::census_sample::sample_censuses(
                sim.host_mut_only("census sampling"),
                symbi_substrate::census_sample::NonphysicalCells { excision_radius: kernels.excision_radius() },
            );
        }

        Ok(())
    };
    march_local(&mut (sim, stage), t_final, interval, |state| (state.0.time, state.0.iteration), advance, |state, event| {
        if event == Publication::Halt {
            return std::ops::ControlFlow::Continue(());
        }
        crate::regimes::substrate_gpu::device_sync::<Mem>();
        callback(state.0, state.1, event)
    })
}

// =============================================================================
// the explicit SSP time step — a single driver for every scheme.
//
// the integrator is `sim.timestepping.stages()`: a list of Shu-Osher convex coefficients
// `(a0, ac)`, one row per stage. each stage recomputes the spatial operator (reconstruct ->
// flux -> divergence) and applies the convex combine `cons = a0*u_n + ac*(cons - dt*div + dt*S)`
// via the one `godunov_stage` kernel. forward-Euler, SSP-RK2, and SSP-RK3 differ only in the
// table — no scheme-specific control flow. the body source is weighted by `ac` (the same convex
// coefficient that weights the flux divergence) — the SSP source treatment `ac*dt*S` per stage.
// =============================================================================

// =============================================================================
// stage pipeline: the per-stage kernel sequence as data.
//
// each `Phase` declares the field groups it reads and writes; `step` folds over the
// list, and a debug-only assert verifies every phase's reads were produced by an
// earlier phase's writes (or were stage-entry-current) — the implicit ordering
// invariant made explicit + machine-checked. a reordered or newly-inserted phase
// that reads a stale field trips the assert; silently running on last step's
// data is the failure it prevents. zero hot-path cost: the pipeline is `const`, dispatch is a `match`,
// the assert is debug-only, and the calls / order / gates are byte-identical to
// a hand-written imperative sequence.
//
// `FieldSet` tracks only the regime-independent data flow (cons / prim / flux /
// u_stage) — every regime carries these, so the assert's checks hold true for every regime.
// regime-specific scratch (the RMHD wave-speed buffers `wave_speeds` -> `flux`
// feeds; the MHD CT fields `efield` / `post_godunov` touch) is real but kept
// outside the checked set; those orderings are fixed by the pipeline below.
// =============================================================================

// =============================================================================
// tests
// =============================================================================

#[cfg(test)]
mod tests;
