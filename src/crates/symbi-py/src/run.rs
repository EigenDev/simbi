// =============================================================================
// run.rs
//
// shared retry settings, starting clocks and halt reports for the run drivers.
//
// usage:
//  let guard = retry_guard_of(cfg);
// =============================================================================

mod assembly;
mod dispatch;
mod grid;
pub(super) mod layout;
mod local;
pub(crate) mod partition;
pub(crate) mod plan;
mod refined;
mod tiled;
pub(super) mod worker;

pub(super) use dispatch::dispatch_and_run;
pub(super) use worker::build::run_worker_process;

use symbi::prelude::MemorySpace;

use layout::motion_state;

use crate::report;
use crate::config::Config;

/// the outer horizon radius r_+ = M + sqrt(M^2 - a^2) of a cartesian black-hole run, 0 on any
/// other: the radius the FOFC census splits its report at
fn outer_horizon_radius(cfg: &Config) -> f64 {
    if cfg.spacetime != "minkowski" && cfg.coord_system == "cartesian" && cfg.schwarzschild_mass > 0.0 {
        let m = cfg.schwarzschild_mass;
        let a = cfg.kerr_spin.abs().min(m); // |a| <= M; clamp guards the sqrt
        m + (m * m - a * a).sqrt()
    } else {
        0.0
    }
}

/// the retry exclusion this runner configures for a run, applied to every tile and level of every
/// run shape: on a cartesian black-hole run the freeze acts inside the euclidean sphere of the outer
/// horizon radius do not reject a step or count toward the freeze-streak halt, and on every other
/// run each freeze act is evidence. a compatibility choice that reproduces this runner's decision
/// from before the policy was a property of the simulation; it states nothing about which cells
/// the scheme may exclude.
fn retry_exclusion_of(cfg: &Config) -> symbi_sim::substrate_seam::RetryExclusion {
    match outer_horizon_radius(cfg) {
        radius if radius > 0.0 => symbi_sim::substrate_seam::RetryExclusion::LegacyEuclideanSphere { radius },
        _ => symbi_sim::substrate_seam::RetryExclusion::None,
    }
}

fn retry_guard_of(cfg: &Config) -> symbi_sim::retry_guard::RetryGuard {
    symbi_sim::retry_guard::RetryGuard {
        max_rejections: cfg.retry_max_rejections,
        severe_ratio: cfg.retry_severe_ratio,
        sustained_steps: cfg.retry_sustained_steps,
    }
}

/// the retry guard's opening report for a run whose root store is `store`. both lines go to the
/// run log; each reaches stderr when it departs from the default run: thresholds other than the
/// defaults, a severe streak carried over, thresholds changed on restart, a retry exclusion
fn announce_retry_guard<const D: usize, const DOF: usize, Mem: symbi::symbi_xpu::MemorySpace, Sc: symbi_sim::checkpoint::FieldScalar>(
    cfg: &Config,
    store: &symbi_sim::state::FieldStore<D, DOF, Mem, Sc>,
) {
    let guard = store.retry_guard;
    let changed = store.retry_guard_recorded.is_some_and(|recorded| recorded != guard);
    let notable = guard != symbi_sim::retry_guard::RetryGuard::default() || store.severe_streak > 0 || changed;
    let report = symbi_sim::retry_guard::opening_report(&guard, store.retry_guard_recorded.as_ref(), store.severe_streak);
    report::opening_record(cfg, &report, notable);
    let exclusion = store.retry_exclusion;
    report::opening_record(
        cfg,
        &format!("retry exclusion: {exclusion}"),
        exclusion != symbi_sim::substrate_seam::RetryExclusion::None,
    );
}

/// which halt condition stopped a march, with its numbers: a caught step panic carries its own
/// message (the FOFC freeze-streak halt names the offending cell and state), a halted root step
/// the retry guard's or the timestep floor's evidence, a non-finite rate is a poisoned cell, a
/// non-positive one a degenerate state, and a positive one a reduced retry that could no longer
/// advance time.
fn crash_cause(dt_cfl: f64, panic: Option<&str>, step: Option<&symbi_sim::step_transaction::StepHalt>) -> String {
    if let Some(msg) = panic {
        format!("step panic: {msg}")
    } else if let Some(step) = step {
        step.detail().to_string()
    } else if dt_cfl.is_nan() {
        "cfl dt is NaN — a non-finite wave speed (poisoned cell or boundary)".to_string()
    } else if dt_cfl <= 0.0 {
        format!("cfl dt is non-positive ({dt_cfl:.6e})")
    } else {
        format!("invalid cfl dt ({dt_cfl:.6e})")
    }
}

/// whether a march whose root level stands at `iteration` has reached the configured step cap.
/// `max_steps` bounds the root iteration itself, a resumed run's checkpointed iterations included,
/// so a run resumed at or past the cap takes no step; zero leaves the march unbounded.
fn step_cap_reached(cfg: &Config, iteration: u64) -> bool {
    symbi_march::MarchEnd { time: cfg.t_final, max_steps: cfg.max_steps }.step_cap_reached(iteration)
}

/// pin a state's clock to the run's start time and give it the user timestep clamp. the march
/// advances from start_time, the checkpoint's time on a restart, and every level, tile and worker
/// clamps its step alike.
fn pin_run_clock<const D: usize, const DOF: usize, Mem: MemorySpace, Sc: symbi_sim::checkpoint::FieldScalar>(
    store: &mut symbi_sim::state::FieldStore<D, DOF, Mem, Sc>,
    cfg: &Config,
) {
    store.time = cfg.start_time;
    store.max_dt = cfg.max_dt;
}

/// seed a freshly built state for the run: its clock and clamp, and the mesh-motion state from
/// the scale-factor scalars or the traced a(t) law, sampled at the physical start time. every
/// single grid, level, tile and worker seeds through it, so all advance the identical law in
/// lockstep. a resumed state keeps the motion its checkpoint restored and only re-pins its clock.
fn seed_run_state<const D: usize, const DOF: usize, Mem: MemorySpace, Sc: symbi_sim::checkpoint::FieldScalar>(
    store: &mut symbi_sim::state::FieldStore<D, DOF, Mem, Sc>,
    cfg: &Config,
) -> Result<(), String> {
    pin_run_clock(store, cfg);
    store.motion = motion_state(cfg);
    if let Some(ref mj) = cfg.motion_json {
        let t0 = store.time;
        let law = symbi_source_compile::motion_law::MotionLaw::from_json(mj, t0, cfg.t_final)
            .map_err(|e| format!("mesh motion: {e}"))?;
        store.motion = symbi_geometry::MotionState::homologous(law.a_at(t0), law.adot_at(t0));
        store.motion_law = Some(law);
    }
    Ok(())
}

/// the line a halted run ends on, in every driver: the steps this run accepted since it
/// started or resumed, the time it stopped at, the iteration of the whole series (the
/// iteration the run entered at plus those steps), the cause, and the crashed snapshot
pub(super) fn halt_summary(steps: u64, iteration: u64, time: f64, cause: &str, crashed: &str) -> String {
    format!("crashed — {steps} steps, t = {time:.4} — iteration {iteration} — {cause} · state {crashed}")
}
