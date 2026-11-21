// =============================================================================
// driver.rs
//
// shared timestep-driver primitives that operate on `SimStateGeneric`.
// these are not specific to the single-grid integrator — both the top-level
// `evolve` loop (symbi) and the refinement hierarchy driver (symbi-refinement) need them, so they
// live in the sim-state core below both drivers:
// - check_dt / check_dt_or_panic — dt-livelock guard (NaN/Inf/non-positive)
// - agree_timestep — the root timestep every march agrees on: candidates judged before any cap,
//   the valid minimum reduced across ranks, then the final-time and user caps
// - retry_timestep — the halved step after a rejection
// - the SYMBI_PROFILE per-phase profiler (prof / reset_profile / report_profile)
// - stage_tag / stage_time_fractions — SSP Shu-Osher stage bookkeeping
// - evolve_bodies — immersed-body diagnostics consolidation + prescribed binary motion
//
// usage:
//  let agreed = agree_timestep(candidates, max_dt, t_final - t, reduce_min)?;
//  let dt = sim.timestepping...; check_dt_or_panic(dt, iter, time);
//  prof("flux", || k.flux(sim, dd));
// =============================================================================

use symbi_geometry::{Metric, MotionState};
use symbi_hydro::eos::Eos;
use symbi_hydro::regime::Regime;
use symbi_xpu::{ExecutionSpace, MemoryStorage};

use crate::state::{FieldStore, SimStateGeneric};

/// the loud livelock guard: a NaN/Inf/non-positive `dt` means the state went NaN and the loop
/// would spin forever without surfacing it. shared by `evolve` and the refinement driver so both paths
/// have identical protection.
pub fn check_dt_or_panic(dt: f64, iter: u64, time: f64) {
    if let Err(e) = check_dt(dt, iter, time) {
        panic!("{}", e.detail);
    }
}

/// fallible form of [`check_dt_or_panic`]: returns `Err` (same diagnostic text) on a
/// NaN/Inf/non-positive dt. used at the `evolve` loop site as `check_dt(..)?`
/// so a NaN cascade surfaces as a `Result::Err` to the caller.
pub fn check_dt(dt: f64, iter: u64, time: f64) -> symbi_xpu::Result<()> {
    if !dt.is_finite() || dt <= 0.0 {
        return Err(symbi_xpu::XpuError {
            operation: "evolve",
            code: -1,
            detail: format!(
                "evolve: invalid dt = {:e} at iter {} (time {:.4e}); state went NaN/inf — \
                 most likely cause: HLLD secant divergence, c2p NaN, or wave-speed quartic with no real roots",
                dt, iter, time,
            ),
        });
    }
    Ok(())
}

/// a raw timestep candidate that cannot advance a march: its position among the candidates the
/// caller passed (the caller maps it to its tile, level or worker) and its value, NaN, infinite or
/// non-positive.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InvalidCandidate {
    pub index: usize,
    pub value: f64,
}

/// the root timestep a march agreed on: the step after the final-time and user caps, and the raw
/// cfl minimum it came from, before any cap.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AgreedTimestep {
    pub dt: f64,
    pub raw: f64,
}

/// why a march agreed no timestep: a candidate it cannot step on, or the collective reducing the
/// candidates across workers failed.
#[derive(Debug)]
pub enum TimestepFailure<E> {
    Invalid(InvalidCandidate),
    Collective(E),
}

/// the root timestep of one step, agreed across every tile or worker of a march. each raw
/// candidate is a cfl limit already in root-step units (a level that subcycles ratio^l times
/// enters scaled by ratio^l), and each is judged before any cap, since `f64::min` replaces a NaN
/// with its other operand; an empty candidate set is invalid. the valid minimum is reduced across
/// ranks by `reduce_min` (the identity in process, the fabric minimum across workers), so an
/// invalid value never enters the collective: a rank holding one fails before it and ends the
/// session through its own abort path. the agreed step is the reduced minimum capped by the
/// `remaining` time to `t_final` and by a positive user `max_dt`; a march calls this while
/// `remaining` is positive, so reaching `t_final` ends the march by its own loop condition.
pub fn agree_timestep<E>(
    candidates: impl IntoIterator<Item = f64>,
    max_dt: f64,
    remaining: f64,
    reduce_min: impl FnOnce(f64) -> Result<f64, E>,
) -> Result<AgreedTimestep, TimestepFailure<E>> {
    debug_assert!(remaining > 0.0, "a march agrees a timestep only before its final time: remaining {remaining:e}");
    let mut local = f64::INFINITY;
    let mut count = 0usize;
    for (index, value) in candidates.into_iter().enumerate() {
        if !value.is_finite() || value <= 0.0 {
            return Err(TimestepFailure::Invalid(InvalidCandidate { index, value }));
        }
        local = local.min(value);
        count += 1;
    }
    if count == 0 {
        return Err(TimestepFailure::Invalid(InvalidCandidate { index: 0, value: f64::INFINITY }));
    }
    let raw = reduce_min(local).map_err(TimestepFailure::Collective)?;
    let dt = raw.min(remaining);
    let dt = if max_dt > 0.0 { dt.min(max_dt) } else { dt };
    Ok(AgreedTimestep { dt, raw })
}

/// reduce a rejected explicit timestep while preserving a representable clock
/// increment. rejection is a numerical recovery action, not a state update.
pub fn retry_timestep(dt: f64, time: f64) -> symbi_xpu::Result<f64> {
    let retry = 0.5 * dt;
    if !retry.is_finite() || retry <= 0.0 || time + retry == time {
        return Err(symbi_xpu::XpuError {
            operation: "evolve",
            code: -1,
            detail: format!(
                "evolve: rejected timestep cannot be reduced further: dt={dt:e}, time={time:e}"
            ),
        });
    }
    Ok(retry)
}

/// return the simulation clock after one accepted step.
pub fn advance_clock(time: f64, iteration: u64, dt: f64) -> (f64, u64) {
    (time + dt, iteration + 1)
}

/// a multistage SSP scheme needs the step-entry state for later convex blends.
pub fn needs_step_snapshot(stages: &[(f64, f64)]) -> bool {
    stages.len() > 1
}

/// the downstream shu-osher propagation weight of stage `stage`'s output: the
/// product of the convex coefficients `ac` of every later stage. each later
/// combine `a0*u_n + ac*(u_prev + dt L)` folds the previous state in with
/// weight `ac` and the flux divergence telescopes over the interior, so a
/// conserved-quantity delta added to a stage's output reaches the accepted
/// step total scaled by exactly this factor. euler -> [1]; rk2 -> [1/2, 1];
/// rk3 -> [1/6, 2/3, 1].
pub fn downstream_injection_weight(stages: &[(f64, f64)], stage: usize) -> f64 {
    stages[stage + 1..].iter().map(|&(_a0, ac)| ac).product()
}

// env-gated per-phase profiler (SYMBI_PROFILE=1). accumulates main-thread wall
// time per phase; each kernel call returns when its rayon par_iter joins, so
// main-thread timing captures the phase's wall cost. used by the zone-cycle
// bench to find which phases fail to scale across cores.
static PROFILE_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
static PHASE_MS: std::sync::Mutex<std::collections::BTreeMap<&'static str, f64>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());
// the wall time some phase was open on a timing thread: the outermost intervals alone, so a phase
// nested inside another counts once here however the per-phase rows overlap
static COVERED_MS: std::sync::Mutex<f64> = std::sync::Mutex::new(0.0);
// how often each phase was entered: a phase that wraps one device submission or one device wait
// counts the submissions and waits of the run
static PHASE_CALLS: std::sync::Mutex<std::collections::BTreeMap<&'static str, u64>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());
// the halo strips moved from one logical device to another, as (strips, cells) per (source,
// destination) pair
static HALO_TRAFFIC: std::sync::Mutex<std::collections::BTreeMap<(i32, i32), (u64, u64)>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());
// the payloads a batching transport moved, as (transfers, bytes) per (source, destination) pair,
// and the most scratch bytes its queues held at one time
static HALO_TRANSFERS: std::sync::Mutex<std::collections::BTreeMap<(i32, i32), (u64, u64)>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());
// the strips and payloads moved before the first step: the priming exchange
static HALO_STARTUP: std::sync::Mutex<(Vec<((i32, i32), (u64, u64))>, Vec<((i32, i32), (u64, u64))>)> = std::sync::Mutex::new((Vec::new(), Vec::new()));
static HALO_SCRATCH_PEAK: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static HALO_SCRATCH_ALLOCATED_PEAK: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// whether a worker holding several host tiles computes a stage's face fluxes one tile to a pool
/// thread (`SYMBI_CONCURRENT_FLUX=1`), where the default computes them in tile order
pub fn concurrent_flux() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SYMBI_CONCURRENT_FLUX").is_ok_and(|v| v == "1"))
}
/// whether such a worker also makes a stage's conserved updates one tile to a pool thread
/// (`SYMBI_CONCURRENT_GODUNOV=1` beside `SYMBI_CONCURRENT_FLUX=1`)
pub fn concurrent_update() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| concurrent_flux() && std::env::var("SYMBI_CONCURRENT_GODUNOV").is_ok_and(|v| v == "1"))
}
/// whether such a worker also recovers a stage's primitives one tile to a pool thread
/// (`SYMBI_CONCURRENT_C2P=1` beside the two switches before it)
pub fn concurrent_recovery() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| concurrent_update() && std::env::var("SYMBI_CONCURRENT_C2P").is_ok_and(|v| v == "1"))
}
fn profiling() -> bool {
    *PROFILE_ON.get_or_init(|| std::env::var("SYMBI_PROFILE").is_ok())
}
pub fn prof<T>(name: &'static str, f: impl FnOnce() -> T) -> T {
    if !profiling() {
        return f();
    }
    timed_once(name, f)
}

thread_local! {
    // the phases open on this thread: a phase timed inside an open phase of the same name is
    // already inside that phase's interval
    static OPEN_PHASES: std::cell::RefCell<Vec<&'static str>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// run `f` and book its wall time under `name`, once: a call nested inside an open phase of the
/// same name on this thread books nothing, so every instant of the run counts toward a phase at
/// most once per name
fn timed_once<T>(name: &'static str, f: impl FnOnce() -> T) -> T {
    if OPEN_PHASES.with(|open| open.borrow().contains(&name)) {
        return f();
    }
    // closes the phase when `f` returns or unwinds
    struct Open(&'static str);
    impl Drop for Open {
        fn drop(&mut self) {
            OPEN_PHASES.with(|open| {
                let mut open = open.borrow_mut();
                if let Some(at) = open.iter().rposition(|phase| *phase == self.0) {
                    open.remove(at);
                }
            });
        }
    }
    let outermost = OPEN_PHASES.with(|open| {
        let mut open = open.borrow_mut();
        open.push(name);
        open.len() == 1
    });
    let open = Open(name);
    let t0 = std::time::Instant::now();
    let r = f();
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    drop(open);
    *PHASE_MS.lock().unwrap().entry(name).or_insert(0.0) += ms;
    *PHASE_CALLS.lock().unwrap().entry(name).or_insert(0) += 1;
    if outermost {
        *COVERED_MS.lock().unwrap() += ms;
    }
    r
}
/// clear the per-phase profile accumulator (call after warmup).
pub fn reset_profile() {
    PHASE_MS.lock().unwrap().clear();
    PHASE_CALLS.lock().unwrap().clear();
    HALO_TRAFFIC.lock().unwrap().clear();
    HALO_TRANSFERS.lock().unwrap().clear();
    *HALO_STARTUP.lock().unwrap() = (Vec::new(), Vec::new());
    HALO_SCRATCH_PEAK.store(0, std::sync::atomic::Ordering::Relaxed);
    HALO_SCRATCH_ALLOCATED_PEAK.store(0, std::sync::atomic::Ordering::Relaxed);
    *COVERED_MS.lock().unwrap() = 0.0;
}
/// the wall time, in milliseconds, inside at least one open phase: the window less this is the
/// time no phase accounts for, and the rows' sum less this is their overlap
pub fn report_covered() -> f64 {
    *COVERED_MS.lock().unwrap()
}
/// drain the per-phase profile as (phase, milliseconds) pairs.
pub fn report_profile() -> Vec<(&'static str, f64)> {
    PHASE_MS
        .lock()
        .unwrap()
        .iter()
        .map(|(k, v)| (*k, *v))
        .collect()
}

/// the entries of each profiled phase as (phase, count) pairs
pub fn report_phase_calls() -> Vec<(&'static str, u64)> {
    PHASE_CALLS.lock().unwrap().iter().map(|(k, v)| (*k, *v)).collect()
}

/// book one halo strip of `cells` cells moved from logical device `src` to `dst`; a no-op with
/// the profile off
pub fn tally_halo_strip(src: i32, dst: i32, cells: usize) {
    if !profiling() {
        return;
    }
    let mut traffic = HALO_TRAFFIC.lock().unwrap();
    let pair = traffic.entry((src, dst)).or_insert((0, 0));
    pair.0 += 1;
    pair.1 += cells as u64;
}

/// the halo traffic of the run as ((source device, destination device), (strips, cells)) rows
pub fn report_halo_traffic() -> Vec<((i32, i32), (u64, u64))> {
    HALO_TRAFFIC.lock().unwrap().iter().map(|(k, v)| (*k, *v)).collect()
}

/// set the halo traffic booked so far aside as the run's startup, the priming exchange, so the
/// traffic and transfer rows that follow count the steps alone
pub fn mark_halo_startup() {
    if !profiling() {
        return;
    }
    let strips = std::mem::take(&mut *HALO_TRAFFIC.lock().unwrap()).into_iter().collect();
    let payloads = std::mem::take(&mut *HALO_TRANSFERS.lock().unwrap()).into_iter().collect();
    *HALO_STARTUP.lock().unwrap() = (strips, payloads);
}

/// the startup halo traffic as (strips rows, payload rows), each ((source, destination), (count,
/// cells or bytes))
#[allow(clippy::type_complexity)]
pub fn report_halo_startup() -> (Vec<((i32, i32), (u64, u64))>, Vec<((i32, i32), (u64, u64))>) {
    HALO_STARTUP.lock().unwrap().clone()
}

/// book one payload of `bytes` bytes a batching transport moved from logical device `src` to
/// `dst`; a no-op with the profile off
pub fn tally_halo_transfer(src: i32, dst: i32, bytes: usize) {
    if !profiling() {
        return;
    }
    let mut transfers = HALO_TRANSFERS.lock().unwrap();
    let pair = transfers.entry((src, dst)).or_insert((0, 0));
    pair.0 += 1;
    pair.1 += bytes as u64;
}

/// the payloads batching transports moved as ((source device, destination device), (transfers,
/// bytes)) rows; empty when every strip moved as its own payload
pub fn report_halo_transfers() -> Vec<((i32, i32), (u64, u64))> {
    HALO_TRANSFERS.lock().unwrap().iter().map(|(k, v)| (*k, *v)).collect()
}

/// note the scratch a batching transport's queues hold: the `live` bytes of payload and offsets in
/// use, and the bytes its buffers have `allocated`; the profile keeps the largest of each
pub fn note_halo_scratch(live: usize, allocated: usize) {
    if profiling() {
        HALO_SCRATCH_PEAK.fetch_max(live, std::sync::atomic::Ordering::Relaxed);
        HALO_SCRATCH_ALLOCATED_PEAK.fetch_max(allocated, std::sync::atomic::Ordering::Relaxed);
    }
}

/// the most payload and offset bytes a batching transport's queues held in use at one time
pub fn report_halo_scratch_peak() -> usize {
    HALO_SCRATCH_PEAK.load(std::sync::atomic::Ordering::Relaxed)
}

/// the most bytes a batching transport's queue buffers had allocated at one time
pub fn report_halo_scratch_allocated_peak() -> usize {
    HALO_SCRATCH_ALLOCATED_PEAK.load(std::sync::atomic::Ordering::Relaxed)
}

/// `c_{k+1} = ac*(c_k + 1)` — euler -> [1]; rk2 -> [1, 1]; rk3 -> [1, 1/2, 1].
/// consumers: the refinement coarse-fine ghost time interpolation (stage k+1
/// reconstructs from that state) and the mesh-motion stage clock (a stage's
/// entry time is the previous stage's exit).
pub fn stage_time_fractions(stages: &[(f64, f64)]) -> Vec<f64> {
    let mut c = 0.0;
    stages
        .iter()
        .map(|&(_a0, ac)| {
            c = ac * (c + 1.0);
            c
        })
        .collect()
}

/// the time fraction of the step at which stage `stage`'s output state stands: the entry of the
/// next stage, and the end of the step for the last
pub fn stage_exit_fraction(stages: &[(f64, f64)], stage: usize) -> f64 {
    if stage + 1 == stages.len() { 1.0 } else { stage_time_fractions(stages)[stage] }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StageSpec {
    pub index: usize,
    pub a0: f64,
    pub ac: f64,
    pub entry: f64,
}

/// build the canonical stage schedule, including the physical time fraction
/// at which each stage reads its input state.
pub fn stage_schedule(stages: &[(f64, f64)]) -> Vec<StageSpec> {
    let exits = stage_time_fractions(stages);
    stages
        .iter()
        .enumerate()
        .map(|(ii, &(a0, ac))| StageSpec {
            index: ii,
            a0,
            ac,
            entry: if ii == 0 { 0.0 } else { exits[ii - 1] },
        })
        .collect()
}

/// set mesh motion to the stage-entry clock shared by every topology.
pub fn set_stage_motion(
    motion: &mut MotionState<f64>,
    law_value: Option<(f64, f64)>,
    dt: f64,
    a_n: f64,
    entry: f64,
) {
    if let Some((a, a_dot)) = law_value {
        motion.a = a;
        motion.a_dot = a_dot;
    } else if motion.homologous {
        motion.a = a_n + motion.a_dot * entry * dt;
    }
}

/// advance mesh motion to the accepted step time.
pub fn advance_motion(motion: &mut MotionState<f64>, law_value: Option<(f64, f64)>, dt: f64) {
    if let Some((a, a_dot)) = law_value {
        motion.a = a;
        motion.a_dot = a_dot;
    } else if motion.homologous {
        motion.a += motion.a_dot * dt;
    }
}

/// advance one field store to its accepted step time, including its motion law.
pub fn advance_state_clock<const D: usize, const DOF: usize, Mem>(
    state: &mut FieldStore<D, DOF, Mem, f64>,
    dt: f64,
) where
    Mem: MemoryStorage,
{
    (state.time, state.iteration) = advance_clock(state.time, state.iteration, dt);
    let law_value = state
        .motion_law
        .as_ref()
        .map(|law| (law.a_at(state.time), law.adot_at(state.time)));
    advance_motion(&mut state.motion, law_value, dt);
}

/// return the first horizon body's index and diagnostic-shell radius.
pub fn horizon_request<const D: usize, const DOF: usize, Mem>(
    state: &FieldStore<D, DOF, Mem, f64>,
) -> Option<(usize, f64)>
where
    Mem: MemoryStorage,
{
    state.immersed.as_ref().and_then(|immersed| {
        immersed
            .bodies
            .bodies()
            .iter()
            .enumerate()
            .find_map(|(index, body)| match body.kind {
                symbi_ib::BodyKind::Horizon {
                    diagnostic_radius, ..
                } => Some((index, diagnostic_radius)),
                _ => None,
            })
    })
}

/// the outward flux through the diagnostic shell that one store's interior holds, as exact sums of
/// the per-face densitized rest-mass and covariant-energy fluxes: the partials of every tile merge
/// into the same totals the whole grid holds, and `rates` rounds each once
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HorizonPartial {
    pub mass: symbi_algebra::ExactSum,
    pub nrg: symbi_algebra::ExactSum,
}

impl HorizonPartial {
    /// the partial of a store whose outward shell fluxes total `-mdot` and `-edot`
    pub fn from_rates(mdot: f64, edot: f64) -> Self {
        let mut partial = Self::default();
        partial.mass.add(-mdot);
        partial.nrg.add(-edot);
        partial
    }

    pub fn merge(&mut self, other: &HorizonPartial) {
        self.mass.merge(&other.mass);
        self.nrg.merge(&other.nrg);
    }

    /// `(mdot, edot)` into the hole: the inward fluxes, the negated outward totals
    pub fn rates(&self) -> (f64, f64) {
        (-self.mass.value(), -self.nrg.value())
    }

    /// the length of the wire form `to_words` writes
    pub const WORDS: usize = 2 * symbi_algebra::ExactSum::WORDS;

    /// the partial's wire form: the mass sum's words, then the energy sum's
    pub fn to_words(&self) -> Vec<u64> {
        let mut words = self.mass.to_words().to_vec();
        words.extend_from_slice(&self.nrg.to_words());
        words
    }

    /// the partial `to_words` wrote
    pub fn from_words(words: &[u64]) -> Result<Self, String> {
        if words.len() != Self::WORDS {
            return Err(format!("a horizon partial travels as {} words, not {}", Self::WORDS, words.len()));
        }
        let half = symbi_algebra::ExactSum::WORDS;
        Ok(Self {
            mass: symbi_algebra::ExactSum::from_words(&words[..half])?,
            nrg: symbi_algebra::ExactSum::from_words(&words[half..])?,
        })
    }
}

/// the partial of a horizon-bearing store from its kernel set, which books the shell flux of every
/// excising chart it builds
pub fn horizon_partial_of<const D: usize, const DOF: usize, Mem, K>(
    kernels: &K,
    state: &FieldStore<D, DOF, Mem, f64>,
    diagnostic_radius: f64,
) -> HorizonPartial
where
    Mem: MemoryStorage,
    K: crate::substrate_seam::KernelSet<D, DOF, Mem, f64>,
{
    prof("horizon_accretion", || kernels.horizon_accretion(state, diagnostic_radius)).unwrap_or_else(|| {
        panic!(
            "a horizon body is attached to a store whose kernel set books no diagnostic-shell flux \
             ({:?} spacetime, {:?} chart); its horizon ledger would read zero",
            state.geom.spacetime, state.geom.coords
        )
    })
}

/// book one accepted diagnostic-shell flux receipt onto a horizon body.
pub fn book_horizon_receipt<const D: usize, const DOF: usize, Mem>(
    state: &mut FieldStore<D, DOF, Mem, f64>,
    index: usize,
    mdot: f64,
    edot: f64,
    dt: f64,
) where
    Mem: MemoryStorage,
{
    let Some(immersed) = state.immersed.as_mut() else {
        return;
    };
    if let symbi_ib::BodyKind::Horizon {
        total_accreted_mass,
        total_accreted_energy,
        mdot: mass_rate,
        edot: energy_rate,
        ..
    } = &mut immersed.bodies.get_mut(index).kind
    {
        *total_accreted_mass += mdot * dt;
        *total_accreted_energy += edot * dt;
        *mass_rate = mdot;
        *energy_rate = edot;
    }
}

/// map a stage index to the `post_godunov` semantic tag that the constrained-transport hook
/// consumes: 0 = single (forward-Euler), 1 = predictor (saves E_n / bcell_n), 2 = corrector
/// (time-averages the EMF). a >2-stage scheme's interior stages get tag 3 — a no-op for hydro,
/// and rejected by the RMHD CT hook (SSP-RK3 + constrained transport is unimplemented).
pub fn stage_tag(ii: usize, n: usize) -> u8 {
    if n == 1 {
        0
    } else if ii == 0 {
        1
    } else if ii == n - 1 {
        2
    } else {
        3
    }
}

/// per-step immersed-body bookkeeping: consolidate the feedback diagnostics (force / torque /
/// would-be accreted mass) recorded by the kernel `body_feedback` pass into the bodies, then
/// advance prescribed binary orbital (Keplerian) motion. diagnostics-only for the gravitating
/// mass (fixed-potential sink); no kernel dispatch — pure host bookkeeping over the sim.
pub fn evolve_bodies<R: Regime<f64, D>, const D: usize, const DOF: usize, M, E, S, Mem>(
    sim: &mut SimStateGeneric<R, D, DOF, M, E, S, Mem>,
) where
    M: Metric<f64, D> + Copy,
    E: Eos<f64>,
    S: ExecutionSpace,
    Mem: MemoryStorage,
{
    let (dt, time) = (sim.dt, sim.time);

    let Some(im) = sim.immersed.as_mut() else {
        return;
    };
    // fragments without their pair physics would feel wall forces yet never
    // move — a silently frozen cluster reads as valid output, so refuse it.
    assert!(
        im.bodies.fragment_count() == 0 || im.fragment_physics.is_some(),
        "{} fragments attached without fragment physics (attach_fragment_physics)",
        im.bodies.fragment_count(),
    );
    let step_deltas = im.diagnostics.consolidate();

    // record feedback as diagnostics + advance the prescribed binary orbit (the body's gravitating
    // mass is held fixed -- a fixed-potential sink: the fluid is removed + accretion measured, but
    // the central potential does not drift; force/torque are recorded for output only; the
    // prescribed motion does not consume them). the same apply the decomposed body step uses with its cross-tile sum.
    // only the source prefix integrates here; fragment motion belongs to the
    // bonded subcycle below.
    symbi_ib::apply_body_deltas(&mut im.bodies, &step_deltas, dt);

    // bonded fragments: the penalization receipts become frozen external
    // loads and the fragment system subcycles (bonds + contact + mutual
    // gravity + gas drag) over the step.
    if let Some(sys) = im.fragment_physics.as_mut() {
        let n_src = im.bodies.source_count();
        let mut external = vec![symbi_ib::ExternalLoad::zero(); im.bodies.len()];
        for delta in &step_deltas {
            if delta.idx >= n_src && delta.idx < external.len() {
                external[delta.idx].force = delta.force_delta;
                external[delta.idx].torque = delta.torque_delta;
            }
        }
        sys.advance(&mut im.bodies, dt, &external);
    }

    // the per-step exchange series: Mdot(t) and F_acc(t) as functionals of the
    // solved flow — the record the steady-state detector consumes.
    im.history.push(time, dt, &step_deltas);

    im.diagnostics.reset();
}

#[cfg(test)]
mod tests {
    use super::{
        AgreedTimestep, InvalidCandidate, TimestepFailure, advance_clock, agree_timestep, check_dt_or_panic,
        downstream_injection_weight, needs_step_snapshot, retry_timestep, stage_schedule,
    };

    #[test]
    fn check_dt_or_panic_accepts_positive_finite() {
        // does not panic.
        check_dt_or_panic(1e-3, 0, 0.0);
        check_dt_or_panic(1.0, 100, 0.5);
        check_dt_or_panic(f64::MIN_POSITIVE, 0, 0.0);
    }

    #[test]
    #[should_panic(expected = "invalid dt")]
    fn check_dt_or_panic_rejects_nan() {
        check_dt_or_panic(f64::NAN, 42, 1.5);
    }

    #[test]
    #[should_panic(expected = "invalid dt")]
    fn check_dt_or_panic_rejects_pos_inf() {
        check_dt_or_panic(f64::INFINITY, 42, 1.5);
    }

    #[test]
    #[should_panic(expected = "invalid dt")]
    fn check_dt_or_panic_rejects_neg_inf() {
        check_dt_or_panic(f64::NEG_INFINITY, 42, 1.5);
    }

    #[test]
    #[should_panic(expected = "invalid dt")]
    fn check_dt_or_panic_rejects_zero() {
        // dt == 0 is the proximate cause of livelock: `time += 0` never advances.
        check_dt_or_panic(0.0, 42, 1.5);
    }

    #[test]
    #[should_panic(expected = "invalid dt = -0e0")]
    fn check_dt_or_panic_rejects_negative_zero_with_diagnostic() {
        // -0.0 is the actual symptom of NaN-poisoned cfl reduction
        // (f64::max(NaN, x) returns x; reduction stays at NEG_INFINITY;
        // cfl_from_smax = c * dx / -inf = -0.0). the panic message
        // formats it as `-0e0` so future debuggers grep for the
        // canonical form.
        check_dt_or_panic(-0.0, 42, 1.5);
    }

    #[test]
    #[should_panic(expected = "invalid dt")]
    fn check_dt_or_panic_rejects_negative() {
        check_dt_or_panic(-1.0, 42, 1.5);
    }

    #[test]
    #[should_panic(expected = "iter 99")]
    fn check_dt_or_panic_message_carries_iter() {
        check_dt_or_panic(f64::NAN, 99, 2.5);
    }

    #[test]
    fn rk3_stage_schedule_uses_stage_input_times() {
        let schedule = stage_schedule(&[(0.0, 1.0), (0.75, 0.25), (1.0 / 3.0, 2.0 / 3.0)]);
        assert_eq!(schedule.len(), 3);
        assert_eq!(schedule[0].entry, 0.0);
        assert_eq!(schedule[1].entry, 1.0);
        assert_eq!(schedule[2].entry, 0.5);
    }



    #[test]
    fn rejected_timestep_is_halved_without_advancing_the_clock() {
        assert_eq!(retry_timestep(0.25, 3.0).unwrap(), 0.125);
    }

    #[test]
    fn rejected_timestep_fails_when_the_clock_cannot_represent_progress() {
        let err = retry_timestep(f64::MIN_POSITIVE, 1.0).unwrap_err();
        assert!(err.detail.contains("cannot be reduced further"));
    }

    #[test]
    fn accepted_step_advances_time_and_iteration_once() {
        let (time, iteration) = advance_clock(1.25, 7, 0.125);
        assert_eq!(time, 1.375);
        assert_eq!(iteration, 8);
    }

    #[test]
    fn only_multistage_schemes_need_a_step_snapshot() {
        assert!(!needs_step_snapshot(&[(0.0, 1.0)]));
        assert!(needs_step_snapshot(&[(0.0, 1.0), (0.5, 0.5)]));
    }

    /// the downstream propagation weights of the three SSP tables, exactly:
    /// a delta injected after a stage's combine is rescaled by every later
    /// convex coefficient on its way into the accepted step.
    #[test]
    fn injection_weights_match_the_ssp_convexity() {
        use crate::state::Timestepping;
        let w = |t: Timestepping| -> Vec<f64> {
            let stages = t.stages();
            (0..stages.len())
                .map(|s| downstream_injection_weight(stages, s))
                .collect()
        };
        assert_eq!(w(Timestepping::Euler), vec![1.0]);
        assert_eq!(w(Timestepping::Rk2), vec![0.5, 1.0]);
        assert_eq!(w(Timestepping::Rk3), vec![1.0 / 6.0, 2.0 / 3.0, 1.0]);
    }

    // a NaN candidate under a positive user cap is judged before the cap could replace it
    #[test]
    fn an_invalid_candidate_under_a_positive_cap_is_refused() {
        let out = agree_timestep([0.02, f64::NAN, 0.03], 0.001, 1.0, Ok::<f64, ()>);
        assert!(matches!(out, Err(TimestepFailure::Invalid(InvalidCandidate { index: 1, value })) if value.is_nan()));
        let zero = agree_timestep([0.02, 0.0], 0.001, 1.0, Ok::<f64, ()>);
        assert!(matches!(zero, Err(TimestepFailure::Invalid(InvalidCandidate { index: 1, value: 0.0 }))));
        let none = agree_timestep(std::iter::empty::<f64>(), 0.001, 1.0, Ok::<f64, ()>);
        assert!(matches!(none, Err(TimestepFailure::Invalid(_))));
    }

    // the step is the smallest of the raw minimum, the remaining time and a positive user cap,
    // and the raw minimum is reported uncapped
    #[test]
    fn the_caps_shorten_the_step_and_leave_the_raw_minimum() {
        let free = agree_timestep([0.03, 0.02], 0.0, 1.0, Ok::<f64, ()>).unwrap();
        assert_eq!(free, AgreedTimestep { dt: 0.02, raw: 0.02 });
        let last = agree_timestep([0.03, 0.02], 0.0, 0.005, Ok::<f64, ()>).unwrap();
        assert_eq!(last, AgreedTimestep { dt: 0.005, raw: 0.02 });
        let capped = agree_timestep([0.03, 0.02], 0.004, 1.0, Ok::<f64, ()>).unwrap();
        assert_eq!(capped, AgreedTimestep { dt: 0.004, raw: 0.02 });
    }

    // the collective reduces this rank's valid minimum only, and its failure is passed through
    #[test]
    fn the_collective_sees_the_valid_local_minimum() {
        let mut seen = None;
        let agreed = agree_timestep([0.03, 0.02], 0.0, 1.0, |local| {
            seen = Some(local);
            Ok::<f64, ()>(0.01)
        })
        .unwrap();
        assert_eq!((seen, agreed), (Some(0.02), AgreedTimestep { dt: 0.01, raw: 0.01 }));
        let mut reached = false;
        let refused = agree_timestep([f64::NAN], 0.0, 1.0, |local| {
            reached = true;
            Ok::<f64, ()>(local)
        });
        assert!(matches!(refused, Err(TimestepFailure::Invalid(_))) && !reached, "an invalid value reached the collective");
        let failed = agree_timestep([0.02], 0.0, 1.0, |_| Err::<f64, &str>("lost"));
        assert!(matches!(failed, Err(TimestepFailure::Collective("lost"))));
    }
}

#[cfg(test)]
mod horizon_partial_tests {
    use super::HorizonPartial;

    /// a partial travels as words and merges after decoding to the same totals as before
    #[test]
    fn a_horizon_partial_round_trips_its_words() {
        let mut a = HorizonPartial::from_rates(0.3, -1.25e-7);
        a.merge(&HorizonPartial::from_rates(-2.0e-300, 4.5));
        let b = HorizonPartial::from_words(&a.to_words()).expect("round trip");
        assert_eq!(b.to_words(), a.to_words());
        assert_eq!(b.rates().0.to_bits(), a.rates().0.to_bits());
        assert_eq!(b.rates().1.to_bits(), a.rates().1.to_bits());
        assert!(a.to_words().iter().all(|&w| w != u64::MAX), "a word takes the absent bits");
        assert!(HorizonPartial::from_words(&a.to_words()[1..]).is_err());
    }
}

#[cfg(test)]
mod phase_timing_tests {
    use super::{PHASE_MS, timed_once};

    fn booked(name: &str) -> f64 {
        PHASE_MS.lock().unwrap().get(name).copied().unwrap_or(0.0)
    }

    fn spin(ms: u64) {
        let t0 = std::time::Instant::now();
        while t0.elapsed() < std::time::Duration::from_millis(ms) {}
    }

    #[test]
    fn a_phase_nested_in_itself_is_booked_once() {
        let outer = std::time::Instant::now();
        timed_once("nested_once", || {
            spin(20);
            timed_once("nested_once", || spin(20));
        });
        let wall = outer.elapsed().as_secs_f64() * 1e3;
        let total = booked("nested_once");
        assert!(total >= 40.0, "the outer interval was not booked: {total} ms");
        assert!(total <= wall, "the phase booked {total} ms inside a {wall} ms interval; the nested call counted twice");
    }

    #[test]
    fn distinct_phases_nest_and_both_book() {
        timed_once("outer_distinct", || {
            spin(10);
            timed_once("inner_distinct", || spin(10));
        });
        assert!(booked("outer_distinct") >= 20.0);
        assert!(booked("inner_distinct") >= 10.0);
    }

    #[test]
    fn a_phase_that_unwinds_closes() {
        let unwound = std::panic::catch_unwind(|| timed_once("unwinds", || panic!("inside the phase")));
        assert!(unwound.is_err());
        timed_once("unwinds", || spin(5));
        assert!(booked("unwinds") >= 5.0, "the phase stayed open after unwinding and booked nothing");
    }
}
