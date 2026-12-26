// =============================================================================
// fofc.rs
//
// the first-order flux correction (FOFC) orchestration, shared by every substrate that
// opts in (the MHD regimes + the hydro regimes). after a high-order stage the c2p of some
// zones goes unphysical (or non-finite); FOFC redoes those zones with a first-order (PCM +
// robust HLLE/light-cone) update from the physical stage-input state and, per zone, keeps
// whichever tier is physical: high-order, else first-order, else the frozen stage input.
//
// GRMHD replaces the last two tiers with a conservative recovery (`SourceReplay`): the spliced
// first-order flux and edge EMF are kept single-valued, and the only thing clipped is the
// pointwise geometric (metric) source, scaled to the largest fraction of the source ray that
// stays inside the Wu & Tang admissible set. that leaves nothing to freeze — a state the
// source-free low-order operator cannot make admissible is a statement about the timestep, and
// the orchestrator reports it up so the driver rejects the step and replays at a smaller dt.
//
// usage:
//  fofc_orchestrate(sim, prefix, has_additive, first_order_flux, c2p, godunov, source_apply);
//  where the closures dispatch the substrate's own first-order flux / c2p / godunov / source.
// =============================================================================

mod buffers;
pub(crate) use buffers::{fofc_comp, fofc_copy, troubled_from_status, fofc_flag_count, fofc_splice};
use buffers::push_candidate_outside;
pub use buffers::{fofc_select, fofc_select_with_body};

mod decision;
use decision::{
    post_first_fallback, horizon_split_count, decision_freezes, record_rejection_evidence,
    book_census, FOFC_FREEZE_HALT_STREAK, fofc_diagnostics_enabled, advance_freeze_streak,
};
pub use decision::horizon_flagged_count;

use symbi_algebra::OrderedNumeric;

use symbi_carrier::Scalar;

use symbi_grid::Field;

use symbi_sim::state::{ConsFieldsGeneric, FieldStore, PrimFieldsGeneric};

use symbi_sim::substrate_seam::{FofcDecision, FofcReport, RetryExclusion, SourceReplayOutcome};

use symbi_xpu::{MemorySpace, MemoryStorage};

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};


use crate::regimes::substrate_gpu::field_reduce;

use crate::regimes::substrate_kernels::{
    bind_by_manifest, coord_suffix, ct_role, dispatch_fields_each, free_payload,
    resolve_body_scalars,
};

use symbi_ir::emit::ReductionOp;

use symbi_ir::{CtCellCt, CtScratch, FieldBind, FieldRef};

// FOFC observability counters — the running totals of deliberate fallback events over a run, so a
// run can surface how often/where the first-order flux correction and the last-resort freeze fired
// (a limiter is fine as long as it is visible). `FALLBACK_CELLS` counts flagged-cell x
// substage events (a cell whose high-order c2p was unphysical and took the first-order redo);
// `FREEZE_CELLS` counts the frozen-cell x substage events (neither order recovered it -> held at the
// stage input). read + reset by the driver at its benchmark cadence to show a per-window delta.
static FOFC_FALLBACK_CELLS: AtomicU64 = AtomicU64::new(0);

static FOFC_FREEZE_CELLS: AtomicU64 = AtomicU64::new(0);

// the horizon-region subtotals: events whose cell center lies inside the configured
// horizon radius. on a black-hole run everything inside r_+ is causally disconnected
// from the exterior, so fallbacks there (e.g. the ring at the metric-guard radius,
// where the clamped metric's source is discontinuous) are expected and harmless —
// the acceptance criterion for a production run is exterior events == 0, and that
// signal must not be drowned by the interior's steady, legitimate firing.
static FOFC_FALLBACK_CELLS_HORIZON: AtomicU64 = AtomicU64::new(0);

static FOFC_FREEZE_CELLS_HORIZON: AtomicU64 = AtomicU64::new(0);

// the horizon radius (f64 bits) for the region split; 0.0 = no split (flat runs,
// and charts without a euclidean cell-center radius).
static FOFC_HORIZON_RADIUS_BITS: AtomicU64 = AtomicU64::new(0);

static FOFC_DIAGNOSTIC_POSTED: AtomicBool = AtomicBool::new(false);

/// the cumulative (fallback-cell, freeze-cell) FOFC event totals since the last `fofc_reset_stats`.
/// each is a sum over substages of the per-substage flagged/frozen interior-cell count.
pub fn fofc_stats() -> (u64, u64) {
    (
        FOFC_FALLBACK_CELLS.load(Ordering::Relaxed),
        FOFC_FREEZE_CELLS.load(Ordering::Relaxed),
    )
}

/// the (fallback, freeze) subtotals whose cells lie inside the configured horizon radius —
/// the causally disconnected region of a black-hole run. exterior counts are the totals
/// minus these. both zero when no horizon radius is configured.
pub fn fofc_horizon_stats() -> (u64, u64) {
    (
        FOFC_FALLBACK_CELLS_HORIZON.load(Ordering::Relaxed),
        FOFC_FREEZE_CELLS_HORIZON.load(Ordering::Relaxed),
    )
}

/// configure the horizon radius for the FOFC reporting split: events at euclidean cell-center
/// radius |x| < r_h book into the horizon subtotals of the census and the guard receipts.
/// cartesian charts only (the euclidean center radius is meaningless on an angular grid); 0
/// disables the split. host-memory runs only — a device run keeps global counts. the split is an
/// observation: step rejection and the freeze-streak halt read the store's own retry exclusion.
pub fn fofc_set_horizon_radius(r_h: f64) {
    FOFC_HORIZON_RADIUS_BITS.store(r_h.to_bits(), Ordering::Relaxed);
}

/// zero the fofc event counters (call at run start / after reading a window delta).
pub fn fofc_reset_stats() {
    FOFC_FALLBACK_CELLS.store(0, Ordering::Relaxed);
    FOFC_FREEZE_CELLS.store(0, Ordering::Relaxed);
    FOFC_FALLBACK_CELLS_HORIZON.store(0, Ordering::Relaxed);
    FOFC_FREEZE_CELLS_HORIZON.store(0, Ordering::Relaxed);
    FOFC_DIAGNOSTIC_POSTED.store(false, Ordering::Relaxed);
}

/// decode the recovery status into the troubled-cell flag over the interior and count it:
/// the first half of a correction pass, which a decomposed driver runs on every tile before
/// the flags cross the cuts. with an excision radius `r_exc > 0` the cells of the excised region
/// are dropped from the flag before the count, so they neither start a correction nor cross a
/// cut; the fill overwrites them. `r_exc = 0` decodes every interior cell.
pub(crate) fn fofc_mark<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    r_exc: f64,
) -> u64
where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let flag = &sim.workspace.fofc_flag;
    if r_exc > 0.0 {
        crate::regimes::substrate_kernels::dispatch_fofc_flag_unexcised(sim, r_exc, flag);
    } else {
        troubled_from_status(sim, flag);
    }
    fofc_flag_count(sim, flag)
}

/// the (live, saved) pairing of the step-entry conserved state of a gas regime: the conserved
/// vector, the passive scalar with it when the run carries one. `u_n` holds the step entry on
/// every scheme once `snapshot_retry` has written it.
fn gas_step_snapshot_pairs<'a, const D: usize, const DOF: usize, Mem, Sc>(
    sim: &'a FieldStore<D, DOF, Mem, Sc>,
) -> Vec<(&'a Field<Sc, D, Mem>, &'a Field<Sc, D, Mem>)>
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    let (cons, saved) = (&sim.fields.cons, &sim.workspace.u_n);
    let mut pairs = vec![(&cons.den, &saved.den)];
    for k in 0..DOF {
        pairs.push((&cons.mom[k], &saved.mom[k]));
    }
    if let (Some(live), Some(kept)) = (cons.nrg_field(), saved.nrg_field()) {
        pairs.push((live, kept));
    }
    if let (Some(live), Some(kept)) = (cons.chi_field(), saved.chi_field()) {
        pairs.push((live, kept));
    }
    pairs
}

/// whether the conserved vector is every input a fresh attempt of a step needs on `sim`: a
/// gas regime rebuilds its primitives and ghosts from it, and the passive scalar rides in it.
/// tracers and immersed bodies keep state outside the conserved vector.
pub(crate) fn gas_rollback_snapshot_is_complete<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
) -> bool
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    sim.tracers.is_none() && sim.continuous_tracers.is_none() && sim.immersed.is_none()
}

/// keep the step-entry conserved state of a gas regime: `u_n <- cons`, ghosts included. on a
/// multistage scheme the driver's own step snapshot writes the same buffer right after.
pub(crate) fn gas_snapshot_retry<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
) where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    crate::regimes::mhd_substrate::fofc_copy_fields(&gas_step_snapshot_pairs(sim));
}

/// restore the step-entry conserved state of a gas regime after a rejected step:
/// `cons <- u_n` over the allocated domain. the caller re-derives the primitives and fills
/// their ghosts, so the retry reconstructs from the entry state.
pub(crate) fn gas_restore_step<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
) where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    let pairs: Vec<_> = gas_step_snapshot_pairs(sim)
        .into_iter()
        .map(|(live, saved)| (saved, live))
        .collect();
    crate::regimes::mhd_substrate::fofc_copy_fields(&pairs);
}

/// the number of set troubled-cell flags inside `region`, ghost cells included.
pub(crate) fn fofc_flags_in<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    region: &symbi_algebra::Domain<D>,
) -> u64
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    field_reduce(&sim.workspace.fofc_flag, region, ReductionOp::Add) as u64
}

/// the constrained-transport hooks of the FOFC redo, carried as one value: four
/// same-signature closures traveled as positional arguments, so transposing two of
/// them typechecked and linked while corrupting `bcell` only on FOFC cells. hydro
/// regimes pass `CtHooks::none()`; MHD names each field at the call site. a flagged
/// cell needs first-order (diffused) B to recover, so the redo re-runs the CT with
/// the edge EMF spliced (HO off the fallback region, FO on it):
///  - `save`         : bflux -> bflux_ho + efield -> efield_ho (the HO induction flux +
///    edge EMF), before the FO flux redo overwrites them.
///  - `restore`      : bcell <- bcell_stage (the stage-input cell B, so the recomputed
///    EMF + the cell-B predictor read the correct base).
///  - `flux_and_curl`: after the FO flux + gas splice, before the godunov — splice
///    bflux, recompute the FO edge EMF (Contact/HLL), splice the edge EMF (HO on
///    non-flagged edges, FO on flagged), restore bface <- bface_n and re-curl. gives
///    flagged cells FO B, leaves non-flagged B unchanged.
///  - `resync`       : bcell_from_bface (the patch-applying stages only) — re-interp
///    `bcell` from the re-curled face field + the small (FO-vs-FO) energy patch.
pub(crate) struct CtHooks<S1, S2, S3, S4>
where
    S1: Fn(),
    S2: Fn(),
    S3: Fn(),
    S4: Fn(),
{
    pub save: S1,
    pub restore: S2,
    pub flux_and_curl: S3,
    pub resync: S4,
}

fn ct_noop() {}

impl CtHooks<fn(), fn(), fn(), fn()> {
    /// the hydro case: no induction flux, no cell B, nothing to re-curl or re-sync.
    pub fn none() -> Self {
        CtHooks {
            save: ct_noop,
            restore: ct_noop,
            flux_and_curl: ct_noop,
            resync: ct_noop,
        }
    }
}

/// the face-based FOFC flow. (1) decode the recovery's C2pStatus into the TroubledCell flag
/// over the interior, boundary-fill the flag; early-out if none. (2) save the high-order fluxes.
/// (3) restore cons <- u_stage so the first-order flux reconstructs from the physical stage input;
/// c2p. (4) re-flux at first order (the caller's `first_order_flux`). (5) splice per face: keep the
/// first-order flux where either adjacent cell is flagged, else the saved high-order flux — one flux
/// per face. (6) the single conservative godunov from the spliced fluxes (+ additive source); c2p.
/// (7) the freeze tier holds the stage input on any cell the spliced update still left unphysical
/// (the documented single-cell conservation waiver); c2p to re-derive the primitive. a frozen
/// cell the recovery still finds outside the admissible set rejects the attempt. because every
/// face carries one flux, the update telescopes exactly across every fallback boundary — the mass /
/// momentum / energy created at flag boundaries by a per-cell state replacement is gone. the caller
/// supplies the substrate's own first-order flux (per direction) / c2p / godunov / source_apply.
///
/// step (6) is where GRMHD diverges: `source_replay` completes the substage itself with the
/// geometric source limited per cell. the correcting select writes the FreezeApplied mask (the
/// act, per cell), and the returned [`FofcReport`] carries the troubled and frozen counts, the
/// replay path, and the accept/retry decision — a substage whose stage input is unrecoverable at
/// this timestep reports `RetryStep`, and the driver rolls the step back and replays it at a
/// smaller dt (the rollback discards the selected state; the act is still the act).
pub(crate) fn fofc_orchestrate<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    prefix: &str,
    // the DOF-lift tag distinguishing the spherical-swirl (DOF > D) fofc kernels from the DOF == D
    // ones (both share the `_{D}d` grid tag); "" for DOF == D and for the always-3-vector MHD.
    dof_sfx: &str,
    // the configured excision radius; 0 on a run without excision. the excised cells start no
    // correction (see `fofc_mark`).
    r_exc: f64,
    // the stage tag the correction runs under (1 the first stage), named in the evidence of a
    // retry request
    stage: u8,
    has_additive: bool,
    freeze_streak: &AtomicU32,
    first_order_flux: impl Fn(usize),
    c2p: impl Fn(),
    godunov: impl Fn(),
    source_apply: impl Fn(),
    // the immersed-body source (gravity + accretion), re-applied in the redo exactly as the
    // high-order substage does it (hierarchy.rs: godunov -> additive -> body). the redo restores
    // `u_stage` (the stage input, before any source) and re-runs the godunov, so without this a
    // FO/freeze-selected cell near a body would lose its body source for the substage — precisely
    // the cells where fallback is most likely. self-gating (no-op when the sim has no bodies); a
    // no-op where the godunov already fuses the body (iso cartesian), so it never double-applies.
    body_apply: impl Fn(),
    // the driver's composite step on a stage update, applied after the redo's update and its
    // sources, where the first span's update passed it
    redo_update: &mut dyn FnMut(),
    // the admissible-boundary projection (GR-hydro): blend every spliced cell toward the admissible
    // stage-input anchor onto partial-G before the c2p, so the recovery succeeds on every cell and the
    // freeze tier below fires only on a genuinely inadmissible anchor. a no-op for regimes without a
    // baked projection (flat, MHD, iso), which keep the freeze parachute. curved GRMHD returns the
    // projection ledger receipt for this pass; every other regime returns None.
    project: impl Fn() -> Option<symbi_sim::projection_ledger::ProjectionReceipt>,
    // the freeze-tier body parachute: `Some((dt_eff, gamma))` when the sim carries immersed bodies and
    // the regime has a `_with_body` freeze-select kernel (adiabatic only). a frozen cell holds the
    // stage input `u_stage` (pre-body), so `body_apply` above — which targets the live cons — never
    // reaches it; the with-body select instead evolves the parachute by the body source inline. `None`
    // falls back to the plain `fofc_select` (regimes without the kernel keep the pre-body freeze).
    body_freeze: Option<(f64, f64)>,
    // the MHD constrained-transport hooks (see `CtHooks`); `CtHooks::none()` for hydro.
    ct: CtHooks<impl Fn(), impl Fn(), impl Fn(), impl Fn()>,
    // the GRMHD conservative source replay, called once the single-valued gas flux and edge EMF are
    // spliced: it limits the (non-conservative) geometric source to the largest admissible fraction
    // of the source ray instead of blending whole cell states, so the flux and CT operators stay
    // untouched. every other regime reports the shared redo.
    source_replay: impl Fn() -> SourceReplayOutcome,
    // true requests whole-step replay for any exterior freeze. false accepts a
    // frozen state only if the recovery certifies it as admissible.
    retry_on_freeze: bool,
) -> FofcReport
where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let ws = &sim.workspace;
    let flag = &ws.fofc_flag;
    // host gate + flag: the TroubledCell decode of the recovery's status channel over the
    // interior. FOFC only corrects a flagged cell (a physical one keeps its high-order flux
    // on every non-fallback face), so with none the whole pass is a no-op — skip it. a clean
    // substage costs one pointwise decode + a reduction, skipping the flux sweep + two extra
    // c2p passes.
    // a stage folded in two marked the flag before the flags crossed the cuts; the flag then
    // stands as marked and is only counted here.
    let troubled = if ws.fofc_marked.swap(false, Ordering::Relaxed) {
        fofc_flag_count(sim, flag)
    } else {
        fofc_mark(sim, r_exc)
    };
    // a neighboring tile's troubled cell in this tile's first ghost layer puts a face the two
    // tiles share on the first-order flux; this tile then runs the pass with a clean interior
    // so both sides of that face take the same flux. the driver that raised the mark has
    // already written the neighbor's flags into the cut ghosts.
    let cut_trouble = ws.fofc_cut_trouble.load(Ordering::Relaxed);
    if troubled == 0 && !cut_trouble {
        advance_freeze_streak(freeze_streak, 0);
        return FofcReport::of_pass(
            0,
            0,
            0,
            SourceReplayOutcome::SharedRedo,
            FofcDecision::Accept,
        );
    }
    if troubled > 0 {
        if let (Some(host), Some(flag)) = (sim.host(), flag.host()) {
            post_first_fallback(host, flag);
        }
    }
    // boundary-consistent ghosts for the flag: a face straddling the periodic wrap (or any boundary)
    // must take one first-order decision from both of its cells, else the splice re-creates the very
    // non-conservation it exists to remove.
    crate::regimes::mhd_substrate::flag_ghost_fill(
        sim,
        flag,
        crate::kernels::support::to_bc_array::<D>(&sim.boundaries),
    );

    let (cons, prim) = (&sim.fields.cons, &sim.fields.prim);
    // save the high-order fluxes before the first-order redo overwrites the live buffers. the
    // componentwise conserved copy is exactly `fofc_restore` (d_x = s_x), reused on the per-direction
    // flux ConsFields.
    for dir in 0..D {
        fofc_copy(
            sim,
            prefix,
            dof_sfx,
            "restore",
            (&sim.fields.flux[dir], prim),
            (&ws.flux_ho[dir], prim),
        );
    }
    (ct.save)(); // MHD: bflux -> bflux_ho + efield -> efield_ho (the HO induction flux + edge EMF)
    // the stage input via the accessor: at the first stage of a multi-stage scheme
    // the driver elides the cons -> u_stage copy (u_n is the stage input), so a
    // direct ws.u_stage read restores from a stale (first step: zeroed) buffer —
    // the redo then rebuilds the flow from garbage and the freeze tier both
    // fires where it should not and parachutes into zeros where it fires.
    fofc_copy(
        sim,
        prefix,
        dof_sfx,
        "restore",
        (sim.stage_input(), prim),
        (cons, prim),
    );
    (ct.restore)(); // MHD: bcell <- bcell_stage (stage-input cell B, the correct EMF/predictor base)
    c2p();
    for dir in 0..D {
        first_order_flux(dir);
    }
    for dir in 0..D {
        fofc_splice(sim, prefix, dof_sfx, dir, flag, &ws.flux_ho[dir]);
    }
    (ct.flux_and_curl)(); // MHD: splice bflux, recompute + splice the edge EMF, re-curl bface_n -> FO B on flagged
    let replay = source_replay();
    match replay {
        SourceReplayOutcome::ConservativeReplay => {}
        SourceReplayOutcome::SharedRedo => {
            godunov();
            (ct.resync)(); // MHD: bcell_from_bface (patch stages) — re-interp bcell + the small FO-vs-FO patch
            if has_additive {
                source_apply();
            }
            body_apply(); // re-apply the immersed-body source on the redo (mirrors the HO godunov->additive->body order)
        }
    }
    redo_update();
    // admissible-boundary projection — the tier below every conservative correction above, and it
    // must sit below all of them: the flux splice and the source limiter both act on the operator
    // (a face flux, a source magnitude) and neither can move a cell that is already outside G. this
    // maps such a cell onto partial-G along the segment to the admissible stage-input anchor, so the
    // freeze tier afterwards counts only a genuinely inadmissible anchor. exact passthrough on an
    // admissible cell, hence a no-op wherever the tiers above already succeeded. a no-op entirely
    // for regimes with no baked projection (flat MHD, iso), which keep the freeze parachute.
    push_candidate_outside(sim, stage);
    let projection_receipt = project();
    c2p();
    // the correcting select is the only component that freezes, and therefore the only
    // reporter: it writes the chosen state and the FreezeApplied mask together. it runs
    // before the retry decision below — on a rejected step the driver's rollback discards
    // the selected state, and the report still records the act that was performed.
    let freeze = &ws.freeze_applied;
    match body_freeze {
        Some((dt_eff, gamma)) => fofc_select_with_body(sim, prefix, dt_eff, gamma, freeze),
        None => fofc_select(sim, prefix, dof_sfx, sim.stage_input(), cons, prim, freeze),
    }
    c2p();
    // persistent-freeze fail-loud: the freeze act holds the stage input where even full
    // first-order fluxes leave a cell unphysical. it is the rare correct parachute for a
    // genuinely hard cell (isolated in time), so a single firing is not a failure — but a
    // poisoned source / initial datum that FOFC cannot fix freezes every stage. track the
    // consecutive streak and halt loudly once it persists.
    let frozen = fofc_flag_count(sim, freeze);
    // the freeze acts that count as decision evidence — for the freeze-streak halt below and the
    // step retry — are the store's own, under its retry exclusion: every act unless the run names
    // one. the reporting split inside the configured horizon radius is a separate observation for
    // the census and the guard receipts and takes no part in either decision.
    let frozen_interior = if frozen > 0 {
        horizon_split_count(sim, freeze)
    } else {
        0
    };
    let exterior_froze = if frozen > 0 {
        decision_freezes(sim, freeze, frozen)
    } else {
        0
    };
    let streak = advance_freeze_streak(freeze_streak, exterior_froze);
    // the halt above fires on a sixteen-substage streak, so the freezes that
    // precede it are recovered silently; the first few carry the location where
    // admissibility erosion begins, which no post-mortem can recover. enabled
    // by SIMBI_FOFC_DIAGNOSTICS=1.
    if exterior_froze > 0 && fofc_diagnostics_enabled() {
        static LOGGED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if n < 64 {
            let first = sim
                .host()
                .and_then(symbi_sim::hydro_ops::first_c2p_error)
                .map(|(coord, code)| format!("{coord:?}:{code}"))
                .unwrap_or_else(|| "unavailable".to_string());
            eprintln!("[fofc] {exterior_froze} exterior freeze(s), streak {streak}, first {first}");
        }
    }
    if streak >= FOFC_FREEZE_HALT_STREAK {
        // the host scans name the failure on host-dereferenceable storage; device-local storage
        // reports the halt without them
        let host = sim.host();
        let c2p_errors = host
            .map(|h| symbi_sim::hydro_ops::scan_c2p_errors(h).to_string())
            .unwrap_or_else(|| "unavailable".to_string());
        let first_error = host
            .and_then(symbi_sim::hydro_ops::first_c2p_error)
            .map(|(coord, code)| format!("{coord:?}:{code}"))
            .unwrap_or_else(|| "unavailable".to_string());
        let first_state = host
            .and_then(symbi_sim::hydro_ops::first_c2p_failure_state)
            .unwrap_or_else(|| "unavailable".to_string());
        panic!(
            "FOFC last-resort freeze fired on {streak} consecutive substages outside any configured \
             excision region (regime={prefix}{dof_sfx}): the first-order redo leaves this zone's stage \
             input outside the admissible set at every retried timestep. projected c2p errors: \
             {c2p_errors}; first host error: {first_error}; first state: {first_state}."
        );
    }
    // a freeze discards the flux update on one side of a shared face. runs
    // requiring conservative replay retry the step even for an admissible
    // frozen state. other runs test the recovered state after the select.
    // the accepted substage is admissible on every exterior cell, judged by the recovery's
    // certificate of the raw recovered state (positive density and pressure, finite velocity,
    // finite field), which applies no floor. a frozen magnetized cell holds its stage-input gas
    // while constrained transport has advanced the faces it shares with its neighbors, and the
    // pair can leave the internal energy negative; a frozen gas cell holds its stage input, which
    // is inadmissible only where that input already was. such an attempt is rejected whole, and
    // the driver replays the step from its entry state (gas, cell and face field, bodies,
    // ledgers) at a smaller timestep, under the same streak and retry bounds; an entry state that
    // is itself inadmissible ends the run at the streak or the guard with the diagnostic.
    let inadmissible = if frozen > 0 && !retry_on_freeze {
        troubled_from_status(sim, &ws.fofc_inadmissible);
        let count = fofc_flag_count(sim, &ws.fofc_inadmissible);
        if count > 0 {
            decision_freezes(sim, &ws.fofc_inadmissible, count)
        } else {
            0
        }
    } else {
        0
    };
    let rejects = (exterior_froze > 0 && retry_on_freeze) || inadmissible > 0;
    let decision = if rejects && streak < FOFC_FREEZE_HALT_STREAK {
        FofcDecision::RetryStep
    } else {
        FofcDecision::Accept
    };
    if decision == FofcDecision::RetryStep {
        let evidence = if retry_on_freeze { freeze } else { &ws.fofc_inadmissible };
        record_rejection_evidence(sim, evidence, stage);
    }
    // the horizon subtotals split on the channel masks: the troubled subset from
    // the flag, the frozen subset from the freeze-applied mask.
    let troubled_interior = horizon_split_count(sim, flag);
    // the guard receipt, minted at the sites that performed the acts: troubled
    // from the recovery flag, frozen from the freeze-applied mask.
    let guards = symbi_sim::guard_ledger::GuardReceipt::of_pass(
        troubled,
        troubled_interior,
        frozen,
        frozen_interior,
    );
    // a clean interior driven by a neighbor's trouble across a cut reports the acts of its
    // shared redo without a troubled count of its own
    let report = if troubled == 0 {
        FofcReport::of_cut_pass(frozen, exterior_froze, replay, decision)
    } else {
        FofcReport::of_pass(troubled, frozen, exterior_froze, replay, decision)
    }
    .with_receipt(projection_receipt)
    .with_guards(guards);
    // the process-global census counters observe the report as attempted events.
    book_census(&report, troubled_interior, frozen_interior);
    report
}
