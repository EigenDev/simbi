// =============================================================================
// stage_pipeline_law.rs
//
// the stage-sequence equality law: the uni-grid driver (`sim::evolve::step`,
// folding STAGE_PIPELINE) and the hierarchy driver (`Hierarchy::level_stage`,
// a hand-maintained copy) must issue the identical per-stage kernel-call
// sequence under every gate combination. the two sequences are hand-copies of
// one another, and a phase added to one but not the other runs silently
// short on whichever driver a run happens to take — the python frontend
// always drives the hierarchy, so such drift freezes the missing physics in
// every python run while uni-grid tests stay green.
//
// mechanism: a recording kernel set logs every trait-method call; both
// drivers advance the same tiny sim for the same steps; the logs must be
// equal (not merely same-set: ordering and per-stage multiplicity count) for
// all 2^3 combinations of (additive source, fofc, passive scalar). immersed
// bodies are excluded: their per-step machinery (penalize/feedback/motion)
// legitimately differs between drivers and is gated by its own equivalence
// suite (decomp_body_equivalence).
//
// run: cargo test -p symbi --test stage_pipeline_law
// =============================================================================

use std::sync::{Arc, Mutex};
use symbi_hydro::quantity::{Density, Pressure};

use symbi::sim::evolve::{KernelSet, evolve};
use symbi::sim::refinement::Hierarchy;
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_geometry::Cartesian;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::newtonian::Newtonian;
use symbi_hydro::state::Prim;
use symbi_xpu::{CpuSpace, HostMemory};

const GAMMA: f64 = 1.4;
const N: usize = 8;

type Sim = SimState<Newtonian, 2, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>;
type Store = FieldStore<2, 2, HostMemory, f64>;

/// records every kernel-set call in order; touches no fields. `dt` is fixed so
/// both drivers take identical steps. the post-step gates (a viscous transport,
/// an excision region needing `excise_passes` fill passes) are off unless
/// `with_post_step` turns them on.
#[derive(Clone)]
struct Recorder {
    log: Arc<Mutex<Vec<String>>>,
    /// the captures of the correction's face input, counted beside the call log
    face_snapshots: Arc<Mutex<usize>>,
    additive: bool,
    fofc: bool,
    viscous: bool,
    excise_passes: usize,
    /// whether the acts a stage adds around its kernel phases are logged with the phases: the
    /// dye flux, the extrema of the stage output, the troubled-cell mark and the wall receipt
    acts: bool,
    /// the recovery status the set reports where it is set, in place of the store's
    recovery_code: Option<u8>,
}

/// the fill passes the recorded excision region needs; more than one, so the
/// per-pass multiplicity is part of the compared sequence
const EXCISE_PASSES: usize = 2;

impl Recorder {
    fn new(additive: bool, fofc: bool) -> Self {
        Self {
            log: Arc::new(Mutex::new(Vec::new())),
            face_snapshots: Arc::new(Mutex::new(0)),
            additive,
            fofc,
            viscous: false,
            excise_passes: 0,
            acts: false,
            recovery_code: None,
        }
    }
    /// the recovery reporting `code` on every store
    fn with_recovery_code(mut self, code: u8) -> Self {
        self.recovery_code = Some(code);
        self
    }
    /// the stage's acts logged beside its phases
    fn with_acts(mut self) -> Self {
        self.acts = true;
        self
    }
    fn push_act(&self, s: &str) {
        if self.acts {
            self.push(s);
        }
    }
    /// the post-step operators gated on: the viscous transport and the excision passes
    fn with_post_step(mut self) -> Self {
        self.viscous = true;
        self.excise_passes = EXCISE_PASSES;
        self
    }
    fn push(&self, s: &str) {
        self.log.lock().unwrap().push(s.to_string());
    }
    fn take(&self) -> Vec<String> {
        std::mem::take(&mut *self.log.lock().unwrap())
    }
}

impl KernelSet<2, 2, HostMemory, f64> for Recorder {
    fn flux(&self, _s: &Store, dir: usize) {
        self.push(&format!("flux{dir}"));
    }
    fn flux_apart(&self, _store: &Store) -> Option<symbi::sim::substrate_seam::FluxApart<2, 2, HostMemory, f64>> {
        let log = self.log.clone();
        Some(Box::new(move |_s, dir| log.lock().unwrap().push(format!("flux{dir}"))))
    }
    fn godunov_apart(&self) -> Option<symbi::sim::substrate_seam::UpdateApart<2, 2, HostMemory, f64>> {
        let log = self.log.clone();
        Some(Box::new(move |_s, _dt, _a0, _ac| log.lock().unwrap().push("godunov_stage".to_string())))
    }
    fn c2p_apart(&self) -> Option<symbi::sim::substrate_seam::RecoveryApart<2, 2, HostMemory, f64>> {
        let log = self.log.clone();
        Some(Box::new(move |_s| log.lock().unwrap().push("c2p".to_string())))
    }
    fn c2p(&self, _s: &Store) {
        self.push("c2p");
    }
    fn chi_flux(&self, _s: &Store) {
        self.push_act("chi_flux");
    }
    fn recovery_status(&self, s: &Store) -> u8 {
        self.recovery_code.unwrap_or_else(|| symbi_sim::hydro_ops::scan_c2p_errors(s).0)
    }
    fn stage_extremes(&self, _s: &Store) -> Option<(symbi_sim::conservation_ledger::Extreme, symbi_sim::conservation_ledger::Extreme)> {
        self.push_act("stage_extremes");
        None
    }
    fn fofc_mark(&self, _s: &Store) -> u64 {
        self.push_act("fofc_mark");
        0
    }
    fn wall_sums(&self, _s: &Store) -> Option<Vec<(usize, usize, symbi_sim::conservation_ledger::WallSums)>> {
        self.push_act("wall_receipt");
        None
    }
    fn snapshot_stage_faces(&self, _s: &Store) {
        *self.face_snapshots.lock().unwrap() += 1;
    }
    fn godunov_stage(&self, _s: &Store, _dt: f64, _a0: f64, _ac: f64) {
        self.push("godunov_stage");
    }
    fn cfl(&self, _s: &Store) -> f64 {
        1e-3
    }
    fn ghost_fill(&self, _s: &Store) {
        self.push("ghost_fill");
    }
    fn snapshot(&self, _s: &Store) {
        self.push("snapshot");
    }
    fn fofc(
        &self,
        _s: &Store,
        _dt: f64,
        _a0: f64,
        _ac: f64,
        _stage: u8,
        _redo_update: &mut dyn FnMut(),
    ) -> symbi_sim::substrate_seam::FofcReport {
        self.push("fofc");
        symbi_sim::substrate_seam::FofcReport::inactive()
    }
    fn fofc_active(&self) -> bool {
        self.fofc
    }
    fn stage_emf(&self, _s: &Store, _args: symbi_sim::stage::StageArgs) {
        self.push("stage_emf");
    }
    fn axis_emf(&self, _s: &Store) {
        self.push("axis_emf");
    }
    fn stage_curl(&self, _s: &Store, _args: symbi_sim::stage::StageArgs) {
        self.push("stage_curl");
    }
    fn efield(&self, _s: &Store) {
        self.push("efield");
    }
    fn wave_speeds(&self, _s: &Store) {
        self.push("wave_speeds");
    }
    fn body_source(&self, _s: &Store, _dt: f64) {
        self.push("body_source");
    }
    fn has_additive_source(&self) -> bool {
        self.additive
    }
    fn copy_stage_input(&self, _s: &Store) {
        self.push("snapshot_stage");
    }
    fn source_apply(&self, _s: &Store, _w: f64) {
        self.push("source_apply");
    }
    fn chi_update(&self, _s: &Store, _dt: f64, _a0: f64, _ac: f64) {
        self.push("chi_update");
    }
    fn viscous(&self, _s: &Store, _dt: f64) {
        self.push("viscous");
    }
    fn is_viscous(&self) -> bool {
        self.viscous
    }
    fn excise_pass_count(&self, _s: &Store) -> usize {
        self.excise_passes
    }
    fn penalize(&self, _s: &Store, _dt: f64) {
        self.push("penalize");
    }
    fn body_feedback(&self, _s: &Store, _dt: f64) {
        self.push("body_feedback");
    }
    fn horizon_accretion(&self, _s: &Store, _r: f64) -> Option<symbi_sim::driver::HorizonPartial> {
        self.push("horizon_accretion");
        Some(symbi_sim::driver::HorizonPartial::from_rates(0.0, 0.0))
    }
    fn excise_sweep(&self, _s: &Store) {
        self.push("excise_sweep");
    }
    fn excise_finalize(&self, _s: &Store) {
        self.push("excise_finalize");
    }
}

fn tiny_sim(with_chi: bool) -> Sim {
    let dx = 2.0 / N as f64;
    let sim = Sim::build(Newtonian, IdealGas { gamma: GAMMA }, Cartesian)
        .cells([N, N])
        .origin([-1.0, -1.0])
        .spacing([dx, dx])
        .boundaries(Boundaries::uniform(BoundaryType::Outflow))
        .allocate()
        .expect("sim")
        .set_initial(|_| Prim::adiabatic(Density(1.0), Tensor::new([0.0, 0.0]), Pressure(1.0)))
        .build();
    if with_chi {
        sim.with_passive_scalar().expect("chi alloc")
    } else {
        sim
    }
}

// the per-step extras (viscous, excise, horizon ledger, penalize, feedback)
// under the same equality demand. an extra present in one driver only — a
// horizon-ledger booking, say — reports zero on every run that takes the other
// driver, and only a per-step sequence comparison catches it.
#[test]
fn both_drivers_issue_the_identical_per_step_sequence_with_bodies() {
    const T: f64 = 2.5e-3;
    // three body configurations: none; a one-way gravitational mass (feedback
    // reduction skipped by the needs_feedback gate on both drivers); a two-way
    // rigid body plus a GR horizon diagnostic body (penalize + feedback +
    // shell-flux ledger all active).
    let configs: Vec<(&str, Option<symbi_ib::BodyCollection<f64, 2>>)> = vec![
        ("none", None),
        (
            "one-way-grav",
            Some(
                symbi_ib::BodyCollection::new().add(symbi_ib::Body::gravitational(
                    0,
                    Tensor::new([0.0, 0.0]),
                    Tensor::zeros(),
                    1.0,
                    0.1,
                    0.05,
                )),
            ),
        ),
        (
            "two-way-rigid+horizon",
            Some(
                symbi_ib::BodyCollection::new()
                    .add(
                        symbi_ib::Body::rigid_sphere(
                            0,
                            Tensor::new([0.0, 0.0]),
                            Tensor::zeros(),
                            1.0,
                            0.2,
                            0.05,
                            true,
                        )
                        .with_two_way_coupling(true),
                    )
                    .add(symbi_ib::Body::horizon(1, 0.3, 0.6)),
            ),
        ),
    ];
    for (tag, bodies) in configs {
        let rec_a = Recorder::new(false, false).with_post_step();
        let mut sim_a = tiny_sim(false);
        if let Some(b) = bodies.clone() {
            sim_a = sim_a.with_bodies(b);
        }
        evolve(&mut sim_a, &rec_a, T).expect("uni-grid drive");
        let uni = rec_a.take();

        let rec_b = Recorder::new(false, false).with_post_step();
        let mut sim_b = tiny_sim(false);
        if let Some(b) = bodies.clone() {
            sim_b = sim_b.with_bodies(b);
        }
        let mut hier = Hierarchy::single(sim_b, rec_b.clone());
        hier.evolve(T).expect("hierarchy drive");
        let hi = rec_b.take();

        assert_eq!(
            uni, hi,
            "per-step sequences diverged for bodies = {tag}:\nuni-grid:  {uni:?}\nhierarchy: {hi:?}"
        );
        // both post-step operators issued, the excision with every one of its passes
        let count = |name: &str| uni.iter().filter(|p| *p == name).count();
        assert!(count("viscous") > 0, "the viscous gate is on but no viscous transport was issued");
        assert!(count("excise_finalize") > 0, "the excision gate is on but no excision was issued");
        assert_eq!(count("excise_sweep"), EXCISE_PASSES * count("excise_finalize"), "an excision ran short of its passes");
        // the excision closes every stage and the step: two stages and the post-step fold per
        // rk2 step, the per-step snapshot marking each step
        assert_eq!(count("excise_finalize"), 3 * count("snapshot"), "an excision is missing from a stage end or the step end");
        match tag {
            "none" => assert!(!uni.contains(&"penalize".to_string())),
            "one-way-grav" => {
                assert!(uni.contains(&"penalize".to_string()));
                assert!(
                    !uni.contains(&"body_feedback".to_string()),
                    "one-way mass must skip the feedback reduction"
                );
            }
            _ => {
                assert!(uni.contains(&"penalize".to_string()));
                assert!(uni.contains(&"body_feedback".to_string()));
                assert!(
                    uni.contains(&"horizon_accretion".to_string()),
                    "the horizon ledger must be booked on both drivers"
                );
            }
        }
    }
}

// the decomposed (gpus > 1) driver against the canonical sequence, modulo its
// three documented structural deltas — anything else is drift:
//   - no stage-input elision: snapshot_stage runs at every gated stage,
//     including stage 0 of a multi-stage scheme (the uni-grid driver elides
//     that copy into the per-step snapshot);
//   - one more ghost_fill closing every run of ghost_fills: the physical
//     refill after the halo exchange (cut-corner consistency);
//   - the excise protocol is sweep-based with its own equivalence oracle
//     (decomp_excise_equivalence), so excise-family calls are normalized out
//     of both logs here, with the halo refresh the decomposed driver issues
//     after each sweep and after the finalize.
// the passive scalar is config-fenced off this driver, so chi stays false.
#[test]
fn decomposed_driver_matches_the_canonical_sequence_modulo_documented_deltas() {
    use symbi::sim::decomp::{LocalCopy, evolve_decomposed};
    const T: f64 = 2.5e-3;
    for additive in [false, true] {
        for fofc in [false, true] {
            let rec_a = Recorder::new(additive, fofc);
            let mut sim_a = tiny_sim(false);
            evolve(&mut sim_a, &rec_a, T).expect("uni-grid drive");
            let uni = rec_a.take();

            // transform the canonical log by the documented deltas: drop the
            // excise family, close every ghost_fill run with the refill after the
            // exchange, and materialize the elided stage-0 snapshot_stage (it
            // directly follows the per-step snapshot in the canonical order).
            let gated = additive || fofc;
            let mut expected: Vec<String> = Vec::new();
            for ph in with_exchange_refills(&uni) {
                let snapshot = ph == "snapshot";
                expected.push(ph);
                if snapshot && gated {
                    expected.push("snapshot_stage".to_string());
                }
            }

            let rec_c = Recorder::new(additive, fofc);
            let mut sim_c = tiny_sim(false);
            let stores: &mut [&mut Store] = &mut [&mut sim_c];
            let kernels: Vec<&Recorder> = vec![&rec_c];
            evolve_decomposed(
                stores,
                &kernels,
                [1, 1],
                &[0],
                Timestepping::Rk2,
                0.0,
                T,
                u64::MAX,
                &LocalCopy,
                |_, _, _| std::ops::ControlFlow::Continue(()),
            );
            let dec: Vec<String> = rec_c
                .take()
                .into_iter()
                .filter(|p| !p.starts_with("excise"))
                .collect();

            assert_eq!(
                dec, expected,
                "decomposed sequence drifted from the canonical (additive={additive}, \
                 fofc={fofc}):\ndecomposed: {dec:?}\nexpected:   {expected:?}"
            );
        }
    }
}

// the decomposed driver's per-step extras (viscous / penalize / gated
// feedback) against the canonical order, with a two-way body active — the
// same transform as the stage law (excise family normalized: the decomposed
// sweep protocol has its own oracle; body motion is driver-level shared code,
// invisible to the recorder on every driver).
#[test]
fn decomposed_per_step_extras_match_the_canonical_order() {
    use symbi::sim::decomp::{LocalCopy, evolve_decomposed};
    const T: f64 = 2.5e-3;
    let bodies = || {
        symbi_ib::BodyCollection::new().add(
            symbi_ib::Body::rigid_sphere(
                0,
                Tensor::new([0.0, 0.0]),
                Tensor::zeros(),
                1.0,
                0.2,
                0.05,
                true,
            )
            .with_two_way_coupling(true),
        )
    };

    let rec_a = Recorder::new(false, false).with_post_step();
    let mut sim_a = tiny_sim(false).with_bodies(bodies());
    evolve(&mut sim_a, &rec_a, T).expect("uni-grid body drive");
    let mut expected: Vec<String> = Vec::new();
    for ph in with_exchange_refills(&rec_a.take()) {
        let snapshot = ph == "snapshot";
        expected.push(ph);
        // this sim carries bodies, and the immersed-body pass evaluates its contribution at
        // the stage input, so the snapshot is gated on. the decomposed driver does not elide
        // the stage-0 copy, so it materializes right after the per-step snapshot.
        if snapshot {
            expected.push("snapshot_stage".to_string());
        }
    }

    let rec_c = Recorder::new(false, false).with_post_step();
    let mut sim_c = tiny_sim(false).with_bodies(bodies());
    let stores: &mut [&mut Store] = &mut [&mut sim_c];
    let kernels: Vec<&Recorder> = vec![&rec_c];
    evolve_decomposed(
        stores,
        &kernels,
        [1, 1],
        &[0],
        Timestepping::Rk2,
        0.0,
        T,
        u64::MAX,
        &LocalCopy,
        |_, _, _| std::ops::ControlFlow::Continue(()),
    );
    let raw = rec_c.take();
    // the decomposed driver ran every excision pass the region asks for
    let count = |name: &str| raw.iter().filter(|p| *p == name).count();
    assert!(count("excise_finalize") > 0, "the excision gate is on but the decomposed driver issued no excision");
    assert_eq!(count("excise_sweep"), EXCISE_PASSES * count("excise_finalize"), "a decomposed excision ran short of its passes");
    let dec = without_excise_protocol(&raw);

    assert_eq!(
        dec, expected,
        "decomposed per-step extras drifted:\ndecomposed: {dec:?}\nexpected:   {expected:?}"
    );
    assert!(expected.contains(&"penalize".to_string()));
    assert!(expected.contains(&"body_feedback".to_string()));
    assert!(expected.contains(&"viscous".to_string()));
}

/// a decomposed log with the excise protocol normalized out: every excise-family call and
/// the one halo refresh (a ghost_fill) the protocol issues after each sweep and after the
/// finalize. the protocol is gated by its own equivalence oracle (decomp_excise_equivalence)
fn without_excise_protocol(log: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(log.len());
    let mut after_excise = false;
    for p in log {
        if p.starts_with("excise") {
            after_excise = true;
            continue;
        }
        if after_excise && p == "ghost_fill" {
            after_excise = false;
            continue;
        }
        after_excise = false;
        out.push(p.clone());
    }
    out
}

// law completeness: every phase in the canonical table must actually appear in
// the recorded logs when its gate is on. this closes the recorder-coupling
// gap: a phase added to STAGE_PIPELINE whose recorder method is missing would
// no-op identically on every driver — the equality laws would still pass while
// their coverage silently shrank. iterating the exported table makes that
// impossible: the new phase's name never appears and this test names it.
#[test]
fn every_canonical_phase_appears_in_the_recorded_union() {
    const T: f64 = 2.5e-3;
    let mut union: Vec<String> = Vec::new();

    // all scalar gates on at once (additive + fofc + chi)...
    let rec = Recorder::new(true, true);
    let mut sim = tiny_sim(true);
    evolve(&mut sim, &rec, T).expect("gated drive");
    union.extend(rec.take());

    // ...plus a body-bearing run for the Bodies gate, with the post-step gates on.
    let rec = Recorder::new(false, false).with_post_step();
    let mut sim = tiny_sim(false).with_bodies(symbi_ib::BodyCollection::new().add(
        symbi_ib::Body::gravitational(0, Tensor::new([0.0, 0.0]), Tensor::zeros(), 1.0, 0.1, 0.05),
    ));
    evolve(&mut sim, &rec, T).expect("body drive");
    union.extend(rec.take());

    for ph in symbi_sim::stage::STAGE_PIPELINE {
        // the flux phase logs per direction ("flux0", "flux1"); every other
        // phase logs its table name verbatim.
        let present = union.iter().any(|e| e == ph.name || e.starts_with(ph.name));
        assert!(
            present,
            "canonical phase '{}' never appeared in any recorded log — the law's \
             recorder is missing its method, so sequence equality no longer covers it",
            ph.name,
        );
    }
    // the post-step table under the same demand: the excise phase logs its passes and
    // its finalize ("excise_sweep", "excise_finalize"); the viscous phase its table name
    for ph in symbi_sim::stage::POST_STEP_PIPELINE {
        let present = union.iter().any(|e| e.starts_with(ph.name));
        assert!(
            present,
            "post-step phase '{}' never appeared in any recorded log — its gate is off in \
             the recorder or its method is missing, so sequence equality no longer covers it",
            ph.name,
        );
    }
}

#[test]
fn both_drivers_issue_the_identical_stage_sequence() {
    // fixed dt = 1e-3, t_final = 2.5e-3 -> the same 3 steps on both drivers.
    const T: f64 = 2.5e-3;
    for additive in [false, true] {
        for fofc in [false, true] {
            for chi in [false, true] {
                let rec_a = Recorder::new(additive, fofc);
                let mut sim_a = tiny_sim(chi);
                evolve(&mut sim_a, &rec_a, T).expect("uni-grid drive");
                let uni = rec_a.take();

                let rec_b = Recorder::new(additive, fofc);
                let sim_b = tiny_sim(chi);
                let mut hier = Hierarchy::single(sim_b, rec_b.clone());
                hier.evolve(T).expect("hierarchy drive");
                let hi = rec_b.take();

                assert_eq!(
                    uni, hi,
                    "stage sequences diverged at (additive={additive}, fofc={fofc}, \
                     chi={chi}):\nuni-grid:  {uni:?}\nhierarchy: {hi:?}"
                );
                // and the sequence must actually contain the gated phases when
                // their gates are on — equality of two empty logs proves nothing.
                assert!(uni.contains(&"godunov_stage".to_string()));
                if chi {
                    assert!(
                        uni.contains(&"chi_update".to_string()),
                        "chi gate on but chi_update never issued"
                    );
                }
                if fofc {
                    assert!(uni.contains(&"fofc".to_string()));
                }
                if additive {
                    assert!(uni.contains(&"source_apply".to_string()));
                }
            }
        }
    }
}

/// a canonical log with the excise family dropped and every run of consecutive ghost_fills
/// closed by one more: the physical refill the decomposed driver runs after each halo exchange
fn with_exchange_refills(log: &[String]) -> Vec<String> {
    let kept: Vec<&String> = log.iter().filter(|p| !p.starts_with("excise")).collect();
    let mut out = Vec::with_capacity(kept.len() * 2);
    for (ii, p) in kept.iter().enumerate() {
        out.push((*p).clone());
        let run_ends = kept.get(ii + 1).is_none_or(|next| *next != "ghost_fill");
        if *p == "ghost_fill" && run_ends {
            out.push("ghost_fill".to_string());
        }
    }
    out
}

/// the stage folded in two spans per store, with the face fluxes of every store computed ahead
/// of the spans: each store's kernel set sees the calls of the plain fold, the two flux sweeps
/// moved to the front and made once; the stage hook fires at the same points; a store whose
/// update is made apart captures its correction's face input once, is updated once, and its
/// stage keeps one write audit from the span that opens it to the span that closes it
#[test]
fn fluxes_and_updates_made_ahead_keep_each_stores_stage_sequence() {
    use symbi_sim::stage::{HookPoint, MadeApart, StageArgs, fold_fluxes_ahead, fold_recoveries_ahead, fold_stage_before_recovery, fold_stage_before_update, fold_stage_from_correction, fold_stage_through_mark, fold_stage_through_mark_from, fold_updates_ahead};
    let label = |point: HookPoint| {
        [(HookPoint::AfterFlux, "AfterFlux"), (HookPoint::BeforeC2p, "BeforeC2p"), (HookPoint::BeforeGhostFill, "BeforeGhostFill"), (HookPoint::AfterGhostFill, "AfterGhostFill")]
            .into_iter()
            .find_map(|(known, name)| (known == point).then_some(name))
            .expect("a known hook point")
    };
    for fofc in [false, true] {
        for stage in 0..2 {
            let args = StageArgs { dt: 1.0e-3, a0: if stage == 0 { 0.0 } else { 0.5 }, ac: if stage == 0 { 1.0 } else { 0.5 }, stage, n_stages: 2, injection_weight: 1.0, allow_elision: true, exit_fraction: 1.0 };
            let fold = |ahead: bool, updates_ahead: bool, recoveries_ahead: bool| {
                let sims = [tiny_sim(false), tiny_sim(false), tiny_sim(false)];
                let sets: Vec<Recorder> = sims.iter().map(|_| Recorder::new(false, fofc)).collect();
                let stores: Vec<&Store> = sims.iter().map(|sim| &**sim).collect();
                // store by store, the operator made apart that the store's stage resumes from
                let mut made: Vec<Option<MadeApart>> = (0..3).map(|_| None).collect();
                if ahead {
                    let fluxes: Vec<_> = sets.iter().zip(&stores).map(|(set, store)| set.flux_apart(store).expect("the recorder hands its flux over")).collect();
                    made = fold_fluxes_ahead(&stores, &fluxes).into_iter().map(|flux| Some(MadeApart::Flux(flux))).collect();
                    assert_eq!(made.len(), 3, "every store is fluxed");
                }
                let mut hooks = Vec::new();
                let updates_of = |sets: &[Recorder]| sets.iter().map(|set| set.log.lock().unwrap().iter().filter(|call| *call == "godunov_stage").count()).collect::<Vec<_>>();
                let face_snapshots_of = |sets: &[Recorder]| sets.iter().map(|set| *set.face_snapshots.lock().unwrap()).collect::<Vec<_>>();
                // the stage's write audit is armed in a debug build from its first span to its last
                #[cfg(debug_assertions)]
                let audited = |stores: &[&Store]| stores.iter().map(|store| store.workspace.stage_writes.lock().unwrap().is_some()).collect::<Vec<_>>();
                let mut after_update = Vec::new();
                if updates_ahead {
                    let due: Vec<_> = stores
                        .iter()
                        .zip(&sets)
                        .zip(std::mem::take(&mut made))
                        .enumerate()
                        .map(|(kk, ((store, set), fluxed))| {
                            let Some(MadeApart::Flux(flux)) = fluxed else { panic!("the updates made apart follow the fluxes made apart") };
                            fold_stage_before_update(*store, set, args, Some(flux), &mut |point: HookPoint| hooks.push((kk, label(point))))
                        })
                        .collect();
                    // folded up to the update: the face input captured, the update still owed
                    assert_eq!(updates_of(&sets), vec![0; 3], "a span before the update made the update");
                    assert_eq!(face_snapshots_of(&sets), vec![usize::from(fofc); 3], "the first span captures the correction's face input once");
                    assert!(hooks.iter().all(|&(_, point)| point == "AfterFlux") && hooks.iter().map(|&(kk, _)| kk).collect::<Vec<_>>() == vec![0, 1, 2], "the spans before the update fired {hooks:?}");
                    let updates: Vec<_> = sets.iter().map(|set| set.godunov_apart().expect("the recorder hands its update over")).collect();
                    after_update = fold_updates_ahead(&stores, &updates, args, due);
                    assert_eq!(after_update.len(), 3, "every store is updated");
                    assert_eq!(updates_of(&sets), vec![1; 3], "each store is updated once");
                    assert!(sets.iter().all(|set| set.log.lock().unwrap().last().is_some_and(|call| call == "godunov_stage")), "a phase past the update ran with the updates");
                    #[cfg(debug_assertions)]
                    assert_eq!(audited(&stores), vec![true; 3], "the stage's write audit stands across the update");
                }
                if recoveries_ahead {
                    let due: Vec<_> = stores
                        .iter()
                        .zip(&sets)
                        .zip(std::mem::take(&mut after_update))
                        .enumerate()
                        .map(|(kk, ((store, set), after))| fold_stage_before_recovery(*store, set, args, after, &mut |point: HookPoint| hooks.push((kk, label(point)))))
                        .collect();
                    assert_eq!(updates_of(&sets), vec![1; 3], "a span past the update made it again");
                    assert!(sets.iter().all(|set| !set.log.lock().unwrap().contains(&"c2p".to_string())), "a span up to the recovery made the recovery");
                    let recoveries: Vec<_> = sets.iter().map(|set| set.c2p_apart().expect("the recorder hands its recovery over")).collect();
                    made = fold_recoveries_ahead(&stores, &recoveries, due).into_iter().map(|done| Some(MadeApart::Recovery(done))).collect();
                    assert_eq!(made.len(), 3, "every store is recovered");
                } else if updates_ahead {
                    made = after_update.into_iter().map(|after| Some(MadeApart::Update(after))).collect();
                }
                // a store with an operator made apart resumes past it; any other folds through
                // its mark from the opening of its stage
                assert_eq!(made.iter().filter(|held| held.is_some()).count(), if ahead { 3 } else { 0 }, "each store fluxed apart resumes from the last operator made apart on it");
                for (kk, ((store, set), held)) in stores.iter().zip(&sets).zip(made).enumerate() {
                    match held {
                        Some(held) => fold_stage_through_mark_from(*store, set, args, held, &mut |point: HookPoint| hooks.push((kk, label(point)))),
                        None => fold_stage_through_mark(*store, set, args, &mut |point: HookPoint| hooks.push((kk, label(point)))),
                    };
                }
                #[cfg(debug_assertions)]
                assert_eq!(audited(&stores), vec![true; 3], "the stage's write audit stands through the mark");
                for (kk, (store, set)) in stores.iter().zip(&sets).enumerate() {
                    let _ = fold_stage_from_correction(*store, set, args, false, &mut |point: HookPoint| hooks.push((kk, label(point))));
                }
                #[cfg(debug_assertions)]
                assert_eq!(audited(&stores), vec![false; 3], "the stage's write audit closes with the stage");
                assert_eq!(updates_of(&sets), vec![1; 3], "each store is updated once over the stage");
                assert_eq!(face_snapshots_of(&sets), vec![usize::from(fofc); 3], "each store captures the correction's face input once over the stage");
                (sets.iter().map(Recorder::take).collect::<Vec<_>>(), hooks)
            };
            let (plain, plain_hooks) = fold(false, false, false);
            let (ahead, ahead_hooks) = fold(true, false, false);
            // with the updates made together as well, each store sees the same calls in the same
            // order and its hook fires at the same points in the same order
            let (both, both_hooks) = fold(true, true, false);
            assert_eq!(both, ahead, "fofc={fofc} stage={stage}: the updates made together changed a store's sequence");
            // and with the recoveries made together after them: the same calls and hook points
            // again, the hook before the recovery ahead of it, one recovery a store
            let (all, all_hooks) = fold(true, true, true);
            assert_eq!(all, ahead, "fofc={fofc} stage={stage}: the recoveries made together changed a store's sequence");
            assert_eq!(all.iter().map(|log| log.iter().filter(|call| *call == "c2p").count()).collect::<Vec<_>>(), plain.iter().map(|log| log.iter().filter(|call| *call == "c2p").count()).collect::<Vec<_>>());
            assert!(all.iter().all(|log| log.contains(&"c2p".to_string())));
            for kk in 0..3 {
                let of = |hooks: &[(usize, &'static str)]| hooks.iter().filter(|(tile, _)| *tile == kk).map(|&(_, point)| point).collect::<Vec<_>>();
                assert_eq!(of(&all_hooks), of(&plain_hooks), "fofc={fofc} stage={stage} store {kk}: the stage hook fired at other points");
            }
            for kk in 0..3 {
                let of = |hooks: &[(usize, &'static str)]| hooks.iter().filter(|(tile, _)| *tile == kk).map(|&(_, point)| point).collect::<Vec<_>>();
                assert_eq!(of(&both_hooks), of(&plain_hooks), "fofc={fofc} stage={stage} store {kk}: the stage hook fired at other points");
            }
            assert_eq!(both.iter().map(|log| log.iter().filter(|call| *call == "godunov_stage").count()).collect::<Vec<_>>(), vec![1; 3]);
            assert_eq!(ahead_hooks, plain_hooks, "fofc={fofc} stage={stage}: the stage hook fired at other points");
            assert!(plain_hooks.iter().any(|&(_, point)| point == "AfterFlux"));
            for (kk, (got, want)) in ahead.iter().zip(&plain).enumerate() {
                assert_eq!(want.iter().filter(|call| call.starts_with("flux")).count(), 2, "the plain fold sweeps each axis once");
                let mut moved = vec!["flux0".to_string(), "flux1".to_string()];
                moved.extend(want.iter().filter(|call| !call.starts_with("flux")).cloned());
                assert_eq!(got, &moved, "fofc={fofc} stage={stage} store {kk}");
            }
        }
    }
}

/// the acts a stage adds around its kernel phases each hold one place in the stage order,
/// whichever operators are made apart: the dye flux follows the last flux sweep and precedes the
/// hook after the flux; the hook before the recovery and then the extrema of the stage output
/// precede the recovery; the troubled-cell mark of a stage folded in spans follows the recovery;
/// the wall receipt follows the correction, or the recovery where no correction runs, so it reads
/// the fluxes the accepted update used
#[test]
fn the_acts_of_a_stage_hold_their_places_however_its_operators_are_made() {
    use symbi_sim::stage::{HookPoint, MadeApart, StageArgs, fold_fluxes_ahead, fold_recoveries_ahead, fold_stage, fold_stage_before_recovery, fold_stage_before_update, fold_stage_from_correction, fold_stage_through_mark, fold_stage_through_mark_from, fold_updates_ahead};
    // the extrema and the wall receipt are booked under an open ledger scope
    let _scope = symbi_sim::conservation_ledger::open_scope();
    let label = |point: HookPoint| {
        [(HookPoint::AfterFlux, "hook:AfterFlux"), (HookPoint::BeforeC2p, "hook:BeforeC2p"), (HookPoint::BeforeGhostFill, "hook:BeforeGhostFill"), (HookPoint::AfterGhostFill, "hook:AfterGhostFill")]
            .into_iter()
            .find_map(|(known, name)| (known == point).then_some(name))
            .expect("a known hook point")
    };
    // the second stage of a two-stage scheme: the stage takes its own input snapshot
    let args = StageArgs { dt: 1.0e-3, a0: 0.5, ac: 0.5, stage: 1, n_stages: 2, injection_weight: 1.0, allow_elision: true, exit_fraction: 1.0 };
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Made {
        Whole,
        Spans,
        Flux,
        Update,
        Recovery,
    }
    for fofc in [false, true] {
        let fold = |made: Made| -> Vec<String> {
            let sim = tiny_sim(false);
            let store: &Store = &sim;
            let set = Recorder::new(false, fofc).with_acts();
            let log = set.log.clone();
            let mut hook = |point: HookPoint| log.lock().unwrap().push(label(point).to_string());
            if made == Made::Whole {
                let _ = fold_stage(store, &set, args, &mut hook);
                return set.take();
            }
            let mut held = None;
            if made != Made::Spans {
                let flux = fold_fluxes_ahead(&[store], &[set.flux_apart(store).expect("the flux")]).pop().expect("one store, one flux");
                held = Some(MadeApart::Flux(flux));
            }
            if matches!(made, Made::Update | Made::Recovery) {
                let Some(MadeApart::Flux(flux)) = held.take() else { panic!("the store is fluxed apart") };
                let due = vec![fold_stage_before_update(store, &set, args, Some(flux), &mut hook)];
                let after = fold_updates_ahead(&[store], &[set.godunov_apart().expect("the update")], args, due).pop().expect("one store, one update");
                held = Some(MadeApart::Update(after));
            }
            if made == Made::Recovery {
                let Some(MadeApart::Update(after)) = held.take() else { panic!("the store is updated apart") };
                let due = vec![fold_stage_before_recovery(store, &set, args, after, &mut hook)];
                let done = fold_recoveries_ahead(&[store], &[set.c2p_apart().expect("the recovery")], due).pop().expect("one store, one recovery");
                held = Some(MadeApart::Recovery(done));
            }
            let _ = match held {
                Some(held) => fold_stage_through_mark_from(store, &set, args, held, &mut hook),
                None => fold_stage_through_mark(store, &set, args, &mut hook),
            };
            let _ = fold_stage_from_correction(store, &set, args, false, &mut hook);
            set.take()
        };
        // the stage folded in spans, with every act at its place
        let corrected = [
            "snapshot_stage", "wave_speeds", "flux0", "flux1", "chi_flux", "hook:AfterFlux", "efield", "godunov_stage", "stage_emf", "axis_emf", "stage_curl",
            "hook:BeforeC2p", "stage_extremes", "c2p", "fofc_mark", "fofc", "wall_receipt", "hook:BeforeGhostFill", "ghost_fill", "hook:AfterGhostFill",
        ];
        // a set without the correction takes no input snapshot and casts no vote
        let spans: Vec<String> = corrected.iter().filter(|call| fofc || !["snapshot_stage", "fofc_mark", "fofc"].contains(call)).map(|call| call.to_string()).collect();
        assert_eq!(fold(Made::Spans), spans, "fofc={fofc}");
        // one store folded whole leaves the mark to its correction
        let whole: Vec<String> = spans.iter().filter(|call| *call != "fofc_mark").cloned().collect();
        assert_eq!(fold(Made::Whole), whole, "fofc={fofc}");
        // an operator made apart moves the two flux sweeps to the front and leaves every act
        // where the spans hold it
        let mut ahead = vec!["flux0".to_string(), "flux1".to_string()];
        ahead.extend(spans.iter().filter(|call| !call.starts_with("flux")).cloned());
        for made in [Made::Flux, Made::Update, Made::Recovery] {
            assert_eq!(fold(made), ahead, "fofc={fofc} {made:?}");
        }
    }
}

/// a stage whose recovery fails on a set without the first-order correction asks for a retry at
/// the correction's place and books no wall transport, although the fluxes the transport would
/// read stand from the flux phase on: the rejected attempt's ledger holds the extrema booked
/// ahead of the recovery and no wall contribution
#[test]
fn a_stage_rejected_at_its_recovery_books_no_wall_transport() {
    use symbi_sim::stage::{HookPoint, StageArgs, StageOutcome, fold_stage, fold_stage_from_correction, fold_stage_through_mark};
    let _scope = symbi_sim::conservation_ledger::open_scope();
    let args = StageArgs { dt: 1.0e-3, a0: 0.5, ac: 0.5, stage: 1, n_stages: 2, injection_weight: 1.0, allow_elision: true, exit_fraction: 1.0 };
    let fold = |code: Option<u8>, whole: bool| -> (StageOutcome, Vec<String>) {
        let sim = tiny_sim(false);
        let store: &Store = &sim;
        let set = Recorder::new(false, false).with_acts();
        let set = match code {
            Some(code) => set.with_recovery_code(code),
            None => set,
        };
        let outcome = if whole {
            fold_stage(store, &set, args, &mut |_: HookPoint| {})
        } else {
            let _ = fold_stage_through_mark(store, &set, args, &mut |_: HookPoint| {});
            fold_stage_from_correction(store, &set, args, false, &mut |_: HookPoint| {})
        };
        (outcome, set.take())
    };
    for whole in [true, false] {
        // the premise: the accepted stage books its wall transport past the recovery
        let (outcome, log) = fold(None, whole);
        assert_eq!(outcome, StageOutcome::Accepted, "whole={whole}");
        let recovered = log.iter().position(|call| call == "c2p").expect("the stage recovers");
        assert_eq!(log[recovered + 1], "wall_receipt", "whole={whole}: the accepted stage ran {log:?}");

        let (outcome, log) = fold(Some(1), whole);
        assert_eq!(outcome, StageOutcome::RetryStep, "whole={whole}: a failed recovery was accepted");
        assert!(!log.contains(&"wall_receipt".to_string()), "whole={whole}: the rejected stage booked its wall transport: {log:?}");
        // the fluxes the transport reads stood, and the extrema were booked ahead of the recovery
        assert!(log.contains(&"flux0".to_string()) && log.contains(&"flux1".to_string()));
        assert_eq!(log.last().map(String::as_str), Some("c2p"), "whole={whole}: the rejected stage ran {log:?}");
        assert_eq!(log[log.len() - 2], "stage_extremes", "whole={whole}: the rejected stage ran {log:?}");
    }
}

/// a sheared layer with a transverse ripple, its phase set by the tile index
fn flow_tile(kk: usize) -> Sim {
    let (nx, ny) = (32usize, 16usize);
    let phase = 0.37 * kk as f64;
    Sim::build(Newtonian, IdealGas { gamma: GAMMA }, Cartesian)
        .cells([nx, ny])
        .spacing([1.0 / nx as f64, 1.0 / ny as f64])
        .boundaries(Boundaries::uniform(BoundaryType::Periodic))
        .allocate()
        .expect("the tile allocates")
        .set_initial(move |x| {
            let layer = ((x[1] - 0.5) / 0.05).tanh();
            let ripple = (std::f64::consts::TAU * (2.0 * x[0] + phase)).sin();
            Prim::adiabatic(Density(1.5 + 0.5 * layer + 0.1 * ripple), Tensor::new([0.5 * layer, 0.1 * ripple]), Pressure(2.5))
        })
        .build()
}

/// the adiabatic set's stage with the update made apart and the store resumed through its mark:
/// the stage keeps one write audit across the update, the span past it holding every buffer the
/// span before it wrote, and the store ends on the bits of the stage folded through its mark
/// in one span
#[test]
fn a_store_updated_apart_resumes_under_the_audit_its_stage_opened() {
    use symbi::regimes::substrate_newton::AdiabaticSubstrateKernelSet;
    use symbi_sim::stage::{HookPoint, MadeApart, StageArgs, fold_stage_before_update, fold_stage_from_correction, fold_stage_through_mark, fold_stage_through_mark_from, fold_updates_ahead};
    let args = StageArgs { dt: 5.0e-4, a0: 0.0, ac: 1.0, stage: 0, n_stages: 1, injection_weight: 1.0, allow_elision: true, exit_fraction: 1.0 };
    let primed = || {
        let tile = flow_tile(1);
        let set = AdiabaticSubstrateKernelSet::<HostMemory, f64, 2>::new(GAMMA, 0.4, &tile.geom.allocated);
        KernelSet::c2p(&set, &tile);
        KernelSet::ghost_fill(&set, &tile);
        KernelSet::snapshot(&set, &tile);
        (tile, set)
    };
    let state = |store: &Store| -> Vec<u64> {
        let fields = [&store.fields.cons.den, &store.fields.cons.mom[0], &store.fields.cons.mom[1], store.fields.cons.nrg_field().expect("nrg"), &store.fields.prim.rho];
        fields.iter().flat_map(|field| store.geom.interior.iter().map(|cc| field.view().at(cc).to_bits()).collect::<Vec<_>>()).collect()
    };
    let (whole_tile, whole_set) = primed();
    let entry = state(&whole_tile);
    let _ = fold_stage_through_mark(&*whole_tile, &whole_set, args, &mut |_: HookPoint| {});
    let _ = fold_stage_from_correction(&*whole_tile, &whole_set, args, false, &mut |_: HookPoint| {});
    assert_ne!(state(&whole_tile), entry, "the stage left the store as it entered; the comparison is empty");

    for on_owner in [false, true] {
        let (tile, set) = primed();
        let store: &Store = &tile;
        #[cfg(debug_assertions)]
        let written = || store.workspace.stage_writes.lock().unwrap().clone();
        let mut points = Vec::new();
        let due = fold_stage_before_update(store, &set, args, None, &mut |point: HookPoint| points.push(point == HookPoint::AfterFlux));
        #[cfg(debug_assertions)]
        let early = written();
        let after = if on_owner {
            due.apply(store, &set, args)
        } else {
            let update = KernelSet::<2, 2, HostMemory, f64>::godunov_apart(&set).expect("the adiabatic set hands its update over");
            fold_updates_ahead(&[store], &[update], args, vec![due]).pop().expect("one store, one resume")
        };
        let _ = fold_stage_through_mark_from(store, &set, args, MadeApart::Update(after), &mut |point: HookPoint| points.push(point == HookPoint::AfterFlux));
        #[cfg(debug_assertions)]
        let late = written();
        let _ = fold_stage_from_correction(store, &set, args, false, &mut |_: HookPoint| {});
        // the hook fired after the flux in the first span and at its later points past the update
        assert_eq!(points.first(), Some(&true), "the span before the update fired {points:?}");
        assert!(points.len() > 1 && points[1..].iter().all(|after_flux| !after_flux), "the span past the update fired {points:?}");
        #[cfg(debug_assertions)]
        {
            let (early, late) = (early.expect("the audit is armed before the update"), late.expect("the audit is armed past the update"));
            assert!(!early.is_empty(), "the span before the update wrote no audited buffer; the comparison is empty");
            assert!(early.is_subset(&late), "the audit past the update lost the writes made before it");
        }
        assert_eq!(state(store), state(&whole_tile), "the store updated apart ends on other bits than the stage folded in one span");
    }
}

#[test]
#[should_panic(expected = "the update belongs to the store that opened the stage")]
fn a_pending_update_refuses_another_store() {
    use symbi::regimes::substrate_newton::AdiabaticSubstrateKernelSet;
    use symbi_sim::stage::{StageArgs, fold_stage_before_update};
    let tile = flow_tile(1);
    let other = flow_tile(2);
    let set = AdiabaticSubstrateKernelSet::<HostMemory, f64, 2>::new(GAMMA, 0.4, &tile.geom.allocated);
    set.c2p(&tile);
    set.ghost_fill(&tile);
    let args = StageArgs::equilibrium_probe(5.0e-4);
    let due = fold_stage_before_update(&tile, &set, args, None, &mut |_| {});
    let _ = due.apply(&other, &set, args);
}

/// two of three stores each carry a conserved energy their recovery refuses: written by the
/// stage hook ahead of the recovery, which the first-order redo corrects, or scheduled in the
/// store's one-shot slot, which poisons the redo's input as well. with the recoveries made
/// together and the first store's held until the last store's has returned, every store's
/// troubled count, flagged cells, stage outcome, rejection evidence and state equal those of
/// the stage folded in store order
#[test]
fn recoveries_finishing_out_of_order_report_each_stores_failure_in_store_order() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use symbi::regimes::substrate_newton::AdiabaticSubstrateKernelSet;
    use symbi_sim::stage::{HookPoint, MadeApart, StageArgs, fold_fluxes_ahead, fold_recoveries_ahead, fold_stage_before_recovery, fold_stage_before_update, fold_stage_from_correction, fold_stage_through_mark, fold_stage_through_mark_from, fold_updates_ahead};
    type Kernels = AdiabaticSubstrateKernelSet<HostMemory, f64, 2>;
    // the refused cell of each store
    const BAD: [Option<[isize; 2]>; 3] = [Some([21, 9]), None, Some([5, 3])];
    let args = StageArgs { dt: 5.0e-4, a0: 0.0, ac: 1.0, stage: 0, n_stages: 1, injection_weight: 1.0, allow_elision: true, exit_fraction: 1.0 };
    let run = |together: bool, scheduled: bool| {
        let tiles: Vec<Sim> = (0..3).map(flow_tile).collect();
        let sets: Vec<Kernels> = tiles.iter().map(|tile| Kernels::new(GAMMA, 0.4, &tile.geom.allocated)).collect();
        for (tile, set) in tiles.iter().zip(&sets) {
            KernelSet::c2p(set, tile);
            KernelSet::ghost_fill(set, tile);
            KernelSet::snapshot(set, tile);
        }
        let stores: Vec<&Store> = tiles.iter().map(|tile| &**tile).collect();
        // the stage's receipts book on this thread: each store's extrema as its recovery
        // phase opens, the cells its correction corrected
        let booked = symbi_sim::conservation_ledger::open_scope();
        let planted = std::cell::Cell::new(0);
        if scheduled {
            for (store, cell) in stores.iter().zip(BAD) {
                if let Some(cell) = cell {
                    store.workspace.unrecoverable_once.lock().unwrap().push((store.iteration, args.stage, cell, false));
                    planted.set(planted.get() + 1);
                }
            }
        }
        // the face fluxes and the conserved state of each store as the stage hook sees them
        let flux_bits = |store: &Store| -> Vec<u64> {
            let faces = [&store.fields.flux[0].den, &store.fields.flux[1].den, store.fields.flux[0].nrg.as_ref().expect("flux.nrg"), store.fields.flux[1].nrg.as_ref().expect("flux.nrg")];
            faces.iter().flat_map(|field| { let view = field.view(); store.geom.interior.iter().map(move |cc| view.at(cc).to_bits()).collect::<Vec<_>>() }).collect()
        };
        let cons_bits = |store: &Store| -> Vec<u64> {
            let cons = &store.fields.cons;
            let fields = [&cons.den, &cons.mom[0], &cons.mom[1], cons.nrg_field().expect("cons.nrg")];
            fields.iter().flat_map(|field| { let view = field.view(); store.geom.interior.iter().map(move |cc| view.at(cc).to_bits()).collect::<Vec<_>>() }).collect()
        };
        let seen = std::cell::RefCell::new(std::collections::BTreeMap::new());
        let plant = |kk: usize, point: HookPoint| {
            match point {
                HookPoint::AfterFlux => drop(seen.borrow_mut().insert((kk, "flux after the flux phase"), flux_bits(stores[kk]))),
                HookPoint::BeforeC2p if !seen.borrow().contains_key(&(kk, "flux at the update's output")) => {
                    seen.borrow_mut().insert((kk, "flux at the update's output"), flux_bits(stores[kk]));
                    seen.borrow_mut().insert((kk, "conserved at the update's output"), cons_bits(stores[kk]));
                }
                _ => {}
            }
            if let (false, HookPoint::BeforeC2p, Some(cell)) = (scheduled, point, BAD[kk]) {
                stores[kk].fields.cons.nrg_field().expect("cons.nrg").set(cell, -1.0e3);
                planted.set(planted.get() + 1);
            }
        };
        let mut marked = Vec::new();
        let mut recovered: Vec<Option<MadeApart>> = (0..3).map(|_| None).collect();
        if together {
            let fluxes: Vec<_> = sets.iter().zip(&stores).map(|(set, store)| KernelSet::<2, 2, HostMemory, f64>::flux_apart(set, store).expect("the flux")).collect();
            let fluxed = fold_fluxes_ahead(&stores, &fluxes);
            let due: Vec<_> = fluxed.into_iter().enumerate().map(|(kk, flux)| fold_stage_before_update(stores[kk], &sets[kk], args, Some(flux), &mut |point| plant(kk, point))).collect();
            // the buffers each store's stage has written so far, as its write audit holds them
            // in a debug build
            #[cfg(debug_assertions)]
            let written = |kk: usize| stores[kk].workspace.stage_writes.lock().unwrap().clone();
            #[cfg(debug_assertions)]
            let before_update: Vec<_> = (0..3).map(written).collect();
            let updates: Vec<_> = sets.iter().map(|set| KernelSet::<2, 2, HostMemory, f64>::godunov_apart(set).expect("the update")).collect();
            let owed: Vec<_> = fold_updates_ahead(&stores, &updates, args, due)
                .into_iter()
                .enumerate()
                .map(|(kk, after)| fold_stage_before_recovery(stores[kk], &sets[kk], args, after, &mut |point| plant(kk, point)))
                .collect();
            // one audit spans the update: the span past it still holds what the span before it wrote
            #[cfg(debug_assertions)]
            {
                for kk in 0..3 {
                    let (early, late) = (before_update[kk].clone().expect("the audit is armed before the update"), written(kk).expect("the audit is armed past the update"));
                    assert!(!early.is_empty(), "store {kk}: the span before the update wrote no audited buffer; the comparison is empty");
                    assert!(early.is_subset(&late), "store {kk}: the audit past the update lost the writes made before it");
                }
            }
            assert_eq!(planted.get(), 2, "the hook wrote both refused cells ahead of the recoveries");
            // store 0's recovery starts once store 2's has returned
            let last_done = Arc::new(AtomicBool::new(false));
            let finished = Arc::new(Mutex::new(Vec::new()));
            let recoveries: Vec<symbi::sim::substrate_seam::RecoveryApart<2, 2, HostMemory, f64>> = sets
                .iter()
                .enumerate()
                .map(|(kk, set)| {
                    let inner = KernelSet::<2, 2, HostMemory, f64>::c2p_apart(set).expect("the recovery");
                    let (last_done, finished) = (last_done.clone(), finished.clone());
                    Box::new(move |store: &Store| {
                        let waited = std::time::Instant::now();
                        while kk == 0 && !last_done.load(Ordering::SeqCst) && waited.elapsed() < std::time::Duration::from_secs(20) {
                            std::thread::sleep(std::time::Duration::from_millis(1));
                        }
                        inner(store);
                        finished.lock().unwrap().push(kk);
                        if kk == 2 {
                            last_done.store(true, Ordering::SeqCst);
                        }
                    }) as symbi::sim::substrate_seam::RecoveryApart<2, 2, HostMemory, f64>
                })
                .collect();
            recovered = fold_recoveries_ahead(&stores, &recoveries, owed).into_iter().map(|done| Some(MadeApart::Recovery(done))).collect();
            let finished = finished.lock().unwrap().clone();
            assert_eq!(finished.len(), 3, "every recovery returned before the statuses are read");
            assert!(
                finished.iter().position(|&kk| kk == 2) < finished.iter().position(|&kk| kk == 0),
                "store 0's recovery returned ahead of store 2's ({finished:?}); the order under test never occurred"
            );
        }
        for (kk, held) in recovered.into_iter().enumerate() {
            marked.push(match held {
                Some(held) => fold_stage_through_mark_from(stores[kk], &sets[kk], args, held, &mut |point| plant(kk, point)),
                None => fold_stage_through_mark(stores[kk], &sets[kk], args, &mut |point| plant(kk, point)),
            });
        }
        assert_eq!(planted.get(), 2, "the hook wrote each refused cell once");
        let status: Vec<Vec<([isize; 2], u64)>> = stores
            .iter()
            .map(|store| {
                let view = store.fields.c2p_error.view();
                store.geom.interior.iter().filter(|&cc| *view.at(cc) != 0.0).map(|cc| (cc, view.at(cc).to_bits())).collect()
            })
            .collect();
        // the stores are three grids, each with walls of its own: the book closes one stage a
        // store as that store's correction ends. the first holds every store's extrema, booked
        // as the recovery phases opened
        let outcomes: Vec<_> = (0..3)
            .map(|kk| {
                let outcome = fold_stage_from_correction(stores[kk], &sets[kk], args, false, &mut |point| plant(kk, point));
                symbi_sim::conservation_ledger::close_stage();
                outcome
            })
            .collect();
        let flagged: Vec<_> = stores.iter().map(|store| symbi_sim::hydro_ops::flagged_cells(*store)).collect();
        for (kk, store) in stores.iter().enumerate() {
            seen.borrow_mut().insert((kk, "flux after the correction"), flux_bits(store));
        }
        let evidence: Vec<String> = stores.iter().enumerate().flat_map(|(kk, store)| symbi_sim::retry_guard::take_evidence(*store, &format!("store {kk}"), 0)).collect();
        let bits: Vec<Vec<u64>> = stores
            .iter()
            .map(|store| {
                let (cons, prim) = (&store.fields.cons, &store.fields.prim);
                let fields = [&cons.den, &cons.mom[0], &cons.mom[1], cons.nrg_field().expect("cons.nrg"), &prim.rho, &prim.vel[0], &prim.vel[1], prim.pre_field().expect("prim.pre")];
                fields.iter().flat_map(|field| { let view = field.view(); store.geom.interior.iter().map(move |cc| view.at(cc).to_bits()).collect::<Vec<_>>() }).collect()
            })
            .collect();
        // a step every store accepted commits its receipts, any other discards them
        if outcomes.iter().all(|outcome| *outcome == symbi_sim::stage::StageOutcome::Accepted) {
            symbi_sim::conservation_ledger::step_commit();
        } else {
            symbi_sim::conservation_ledger::step_discard();
        }
        let (attempted, accepted) = symbi_sim::conservation_ledger::ledger_report();
        let corrections = symbi_sim::conservation_ledger::corrections_report();
        drop(booked);
        let receipts = (symbi_sim::conservation_ledger::to_values(&attempted), symbi_sim::conservation_ledger::to_values(&accepted), corrections, attempted, accepted);
        (marked, status, outcomes, flagged, evidence, bits, seen.into_inner(), receipts)
    };
    for scheduled in [false, true] {
        let in_order = run(false, scheduled);
        let together = run(true, scheduled);
        // the recovery refused the planted cell of each store and no other
        for kk in 0..3 {
            let refused: Vec<[isize; 2]> = in_order.1[kk].iter().map(|&(cc, _)| cc).collect();
            assert_eq!(refused, BAD[kk].into_iter().collect::<Vec<_>>(), "store {kk}'s refused cells in store order");
        }
        assert_eq!(together.0, in_order.0, "the troubled counts of the marks");
        assert_eq!(together.1, in_order.1, "the recovery status of each store");
        assert_eq!(together.2, in_order.2, "the stage outcomes");
        assert_eq!(together.3, in_order.3, "the cells each store's correction flagged");
        assert_eq!(together.4, in_order.4, "the rejection evidence, store by store");
        assert!(together.5 == in_order.5, "a conserved or primitive value differs");
        // the first update consumed the flux the flux phase left: the faces are the same bits
        // at its output, in either order of execution, and so is the state it produced. the
        // correction then changed a face flux of each store it corrected and of no other, and
        // what follows it holds the same final flux in either order
        assert!(together.6 == in_order.6, "a face flux or the update's output differs");
        for kk in 0..3 {
            let of = |what: &'static str| &in_order.6[&(kk, what)];
            assert!(of("flux after the flux phase") == of("flux at the update's output"), "store {kk}: a face flux changed ahead of the update's output");
            let changed = of("flux after the correction") != of("flux after the flux phase");
            assert_eq!(changed, BAD[kk].is_some(), "store {kk}: whether the correction changed a face flux");
        }
        // the receipts: the attempted and accepted totals bit for bit, and the corrected cells.
        // the extrema were booked on the state the hook left: the lowest specific internal
        // energy is the refused cell's, in the first store that carries one
        let bits_of = |values: &Vec<f64>| values.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits_of(&together.7.0), bits_of(&in_order.7.0), "the attempted receipts");
        assert_eq!(bits_of(&together.7.1), bits_of(&in_order.7.1), "the accepted receipts");
        assert_eq!(together.7.2, in_order.7.2, "the corrected cells the receipts name");
        let (attempted, accepted) = (in_order.7.3, in_order.7.4);
        // a store whose correction ends in a retry books no walls: the scheduled cells leave
        // the middle store's stage alone
        assert_eq!(attempted.stages, if scheduled { 1 } else { 3 }, "one stage a store that closed its correction");
        assert!(attempted.lowest_specific_internal.value < -1.0e2, "the extrema missed the refused cell: {:?}", attempted.lowest_specific_internal);
        assert!(
            [[21, 9, 0], [5, 3, 0]].contains(&attempted.lowest_specific_internal.cell),
            "the lowest specific internal energy is booked at {:?}", attempted.lowest_specific_internal.cell
        );
        if scheduled {
            assert_eq!(accepted.stages, 0, "a rejected step's receipts stay out of the accepted totals");
        } else {
            assert_eq!(accepted.stages, 3);
            assert_eq!(accepted.lowest_specific_internal, attempted.lowest_specific_internal);
            let named: Vec<[isize; 3]> = in_order.7.2.iter().map(|&(cell, _)| cell).collect();
            assert!(named.contains(&[21, 9, 0]) && named.contains(&[5, 3, 0]), "the receipts name the corrected cells {named:?}");
        }
        // the stage exercised what it compares: both marks counted their cell, the correction
        // flagged it, and the scheduled cells froze, each store's evidence naming its own cell
        use symbi_sim::stage::StageOutcome::{Accepted, RetryStep};
        assert_eq!(in_order.0, vec![1, 0, 1], "the marks of the stage folded in store order");
        let flagged: Vec<Vec<[isize; 3]>> = BAD.iter().map(|cell| cell.iter().map(|cc| [cc[0], cc[1], 0]).collect()).collect();
        assert_eq!(in_order.3, flagged.into_iter().map(Some).collect::<Vec<_>>());
        if scheduled {
            assert_eq!(in_order.2, vec![RetryStep, Accepted, RetryStep]);
            assert_eq!(in_order.4.len(), 2, "one line of evidence a refused store: {:?}", in_order.4);
            assert!(in_order.4[0].starts_with("store 0,") && in_order.4[0].contains("frozen cell [21, 9]"), "{}", in_order.4[0]);
            assert!(in_order.4[1].starts_with("store 2,") && in_order.4[1].contains("frozen cell [5, 3]"), "{}", in_order.4[1]);
        } else {
            assert_eq!(in_order.2, vec![Accepted; 3]);
            assert!(in_order.4.is_empty());
        }
    }
}

/// the adiabatic set declares what its flux consumes, and a store answers whether it may run
/// as the stage opens: its recovery leaves the halo behind until the exchange that follows,
/// and a set that declares nothing is held at its place
#[test]
fn a_stores_flux_is_ready_once_its_halo_follows_its_recovery() {
    use symbi::regimes::substrate_newton::AdiabaticSubstrateKernelSet;
    use symbi_sim::stage::{FieldSet, PhaseKind, STAGE_PIPELINE};
    use symbi_sim::stage_readiness::{Declined, Gates, Part, StageInput, Version, ready_at_stage_open};
    let tile = flow_tile(0);
    let set = AdiabaticSubstrateKernelSet::<HostMemory, f64, 2>::new(GAMMA, 0.4, &tile.geom.allocated);
    let store: &Store = &tile;
    let inputs = KernelSet::<2, 2, HostMemory, f64>::flux_inputs(&set, store).expect("the adiabatic set declares its flux inputs");
    let halo = StageInput { field: FieldSet::PRIM, part: Part::Halo, version: Version::StageEntry, reach: KernelSet::<2, 2, HostMemory, f64>::reconstruction_reach(&set) };
    assert_eq!(inputs, vec![StageInput { field: FieldSet::PRIM, part: Part::Interior, version: Version::StageEntry, reach: 0 }, halo]);
    assert!(halo.reach >= 2);
    let gates = Gates::gas(KernelSet::<2, 2, HostMemory, f64>::has_additive_source(&set), store.has_bodies(), KernelSet::<2, 2, HostMemory, f64>::fofc_active(&set), store.has_passive_scalar());
    let ready = || ready_at_stage_open(STAGE_PIPELINE, gates, PhaseKind::Flux, &inputs, store.stage_open_facts());
    KernelSet::c2p(&set, store);
    assert_eq!(ready(), Err(Declined::HaloBehind(halo)), "a recovery leaves the halo behind the interior");
    store.mark_primitive_halo_current();
    assert_eq!(ready(), Ok(()));
    KernelSet::c2p(&set, store);
    assert_eq!(ready(), Err(Declined::HaloBehind(halo)), "the next recovery leaves it behind again");
    assert!(KernelSet::<2, 2, HostMemory, f64>::flux_inputs(&Recorder::new(false, false), store).is_none());
}

/// the second stage of a two-stage scheme on the adiabatic set: the step-entry snapshot and the
/// stage's own conserved state differ at the checked cell, the update is a0*u_n + ac*fe(cons)
/// with each in its place, and the declaration the set reads off its baked kernel's bindings
/// names both versions and the high-order flux
#[test]
fn the_second_stage_update_consumes_the_step_entry_and_the_stage_entry_states() {
    use symbi::regimes::substrate_newton::AdiabaticSubstrateKernelSet;
    use symbi_sim::stage::{FieldSet, HookPoint, PhaseKind, STAGE_PIPELINE, StageArgs, fold_stage};
    use symbi_sim::stage_readiness::{Declined, Gates, Part, StageInput, Version, ready_at_its_place};
    const CELL: [isize; 2] = [11, 7];
    const DT: f64 = 5.0e-4;
    let tile = flow_tile(1);
    let set = AdiabaticSubstrateKernelSet::<HostMemory, f64, 2>::new(GAMMA, 0.4, &tile.geom.allocated);
    let store: &Store = &tile;
    KernelSet::c2p(&set, store);
    KernelSet::ghost_fill(&set, store);
    KernelSet::snapshot(&set, store);
    let input = |field, version| StageInput { field, part: Part::Interior, version, reach: 0 };
    let (own, snapshot, high_order) = (input(FieldSet::CONS, Version::StageEntry), input(FieldSet::UN, Version::StepEntry), input(FieldSet::FLUX, Version::After(PhaseKind::Flux)));
    let declared = KernelSet::<2, 2, HostMemory, f64>::godunov_inputs(&set, store).expect("the adiabatic set declares its update's inputs");
    let mut sorted = declared.clone();
    sorted.sort_by_key(|declared| format!("{declared:?}"));
    let mut expected = vec![own, snapshot, high_order];
    expected.sort_by_key(|declared| format!("{declared:?}"));
    assert_eq!(sorted, expected, "the inputs the baked cartesian update binds");
    let gates = Gates::gas(KernelSet::<2, 2, HostMemory, f64>::has_additive_source(&set), store.has_bodies(), KernelSet::<2, 2, HostMemory, f64>::fofc_active(&set), store.has_passive_scalar());
    for stage in 0..2 {
        assert_eq!(ready_at_its_place(STAGE_PIPELINE, gates, PhaseKind::Godunov, &declared, stage), Ok(()));
    }
    // the first stage of the step, whole
    let first = StageArgs { dt: DT, a0: 0.0, ac: 1.0, stage: 0, n_stages: 2, injection_weight: 1.0, allow_elision: true, exit_fraction: 1.0 };
    let _ = fold_stage(store, &set, first, &mut |_: HookPoint| {});
    let conserved = |cons: &ConsFieldsGeneric<2, 2, HostMemory, f64>| [*cons.den.view().at(CELL), *cons.mom[0].view().at(CELL), *cons.mom[1].view().at(CELL), *cons.nrg_field().expect("nrg").view().at(CELL)];
    let (u_n, u_stage) = (conserved(&store.workspace.u_n), conserved(&store.fields.cons));
    for comp in 0..4 {
        assert!((u_n[comp] - u_stage[comp]).abs() > 1.0e-9 * u_n[comp].abs().max(1.0), "component {comp}: the step entry {} and the stage entry {} coincide at the checked cell", u_n[comp], u_stage[comp]);
    }
    // the second stage's fluxes, then its update twice from the same stage state: as the scheme
    // weights it, and as the forward-euler operator alone
    KernelSet::flux(&set, store, 0);
    KernelSet::flux(&set, store, 1);
    let saved: Vec<Vec<f64>> = [&store.fields.cons.den, &store.fields.cons.mom[0], &store.fields.cons.mom[1], store.fields.cons.nrg_field().expect("nrg")].iter().map(|field| field.download().expect("a host field")).collect();
    KernelSet::godunov_stage(&set, store, DT, 0.5, 0.5);
    let weighted = conserved(&store.fields.cons);
    for (field, values) in [&store.fields.cons.den, &store.fields.cons.mom[0], &store.fields.cons.mom[1], store.fields.cons.nrg_field().expect("nrg")].iter().zip(&saved) {
        field.upload(values).expect("a host field");
    }
    KernelSet::godunov_stage(&set, store, DT, 0.0, 1.0);
    let euler = conserved(&store.fields.cons);
    for comp in 0..4 {
        let scale = u_n[comp].abs().max(1.0);
        let from_both = 0.5 * u_n[comp] + 0.5 * euler[comp];
        let from_the_stage_alone = 0.5 * u_stage[comp] + 0.5 * euler[comp];
        assert!((weighted[comp] - from_both).abs() <= 1.0e-14 * scale, "component {comp}: {} against a0*u_n + ac*fe = {}", weighted[comp], from_both);
        assert!((weighted[comp] - from_the_stage_alone).abs() > 1.0e-10 * scale, "component {comp}: the update is blind to which state stands in the a0 term");
    }
    // a declaration that names either state by the other's version passes the first stage and
    // is refused at this one
    for (wrong, held) in [(input(FieldSet::CONS, Version::StepEntry), Version::StageEntry), (input(FieldSet::UN, Version::StageEntry), Version::StepEntry)] {
        assert_eq!(ready_at_its_place(STAGE_PIPELINE, gates, PhaseKind::Godunov, &[wrong, high_order], 0), Ok(()));
        assert_eq!(ready_at_its_place(STAGE_PIPELINE, gates, PhaseKind::Godunov, &[wrong, high_order], 1), Err(Declined::HoldsOtherVersion(wrong, held)));
    }
}

/// on a cylindrical annulus the baked update binds the primitives its geometric source reads,
/// and the declaration read off those bindings names them at the stage's entry beside the
/// conserved state, the step snapshot and the high-order flux; the update and the recovery are
/// ready at their places at both stages of a two-stage scheme
#[test]
fn the_curvilinear_update_declares_the_primitives_its_geometric_source_binds() {
    use symbi::regimes::substrate_newton::AdiabaticSubstrateKernelSet;
    use symbi_geometry::Cylindrical;
    use symbi_sim::stage::{FieldSet, PhaseKind, STAGE_PIPELINE};
    use symbi_sim::stage_readiness::{Gates, Part, StageInput, Version, ready_at_its_place};
    type Disk = SimStateGeneric<Newtonian, 2, 2, Cylindrical, IdealGas<f64>, CpuSpace, HostMemory>;
    let disk = Disk::build(Newtonian, IdealGas { gamma: GAMMA }, Cylindrical)
        .cyl_plane(symbi_sim::state::CylPlane::RPhi)
        .cells([16, 24])
        .origin([1.0, 0.0])
        .spacing([1.0 / 16.0, std::f64::consts::TAU / 24.0])
        .boundaries(Boundaries::per_axis([[BoundaryType::Outflow, BoundaryType::Outflow], [BoundaryType::Periodic, BoundaryType::Periodic]]))
        .finish()
        .expect("the annulus allocates");
    let set = AdiabaticSubstrateKernelSet::<HostMemory, f64, 2>::new(GAMMA, 0.3, &disk.geom.allocated);
    let store: &FieldStore<2, 2, HostMemory, f64> = &disk;
    let declared = KernelSet::<2, 2, HostMemory, f64>::godunov_inputs(&set, store).expect("every field the cylindrical update binds has a declared version");
    let input = |field, version| StageInput { field, part: Part::Interior, version, reach: 0 };
    for expected in [
        input(FieldSet::CONS, Version::StageEntry),
        input(FieldSet::UN, Version::StepEntry),
        input(FieldSet::FLUX, Version::After(PhaseKind::Flux)),
        input(FieldSet::PRIM, Version::StageEntry),
    ] {
        assert!(declared.contains(&expected), "the cylindrical update declares {declared:?}, without {expected:?}");
    }
    assert_eq!(declared.len(), 4);
    let recovery = KernelSet::<2, 2, HostMemory, f64>::c2p_inputs(&set, store).expect("the cylindrical recovery reads the conserved state alone");
    assert_eq!(recovery, vec![input(FieldSet::CONS, Version::AfterHook(PhaseKind::C2p))]);
    let gates = Gates::gas(KernelSet::<2, 2, HostMemory, f64>::has_additive_source(&set), store.has_bodies(), KernelSet::<2, 2, HostMemory, f64>::fofc_active(&set), store.has_passive_scalar());
    for stage in 0..2 {
        assert_eq!(ready_at_its_place(STAGE_PIPELINE, gates, PhaseKind::Godunov, &declared, stage), Ok(()));
        assert_eq!(ready_at_its_place(STAGE_PIPELINE, gates, PhaseKind::C2p, &recovery, stage), Ok(()));
    }
}

/// a set whose update is the baked kernel fused with a source declares that kernel's bindings
/// and hands the update over; a set whose update is fused with a runtime source at run time
/// declares nothing and hands nothing over, and the schedule keeps its update, and the
/// recovery after it, in tile order
#[test]
fn a_fused_update_is_declared_from_its_own_kernel_or_held_in_tile_order() {
    use symbi::regimes::substrate_kernels::FusedSourceBinding;
    use symbi::regimes::substrate_newton::AdiabaticSubstrateKernelSet;
    use symbi_hydro::NEWTONIAN_SPEC;
    use symbi_sim::stage::{FieldSet, PhaseKind};
    use symbi_sim::stage_readiness::{Part, StageInput, Version};
    use symbi_march::placement::{ExecutionPlan, Facts, LevelSchedule, Operator, Request, TileInputs};
    use symbi_sim::stage_readiness::gates_of;
    use symbi_source_compile::expr_bridge::build_user_source;
    use symbi_source_compile::{FusedSourceFamily, SimulationLaws, SourceConfig};
    type Kernels = AdiabaticSubstrateKernelSet<HostMemory, f64, 2>;
    let tile = flow_tile(0);
    let store: &Store = &tile;
    let input = |field, version| StageInput { field, part: Part::Interior, version, reach: 0 };
    // the baked family: the update launches `adiabatic_godunov_stage_with_uniform_accel_2d`
    let laws = SimulationLaws::new(&NEWTONIAN_SPEC)
        .with_fused_family(FusedSourceFamily::UniformAcceleration { g_ext: vec![0.4, 0.0] }, 2);
    let family = laws.fused_family().unwrap().expect("one family produces a binding");
    assert_eq!(family.source_id(), "uniform_accel");
    let baked = Kernels::new(GAMMA, 0.4, &tile.geom.allocated).with_fused_source(FusedSourceBinding::from(family));
    let plain = Kernels::new(GAMMA, 0.4, &tile.geom.allocated);
    let of = |set: &Kernels| KernelSet::<2, 2, HostMemory, f64>::godunov_inputs(set, store);
    let declared = of(&baked).expect("the baked fused update declares its inputs");
    for expected in [input(FieldSet::CONS, Version::StageEntry), input(FieldSet::UN, Version::StepEntry), input(FieldSet::FLUX, Version::After(PhaseKind::Flux))] {
        assert!(declared.contains(&expected), "the baked fused update declares {declared:?}, without {expected:?}");
    }
    // read off the kernel the fused update launches, a kernel of its own beside the plain one
    use symbi::regimes::substrate_kernels::{godunov_kernel_name, godunov_with_sources_kernel_name, kernel_bindings};
    let (fused_kernel, plain_kernel) = (godunov_with_sources_kernel_name(store, "adiabatic", "uniform_accel"), godunov_kernel_name(store, "adiabatic"));
    assert_eq!((fused_kernel.as_str(), plain_kernel.as_str()), ("adiabatic_godunov_stage_with_uniform_accel_2d", "adiabatic_godunov_stage_2d"));
    assert!(!kernel_bindings(&fused_kernel).is_empty(), "the fused kernel is baked with its bindings");
    assert!(of(&plain).is_some());
    assert!(KernelSet::<2, 2, HostMemory, f64>::godunov_apart(&baked).is_some());
    // the run-time fusion: a source compiled into the update when the run starts
    let source = SourceConfig::from_json(r#"{"kind": "force", "dim": 2, "outputs": [0, 1], "params": [], "vocabulary":{"reads":["x_0"],"params":[]}, "nodes": [ {"op": "VARIABLE_X1"}, {"op": "CONSTANT", "value": 0.0} ]}"#).expect("the source parses");
    let built = build_user_source(&source, &NEWTONIAN_SPEC).expect("the source lowers");
    let mut at_run_time = Kernels::new(GAMMA, 0.4, &tile.geom.allocated).with_runtime_source(built, source.params.clone());
    at_run_time.fuse_runtime = true;
    assert!(of(&at_run_time).is_none() && KernelSet::<2, 2, HostMemory, f64>::godunov_apart(&at_run_time).is_none());
    assert!(KernelSet::<2, 2, HostMemory, f64>::flux_apart(&at_run_time, &tile).is_some());
    let facts = Facts { tiles: 4, pool_threads: 6, host: true };
    let mut flux_tiles = Vec::new();
    let held = ExecutionPlan::build(
        LevelSchedule::Independent(Request::Auto),
        facts,
        2,
        |op| match op {
            Operator::Flux => KernelSet::<2, 2, HostMemory, f64>::flux_apart(&at_run_time, store).is_some(),
            Operator::Update => KernelSet::<2, 2, HostMemory, f64>::godunov_apart(&at_run_time).is_some(),
            Operator::Recovery => panic!("recovery requested after the update stayed in tile order"),
        },
        |op, ii| {
            assert_eq!(op, Operator::Flux);
            flux_tiles.push(ii);
            Some(TileInputs {
                pipeline: KernelSet::<2, 2, HostMemory, f64>::stage_pipeline(&at_run_time, store),
                gates: gates_of(store, &at_run_time),
                inputs: KernelSet::<2, 2, HostMemory, f64>::flux_inputs(&at_run_time, store)?,
            })
        },
    ).placement();
    assert_eq!(flux_tiles, [0, 1, 2, 3]);
    assert_eq!(held.reason, Operator::Update.unavailable());
    assert_eq!((held.name(), held.phases().as_str()), ("tiles-together", "flux"));
}
