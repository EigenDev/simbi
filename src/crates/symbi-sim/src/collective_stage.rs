// =============================================================================
// collective_stage.rs
//
// the agreement of one stage of one level across every tile that folds it, the
// same on every march. a driver supplies the tiles' mechanics and its transport
// through `StageCollective`; `collective_stage` owns the sequence:
// - every local tile folds the stage through the troubled-cell mark (through
//   the edge EMF, the axis-ring reconciliation, the curl and the pole faces
//   derived across the tiles first when the tiles share an axis ring), and a
//   test fault may raise further trouble;
// - the participants agree whether any tile is troubled; only then do the
//   troubled flags cross the cuts, and each tile learns whether a neighbor's
//   trouble reached its cut ghosts;
// - every local tile corrects with that knowledge;
// - the correction produces two independent votes. the agreed freeze advances
//   every tile's streak from its entry count. the agreed retry rejects the
//   step before any halo of the stage moves.
// - where a tile was troubled and the stage stands, the pole faces are derived
//   across the tiles from the faces the corrections left.
// a participant holding no tile at the level issues every agreement with
// neutral inputs, so every participant issues the same collective sequence.
// - the participants merge their tiles' parts of the stage's conservation receipts, and the
//   stage's receipts close as one stage on every participant.
// what follows an agreed stage (excision, halos, tracers, audits) stays with
// the driver.
//
// usage:
//  let agreed = collective_stage(&mut level_stage)?;
//  if agreed.retry { /* the step is rejected */ }
// =============================================================================

use symbi_march::placement::StagePlan;

/// both flags become available after every local correction. the freeze
/// streak includes rejected attempts, so each flag has its own global vote.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CorrectionVote {
    pub froze: bool,
    pub retry: bool,
}

/// the mechanics of one stage of one level on one participant's tiles
pub trait StageCollective {
    type Error;
    /// the participant's tiles at this level
    fn tiles(&self) -> usize;
    /// work of the stage's first span a participant does on its tiles together, ahead of the
    /// per-tile folds, which take it as done
    fn ahead_of_marks(&mut self) -> Result<(), Self::Error> {
        Ok(())
    }
    /// fold tile `k` through the troubled-cell mark; the troubled interior cells it marked
    fn mark(&mut self, k: usize) -> Result<u64, Self::Error>;
    /// whether the tiles share an axis ring, whose edges are reconciled between the stage's edge
    /// EMF and its curl
    fn axis_rings(&self) -> bool {
        false
    }
    /// settle the collective route once for the full attempt, including correction.
    fn stage_plan(&self) -> StagePlan {
        if self.axis_rings() { StagePlan::SharedRing } else { StagePlan::TileOrder }
    }
    /// fold tile `k` through the stage's complete edge EMF
    fn mark_through_emf(&mut self, _k: usize) -> Result<(), Self::Error> {
        unreachable!("a stage without axis rings folds through the mark in one span")
    }
    /// reconcile the axis rings across every tile holding a copy; the evidence each tile's curl
    /// consumes in this stage
    fn reconcile_rings(&mut self) -> Result<crate::axis_ring::RingsReconciled, Self::Error> {
        unreachable!("a stage without axis rings reconciles none")
    }
    /// fold tile `k` through the curl of the edge field `reconciled` covers
    fn curl(&mut self, _k: usize, _reconciled: &crate::axis_ring::RingsReconciled) -> Result<(), Self::Error> {
        unreachable!("a stage without axis rings folds through the mark in one span")
    }
    /// derive the zero-area faces on the spherical poles across every tile holding a part of
    /// their rings, from the azimuthal faces the tiles hold now. `cells` repeats each tile's
    /// face-to-cell conversion over the derived faces: after the curl it does, and after the
    /// corrections the cell field stands as the corrections left it
    fn derive_pole_faces(&mut self, _cells: bool) -> Result<(), Self::Error> {
        unreachable!("a stage without axis rings derives no pole face")
    }
    /// fold tile `k` from the phase after the curl through the troubled-cell mark; the troubled
    /// interior cells
    fn mark_after_curl(&mut self, _k: usize) -> Result<u64, Self::Error> {
        unreachable!("a stage without axis rings folds through the mark in one span")
    }
    /// the cells a test fault raises troubled on tile `k` at this stage
    fn injected_trouble(&mut self, _k: usize) -> u64 {
        0
    }
    /// whether `local` holds on any participant
    fn any(&mut self, local: bool) -> Result<bool, Self::Error>;
    /// carry the troubled flags across the level's cuts; per tile, whether a neighbor's trouble
    /// reached its cut ghosts
    fn exchange_trouble(&mut self) -> Result<Vec<bool>, Self::Error>;
    /// fold tile `k` from the correction on; true on a retry request
    fn correct(&mut self, k: usize, cut_trouble: bool) -> Result<bool, Self::Error>;
    /// the freeze streak tile `k`'s kernel holds
    fn freeze_streak(&self, k: usize) -> u32;
    fn set_freeze_streak(&mut self, k: usize, streak: u32);
    /// whether a test fault forces this stage's rejection
    fn forced_rejection(&mut self) -> bool {
        false
    }
    /// whether any participant asks for a retry, the stage's last agreement. a participant may
    /// hand its part of the stage's conservation receipts over with this vote
    fn agree_retry(&mut self, local: bool) -> Result<bool, Self::Error> {
        self.any(local)
    }
    /// reduce the two results of the same correction pass. scalar transports
    /// can issue the votes separately. workers carry both flags in one word.
    fn agree_correction(&mut self, local: CorrectionVote) -> Result<CorrectionVote, Self::Error> {
        Ok(CorrectionVote {
            froze: self.any(local.froze)?,
            retry: self.agree_retry(local.retry)?,
        })
    }
    /// make this participant's open stage of conservation receipts the merge of every
    /// participant's part, where the retry vote left the parts apart. the tiles of one process
    /// hold the whole stage as they booked it
    fn merge_receipts(&mut self) -> Result<(), Self::Error> {
        Ok(())
    }
}

/// what the participants agreed for one stage
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StageAgreement {
    /// a tile somewhere requested a retry: the step is rejected
    pub retry: bool,
    /// this participant requested the retry, by a tile of its own or by a forced rejection
    pub raised: bool,
    /// a tile somewhere was troubled, so the flags crossed the cuts
    pub exchanged: bool,
    /// local tiles with no trouble of their own that corrected for a neighbor's trouble at a cut
    pub neighbor_corrections: u64,
}

/// one stage of one level, marked, exchanged, corrected and agreed across every participant
pub fn collective_stage<C: StageCollective>(cx: &mut C) -> Result<StageAgreement, C::Error> {
    let n = cx.tiles();
    let mut own = vec![0u64; n];
    let plan = cx.stage_plan();
    if plan == StagePlan::SharedRing {
        for k in 0..n {
            cx.mark_through_emf(k)?;
        }
        // the reconciliation's evidence lives for this stage of this attempt: every curl of
        // the stage consumes it, and the stage ends with it
        let reconciled = cx.reconcile_rings()?;
        for k in 0..n {
            cx.curl(k, &reconciled)?;
        }
        cx.derive_pole_faces(true)?;
        for k in 0..n {
            own[k] = cx.mark_after_curl(k)?;
        }
    } else {
        cx.ahead_of_marks()?;
        for k in 0..n {
            own[k] = cx.mark(k)?;
        }
    }
    for k in 0..n {
        own[k] += cx.injected_trouble(k);
    }
    let exchanged = cx.any(own.iter().any(|&count| count > 0))?;
    let cut_trouble = if exchanged {
        cx.exchange_trouble()?
    } else {
        vec![false; n]
    };
    // every tile holds the level's agreed freeze count between passes: zero when a session opens,
    // the agreed value after every pass, a rejected attempt's included, and untouched by the
    // equilibrium probes, which put back the counts they found
    let prior = if n > 0 { cx.freeze_streak(0) } else { 0 };
    debug_assert!(
        (0..n).all(|k| cx.freeze_streak(k) == prior),
        "the tiles of a level entered a stage holding different freeze counts"
    );
    let mut retry = false;
    let mut neighbor_corrections = 0;
    for k in 0..n {
        neighbor_corrections += u64::from(cut_trouble[k] && own[k] == 0);
        retry |= cx.correct(k, cut_trouble[k])?;
    }
    let raised = retry | cx.forced_rejection();
    let global = cx.agree_correction(CorrectionVote {
        froze: (0..n).any(|kk| cx.freeze_streak(kk) > 0),
        retry: raised,
    })?;
    let streak = crate::stage::agreed_freeze_streak(prior, global.froze);
    for k in 0..n {
        cx.set_freeze_streak(k, streak);
    }
    let retry = global.retry;
    // every local tile has booked its part of the stage's conservation receipts: the participants
    // merge their parts and each closes the stage as one, so every participant holds the whole
    // grid's receipts. a rejected stage's receipts stay pending, and the step's discard drops them
    if crate::conservation_ledger::scope_is_open() {
        cx.merge_receipts()?;
        crate::conservation_ledger::close_stage();
    }
    // a correction curls the faces again and keeps the pole faces its stage derived; the stage
    // that stands leaves them derived from the faces it ends with, as the fill that closes the
    // stage of a store holding its rings whole does. the halos of the stage follow
    if plan.refresh_poles(exchanged, retry) {
        cx.derive_pole_faces(false)?;
    }
    Ok(StageAgreement {
        retry,
        raised,
        exchanged,
        neighbor_corrections,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// a scripted participant: per tile its marked count, freeze outcome and retry request; the
    /// other participants' votes are `others`, consumed in order
    struct Scripted {
        marked: Vec<u64>,
        froze: Vec<bool>,
        retries: Vec<bool>,
        cut: Vec<bool>,
        streaks: Vec<u32>,
        others: Vec<bool>,
        forced: bool,
        injected: Vec<u64>,
        log: Vec<String>,
    }

    impl Scripted {
        fn new(marked: Vec<u64>, others: Vec<bool>) -> Self {
            let n = marked.len();
            Self {
                marked,
                froze: vec![false; n],
                retries: vec![false; n],
                cut: vec![false; n],
                streaks: vec![3; n],
                others,
                forced: false,
                injected: vec![0; n],
                log: Vec::new(),
            }
        }
    }

    impl StageCollective for Scripted {
        type Error = String;
        fn tiles(&self) -> usize {
            self.marked.len()
        }
        fn mark(&mut self, k: usize) -> Result<u64, String> {
            self.log.push(format!("mark {k}"));
            Ok(self.marked[k])
        }
        fn injected_trouble(&mut self, k: usize) -> u64 {
            self.injected[k]
        }
        fn any(&mut self, local: bool) -> Result<bool, String> {
            let other = if self.others.is_empty() {
                false
            } else {
                self.others.remove(0)
            };
            self.log.push(format!("any {local}"));
            Ok(local || other)
        }
        fn exchange_trouble(&mut self) -> Result<Vec<bool>, String> {
            self.log.push("exchange".into());
            Ok(self.cut.clone())
        }
        fn correct(&mut self, k: usize, cut_trouble: bool) -> Result<bool, String> {
            self.log.push(format!("correct {k} {cut_trouble}"));
            self.streaks[k] = if self.froze[k] {
                self.streaks[k] + 1
            } else {
                0
            };
            Ok(self.retries[k])
        }
        fn freeze_streak(&self, k: usize) -> u32 {
            self.streaks[k]
        }
        fn set_freeze_streak(&mut self, k: usize, streak: u32) {
            self.log.push(format!("streak {k} {streak}"));
            self.streaks[k] = streak;
        }
        fn forced_rejection(&mut self) -> bool {
            self.forced
        }
    }

    #[test]
    fn a_clean_stage_on_scalar_transport_exchanges_nothing_and_agrees_three_times() {
        let mut cx = Scripted::new(vec![0, 0], vec![]);
        let agreed = collective_stage(&mut cx).unwrap();
        assert_eq!(agreed, StageAgreement::default());
        assert_eq!(
            cx.log,
            [
                "mark 0",
                "mark 1",
                "any false",
                "correct 0 false",
                "correct 1 false",
                "any false",
                "any false",
                "streak 0 0",
                "streak 1 0"
            ]
        );
    }

    #[test]
    fn trouble_elsewhere_exchanges_the_flags_and_a_clean_tile_corrects_for_its_neighbor() {
        let mut cx = Scripted::new(vec![0, 0], vec![true]);
        cx.cut = vec![false, true];
        let agreed = collective_stage(&mut cx).unwrap();
        assert!(agreed.exchanged && !agreed.retry);
        assert_eq!(agreed.neighbor_corrections, 1);
        assert_eq!(
            &cx.log[..6],
            [
                "mark 0",
                "mark 1",
                "any false",
                "exchange",
                "correct 0 false",
                "correct 1 true"
            ]
        );
    }

    #[test]
    fn the_streak_advances_from_the_count_held_before_the_pass_when_any_tile_froze() {
        let mut cx = Scripted::new(vec![1, 0], vec![]);
        cx.froze = vec![true, false];
        collective_stage(&mut cx).unwrap();
        assert_eq!(
            cx.streaks,
            [4, 4],
            "every tile holds the prior count plus one"
        );

        let mut cx = Scripted::new(vec![0, 0], vec![false, true]);
        collective_stage(&mut cx).unwrap();
        assert_eq!(
            cx.streaks,
            [4, 4],
            "a freeze on another participant advances this one's tiles"
        );
    }

    #[test]
    fn a_participant_without_tiles_issues_every_agreement() {
        let mut cx = Scripted::new(vec![], vec![true, true, true]);
        let agreed = collective_stage(&mut cx).unwrap();
        assert_eq!(
            agreed,
            StageAgreement {
                retry: true,
                raised: false,
                exchanged: true,
                neighbor_corrections: 0
            },
            "a retry the other participants asked for is agreed and is theirs"
        );
        assert_eq!(cx.log, ["any false", "exchange", "any false", "any false"]);
    }

    #[test]
    fn a_forced_rejection_and_a_tile_retry_each_preserve_the_agreed_freeze() {
        let mut cx = Scripted::new(vec![0], vec![]);
        cx.forced = true;
        let agreed = collective_stage(&mut cx).unwrap();
        assert!(agreed.retry && agreed.raised, "the forced rejection is this participant's own");
        assert_eq!(cx.log, ["mark 0", "any false", "correct 0 false", "any false", "any true", "streak 0 0"]);
        assert_eq!(cx.streaks, [0]);

        let mut cx = Scripted::new(vec![0, 0], vec![false, true]);
        cx.retries = vec![false, true];
        let agreed = collective_stage(&mut cx).unwrap();
        assert!(agreed.retry && agreed.raised, "a tile's retry is this participant's own");
        assert_eq!(cx.streaks, [4, 4]);
    }

    /// a participant whose tiles share an axis ring: the stage's spans in order
    struct Ringed {
        inner: Scripted,
    }

    impl StageCollective for Ringed {
        type Error = String;
        fn tiles(&self) -> usize {
            self.inner.tiles()
        }
        fn mark(&mut self, _k: usize) -> Result<u64, String> {
            unreachable!("a stage with axis rings folds in spans")
        }
        fn axis_rings(&self) -> bool {
            true
        }
        fn mark_through_emf(&mut self, k: usize) -> Result<(), String> {
            self.inner.log.push(format!("emf {k}"));
            Ok(())
        }
        fn reconcile_rings(&mut self) -> Result<crate::axis_ring::RingsReconciled, String> {
            self.inner.log.push("reconcile".into());
            Ok(crate::axis_ring::RingsReconciled::of::<1, 1, symbi_xpu::HostMemory, f64>(&[]))
        }
        fn curl(&mut self, k: usize, _reconciled: &crate::axis_ring::RingsReconciled) -> Result<(), String> {
            self.inner.log.push(format!("curl {k}"));
            Ok(())
        }
        fn derive_pole_faces(&mut self, cells: bool) -> Result<(), String> {
            self.inner.log.push(format!("pole faces {cells}"));
            Ok(())
        }
        fn mark_after_curl(&mut self, k: usize) -> Result<u64, String> {
            self.inner.log.push(format!("after {k}"));
            Ok(self.inner.marked[k])
        }
        fn any(&mut self, local: bool) -> Result<bool, String> {
            self.inner.any(local)
        }
        fn exchange_trouble(&mut self) -> Result<Vec<bool>, String> {
            self.inner.exchange_trouble()
        }
        fn correct(&mut self, k: usize, cut_trouble: bool) -> Result<bool, String> {
            self.inner.correct(k, cut_trouble)
        }
        fn freeze_streak(&self, k: usize) -> u32 {
            self.inner.freeze_streak(k)
        }
        fn set_freeze_streak(&mut self, k: usize, streak: u32) {
            self.inner.set_freeze_streak(k, streak);
        }
        fn forced_rejection(&mut self) -> bool {
            self.inner.forced
        }
    }

    // tiles sharing an axis ring: every tile's curl precedes the pole faces derived across the
    // tiles with their cell field, which precede every tile's later phases; a stage with a
    // troubled tile that stands derives the pole faces once more, after the retry is agreed and
    // without the cell field; a clean stage and a rejected one end without it
    #[test]
    fn the_pole_faces_are_derived_after_every_curl_and_after_a_corrected_stage_that_stands() {
        let mut cx = Ringed { inner: Scripted::new(vec![0, 0], vec![]) };
        collective_stage(&mut cx).unwrap();
        assert_eq!(&cx.inner.log[..8], ["emf 0", "emf 1", "reconcile", "curl 0", "curl 1", "pole faces true", "after 0", "after 1"]);
        assert_eq!(cx.inner.log.iter().filter(|entry| entry.starts_with("pole faces")).count(), 1, "a clean stage derives the pole faces once: {:?}", cx.inner.log);

        let mut cx = Ringed { inner: Scripted::new(vec![0, 2], vec![]) };
        let agreed = collective_stage(&mut cx).unwrap();
        assert!(agreed.exchanged && !agreed.retry);
        assert_eq!(cx.inner.log.last().map(String::as_str), Some("pole faces false"), "{:?}", cx.inner.log);
        assert_eq!(
            &cx.inner.log[cx.inner.log.len() - 5..],
            ["any false", "any false", "streak 0 0", "streak 1 0", "pole faces false"],
            "both votes and streaks precede the pole faces"
        );

        let mut cx = Ringed { inner: Scripted::new(vec![0, 2], vec![]) };
        cx.inner.forced = true;
        let agreed = collective_stage(&mut cx).unwrap();
        assert!(agreed.exchanged && agreed.retry);
        assert_eq!(cx.inner.log.iter().filter(|entry| entry.starts_with("pole faces")).count(), 1, "a rejected stage derives no pole face after its corrections: {:?}", cx.inner.log);
    }

    // a neighbor correction is a tile with no troubled cell of its own at the stage, marked or
    // raised by a test fault, that corrects because a neighbor's flag reached its cut ghosts
    #[test]
    fn a_tile_holding_injected_trouble_is_no_neighbor_correction() {
        let mut cx = Scripted::new(vec![0, 0], vec![]);
        cx.injected = vec![1, 0];
        cx.cut = vec![true, true];
        let agreed = collective_stage(&mut cx).unwrap();
        assert!(agreed.exchanged, "the injected cell alone carries the stage's trouble");
        assert_eq!(agreed.neighbor_corrections, 1, "only the tile without trouble of its own counts");
    }
}
