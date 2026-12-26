// =============================================================================
// correction.rs
//
// record source replay and first-order correction outcomes.
//
// usage:
//   cargo check -p symbi-sim
// =============================================================================


/// which fallback-completion path ran on a corrected substage: the shared
/// first-order redo (godunov from the spliced fluxes), or the GRMHD
/// conservative replay that re-runs the update with the geometric source
/// scaled to the largest admissible fraction. an inactive pass, and a locally
/// initiated pass with no troubled cell, carry `SharedRedo` — the normal path,
/// with nothing replayed; a pass a neighbor's trouble drives carries the replay
/// it ran.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SourceReplayOutcome {
    SharedRedo,
    ConservativeReplay,
}

/// the fallback ladder's step decision: accept the substage, or reject the
/// whole step for a replay at a smaller timestep. the stage driver folds this
/// into `StageOutcome` at exactly one site.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FofcDecision {
    Accept,
    RetryStep,
}

/// which freeze acts of the first-order correction count as evidence for rejecting a step or
/// halting a run. a property of one simulation, carried on its store: the decision reads it and
/// nothing process-wide, so a reporting setting or another simulation in the same process leaves
/// acceptance unchanged, on the host and on a device alike.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum RetryExclusion {
    /// every freeze act on the interior is evidence
    #[default]
    None,
    /// the python runner's decision before the policy was made explicit, kept as a compatibility
    /// choice: a freeze act whose cell center lies inside the euclidean sphere `|x| < radius`
    /// about the chart origin is not evidence, on a cartesian chart; every freeze act is evidence
    /// on any other chart. the runner passes the outer horizon radius
    LegacyEuclideanSphere { radius: f64 },
}

impl RetryExclusion {
    /// the policy as two words, (kind, radius bits): what the workers of a run agree on
    pub fn words(&self) -> [u64; 2] {
        match *self {
            RetryExclusion::None => [0, 0],
            RetryExclusion::LegacyEuclideanSphere { radius } => [1, radius.to_bits()],
        }
    }

    /// the policy the words name
    pub fn from_words(words: [u64; 2]) -> Option<Self> {
        match words {
            [0, 0] => Some(RetryExclusion::None),
            [1, bits] => Some(RetryExclusion::LegacyEuclideanSphere { radius: f64::from_bits(bits) }),
            _ => None,
        }
    }
}

impl std::fmt::Display for RetryExclusion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RetryExclusion::None => write!(f, "none (every freeze act is evidence)"),
            RetryExclusion::LegacyEuclideanSphere { radius } => {
                write!(f, "legacy euclidean sphere |x| < {radius} (freeze acts inside it are not evidence)")
            }
        }
    }
}

/// the fallback ladder's per-substage report — four orthogonal facts. counts
/// are named reductions of the channel masks: `troubled` from the
/// `TroubledCell` decode of the recovery status, `frozen` from the
/// `FreezeApplied` mask the correcting select itself wrote — the act
/// performed, never a recomputed prediction. the process-global census
/// counters are observations of this report.
#[must_use = "the FOFC decision must be folded into the stage outcome"]
#[derive(Clone, Copy, Debug)]
pub struct FofcReport {
    pub(super) troubled: u64,
    pub(super) frozen: u64,
    pub(super) replay: SourceReplayOutcome,
    pub(super) decision: FofcDecision,
    /// the admissible-boundary projection's receipt for this pass, when the
    /// regime ran a projection. the substrate produces it; the sim books it
    /// into the projection ledger. the projection is a diagnostic accounting,
    /// so a receipt never changes the decision.
    pub(super) receipt: Option<crate::projection_ledger::ProjectionReceipt>,
    /// the guard acts of this pass — troubled and frozen cell counts — minted at
    /// the sites that performed them. the sim books them into the guard ledger;
    /// diagnostic evidence, so they never change the decision.
    pub(super) guards: crate::guard_ledger::GuardReceipt,
}

impl FofcReport {
    /// the one constructor for a pass whose ladder is inactive (a regime
    /// without FOFC, or a configuration that opts out): zero counts, the
    /// shared-redo path, accept. an inactive pass cannot fabricate a replay
    /// claim or a count.
    pub fn inactive() -> Self {
        Self {
            troubled: 0,
            frozen: 0,
            replay: SourceReplayOutcome::SharedRedo,
            decision: FofcDecision::Accept,
            receipt: None,
            guards: crate::guard_ledger::GuardReceipt::empty(),
        }
    }

    /// the report of an active pass, from the orchestrator's measured facts.
    /// `frozen_exterior` is the decision evidence — the freeze acts the store's
    /// retry exclusion leaves eligible — validated here and folded into the decision's
    /// coherence rather than stored (the four report fields stay orthogonal).
    /// cross-field laws of a locally initiated pass: an untroubled pass carries no acts, no
    /// replay claim, and accepts; a conservative replay requires a troubled pass; a retry
    /// requires at least one exterior freeze act. a pass a neighbor's trouble drives across a
    /// cut reports through `of_cut_pass`, whose premises differ. a freeze count exceeding the
    /// troubled count is lawful — a splice-boundary neighbor of a flagged cell
    /// receives mixed-order fluxes and can freeze without having been flagged.
    pub fn of_pass(
        troubled: u64,
        frozen: u64,
        frozen_exterior: u64,
        replay: SourceReplayOutcome,
        decision: FofcDecision,
    ) -> Self {
        assert!(
            frozen_exterior <= frozen,
            "exterior freeze evidence ({frozen_exterior}) exceeds the freeze count ({frozen})"
        );
        if troubled == 0 {
            assert!(
                frozen == 0
                    && replay == SourceReplayOutcome::SharedRedo
                    && decision == FofcDecision::Accept,
                "an untroubled pass carries no acts, no replay claim, and accepts \
                 (frozen {frozen}, replay {replay:?}, decision {decision:?})"
            );
        }
        if replay == SourceReplayOutcome::ConservativeReplay {
            assert!(
                troubled > 0,
                "a conservative replay requires a troubled pass"
            );
        }
        if decision == FofcDecision::RetryStep {
            assert!(
                frozen_exterior > 0,
                "a retry decision requires an exterior freeze act the mask shows"
            );
        }
        Self {
            troubled,
            frozen,
            replay,
            decision,
            receipt: None,
            guards: crate::guard_ledger::GuardReceipt::empty(),
        }
    }

    /// the report of a pass a neighbor's trouble drove: this tile's interior carries no
    /// flag, so it books no troubled cell, yet the pass is active: the redo on the faces the two
    /// tiles share acts, and a cell next to a shared face receiving mixed-order fluxes can freeze.
    /// the replay is the one the pass ran. curved GRMHD's conservative source replay is tile-wide
    /// within an active substage, clipping each cell's geometric source by that cell's own
    /// admissibility, so a tile beside the trouble runs it on the cells the single grid's
    /// troubled pass covers, and reports it. a retry requires an exterior freeze act.
    pub fn of_cut_pass(
        frozen: u64,
        frozen_exterior: u64,
        replay: SourceReplayOutcome,
        decision: FofcDecision,
    ) -> Self {
        assert!(
            frozen_exterior <= frozen,
            "exterior freeze evidence ({frozen_exterior}) exceeds the freeze count ({frozen})"
        );
        if decision == FofcDecision::RetryStep {
            assert!(
                frozen_exterior > 0,
                "a retry decision requires an exterior freeze act the mask shows"
            );
        }
        Self {
            troubled: 0,
            frozen,
            replay,
            decision,
            receipt: None,
            guards: crate::guard_ledger::GuardReceipt::empty(),
        }
    }

    /// attach the admissible-boundary projection's receipt for this pass. the
    /// substrate calls this on the report it returns; the receipt is evidence,
    /// so it never revises the counts or the decision.
    pub fn with_receipt(
        mut self,
        receipt: Option<crate::projection_ledger::ProjectionReceipt>,
    ) -> Self {
        self.receipt = receipt;
        self
    }

    /// attach this pass's guard acts, minted at the flag and freeze sites. the
    /// substrate calls this on the report it returns; the acts are evidence, so
    /// they never revise the counts or the decision.
    pub fn with_guards(mut self, guards: crate::guard_ledger::GuardReceipt) -> Self {
        self.guards = guards;
        self
    }

    /// the projection receipt of this pass, when a projection ran.
    pub fn receipt(&self) -> Option<crate::projection_ledger::ProjectionReceipt> {
        self.receipt
    }

    /// this pass's guard acts — the troubled and frozen cell counts.
    pub fn guards(&self) -> crate::guard_ledger::GuardReceipt {
        self.guards
    }

    pub fn troubled(&self) -> u64 {
        self.troubled
    }
    /// the freeze acts of this pass. the backing `freeze_applied` mask is
    /// pass-scoped (written only when the ladder fires); this count is the
    /// durable record.
    pub fn frozen(&self) -> u64 {
        self.frozen
    }
    pub fn replay(&self) -> SourceReplayOutcome {
        self.replay
    }
    pub fn decision(&self) -> FofcDecision {
        self.decision
    }
}
