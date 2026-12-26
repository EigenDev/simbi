// =============================================================================
// span.rs
//
// contiguous ranges of the RK stage separated by operations across tiles.
// each range names the action that hands the store to its next operator.
//
// usage:
//  let schedule = StageSpan::BeforeUpdate.schedule();
//  let available = schedule.entry_fields(gates);
// =============================================================================

use super::{FieldSet, Gates, Phase, PhaseKind, STAGE_PIPELINE};

/// each variant identifies both the entry point and the operation due on exit.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StageSpan {
    Whole,
    ThroughMark,
    WithFluxThroughMark,
    BeforeUpdate,
    WithFluxBeforeUpdate,
    AfterUpdateThroughMark,
    BeforeRecovery,
    AfterRecoveryThroughMark,
    ThroughStageEmf,
    FromStageCurlThroughMark,
    StageCurlAlone,
    AfterStageCurlThroughMark,
    FromCorrection,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StageExit {
    /// close the stage's write audit
    Complete,
    /// leave the audit open for the next operator
    Handoff,
    /// run the recovery hook and book extrema before the tiles recover together
    BeforeRecovery,
    /// mark troubled cells before exchanging flags across cuts
    Mark,
}

pub struct Schedule {
    prior: &'static [Phase],
    pub phases: &'static [Phase],
    pub exit: StageExit,
    /// a flux made ahead still takes its dye flux and stage hook at the flux phase
    pub flux_ahead: bool,
}

impl StageSpan {
    /// the endpoints follow named phases of the same table that supplies their operands.
    pub fn schedule(self) -> Schedule {
        self.schedule_for(STAGE_PIPELINE)
    }

    /// slice the shared phase order with the field effects of this method.
    pub fn schedule_for(self, pipeline: &'static [Phase]) -> Schedule {
        use PhaseKind::{AxisEmf, C2p, Fofc, Godunov, StageCurl};
        use StageExit::{Complete, Handoff, Mark};
        use StageSpan::*;

        let place = |kind| {
            pipeline
                .iter()
                .position(|phase| phase.kind == kind)
                .expect("stage boundary in the pipeline")
        };
        let end = pipeline.len();
        // a resumed stage starts after the collective that produced its input.
        let start = match self {
            Whole | ThroughMark | WithFluxThroughMark | BeforeUpdate | WithFluxBeforeUpdate
            | ThroughStageEmf => 0,
            AfterUpdateThroughMark | BeforeRecovery => place(Godunov) + 1,
            AfterRecoveryThroughMark => place(C2p) + 1,
            FromStageCurlThroughMark | StageCurlAlone => place(StageCurl),
            AfterStageCurlThroughMark => place(StageCurl) + 1,
            FromCorrection => place(Fofc),
        };
        // the endpoint owns the corresponding handoff for every entry path.
        let (stop, exit) = match self {
            Whole | FromCorrection => (end, Complete),
            ThroughMark | WithFluxThroughMark | AfterUpdateThroughMark | AfterRecoveryThroughMark
            | FromStageCurlThroughMark | AfterStageCurlThroughMark => (place(Fofc), Mark),
            BeforeUpdate | WithFluxBeforeUpdate => (place(Godunov), Handoff),
            BeforeRecovery => (place(C2p), StageExit::BeforeRecovery),
            ThroughStageEmf => (place(AxisEmf), Handoff),
            StageCurlAlone => (place(StageCurl) + 1, Handoff),
        };
        let (prior, phases) = pipeline[..stop].split_at(start);
        Schedule {
            prior,
            phases,
            exit,
            flux_ahead: matches!(self, WithFluxThroughMark | WithFluxBeforeUpdate),
        }
    }
}

impl Schedule {
    pub fn opens_stage(&self) -> bool {
        self.prior.is_empty()
    }

    /// structural availability for the dispatch audit. kernel-specific versions, halo
    /// freshness and ring evidence are checked against the store by stage_readiness.
    #[inline]
    pub fn entry_fields(&self, gates: Gates) -> FieldSet {
        let opening = FieldSet::CONS.or(FieldSet::PRIM).or(FieldSet::MAG).or(FieldSet::UN);
        self.prior
            .iter()
            .filter(|phase| phase.gate.active(gates))
            .fold(opening, |fields, phase| fields.or(phase.writes))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use PhaseKind::{AxisEmf, C2p, Flux, Fofc, Godunov, StageCurl};
    use StageSpan::*;

    const ROUTES: &[&[(StageSpan, Option<PhaseKind>)]] = &[
        &[(ThroughMark, None)],
        &[(WithFluxThroughMark, None)],
        &[(BeforeUpdate, Some(Godunov)), (AfterUpdateThroughMark, None)],
        &[(WithFluxBeforeUpdate, Some(Godunov)), (AfterUpdateThroughMark, None)],
        &[
            (BeforeUpdate, Some(Godunov)),
            (BeforeRecovery, Some(C2p)),
            (AfterRecoveryThroughMark, None),
        ],
        &[
            (WithFluxBeforeUpdate, Some(Godunov)),
            (BeforeRecovery, Some(C2p)),
            (AfterRecoveryThroughMark, None),
        ],
        &[(ThroughStageEmf, Some(AxisEmf)), (FromStageCurlThroughMark, None)],
        &[
            (ThroughStageEmf, Some(AxisEmf)),
            (StageCurlAlone, None),
            (AfterStageCurlThroughMark, None),
        ],
    ];

    #[test]
    fn every_split_preserves_enabled_phases_and_effects() {
        use crate::stage::POYNTING_PIPELINE;
        use crate::stage_readiness::performed;
        assert_eq!(ROUTES.len(), 8);
        for pipeline in [STAGE_PIPELINE, POYNTING_PIPELINE] {
            for bits in 0..128 {
                let gates = Gates {
                    additive: bits & 1 != 0,
                    bodies: bits & 2 != 0,
                    fofc: bits & 4 != 0,
                    chi: bits & 8 != 0,
                    speeds: bits & 16 != 0,
                    magnetic: bits & 32 != 0,
                    rings: bits & 64 != 0,
                };
                let enabled = |phase: &&Phase| performed(phase, gates);
                let expected: Vec<_> = pipeline.iter().filter(enabled).collect();
                for route in ROUTES {
                    let mut found = Vec::new();
                    for &(span, collective) in *route {
                        found.extend(span.schedule_for(pipeline).phases.iter().filter(enabled));
                        if let Some(kind) = collective {
                            let phase = pipeline.iter().find(|phase| phase.kind == kind).unwrap();
                            if performed(phase, gates) {
                                found.push(phase);
                            }
                        }
                    }
                    found.extend(FromCorrection.schedule_for(pipeline).phases.iter().filter(enabled));
                    assert_eq!(found.len(), expected.len(), "{gates:?} {route:?}");
                    // identity includes each phase's reads and writes in the selected pipeline.
                    for (actual, wanted) in found.iter().zip(&expected) {
                        assert!(std::ptr::eq(*actual, *wanted), "{gates:?} {route:?} at {}", wanted.name);
                    }
                }
            }
        }
    }

    #[test]
    fn split_stages_run_each_phase_once_in_table_order() {
        // the intervening operators run across tiles. each plan includes the exchange
        // between the troubled-cell mark and the correction.
        let routes = ROUTES;
        let kinds = |span: StageSpan| span.schedule().phases.iter().map(|phase| phase.kind);
        let expected: Vec<_> = STAGE_PIPELINE.iter().map(|phase| phase.kind).collect();
        assert_eq!(kinds(Whole).collect::<Vec<_>>(), expected);
        assert_eq!(Whole.schedule().exit, StageExit::Complete);
        assert_eq!(FromCorrection.schedule().exit, StageExit::Complete);
        assert_eq!(kinds(FromCorrection).next(), Some(Fofc));
        assert_eq!(kinds(StageCurlAlone).collect::<Vec<_>>(), [StageCurl]);
        for route in routes {
            let mut found = Vec::new();
            for (ii, &(span, collective)) in route.iter().enumerate() {
                let schedule = span.schedule();
                assert_eq!(schedule.opens_stage(), ii == 0);
                let exit = match collective {
                    Some(C2p) => StageExit::BeforeRecovery,
                    _ if ii + 1 == route.len() => StageExit::Mark,
                    _ => StageExit::Handoff,
                };
                assert_eq!(schedule.exit, exit, "{span:?}");
                assert_eq!(
                    schedule.flux_ahead,
                    matches!(span, WithFluxThroughMark | WithFluxBeforeUpdate)
                );
                if schedule.flux_ahead {
                    assert!(kinds(span).any(|kind| kind == Flux));
                }
                found.extend(kinds(span));
                found.extend(collective);
            }
            found.extend(kinds(FromCorrection));
            assert_eq!(found, expected, "{route:?}");
        }
    }

    #[test]
    fn resumed_spans_inherit_the_writes_of_the_enabled_prefix() {
        for bits in 0..16 {
            let gates = Gates::gas(bits & 1 != 0, bits & 2 != 0, bits & 4 != 0, bits & 8 != 0);
            for span in [
                Whole,
                BeforeUpdate,
                WithFluxBeforeUpdate,
                BeforeRecovery,
                AfterUpdateThroughMark,
                AfterRecoveryThroughMark,
                FromStageCurlThroughMark,
                StageCurlAlone,
                AfterStageCurlThroughMark,
                FromCorrection,
            ] {
                let schedule = span.schedule();
                let mut fields = schedule.entry_fields(gates);
                assert_eq!(
                    fields.contains(FieldSet::USTAGE),
                    !schedule.opens_stage() && bits & 7 != 0,
                    "{span:?}"
                );
                assert_eq!(
                    fields.contains(FieldSet::STATUS),
                    matches!(span, AfterRecoveryThroughMark | FromCorrection)
                );
                assert_eq!(fields.contains(FieldSet::FLUX), !schedule.opens_stage());
                for phase in schedule.phases.iter().filter(|phase| phase.gate.active(gates)) {
                    assert!(
                        fields.contains(phase.reads),
                        "{span:?} lacks inputs of {} for {gates:?}",
                        phase.name
                    );
                    fields = fields.or(phase.writes);
                }
            }
        }
    }
}
