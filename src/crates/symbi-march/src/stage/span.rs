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
        let (start, stop, exit) = match self {
            Whole => (0, end, Complete),
            ThroughMark | WithFluxThroughMark => (0, place(Fofc), Mark),
            BeforeUpdate | WithFluxBeforeUpdate => (0, place(Godunov), Handoff),
            AfterUpdateThroughMark => (place(Godunov) + 1, place(Fofc), Mark),
            BeforeRecovery => (place(Godunov) + 1, place(C2p), StageExit::BeforeRecovery),
            AfterRecoveryThroughMark => (place(C2p) + 1, place(Fofc), Mark),
            ThroughStageEmf => (0, place(AxisEmf), Handoff),
            FromStageCurlThroughMark => (place(StageCurl), place(Fofc), Mark),
            StageCurlAlone => (place(StageCurl), place(StageCurl) + 1, Handoff),
            AfterStageCurlThroughMark => (place(StageCurl) + 1, place(Fofc), Mark),
            FromCorrection => (place(Fofc), end, Complete),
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

    #[test]
    fn split_stages_run_each_phase_once_in_table_order() {
        // the intervening operators run across tiles. each plan includes the exchange
        // between the troubled-cell mark and the correction.
        let routes: &[&[(StageSpan, Option<PhaseKind>)]] = &[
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
