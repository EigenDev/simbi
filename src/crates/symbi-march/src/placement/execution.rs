// =============================================================================
// execution.rs
//
// plan the operator prefix shared by a level's tiles. the launch supplies its
// collective constraint, available resources, kernel bindings and operand
// versions. each stage checks the changing state of the stores at its opening.
//
// usage:
//  let plan = ExecutionPlan::build(level, facts, stages, bind, declaration);
//  let stage = plan.open(stores.iter().map(opening_facts));
// =============================================================================

use super::{Facts, Operator, Request, TileInputs, TilePlan, select};
use crate::stage::FieldSet;
use crate::stage_readiness::{Declined, StageInput, StoreFacts, Version};

/// the axis-ring collective takes precedence over local scheduling requests.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LevelSchedule {
    Independent(Request),
    SharedRing,
}

/// work through the troubled-cell mark in one attempt of one stage.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StagePlan {
    TileOrder,
    SharedRing,
    Together(Operator),
}

impl StagePlan {
    /// a corrected, accepted curl supplies the final pole faces.
    pub fn refresh_poles(self, exchanged: bool, retry: bool) -> bool {
        self == Self::SharedRing && exchanged && !retry
    }
}

/// a run's selected placement and the reads it must recheck after each halo exchange.
pub struct ExecutionPlan {
    level: LevelSchedule,
    placement: TilePlan,
    opening_inputs: Vec<Vec<StageInput>>,
}

impl ExecutionPlan {
    /// bind all tiles for an operator before inspecting that operator's operands.
    /// the first unavailable binding or incompatible read ends the parallel prefix.
    pub fn build(
        level: LevelSchedule,
        facts: Facts,
        stages: usize,
        mut bind: impl FnMut(Operator) -> bool,
        mut declaration: impl FnMut(Operator, usize) -> Option<TileInputs>,
    ) -> Self {
        let mut opening_inputs = Vec::new();
        let placement = match level {
            LevelSchedule::SharedRing => TilePlan::shared_ring(facts),
            LevelSchedule::Independent(request) => select(request, facts, |op| {
                if !bind(op) {
                    return Err(op.unavailable());
                }
                // a rejected operator leaves every tile's prior requirements intact.
                let mut checked = Vec::with_capacity(facts.tiles);
                for ii in 0..facts.tiles {
                    let TileInputs { pipeline, gates, mut inputs } = declaration(op, ii).ok_or_else(|| match op {
                        Operator::Flux => Declined::Undeclared.reason(),
                        Operator::Update => "a tile's kernel set declares no inputs for its update",
                        Operator::Recovery => "a tile's kernel set declares no inputs for its recovery",
                    })?;
                    op.check(pipeline, gates, &inputs, stages).map_err(|err| err.reason())?;
                    inputs.retain(|read| {
                        matches!(read.version, Version::StageEntry | Version::StepEntry)
                            && read.field.meets(FieldSet::PRIM.or(FieldSet::MAG))
                    });
                    checked.push(inputs);
                }
                if op == Operator::Flux {
                    opening_inputs = checked;
                } else {
                    for (reads, extra) in opening_inputs.iter_mut().zip(checked) {
                        for input in extra {
                            if !reads.contains(&input) {
                                reads.push(input);
                            }
                        }
                    }
                }
                Ok(())
            }),
        };
        Self {
            level,
            placement,
            opening_inputs,
        }
    }

    /// the eligible prefix reported for the full run.
    pub fn placement(&self) -> TilePlan {
        self.placement
    }

    /// one stale tile returns the stage to tile order. retries check fresh facts.
    pub fn open(&self, stores: impl ExactSizeIterator<Item = StoreFacts>) -> StagePlan {
        match self.level {
            LevelSchedule::SharedRing => StagePlan::SharedRing,
            LevelSchedule::Independent(_) => self
                .placement
                .through_at_open(&self.opening_inputs, stores)
                .map_or(StagePlan::TileOrder, StagePlan::Together),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stage::{FieldSet, Gates, PhaseKind, POYNTING_PIPELINE, STAGE_PIPELINE};
    use crate::stage_readiness::{Part, Version};

    const HOST: Facts = Facts {
        tiles: 2,
        pool_threads: 4,
        host: true,
    };
    const GAS: Gates = Gates::gas(false, false, true, false);
    const READY: StoreFacts = StoreFacts {
        interior_recovered: true,
        halo_current: true,
    };
    const AUTO: LevelSchedule = LevelSchedule::Independent(Request::Auto);

    fn gas(inputs: Vec<StageInput>) -> TileInputs {
        TileInputs { pipeline: STAGE_PIPELINE, gates: GAS, inputs }
    }

    fn reads(op: Operator) -> Vec<StageInput> {
        let input = |field, version| StageInput {
            field,
            version,
            part: Part::Interior,
            reach: 0,
        };
        match op {
            Operator::Flux => {
                let prim = input(FieldSet::PRIM, Version::StageEntry);
                vec![
                    prim,
                    StageInput {
                        part: Part::Halo,
                        reach: 2,
                        ..prim
                    },
                ]
            }
            Operator::Update => vec![
                input(FieldSet::CONS, Version::StageEntry),
                input(FieldSet::FLUX, Version::After(PhaseKind::Flux)),
            ],
            Operator::Recovery => vec![input(FieldSet::CONS, Version::AfterHook(PhaseKind::C2p))],
        }
    }

    #[test]
    fn missing_declarations_name_the_operator_and_keep_the_proven_prefix() {
        for (missing, name, through) in [
            (Operator::Flux, "flux", StagePlan::TileOrder),
            (Operator::Update, "update", StagePlan::Together(Operator::Flux)),
            (Operator::Recovery, "recovery", StagePlan::Together(Operator::Update)),
        ] {
            let mut inspected = Vec::new();
            let plan = ExecutionPlan::build(
                AUTO,
                HOST,
                2,
                |_| true,
                |op, ii| {
                    inspected.push((op, ii));
                    (op != missing || ii == 0).then(|| gas(reads(op)))
                },
            );
            assert_eq!(inspected.last(), Some(&(missing, 1)));
            assert_eq!(plan.open([READY; 2].into_iter()), through);
            assert_eq!(
                plan.placement().reason,
                format!("a tile's kernel set declares no inputs for its {name}")
            );
        }
    }

    #[test]
    fn a_ring_collective_and_ordered_runs_skip_closure_preparation() {
        let unavailable = |_| panic!("unexpected operator binding");
        let undeclared = |_, _| panic!("unexpected declaration");
        for facts in [HOST, Facts { tiles: 0, ..HOST }, Facts { host: false, ..HOST }] {
            let ring = ExecutionPlan::build(LevelSchedule::SharedRing, facts, 2, unavailable, undeclared);
            assert_eq!(ring.placement(), TilePlan::shared_ring(facts));
            let stage = ring.open(std::iter::empty());
            assert_eq!(stage, StagePlan::SharedRing);
            assert!(stage.refresh_poles(true, false));
            assert!(!stage.refresh_poles(false, false));
            assert!(!stage.refresh_poles(true, true));
        }
        for (level, facts) in [
            (LevelSchedule::Independent(Request::TileOrder), HOST),
            (
                AUTO,
                Facts {
                    pool_threads: 1,
                    ..HOST
                },
            ),
            (AUTO, Facts { tiles: 1, ..HOST }),
            (AUTO, Facts { host: false, ..HOST }),
        ] {
            let plan = ExecutionPlan::build(level, facts, 2, unavailable, undeclared);
            assert_eq!(plan.open(std::iter::empty()), StagePlan::TileOrder);
            assert!(!StagePlan::TileOrder.refresh_poles(true, false));
        }
    }

    #[test]
    fn a_missing_binding_precedes_any_read_and_stops_later_work() {
        let mut bound = Vec::new();
        let plan = ExecutionPlan::build(
            AUTO,
            HOST,
            2,
            |op| {
                bound.push(op);
                op != Operator::Update
            },
            |op, _| {
                assert_eq!(op, Operator::Flux);
                Some(gas(reads(op)))
            },
        );
        assert_eq!(bound, [Operator::Flux, Operator::Update]);
        assert_eq!(plan.placement().reason, Operator::Update.unavailable());
        assert_eq!(plan.open([READY; 2].into_iter()), StagePlan::Together(Operator::Flux));
    }

    #[test]
    fn each_attempt_rechecks_the_declared_halo_without_changing_the_plan() {
        let plan = ExecutionPlan::build(
            AUTO,
            HOST,
            2,
            |_| true,
            |op, ii| {
                let mut inputs = reads(op);
                if ii == 0 && op == Operator::Flux {
                    inputs.truncate(1);
                }
                Some(gas(inputs))
            },
        );
        let stale = StoreFacts {
            halo_current: false,
            ..READY
        };
        let unrecovered = StoreFacts {
            interior_recovered: false,
            ..READY
        };
        let full = StagePlan::Together(Operator::Recovery);
        assert_eq!(plan.open([stale, READY].into_iter()), full);
        assert_eq!(plan.open([READY, stale].into_iter()), StagePlan::TileOrder);
        assert_eq!(plan.open([unrecovered, READY].into_iter()), StagePlan::TileOrder);
        assert_eq!(plan.open([READY; 2].into_iter()), full);
        assert!(!full.refresh_poles(true, false));
    }

    #[test]
    fn placement_uses_the_last_flux_writer_of_each_tiles_method() {
        let magnetic = Gates { magnetic: true, ..GAS };
        let flux = PhaseKind::Flux;
        let transfer = PhaseKind::Efield;
        for (producer, last) in [(transfer, Operator::Recovery), (flux, Operator::Flux)] {
            let plan = ExecutionPlan::build(
                AUTO,
                HOST,
                2,
                |_| true,
                |op, ii| {
                    let mut inputs = reads(op);
                    if ii == 1 && op == Operator::Update {
                        inputs[1].version = Version::After(producer);
                    }
                    Some(TileInputs {
                        pipeline: if ii == 1 { POYNTING_PIPELINE } else { STAGE_PIPELINE },
                        gates: magnetic,
                        inputs,
                    })
                },
            );
            assert_eq!(plan.open([READY; 2].into_iter()), StagePlan::Together(last));
        }
    }

    #[test]
    fn every_stage_must_hold_the_version_each_tile_declares() {
        for (stages, last) in [(1, Operator::Recovery), (2, Operator::Flux)] {
            let plan = ExecutionPlan::build(
                AUTO,
                HOST,
                stages,
                |_| true,
                |op, ii| {
                    let mut inputs = reads(op);
                    if ii == 1 && op == Operator::Update {
                        inputs[0].version = Version::StepEntry;
                    }
                    Some(gas(inputs))
                },
            );
            assert_eq!(plan.open([READY; 2].into_iter()), StagePlan::Together(last));
        }
    }

    #[test]
    fn only_accepted_operators_contribute_opening_reads() {
        let stale = StoreFacts {
            halo_current: false,
            ..READY
        };
        for accept in [true, false] {
            let plan = ExecutionPlan::build(
                AUTO,
                HOST,
                2,
                |_| true,
                |op, ii| {
                    let mut inputs = reads(op);
                    match op {
                        Operator::Flux => inputs.truncate(1),
                        Operator::Update if ii == 0 => inputs.push(reads(Operator::Flux)[1]),
                        Operator::Update if !accept => return None,
                        _ => {}
                    }
                    Some(gas(inputs))
                },
            );
            let through = StagePlan::Together(if accept { Operator::Recovery } else { Operator::Flux });
            assert_eq!(plan.open([READY, stale].into_iter()), through);
            let expected = if accept { StagePlan::TileOrder } else { through };
            assert_eq!(plan.open([stale, READY].into_iter()), expected);
            assert_eq!(plan.open([READY; 2].into_iter()), through);
        }
    }
}
