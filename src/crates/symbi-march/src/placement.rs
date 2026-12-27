// =============================================================================
// placement.rs
//
// decide which operations a worker can run across tiles from launch facts,
// kernel capabilities and the input versions held by each tile.
//
// usage:
//  let chosen = select(request, facts, prepare);
//  let last = chosen.through_at_open(&inputs, stores);
// =============================================================================

mod execution;
pub use execution::{ExecutionPlan, LevelSchedule, StagePlan};

use crate::stage::{Gates, Phase, PhaseKind};
use crate::stage_readiness::{Declined, StageInput, StoreFacts, holds_at_stage_open, ready_at_its_place, ready_at_stage_open};

/// what the launch asked of the schedule
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Request {
    /// chosen from the facts
    Auto,
    /// every operator in tile order
    TileOrder,
    /// the tiles together for the first so many of the flux, the update and the recovery,
    /// wherever the facts and the operators allow it
    Through(usize),
}

/// the facts of one worker's launch the schedule is chosen from
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Facts {
    /// the tiles the worker holds at the level
    pub tiles: usize,
    /// the threads of the pool the worker marches in
    pub pool_threads: usize,
    /// whether the tiles are host storage
    pub host: bool,
}

/// the operators a worker runs with its tiles together, and why
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TilePlan {
    pub facts: Facts,
    pub flux: bool,
    pub update: bool,
    pub recovery: bool,
    pub reason: &'static str,
}

impl TilePlan {
    /// every operator in tile order, for `reason`
    pub fn tile_order(facts: Facts, reason: &'static str) -> Self {
        Self {
            facts,
            flux: false,
            update: false,
            recovery: false,
            reason,
        }
    }

    /// the schedule's name
    pub fn name(&self) -> &'static str {
        if self.flux { "tiles-together" } else { "tile-order" }
    }

    /// the operators run with the tiles together, in stage order
    pub fn phases(&self) -> String {
        let named: Vec<&str> = [(self.flux, "flux"), (self.update, "update"), (self.recovery, "recovery")]
            .into_iter()
            .filter_map(|(on, name)| on.then_some(name))
            .collect();
        if named.is_empty() { "none".to_string() } else { named.join("+") }
    }
}

/// the reason the facts alone keep every operator in tile order, where they do
pub fn held_in_tile_order(request: Request, facts: &Facts) -> Option<&'static str> {
    if request == Request::TileOrder {
        return Some("tile order was requested (SYMBI_TILE_SCHEDULE=order)");
    }
    if !facts.host {
        return Some("the tiles are device storage: one launch already covers a tile");
    }
    if facts.tiles < 2 {
        return Some("the worker holds one tile: each kernel spreads over the whole pool");
    }
    if facts.pool_threads < 2 {
        return Some("the pool has one thread: the tiles have no second thread to run on");
    }
    None
}

/// one tile's operands and the phase table its kernel set executes.
pub struct TileInputs {
    pub pipeline: &'static [Phase],
    pub gates: Gates,
    pub inputs: Vec<StageInput>,
}

/// the operators eligible for concurrent execution across a worker's host tiles,
/// in dependency order. a batch ends at the last operator every tile can run.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Operator {
    Flux,
    Update,
    Recovery,
}

impl Operator {
    /// the reason a kernel set retains this operation on the calling thread
    pub fn unavailable(self) -> &'static str {
        match self {
            Self::Flux => "a tile's kernel set keeps its flux to the thread that holds it",
            Self::Update => {
                "one tile to a thread for the flux; a tile's update is a kernel its set alone holds, and the phases after it follow in tile order"
            }
            Self::Recovery => {
                "one tile to a thread for the flux and the update; a tile's kernel set keeps its recovery to the thread that holds it"
            }
        }
    }

    /// the run-wide proof uses declared versions. each stage checks the changing
    /// interior and halo facts again before issuing any concurrent work.
    pub fn check(self, pipeline: &[Phase], gates: Gates, inputs: &[StageInput], stages: usize) -> Result<(), Declined> {
        let kind = match self {
            Self::Flux => {
                let ready = StoreFacts {
                    interior_recovered: true,
                    halo_current: true,
                };
                return ready_at_stage_open(pipeline, gates, PhaseKind::Flux, inputs, ready);
            }
            Self::Update => PhaseKind::Godunov,
            Self::Recovery => PhaseKind::C2p,
        };
        (0..stages).try_for_each(|stage| ready_at_its_place(pipeline, gates, kind, inputs, stage))
    }
}

impl TilePlan {
    /// the axis collective divides the stage between edge completion and curl
    pub fn shared_ring(facts: Facts) -> Self {
        Self::tile_order(
            facts,
            "the tiles share an axis ring, reconciled between the stage's edge EMF and its curl",
        )
    }

    /// the last operator to run across tiles for this attempt, or tile order.
    /// one stale tile keeps the entire stage in order. the next stage checks again.
    pub fn through_at_open(self, inputs: &[Vec<StageInput>], stores: impl ExactSizeIterator<Item = StoreFacts>) -> Option<Operator> {
        if !self.flux {
            return None;
        }
        assert_eq!(inputs.len(), self.facts.tiles, "one set of opening reads per tile");
        assert_eq!(stores.len(), self.facts.tiles, "one opening state per tile");
        if !inputs
            .iter()
            .zip(stores)
            .all(|(reads, facts)| holds_at_stage_open(reads, facts).is_ok())
        {
            return None;
        }
        Some(if !self.update {
            Operator::Flux
        } else if self.recovery {
            Operator::Recovery
        } else {
            Operator::Update
        })
    }
}

/// prepare operators in dependency order. stop at the first unavailable input,
/// unavailable kernel or requested limit, before preparing any later operator.
pub fn select(request: Request, facts: Facts, mut prepare: impl FnMut(Operator) -> Result<(), &'static str>) -> TilePlan {
    if let Some(reason) = held_in_tile_order(request, &facts) {
        return TilePlan::tile_order(facts, reason);
    }
    let mut selected = TilePlan::tile_order(
        facts,
        "several host tiles on a pool of several threads: one tile to a thread for the flux, the update and the recovery",
    );
    for (ii, op) in [Operator::Flux, Operator::Update, Operator::Recovery].into_iter().enumerate() {
        if request == Request::Through(ii) {
            selected.reason = "the requested operator limit was reached (SYMBI_TILE_SCHEDULE)";
            break;
        }
        if let Err(reason) = prepare(op) {
            selected.reason = reason;
            break;
        }
        match op {
            Operator::Flux => selected.flux = true,
            Operator::Update => selected.update = true,
            Operator::Recovery => selected.recovery = true,
        }
    }
    selected
}

/// choose from precomputed capabilities and readiness verdicts in flux, update and recovery order
pub fn plan(request: Request, facts: Facts, hands: [bool; 3], ready: [Result<(), &'static str>; 3]) -> TilePlan {
    select(request, facts, |op| {
        let at = op as usize;
        if hands[at] { ready[at] } else { Err(op.unavailable()) }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stage::STAGE_PIPELINE;

    const MANY: Facts = Facts {
        tiles: 64,
        pool_threads: 6,
        host: true,
    };

    #[test]
    fn several_host_tiles_on_several_threads_run_together() {
        let chosen = plan(Request::Auto, MANY, [true; 3], [Ok(()); 3]);
        assert!(chosen.flux && chosen.update && chosen.recovery);
        assert_eq!(
            (chosen.name(), chosen.phases().as_str()),
            ("tiles-together", "flux+update+recovery")
        );
        assert_eq!(
            plan(
                Request::Auto,
                Facts {
                    tiles: 2,
                    pool_threads: 2,
                    host: true
                },
                [true; 3],
                [Ok(()); 3]
            )
            .phases(),
            "flux+update+recovery"
        );
    }

    #[test]
    fn one_tile_one_thread_device_tiles_and_a_request_keep_tile_order() {
        for (request, facts) in [
            (Request::Auto, Facts { tiles: 1, ..MANY }),
            (Request::Through(3), Facts { tiles: 1, ..MANY }),
            (Request::Auto, Facts { pool_threads: 1, ..MANY }),
            (Request::Auto, Facts { host: false, ..MANY }),
            (Request::TileOrder, MANY),
        ] {
            let chosen = plan(request, facts, [true; 3], [Ok(()); 3]);
            assert_eq!(
                (chosen.name(), chosen.phases().as_str()),
                ("tile-order", "none"),
                "{request:?} {facts:?}"
            );
            assert_eq!(Some(chosen.reason), held_in_tile_order(request, &facts));
        }
    }

    #[test]
    fn an_operator_runs_together_only_when_the_one_before_it_does() {
        assert_eq!(plan(Request::Auto, MANY, [true, false, true], [Ok(()); 3]).phases(), "flux");
        assert_eq!(plan(Request::Auto, MANY, [true, true, false], [Ok(()); 3]).phases(), "flux+update");
        assert_eq!(plan(Request::Auto, MANY, [false, true, true], [Ok(()); 3]).phases(), "none");
        assert_eq!(plan(Request::Through(1), MANY, [true; 3], [Ok(()); 3]).phases(), "flux");
        assert_eq!(plan(Request::Through(2), MANY, [true; 3], [Ok(()); 3]).phases(), "flux+update");
        assert_eq!(
            plan(Request::Through(3), MANY, [true; 3], [Ok(()); 3]),
            TilePlan {
                ..plan(Request::Auto, MANY, [true; 3], [Ok(()); 3])
            }
        );
    }

    #[test]
    fn a_flux_held_at_its_place_keeps_every_operator_in_tile_order() {
        let held = plan(Request::Auto, MANY, [true; 3], [Err("the halo is behind"), Ok(()), Ok(())]);
        assert_eq!(
            (held.name(), held.phases().as_str(), held.reason),
            ("tile-order", "none", "the halo is behind")
        );
    }

    #[test]
    fn an_update_held_in_its_span_leaves_the_flux_together_alone() {
        let held = plan(Request::Auto, MANY, [true; 3], [Ok(()), Err("another version"), Ok(())]);
        assert_eq!(
            (held.name(), held.phases().as_str(), held.reason),
            ("tiles-together", "flux", "another version")
        );
    }

    #[test]
    fn a_recovery_held_in_its_span_leaves_the_flux_and_the_update_together() {
        let held = plan(Request::Auto, MANY, [true; 3], [Ok(()), Ok(()), Err("ahead of its hook")]);
        assert_eq!(
            (held.name(), held.phases().as_str(), held.reason),
            ("tiles-together", "flux+update", "ahead of its hook")
        );
        // a refusal for an operator the schedule leaves out changes nothing
        assert_eq!(
            plan(Request::Through(2), MANY, [true; 3], [Ok(()), Ok(()), Err("ahead of its hook")]).phases(),
            "flux+update"
        );
    }

    #[test]
    fn every_plan_states_its_reason() {
        let mut reasons = std::collections::BTreeSet::new();
        for hands in [[true; 3], [true, false, false], [true, true, false], [false; 3]] {
            reasons.insert(plan(Request::Auto, MANY, hands, [Ok(()); 3]).reason);
        }
        assert_eq!(reasons.len(), 4);
        assert!(reasons.iter().all(|reason| !reason.is_empty()));
    }

    #[test]
    fn a_requested_stop_names_the_request_even_when_all_three_operators_are_available() {
        let facts = Facts {
            tiles: 3,
            pool_threads: 2,
            host: true,
        };
        for count in [1, 2] {
            let chosen = plan(Request::Through(count), facts, [true; 3], [Ok(()); 3]);
            assert!(chosen.reason.contains("requested"), "{count}: {}", chosen.reason);
        }
    }

    #[test]
    fn placement_stops_before_preparing_an_unreachable_operator() {
        let never = |_| panic!("an ordered run prepared a parallel operator");
        select(Request::Auto, Facts { host: false, ..MANY }, never);
        select(Request::TileOrder, MANY, never);
        select(Request::Auto, Facts { pool_threads: 1, ..MANY }, never);
        select(Request::Auto, Facts { tiles: 1, ..MANY }, never);
        let mut seen = Vec::new();
        let plan = select(Request::Through(1), MANY, |op| {
            seen.push(op);
            Ok(())
        });
        assert_eq!(seen, [Operator::Flux]);
        assert_eq!(plan.phases(), "flux");
        seen.clear();
        let held = select(Request::Auto, MANY, |op| {
            seen.push(op);
            if op == Operator::Update { Err("unavailable") } else { Ok(()) }
        });
        assert_eq!(seen, [Operator::Flux, Operator::Update]);
        assert_eq!(held.reason, "unavailable");
        assert_eq!(held.phases(), "flux");
    }

    #[test]
    fn each_stage_requires_fresh_inputs_on_every_tile() {
        use crate::stage::FieldSet;
        use crate::stage_readiness::{Part, Version};
        let good = StoreFacts {
            interior_recovered: true,
            halo_current: true,
        };
        let facts = Facts { tiles: 2, ..MANY };
        let interior = StageInput {
            field: FieldSet::PRIM,
            part: Part::Interior,
            version: Version::StageEntry,
            reach: 0,
        };
        let halo = StageInput {
            part: Part::Halo,
            reach: 2,
            ..interior
        };
        let reads = [vec![interior, halo], vec![interior, halo]];
        for (count, last) in [(1, Operator::Flux), (2, Operator::Update), (3, Operator::Recovery)] {
            let chosen = plan(Request::Through(count), facts, [true; 3], [Ok(()); 3]);
            for stale in [
                StoreFacts {
                    interior_recovered: false,
                    ..good
                },
                StoreFacts {
                    halo_current: false,
                    ..good
                },
            ] {
                for tiles in [[good, stale], [stale, good]] {
                    assert_eq!(chosen.through_at_open(&reads, tiles.into_iter()), None);
                }
            }
            assert_eq!(chosen.through_at_open(&reads, [good; 2].into_iter()), Some(last));
        }
        let ordered = TilePlan::shared_ring(facts);
        assert_eq!(ordered.through_at_open(&[], [good; 2].into_iter()), None);
    }

    #[test]
    fn placement_checks_later_stage_versions_and_the_recovery_hook() {
        use crate::stage::FieldSet;
        use crate::stage_readiness::{Part, Version};
        let gates = Gates::gas(false, false, false, false);
        let input = StageInput {
            field: FieldSet::CONS,
            part: Part::Interior,
            version: Version::StepEntry,
            reach: 0,
        };
        assert_eq!(Operator::Update.check(STAGE_PIPELINE, gates, &[input], 1), Ok(()));
        assert_eq!(
            Operator::Update.check(STAGE_PIPELINE, gates, &[input], 2),
            Err(Declined::HoldsOtherVersion(input, Version::StageEntry))
        );
        let after = Version::AfterHook(PhaseKind::C2p);
        assert_eq!(
            Operator::Recovery.check(STAGE_PIPELINE, gates, &[input], 2),
            Err(Declined::HoldsOtherVersion(input, after))
        );
        assert_eq!(
            Operator::Recovery.check(STAGE_PIPELINE, gates, &[StageInput { version: after, ..input }], 2),
            Ok(())
        );
        let speeds = StageInput {
            field: FieldSet::WAVE_SPEEDS,
            version: Version::After(PhaseKind::WaveSpeeds),
            ..input
        };
        assert_eq!(
            Operator::Flux.check(STAGE_PIPELINE, Gates { speeds: true, ..gates }, &[speeds], 2),
            Err(Declined::ProducedInStage(speeds))
        );
    }
}
