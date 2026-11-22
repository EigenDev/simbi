// =============================================================================
// tile_schedule.rs
//
// how a worker runs the tile-local operators of a stage over the tiles it
// holds: in tile order, each kernel spreading over the worker's thread pool,
// or the tiles together, one tile to a pool thread. the two schedules compute
// the same bits; the choice is made from the facts of the launch:
// - the tiles the worker holds and the threads of its pool
// - whether the tiles are host storage
// - which operators each tile's kernel set hands over (`KernelSet::flux_apart`,
//   `godunov_apart`, `c2p_apart`), in stage order: an operator runs together
//   only when the one before it does
// `SYMBI_TILE_SCHEDULE` fixes the choice for a comparison: `order`, or `flux`,
// `flux+update`, `together` for the operators allowed to run with the tiles
// together.
//
// usage:
//  let plan = tile_schedule::plan(tile_schedule::request(), facts, hands);
//  if plan.flux { /* fluxes together */ }
// =============================================================================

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

/// the request of this process's environment (`SYMBI_TILE_SCHEDULE`)
pub fn request() -> Request {
    static REQUEST: std::sync::OnceLock<Request> = std::sync::OnceLock::new();
    *REQUEST.get_or_init(|| match std::env::var("SYMBI_TILE_SCHEDULE").as_deref() {
        Err(_) | Ok("") | Ok("auto") => Request::Auto,
        Ok("order") => Request::TileOrder,
        Ok("flux") => Request::Through(1),
        Ok("flux+update") => Request::Through(2),
        Ok("together") => Request::Through(3),
        Ok(other) => panic!("SYMBI_TILE_SCHEDULE is auto, order, flux, flux+update or together, got `{other}`"),
    })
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
        Self { facts, flux: false, update: false, recovery: false, reason }
    }

    /// the schedule's name
    pub fn name(&self) -> &'static str {
        if self.flux { "tiles-together" } else { "tile-order" }
    }

    /// the operators run with the tiles together, in stage order
    pub fn phases(&self) -> String {
        let named: Vec<&str> =
            [(self.flux, "flux"), (self.update, "update"), (self.recovery, "recovery")].into_iter().filter_map(|(on, name)| on.then_some(name)).collect();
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

/// the plan for `facts`, given which of the flux, the conserved update and the recovery every
/// tile's kernel set hands over (`hands`, in that order) and whether every tile may compute its
/// flux as the stage opens (`flux_ready`) and make its update at the update's place apart from
/// the span around it (`update_ready`), each with the refusal in words otherwise
pub fn plan(request: Request, facts: Facts, hands: [bool; 3], flux_ready: Result<(), &'static str>, update_ready: Result<(), &'static str>) -> TilePlan {
    if let Some(reason) = held_in_tile_order(request, &facts) {
        return TilePlan::tile_order(facts, reason);
    }
    if let (true, Err(reason)) = (hands[0], flux_ready) {
        return TilePlan::tile_order(facts, reason);
    }
    let asked = match request {
        Request::Through(count) => count,
        Request::Auto | Request::TileOrder => 3,
    };
    let [flux, update, recovery] = [hands[0] && asked >= 1, hands[1] && asked >= 2, hands[2] && asked >= 3];
    if !flux {
        return TilePlan::tile_order(facts, "a tile's kernel set keeps its flux to the thread that holds it");
    }
    // an update its declarations hold in the span keeps the phases after it there too
    if let (true, Err(reason)) = (update, update_ready) {
        return TilePlan { facts, flux, update: false, recovery: false, reason };
    }
    let recovery = update && recovery;
    let reason = match (update, recovery) {
        (true, true) => "several host tiles on a pool of several threads: one tile to a thread for the flux, the update and the recovery",
        (true, false) => "one tile to a thread for the flux and the update; a tile's kernel set keeps its recovery to the thread that holds it",
        (false, _) => "one tile to a thread for the flux; a tile's update is a kernel its set alone holds, and the phases after it follow in tile order",
    };
    TilePlan { facts, flux, update, recovery, reason }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MANY: Facts = Facts { tiles: 64, pool_threads: 6, host: true };

    #[test]
    fn several_host_tiles_on_several_threads_run_together() {
        let chosen = plan(Request::Auto, MANY, [true; 3], Ok(()), Ok(()));
        assert!(chosen.flux && chosen.update && chosen.recovery);
        assert_eq!((chosen.name(), chosen.phases().as_str()), ("tiles-together", "flux+update+recovery"));
        assert_eq!(plan(Request::Auto, Facts { tiles: 2, pool_threads: 2, host: true }, [true; 3], Ok(()), Ok(())).phases(), "flux+update+recovery");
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
            let chosen = plan(request, facts, [true; 3], Ok(()), Ok(()));
            assert_eq!((chosen.name(), chosen.phases().as_str()), ("tile-order", "none"), "{request:?} {facts:?}");
            assert_eq!(Some(chosen.reason), held_in_tile_order(request, &facts));
        }
    }

    #[test]
    fn an_operator_runs_together_only_when_the_one_before_it_does() {
        assert_eq!(plan(Request::Auto, MANY, [true, false, true], Ok(()), Ok(())).phases(), "flux");
        assert_eq!(plan(Request::Auto, MANY, [true, true, false], Ok(()), Ok(())).phases(), "flux+update");
        assert_eq!(plan(Request::Auto, MANY, [false, true, true], Ok(()), Ok(())).phases(), "none");
        assert_eq!(plan(Request::Through(1), MANY, [true; 3], Ok(()), Ok(())).phases(), "flux");
        assert_eq!(plan(Request::Through(2), MANY, [true; 3], Ok(()), Ok(())).phases(), "flux+update");
        assert_eq!(plan(Request::Through(3), MANY, [true; 3], Ok(()), Ok(())), TilePlan { ..plan(Request::Auto, MANY, [true; 3], Ok(()), Ok(())) });
    }

    #[test]
    fn a_flux_held_at_its_place_keeps_every_operator_in_tile_order() {
        let held = plan(Request::Auto, MANY, [true; 3], Err("the halo is behind"), Ok(()));
        assert_eq!((held.name(), held.phases().as_str(), held.reason), ("tile-order", "none", "the halo is behind"));
    }

    #[test]
    fn an_update_held_in_its_span_leaves_the_flux_together_alone() {
        let held = plan(Request::Auto, MANY, [true; 3], Ok(()), Err("another version"));
        assert_eq!((held.name(), held.phases().as_str(), held.reason), ("tiles-together", "flux", "another version"));
    }

    #[test]
    fn every_plan_states_its_reason() {
        let mut reasons = std::collections::BTreeSet::new();
        for hands in [[true; 3], [true, false, false], [true, true, false], [false; 3]] {
            reasons.insert(plan(Request::Auto, MANY, hands, Ok(()), Ok(())).reason);
        }
        assert_eq!(reasons.len(), 4);
        assert!(reasons.iter().all(|reason| !reason.is_empty()));
    }
}
