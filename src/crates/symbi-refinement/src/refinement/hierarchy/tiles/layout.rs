// =============================================================================
// layout.rs
//
// bind a level's ordered tiles, devices and halo routes for one march.
// each exchange borrows the fields of the current attempt.
//
// usage:
//  let plan = LevelExchange::bind(tiles, level, grid);
// =============================================================================

use symbi_algebra::OrderedNumeric;
use symbi_hydro::Scalar;
use super::{
    ExecutionSpace, FieldStore, FineSubgrid, Hierarchy, KernelSet, MemorySpace, Metric, Regime,
    level_topology, prof, schedule_of_tiles,
};
use symbi_sim::decomp::Schedule;

/// a fixed patch has the same cuts during subcycling, reflux and retry.
pub(super) struct LevelExchange<const D: usize> {
    pub(super) level: usize,
    pub(super) order: Vec<usize>,
    pub(super) devices: Vec<i32>,
    pub(super) schedule: Schedule<D>,
}

impl<const D: usize> LevelExchange<D> {
    pub(super) fn bind<R, const DOF: usize, M, E, S, Mem, K, Sc: Scalar + OrderedNumeric>(
        tiles: &[Hierarchy<R, D, DOF, M, E, S, Mem, K, Sc>],
        level: usize,
        grid: FineSubgrid<D>,
    ) -> Self
    where
        R: Regime<Sc, D>,
        M: Metric<Sc, D> + Copy,
        E: symbi_hydro::eos::Eos<Sc>,
        S: ExecutionSpace,
        Mem: MemorySpace,
        K: KernelSet<D, DOF, Mem, Sc>,
    {
        let FineSubgrid { counts, order, devices } = grid;
        let schedule = prof("exchange_schedule", || {
            let states: Vec<_> = order.iter().map(|&ii| &*tiles[ii].levels[level].state).collect();
            schedule_of_tiles(&states, counts, &level_topology(tiles, level, &order))
        });
        Self { level, order, devices, schedule }
    }

    /// borrow the active stores in the same order as the plan's device map.
    pub(super) fn states<'a, R, const DOF: usize, M, E, S, Mem, K, Sc: Scalar + OrderedNumeric>(
        &self,
        tiles: &'a [Hierarchy<R, D, DOF, M, E, S, Mem, K, Sc>],
    ) -> Vec<&'a FieldStore<D, DOF, Mem, Sc>>
    where
        R: Regime<Sc, D>,
        M: Metric<Sc, D> + Copy,
        E: symbi_hydro::eos::Eos<Sc>,
        S: ExecutionSpace,
        Mem: MemorySpace,
        K: KernelSet<D, DOF, Mem, Sc>,
    {
        self.order.iter().map(|&ii| &*tiles[ii].levels[self.level].state).collect()
    }
}
