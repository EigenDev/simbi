// =============================================================================
// layout.rs
//
// bind a level's ordered tiles, devices and halo routes for one march.
// each exchange borrows the fields of the current attempt.
//
// usage:
//  let plan = LevelExchange::bind(tiles, level, grid);
// =============================================================================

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
    pub(super) fn bind<R, const DOF: usize, M, E, S, Mem, K>(
        tiles: &[Hierarchy<R, D, DOF, M, E, S, Mem, K>],
        level: usize,
        grid: FineSubgrid<D>,
    ) -> Self
    where
        R: Regime<f64, D>,
        M: Metric<f64, D> + Copy,
        E: symbi_hydro::eos::Eos<f64>,
        S: ExecutionSpace,
        Mem: MemorySpace,
        K: KernelSet<D, DOF, Mem, f64>,
    {
        let FineSubgrid { counts, order, devices } = grid;
        let schedule = prof("exchange_schedule", || {
            let states: Vec<_> = order.iter().map(|&ii| &*tiles[ii].levels[level].state).collect();
            schedule_of_tiles(&states, counts, &level_topology(tiles, level, &order))
        });
        Self { level, order, devices, schedule }
    }

    /// borrow the active stores in the same order as the plan's device map.
    pub(super) fn states<'a, R, const DOF: usize, M, E, S, Mem, K>(
        &self,
        tiles: &'a [Hierarchy<R, D, DOF, M, E, S, Mem, K>],
    ) -> Vec<&'a FieldStore<D, DOF, Mem, f64>>
    where
        R: Regime<f64, D>,
        M: Metric<f64, D> + Copy,
        E: symbi_hydro::eos::Eos<f64>,
        S: ExecutionSpace,
        Mem: MemorySpace,
        K: KernelSet<D, DOF, Mem, f64>,
    {
        self.order.iter().map(|&ii| &*tiles[ii].levels[self.level].state).collect()
    }
}
