// =============================================================================
// subcycle.rs
//
// subcycle tiled levels on the root clock.
//
// usage:
//   cargo check -p symbi-refinement
// =============================================================================

use super::{
    ExecutionSpace, FineSubgrid, HaloTransport, Hierarchy, KernelSet, MemorySpace, Metric,
    RATIO, Regime, StencilTime, decomposed_bands, decomposed_level_stage,
    exchange_flux_contributions, exchange_level_halos, exchange_level_ito,
    exchange_level_tracers, gather_prim_stencils_at, migrate_level_continuous, phase_probe,
    record_tiles_level_census, spawn_decomposed_continuous, spawn_decomposed_injections,
    tiles_level_census,
};

/// the subcycle of level `parent + 1` across its tiles within one step `dt` of `parent`: ratio
/// substeps, each prolonging the coarse-fine ghosts from the parent at the substep's time
/// fraction, then the stages with the troubled marks and the halos crossing the cuts, the tail
/// ahead of the finer subcycle, the subcycle of the next level with its restriction and reflux
/// into this one, and the tail after it. `fine[k]` is the sub-grid of the tiles carrying level
/// `k + 1`; `root` is the root tiles' grid and devices, across whose cuts each level-1 stage's
/// register units travel. returns whether some tile rejected the step.
#[allow(clippy::too_many_arguments)]
pub(super) fn decomposed_subcycle<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, T>(
    tiles: &mut [Hierarchy<R, NDIM, DOF, M, E, S, Mem, K>],
    parent: usize,
    fine: &[FineSubgrid<NDIM>],
    root: ([usize; NDIM], &[i32]),
    transport: &T,
    nstages: usize,
    dt: f64,
) -> bool
where
    R: Regime<f64, NDIM> + Copy,
    M: Metric<f64, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<f64, <R as Regime<f64, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, f64>,
    T: HaloTransport,
{
    let level = parent + 1;
    let fg = &fine[parent];
    let fine_dt = dt / RATIO as f64;
    for sub in 0..RATIO {
        let alpha = sub as f64 / RATIO as f64;
        for (k, &i) in fg.order.iter().enumerate() {
            symbi_xpu::with_device(fg.devices[k], || {
                tiles[i].prolong_cf(level, alpha);
                tiles[i].fill_physical_ghosts(level);
            });
        }
        // the cut halos filled before the flux reads them
        exchange_level_halos(tiles, level, &fg.order, fg.counts, &fg.devices, transport);
        for &i in &fg.order {
            phase_probe::set_tile(i);
            phase_probe::sample("prolong", level, &tiles[i].levels[level].state);
        }
        for (k, &i) in fg.order.iter().enumerate() {
            symbi_xpu::with_device(fg.devices[k], || tiles[i].level_step_begin(level, fine_dt));
            phase_probe::set_tile(i);
            phase_probe::sample("begin", level, &tiles[i].levels[level].state);
        }
        // the level at its substep's entry, the old time level of a finer patch face on its cut
        gather_prim_stencils_at(tiles, level, root.1, transport, StencilTime::Old);
        for jj in 0..nstages {
            if decomposed_level_stage(tiles, level, &fg.order, fg.counts, &fg.devices, transport, jj, fine_dt, alpha) {
                return true;
            }
            exchange_level_tracers(tiles, level, jj);
            exchange_level_halos(tiles, level, &fg.order, fg.counts, &fg.devices, transport);
            // the register units of this stage across the cuts of the parent level
            if parent == 0 {
                let order: Vec<usize> = (0..tiles.len()).collect();
                exchange_flux_contributions(tiles, 0, &order, root.0, root.1, transport);
            } else {
                let pg = &fine[parent - 1];
                exchange_flux_contributions(tiles, parent, &pg.order, pg.counts, &pg.devices, transport);
            }
            for &i in &fg.order {
                phase_probe::set_tile(i);
                phase_probe::sample(phase_probe::STAGE[jj], level, &tiles[i].levels[level].state);
            }
        }
        spawn_decomposed_injections(tiles, &fg.order, level);
        for (k, &i) in fg.order.iter().enumerate() {
            phase_probe::set_tile(i);
            symbi_xpu::with_device(fg.devices[k], || tiles[i].level_tail_pre(level, fine_dt));
        }
        // the viscous transport on the run's finest level writes the interior momentum and energy
        // and recovers the primitives: the cut halos carry its output to the readers after the
        // tail and to the checkpoint, as the single hierarchy's fill carries it across a seam
        if fine.get(level).is_none() && fg.order.iter().any(|&i| tiles[i].levels[level].kernels.is_viscous()) {
            exchange_level_halos(tiles, level, &fg.order, fg.counts, &fg.devices, transport);
        }
        // the level's accepted ito coefficients across its cuts, before a finer level prolongs them
        // and the level's tracers interpolate them
        let continuous = fg.order.iter().any(|&i| tiles[i].levels[level].state.continuous_tracers.is_some());
        if continuous {
            exchange_level_ito(tiles, level, &fg.order, fg.counts, &fg.devices, transport);
        }
        if let Some(finer) = fine.get(level) {
            // the level after its stages and tail, the new time level of a finer patch face on its cut
            gather_prim_stencils_at(tiles, level, root.1, transport, StencilTime::New);
            if decomposed_subcycle(tiles, level, fine, root, transport, nstages, fine_dt) {
                return true;
            }
            for (k, &i) in finer.order.iter().enumerate() {
                phase_probe::set_tile(i);
                symbi_xpu::with_device(finer.devices[k], || tiles[i].level_restrict_cells(level));
            }
            // a tile beside a neighbor's finer patch whose face lies on a cut of this level applies
            // the units it received and recovers the level, as the single hierarchy refluxes and
            // recovers every uncovered cell before its bands
            for (k, &i) in fg.order.iter().enumerate() {
                if tiles[i].levels.len() == level + 1 && tiles[i].has_flux_register(level) {
                    symbi_xpu::with_device(fg.devices[k], || tiles[i].reflux_received_at(level));
                }
            }
            decomposed_bands(tiles, level, (&fg.order, fg.counts, &fg.devices), finer, transport);
            for (k, &i) in finer.order.iter().enumerate() {
                symbi_xpu::with_device(finer.devices[k], || tiles[i].level_restrict_finish(level, alpha));
            }
            // every other tile holding this level and none finer recovers it as the restriction
            // recovers the single hierarchy's
            for (k, &i) in fg.order.iter().enumerate() {
                if tiles[i].levels.len() == level + 1 && !tiles[i].has_flux_register(level) {
                    symbi_xpu::with_device(fg.devices[k], || tiles[i].recover_level(level));
                }
            }
            exchange_level_halos(tiles, level, &fg.order, fg.counts, &fg.devices, transport);
            for &i in &finer.order {
                phase_probe::set_tile(i);
                phase_probe::sample("restrict", level, &tiles[i].levels[level].state);
            }
        }
        if continuous {
            // the tail split across the tiles: every tile advances its tracers, the tracers cross to
            // the tiles holding their cells, the held injection spawns once, then each tile finishes
            for (k, &i) in fg.order.iter().enumerate() {
                symbi_xpu::with_device(fg.devices[k], || tiles[i].advance_level_continuous_tracers(level, fine_dt));
            }
            migrate_level_continuous(tiles, level);
            spawn_decomposed_continuous(tiles, &fg.order, level);
            for (k, &i) in fg.order.iter().enumerate() {
                phase_probe::set_tile(i);
                symbi_xpu::with_device(fg.devices[k], || tiles[i].finish_level_tail_post(level, fine_dt));
            }
        } else {
            for (k, &i) in fg.order.iter().enumerate() {
                phase_probe::set_tile(i);
                symbi_xpu::with_device(fg.devices[k], || tiles[i].level_tail_post(level, fine_dt));
            }
        }
        // the level's own census row, once every tile holding it has finished the substep
        if tiles[0].has_per_level_census() {
            let device = |i: usize| fg.devices[fg.order.iter().position(|&j| j == i).expect("a holder of the level")];
            let now = tiles[fg.order[0]].levels[level].state.time;
            let partials = tiles_level_census(tiles, level, now, device);
            record_tiles_level_census(tiles, level, now, &partials);
        }
    }
    false
}
