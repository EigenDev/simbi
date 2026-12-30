// =============================================================================
// slip.rs
//
// synchronize the finest magnetic slip solve and its coarser restrictions across all
// workers.
//
// usage:
//   exchange.slip_sync(tiles, fabric, timing, attempt, half)?;
// =============================================================================

use super::super::hierarchy::Hierarchy;
use super::exchange::Exchanges;
use super::views::Views;
use symbi_fabric::{Fabric, Link};
use symbi_geometry::Metric;
use symbi_grid::Field;
use symbi_hydro::regime::Regime;
use symbi_sim::atlas::{ExchangePoint, TileId};
use symbi_sim::decomp::{HaloTransport, plan_fields};
use symbi_sim::state::FieldStore;
use symbi_sim::substrate_seam::KernelSet;
use symbi_sim::worker::{PlanPart, WorkerError, WorkerTiming, exchange_point_plans, fail};
use symbi_xpu::{ExecutionSpace, MemorySpace, with_device};

impl<const D: usize, T: HaloTransport> Exchanges<'_, '_, D, T> {
    fn slip_rebuild<R, const DOF: usize, M, E, S, Mem, K, Sc, L: Link>(
        &self,
        tiles: &[Hierarchy<R, D, DOF, M, E, S, Mem, K, Sc>],
        fabric: &mut Fabric<L>,
        timing: &mut WorkerTiming,
        attempt: u16,
        point: ExchangePoint,
    ) -> Result<(), WorkerError>
    where
        T: HaloTransport<Sc>,
        Sc: symbi_sim::worker::WorkerScalar,
        R: Regime<Sc, D, Energy = <R as Regime<Sc, DOF>>::Energy> + Regime<Sc, DOF> + Copy,
        M: Metric<Sc, D> + Metric<Sc, DOF> + Copy + Send + Sync,
        E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, D>>::Energy> + Copy + Send + Sync,
        S: ExecutionSpace,
        Mem: MemorySpace + Sync,
        K: KernelSet<D, DOF, Mem, Sc>,
    {
        let held = self.held;
        let plans = self.plans;
        let transport = self.transport;
        let deadline = self.cfg.base.deadline;
        let slip_level = self.plans.nested.len() + 1;
        let slip_holders = self.slip_holders;
        let root_dev = |k: usize| self.held.root_devices[self.held.root_ids[k].0 as usize];
        let plan = if slip_level == 1 {
            &plans.fine
        } else {
            &plans.nested[slip_level - 2].state
        };
        for &k in slip_holders {
            let level = &tiles[k].levels[slip_level];
            with_device(root_dev(k), || level.kernels.c2p(&level.state));
        }
        let fields = Views::new(tiles, held).level(slip_level, plan_fields);
        let part = PlanPart {
            plan: plan,
            fields: &fields,
            devices: held.level_devices(slip_level),
            fault: None,
            dst_fields: None,
        };
        exchange_point_plans(
            &[part],
            transport,
            fabric,
            point,
            self.step,
            attempt,
            deadline,
            &mut timing.exchange,
        )
        .map_err(|e| fail(fabric, e.into()))?;
        for &k in slip_holders {
            let h = &tiles[k];
            with_device(root_dev(k), || h.fill_physical_ghosts(slip_level));
        }
        Ok(())
    }
    pub(super) fn slip_drain<R, const DOF: usize, M, E, S, Mem, K, Sc, L: Link>(
        &self,
        tiles: &[Hierarchy<R, D, DOF, M, E, S, Mem, K, Sc>],
        fabric: &mut Fabric<L>,
        timing: &mut WorkerTiming,
        attempt: u16,
        dt: f64,
        half: u8,
    ) -> Result<(), WorkerError>
    where
        T: HaloTransport<Sc>,
        Sc: symbi_sim::worker::WorkerScalar,
        R: Regime<Sc, D, Energy = <R as Regime<Sc, DOF>>::Energy> + Regime<Sc, DOF> + Copy,
        M: Metric<Sc, D> + Metric<Sc, DOF> + Copy + Send + Sync,
        E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, D>>::Energy> + Copy + Send + Sync,
        S: ExecutionSpace,
        Mem: MemorySpace + Sync,
        K: KernelSet<D, DOF, Mem, Sc>,
    {
        let held = self.held;
        let deadline = self.cfg.base.deadline;
        let slip_level = self.plans.nested.len() + 1;
        let slip_holders = self.slip_holders;
        let root_dev = |k: usize| self.held.root_devices[self.held.root_ids[k].0 as usize];
        let ids = held.level_ids(slip_level);
        let local: Vec<(u64, u64)> = slip_holders
            .iter()
            .map(|&k| {
                (
                    ids[k].expect("a holder holds the level").0 as u64,
                    symbi_sim::state::local_c_a2_max(&tiles[k].levels[slip_level].state).to_bits(),
                )
            })
            .collect();
        let assembled = fabric
            .assemble_windowed(held.level_tiles(slip_level) as u64, &local, deadline)
            .map_err(|e| fail(fabric, e.into()))?;
        let mut c_a2 = 0.0_f64;
        for (tile, bits) in assembled.iter().enumerate() {
            if *bits == symbi_fabric::ABSENT {
                return Err(fail(
                    fabric,
                    WorkerError::Numerics(format!(
                        "no worker supplied level {slip_level} tile {tile}'s Alfven stiffness"
                    )),
                ));
            }
            c_a2 = c_a2.max(f64::from_bits(*bits));
        }
        for &k in slip_holders {
            let level = &tiles[k].levels[slip_level];
            if let Some(im) = level.state.immersed.as_ref() {
                im.set_c_a2_override(c_a2);
            }
            with_device(root_dev(k), || level.kernels.penalize(&level.state, dt));
        }
        self.slip_rebuild(
            tiles,
            fabric,
            timing,
            attempt,
            ExchangePoint::SlipDrain { half: half },
        )?;
        Ok(())
    }
    pub(super) fn slip_mid<R, const DOF: usize, M, E, S, Mem, K, Sc, L: Link>(
        &self,
        tiles: &[Hierarchy<R, D, DOF, M, E, S, Mem, K, Sc>],
        fabric: &mut Fabric<L>,
        timing: &mut WorkerTiming,
        attempt: u16,
        dt: f64,
        half: u8,
    ) -> Result<bool, WorkerError>
    where
        T: HaloTransport<Sc>,
        Sc: symbi_sim::worker::WorkerScalar,
        R: Regime<Sc, D, Energy = <R as Regime<Sc, DOF>>::Energy> + Regime<Sc, DOF> + Copy,
        M: Metric<Sc, D> + Metric<Sc, DOF> + Copy + Send + Sync,
        E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, D>>::Energy> + Copy + Send + Sync,
        S: ExecutionSpace,
        Mem: MemorySpace + Sync,
        K: KernelSet<D, DOF, Mem, Sc>,
    {
        let held = self.held;
        let plans = self.plans;
        let transport = self.transport;
        let deadline = self.cfg.base.deadline;
        let slip_level = self.plans.nested.len() + 1;
        let slip_holders = self.slip_holders;
        let plan = if slip_level == 1 {
            &plans.fine
        } else {
            &plans.nested[slip_level - 2].state
        };
        let level_ids = held.level_ids(slip_level);
        let ids: Vec<TileId> = slip_holders
            .iter()
            .map(|&k| level_ids[k].expect("a holder holds the level"))
            .collect();
        let books = plan.placement().owner_of(TileId(0)) == fabric.me();
        let converged = {
            let stores: Vec<&FieldStore<D, DOF, Mem, Sc>> = slip_holders
                .iter()
                .map(|&k| &*tiles[k].levels[slip_level].state)
                .collect();
            let (reference, kernels) = match slip_holders.first() {
                Some(&k) => (
                    &*tiles[k].levels[slip_level].state,
                    &tiles[k].levels[slip_level].kernels,
                ),
                None => (&*tiles[0].levels[0].state, &tiles[0].levels[0].kernels),
            };
            let cuts = symbi_sim::worker::WorkerSlipCuts::new(
                plan,
                plans
                    .slip_shared
                    .as_ref()
                    .expect("a slip run carries its shared-face plan"),
                plans
                    .slip_cells
                    .as_ref()
                    .expect("a slip run carries its cell plan"),
                &ids,
                held.level_devices(slip_level),
                transport,
                &mut *fabric,
                half,
                self.step,
                attempt,
                deadline,
            );
            let converged = kernels.magnetic_slip_step_tiles(&stores, reference, dt, &cuts, books);
            timing.exchange += cuts.finish()?;
            converged
        };
        if converged {
            self.slip_rebuild(
                tiles,
                fabric,
                timing,
                attempt,
                ExchangePoint::SlipRebuild { half: half },
            )?;
        }
        Ok(converged)
    }
    pub(super) fn slip_sync<R, const DOF: usize, M, E, S, Mem, K, Sc, L: Link>(
        &self,
        tiles: &[Hierarchy<R, D, DOF, M, E, S, Mem, K, Sc>],
        fabric: &mut Fabric<L>,
        timing: &mut WorkerTiming,
        attempt: u16,
        half: u8,
    ) -> Result<(), WorkerError>
    where
        T: HaloTransport<Sc>,
        Sc: symbi_sim::worker::WorkerScalar,
        R: Regime<Sc, D, Energy = <R as Regime<Sc, DOF>>::Energy> + Regime<Sc, DOF> + Copy,
        M: Metric<Sc, D> + Metric<Sc, DOF> + Copy + Send + Sync,
        E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, D>>::Energy> + Copy + Send + Sync,
        S: ExecutionSpace,
        Mem: MemorySpace + Sync,
        K: KernelSet<D, DOF, Mem, Sc>,
    {
        let held = self.held;
        let plans = self.plans;
        let transport = self.transport;
        let deadline = self.cfg.base.deadline;
        let slip_level = self.plans.nested.len() + 1;
        let root_dev = |k: usize| self.held.root_devices[self.held.root_ids[k].0 as usize];
        for (k, h) in tiles.iter().enumerate() {
            with_device(root_dev(k), || h.sync_all_fine_to_coarse());
        }
        let root = Views::new(tiles, held).root();
        let coarser: Vec<Vec<Vec<&Field<Sc, D, Mem>>>> = (1..slip_level)
            .map(|level| Views::new(tiles, held).level(level, plan_fields))
            .collect();
        let mut parts = vec![PlanPart {
            plan: &plans.root,
            fields: &root,
            devices: held.root_devices,
            fault: None,
            dst_fields: None,
        }];
        for (i, level) in (1..slip_level).enumerate() {
            let plan = if level == 1 {
                &plans.fine
            } else {
                &plans.nested[level - 2].state
            };
            parts.push(PlanPart {
                plan,
                fields: &coarser[i],
                devices: held.level_devices(level),
                fault: None,
                dst_fields: None,
            });
        }
        exchange_point_plans(
            &parts,
            transport,
            fabric,
            ExchangePoint::SlipSync { half: half },
            self.step,
            attempt,
            deadline,
            &mut timing.exchange,
        )
        .map_err(|e| fail(fabric, e.into()))?;
        for (k, h) in tiles.iter().enumerate() {
            with_device(root_dev(k), || {
                h.levels[0].kernels.ghost_fill(&h.levels[0].state);
                for level in 1..slip_level.min(h.levels.len()) {
                    h.fill_physical_ghosts(level);
                }
            });
        }
        Ok(())
    }
}
