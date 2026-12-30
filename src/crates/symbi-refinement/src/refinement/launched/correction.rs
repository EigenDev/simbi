// =============================================================================
// correction.rs
//
// coordinate stage correction flags and retry decisions on the fabric.
//
// usage:
//   use super::correction::LaunchedLevelStage;
// =============================================================================

use super::super::hierarchy::Hierarchy;
use std::time::{Duration, Instant};
use symbi_fabric::{Fabric, Link, OpKind};
use symbi_geometry::Metric;
use symbi_grid::Field;
use symbi_hydro::regime::Regime;
use symbi_sim::atlas::{ExchangePoint, TileId};
use symbi_sim::collective_stage::CorrectionVote;
use symbi_sim::decomp::{HaloTransport, drain_devices, plan_fields};
use symbi_sim::plan_exchange::PlanExchange;
use symbi_sim::substrate_seam::KernelSet;
use symbi_sim::worker::{PlanPart, WorkerError, WorkerTiming, exchange_point_plans, fail};
use symbi_xpu::{ExecutionSpace, MemorySpace, with_device};

pub(super) fn vote_retry<L: Link>(
    fabric: &mut Fabric<L>,
    retry: bool,
    deadline: Duration,
    timing: &mut WorkerTiming,
) -> Result<bool, WorkerError> {
    let clock = Instant::now();
    let reject = fabric
        .collective(OpKind::Any, u64::from(retry), deadline)
        .map_err(|e| fail(fabric, e.into()))?;
    timing.collectives += clock.elapsed();
    Ok(reject != 0)
}

/// the troubled flags of one level across its cuts at `point`, from the tiles `mine` this worker
/// holds at the level (`ids` their tile ids, `devices` the level's devices by tile id); per held
/// tile, whether a cut ghost received a flag (a clean tile then corrects at the cut)
#[allow(clippy::too_many_arguments)]
fn exchange_level_flags<R, const D: usize, const DOF: usize, M, E, S, Mem, K, Sc, T, L>(
    tiles: &[Hierarchy<R, D, DOF, M, E, S, Mem, K, Sc>],
    level: usize,
    mine: &[usize],
    plan: &PlanExchange<'_, D>,
    ids: &[TileId],
    devices: &[i32],
    point: ExchangePoint,
    step: u64,
    attempt: u16,
    transport: &T,
    fabric: &mut Fabric<L>,
    deadline: Duration,
    timing: &mut WorkerTiming,
) -> Result<Vec<bool>, WorkerError>
where
    Sc: symbi_sim::worker::WorkerScalar,
    R: Regime<Sc, D> + Copy,
    M: Metric<Sc, D> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, D>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<D, DOF, Mem, Sc>,
    T: HaloTransport<Sc> + HaloTransport,
    L: Link,
{
    let mut lists: Vec<Vec<&Field<Sc, D, Mem>>> =
        (0..plan.plan().n_tiles()).map(|_| Vec::new()).collect();
    for (r, &k) in mine.iter().enumerate() {
        lists[ids[r].0 as usize] = plan_fields(&tiles[k].levels[level].state);
    }
    let part = PlanPart {
        plan,
        fields: &lists,
        devices,
        fault: None,
        dst_fields: None,
    };
    exchange_point_plans(
        &[part],
        transport,
        fabric,
        point,
        step,
        attempt,
        deadline,
        &mut timing.exchange,
    )
    .map_err(|e| fail(fabric, e.into()))?;
    Ok(mine
        .iter()
        .enumerate()
        .map(|(r, &k)| {
            let l = &tiles[k].levels[level];
            with_device(devices[ids[r].0 as usize], || {
                plan.trouble_regions(ids[r])
                    .iter()
                    .any(|region| l.kernels.fofc_flags_in(&l.state, region) > 0)
            })
        })
        .collect())
}

/// the troubled marks of one level across the cuts for a single probe stage: one vote for every
/// tile this worker holds, then the flag exchange when any worker is troubled
#[allow(clippy::too_many_arguments)]
pub(super) fn fine_level_trouble<R, const D: usize, const DOF: usize, M, E, S, Mem, K, Sc, T, L>(
    tiles: &[Hierarchy<R, D, DOF, M, E, S, Mem, K, Sc>],
    level: usize,
    refined: &[usize],
    plan: &PlanExchange<'_, D>,
    fine_ids: &[TileId],
    devices: &[i32],
    troubled: u64,
    point: ExchangePoint,
    step: u64,
    attempt: u16,
    transport: &T,
    fabric: &mut Fabric<L>,
    deadline: Duration,
    timing: &mut WorkerTiming,
    exchanges: &mut u64,
) -> Result<Vec<bool>, WorkerError>
where
    Sc: symbi_sim::worker::WorkerScalar,
    R: Regime<Sc, D> + Copy,
    M: Metric<Sc, D> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, D>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<D, DOF, Mem, Sc>,
    T: HaloTransport<Sc> + HaloTransport,
    L: Link,
{
    let clock = Instant::now();
    let any = fabric
        .collective(OpKind::Any, u64::from(troubled > 0), deadline)
        .map_err(|e| fail(fabric, e.into()))?;
    timing.collectives += clock.elapsed();
    if any == 0 {
        return Ok(vec![false; refined.len()]);
    }
    *exchanges += 1;
    exchange_level_flags(
        tiles, level, refined, plan, fine_ids, devices, point, step, attempt, transport, fabric,
        deadline, timing,
    )
}

/// one stage of one refined level on a worker: the tiles `mine` it holds at the level fold through
/// the hierarchy's own stage halves on the level's devices, a test fault may write a global cell
/// troubled, the flags cross the level's cuts at the stage's troubled exchange point, and every
/// agreement is one vote of this worker over the fabric. a worker holding no tile at the level
/// votes with neutral inputs
pub(super) struct LaunchedLevelStage<
    'a,
    'p,
    R,
    const D: usize,
    const DOF: usize,
    M,
    E,
    S,
    Mem,
    K,
    Sc,
    T,
    L,
> where
    Sc: symbi_sim::worker::WorkerScalar,
    R: Regime<Sc, D> + Copy,
    M: Metric<Sc, D> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, D>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<D, DOF, Mem, Sc>,
    T: HaloTransport<Sc> + HaloTransport,
    L: Link,
{
    pub(super) tiles: &'a mut [Hierarchy<R, D, DOF, M, E, S, Mem, K, Sc>],
    pub(super) mine: &'a [usize],
    pub(super) ids: &'a [TileId],
    pub(super) devices: &'a [i32],
    pub(super) plan: &'a PlanExchange<'p, D>,
    pub(super) level: usize,
    pub(super) ii: usize,
    pub(super) dt: f64,
    pub(super) alpha: f64,
    pub(super) point: ExchangePoint,
    pub(super) step: u64,
    pub(super) attempt: u16,
    pub(super) transport: &'a T,
    pub(super) fabric: &'a mut Fabric<L>,
    pub(super) deadline: Duration,
    pub(super) timing: &'a mut WorkerTiming,
    /// the global cell a test fault writes troubled at this stage
    pub(super) injected: Option<[isize; D]>,
    /// a test fault rejects this stage
    pub(super) forced: bool,
    /// each held tile's tracer interface ledger length as its stage opened
    pub(super) receipt_starts: Vec<usize>,
}

impl<R, const D: usize, const DOF: usize, M, E, S, Mem, K, Sc, T, L>
    symbi_sim::collective_stage::StageCollective
    for LaunchedLevelStage<'_, '_, R, D, DOF, M, E, S, Mem, K, Sc, T, L>
where
    Sc: symbi_sim::worker::WorkerScalar,
    R: Regime<Sc, D> + Copy,
    M: Metric<Sc, D> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, D>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<D, DOF, Mem, Sc>,
    T: HaloTransport<Sc> + HaloTransport,
    L: Link,
{
    type Error = WorkerError;

    fn tiles(&self) -> usize {
        self.mine.len()
    }

    fn mark(&mut self, r: usize) -> Result<u64, WorkerError> {
        let (tile, level, ii, dt, alpha) = (
            &mut self.tiles[self.mine[r]],
            self.level,
            self.ii,
            self.dt,
            self.alpha,
        );
        let mark = with_device(self.devices[self.ids[r].0 as usize], || {
            tile.level_stage_through_mark(level, ii, dt, alpha)
        });
        self.receipt_starts[r] = mark.receipt_start;
        Ok(mark.troubled)
    }

    fn injected_trouble(&mut self, r: usize) -> u64 {
        let Some(local) = self
            .injected
            .and_then(|cell| self.plan.local_cell(self.ids[r], cell))
        else {
            return 0;
        };
        drain_devices::<Mem>(self.devices);
        *self.tiles[self.mine[r]].levels[self.level]
            .state
            .workspace
            .fofc_flag
            .view_mut()
            .at_mut(local) = Sc::ONE;
        1
    }

    fn any(&mut self, local: bool) -> Result<bool, WorkerError> {
        let clock = Instant::now();
        let any = self
            .fabric
            .collective(OpKind::Any, u64::from(local), self.deadline)
            .map_err(|e| fail(self.fabric, e.into()))?;
        self.timing.collectives += clock.elapsed();
        Ok(any != 0)
    }

    fn agree_correction(&mut self, local: CorrectionVote) -> Result<CorrectionVote, WorkerError> {
        let clock = Instant::now();
        let agreed = symbi_sim::worker::agree_correction(self.fabric, local, None, self.deadline);
        self.timing.collectives += clock.elapsed();
        agreed.map_err(|e| fail(self.fabric, e))
    }

    fn exchange_trouble(&mut self) -> Result<Vec<bool>, WorkerError> {
        exchange_level_flags(
            self.tiles,
            self.level,
            self.mine,
            self.plan,
            self.ids,
            self.devices,
            self.point,
            self.step,
            self.attempt,
            self.transport,
            self.fabric,
            self.deadline,
            self.timing,
        )
    }

    fn correct(&mut self, r: usize, cut_trouble: bool) -> Result<bool, WorkerError> {
        let (tile, level, ii, dt, alpha, start) = (
            &mut self.tiles[self.mine[r]],
            self.level,
            self.ii,
            self.dt,
            self.alpha,
            self.receipt_starts[r],
        );
        Ok(with_device(self.devices[self.ids[r].0 as usize], || {
            tile.level_stage_from_correction(level, ii, dt, alpha, cut_trouble, start)
        }))
    }

    fn freeze_streak(&self, r: usize) -> u32 {
        self.tiles[self.mine[r]].levels[self.level]
            .kernels
            .freeze_streak()
    }

    fn set_freeze_streak(&mut self, r: usize, streak: u32) {
        self.tiles[self.mine[r]].levels[self.level]
            .kernels
            .set_freeze_streak(streak);
    }

    fn forced_rejection(&mut self) -> bool {
        self.forced
    }
}

/// a register unit crossing a cut is admitted on a uniform cartesian root alone: the
/// constant-area register kernels are the gated arithmetic; the metric-weighted register
/// path of a curvilinear chart awaits its own arithmetic and process gates
pub fn refuse_transported_registers<R, const D: usize, const DOF: usize, M, E, S, Mem, K, Sc>(
    tiles: &[Hierarchy<R, D, DOF, M, E, S, Mem, K, Sc>],
) -> Result<(), WorkerError>
where
    Sc: symbi_sim::worker::WorkerScalar,
    R: Regime<Sc, D> + Copy,
    M: Metric<Sc, D> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, D>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<D, DOF, Mem, Sc>,
{
    if tiles.iter().any(|h| h.transports_registers())
        && !tiles.iter().all(|h| h.root_is_uniform_cartesian())
    {
        return Err(WorkerError::Refused(
            "a flux-register contribution across a cut on a curvilinear chart is outside the launched \
             refinement until its metric-weighted arithmetic is gated"
                .into(),
        ));
    }
    Ok(())
}
