// =============================================================================
// hierarchy.rs
//
// a common RK3 interval over properly nested Cartesian RMHD levels. each
// level owns its history. the finest coincident transfer drives both updates.
//
// usage:
//   let mut plan = CoupledHierarchy::new(&mut hierarchy)?;
//   plan.advance_to(stop)?;
// =============================================================================
pub(super) mod output;
mod worker;
use symbi_xpu::{CpuSpace, ExecutionSpace, HostMemory, MemorySpace};
pub use worker::{CoupledLaunch, CoupledWorker};
mod partition;
mod subcycle;
pub use partition::CoupledTiles;

use super::{
    BoundaryType, CtMethod, EOS, KernelSet, PredictionCounts, Solver, StageArgs, StageOutcome,
    THETA, Timestepping, Tree, Workspace, buffer::Buffer, fold_stage_before_update,
    forecast::forecast, interface::Interface, refusal, tiles::Layout,
};
use symbi_sim::distributed_checkpoint::BlockScalar;
use symbi_sim::driver::{StageStorage, StepPlan, advance_state_clock, local_timestep};

/// coupled prediction on one nested patch per level. a mark anywhere
/// rejects the interval so that a local repair stays private to that attempt.
/// the plan retains the compensation between calls to advance_to.
/// the grids use Cartesian f32 or f64 RMHD with the same gas, solver and
/// CT requirements as CoupledRk3. each child uses ratio-two PPM transfer
/// and leaves three parent cells of clearance in every direction.
pub struct CoupledHierarchy<
    'a,
    Sc: BlockScalar = f64,
    S: ExecutionSpace = CpuSpace,
    Mem: MemorySpace = HostMemory,
> {
    tree: &'a mut Tree<Sc, S, Mem>,
    stages: Composite<Sc, Mem>,
    schedule: Schedule,
}

#[derive(Clone, Copy, PartialEq)]
enum Schedule {
    Synchronized,
    Subcycled,
    SubcycledWithFallback,
}

impl Schedule {
    // after d dyadic intervals and m common steps, level ll has
    // m + 2^ll d updates. the first two counts determine d and m.
    fn iterations<Sc: BlockScalar, Mem: MemorySpace>(
        self,
        h: &Tree<Sc, impl ExecutionSpace, Mem>,
        ll: usize,
    ) -> Option<u64> {
        let root = h.levels[0].state.iteration;
        let dyadic = match self {
            Self::Synchronized => return Some(root),
            Self::Subcycled => root,
            Self::SubcycledWithFallback => h.levels[1].state.iteration.checked_sub(root)?,
        };
        let common = root.checked_sub(dyadic)?;
        let ratio = 1_u64.checked_shl(ll as u32)?;
        common.checked_add(dyadic.checked_mul(ratio)?)
    }
}

struct Composite<Sc: BlockScalar, Mem: MemorySpace> {
    work: Vec<Workspace<Mem, Sc>>,
    buffers: Vec<Buffer<Sc, Mem>>,
    boundaries: Vec<Interface>,
    predicted: bool,
}

// every entry point checks the selected fan and material model before
// it can hand the state to a forecast with fixed reconstruction parameters.
fn validate_method<Sc: BlockScalar, Mem: MemorySpace>(
    tree: &Tree<Sc, impl ExecutionSpace, Mem>,
    ll: usize,
) -> symbi_xpu::Result<()> {
    let level = &tree.levels[ll];
    let s = &level.state;
    let k = &level.kernels;
    if s.physics.eos.gamma != Sc::from_f64(EOS.gamma)
        || !symbi_sim::state::CtGrid::poynting_gamma::<Sc>(k.eos_param.value())
        || k.solver != Solver::Hlle
        || k.ct_method != CtMethod::Contact
        || k.theta != THETA
    {
        return Err(refusal(
            "requires ideal gamma 4/3, PLM theta 1.5, HLLE and contact CT on every level",
        ));
    }
    super::placement(s)?;
    super::validate_gas(s)?;
    if k.runtime_source.is_some()
        || k.resistivity != 0.
        || k.viscosity != 0.
        || k.alpha != 0.
        || k.excision_radius != 0.
        || level.prim_eq.is_some()
        || k.dual_energy.is_some()
        || k.constraints.floor_temperature != 0.
        || k.constraints.floor_density != 0.
        || k.constraints.ceiling_magnetization != f64::INFINITY
        || !s.censuses.is_empty()
    {
        return Err(refusal(
            "requires ideal source-free levels with neutral constraints and empty census lists",
        ));
    }
    Ok(())
}

fn validate<Sc: BlockScalar, Mem: MemorySpace>(
    tree: &Tree<Sc, impl ExecutionSpace, Mem>,
    schedule: Schedule,
    cuts: [usize; 2],
) -> symbi_xpu::Result<()> {
    let tiled = cuts != [1; 2];
    if tree.levels.is_empty() || (!tiled && tree.levels.len() < 2) || tree.crash.is_some() {
        return Err(refusal("requires a live hierarchy with a refined level"));
    }
    if tree.levels.len() > 1
        && !matches!(
            tree.prolong_order,
            symbi_refinement::refinement::ProlongOrder::Ppm
        )
    {
        return Err(refusal("requires PPM interpolation on refined boundaries"));
    }
    let root = &tree.levels[0].state;
    for (ll, level) in tree.levels.iter().enumerate() {
        let s = &level.state;
        let k = &level.kernels;
        let dx = s.geom.dx;
        let boundary = |dd: usize| {
            if ll == 0 && cuts[dd] == 1 {
                BoundaryType::Periodic
            } else {
                BoundaryType::CoarseFine
            }
        };
        if !s.time.is_finite()
            || s.time != root.time
            || (!tiled && schedule.iterations(tree, ll) != Some(s.iteration))
            || s.timestepping != Timestepping::Rk3
            || s.geom.coords != symbi_geometry::Geometry::Cartesian
            || s.geom.maps.is_some()
            || (!tiled && s.geom.whole_span.is_some())
            || s.geom.ng < 2
            || dx[0] != dx[1]
            || !dx[0].is_finite()
            || dx[0] <= 0.
            || (0..2).any(|dd| s.boundaries.0[dd] != [boundary(dd); 2])
            || level.prim_stencil.is_some()
            || level.face_stencil.is_some()
        {
            return Err(refusal(
                "requires synchronized RK3 levels with square Cartesian cells, a periodic root and interior refined boxes",
            ));
        }
        validate_method(tree, ll)?;
        if !k.rollback_snapshot_is_complete(s) {
            return Err(refusal("requires full rollback storage on every level"));
        }
        k.validate_grid(s, true)?;
        if ll > 0 {
            let parent = &tree.levels[ll - 1];
            let cov = parent
                .coverage
                .as_ref()
                .ok_or_else(|| refusal("missing refinement coverage"))?;
            // two ghost rows use one parent cell plus the PPM radius of two.
            for dd in 0..2 {
                let domain = &parent.state.geom.interior.spaces[dd];
                let patch = &cov.spaces[dd];
                let fine = &s.geom.interior.spaces[dd];
                if (!tiled && (patch.lo - domain.lo < 3 || domain.hi - patch.hi < 3))
                    || fine.lo != 2 * patch.lo
                    || fine.hi != 2 * patch.hi
                    || dx[dd] * 2. != parent.state.geom.dx[dd]
                {
                    return Err(refusal(
                        "requires aligned ratio-two patches with three parent cells of clearance",
                    ));
                }
            }
        }
    }
    Ok(())
}

impl<'a, Sc: BlockScalar, S: ExecutionSpace, Mem: MemorySpace> CoupledHierarchy<'a, Sc, S, Mem> {
    /// advance every level at the smallest CFL timestep.
    pub fn new(tree: &'a mut Tree<Sc, S, Mem>) -> symbi_xpu::Result<Self> {
        Self::build(tree, Schedule::Synchronized)
    }

    /// take two child steps for each parent step. the last stage applies
    /// the shared space-time flux and curl. every local step requires
    /// two-sided fans and admissible provisional states. the root CFL
    /// uses each level's local limit in root units. the trial on each
    /// subtree samples descendant slopes over its parent's full interval.
    /// any failed history or correction retries the entire root interval.
    /// a resumed level's iteration must equal twice its parent's.
    pub fn subcycled(tree: &'a mut Tree<Sc, S, Mem>) -> symbi_xpu::Result<Self> {
        Self::build(tree, Schedule::Subcycled)
    }

    /// use dyadic prediction where available. a missing history on any
    /// level restores the entry and runs the whole tree at the finest
    /// cadence with native RK3 transfers. each new interval tries prediction
    /// again. a stage failure still rejects the entire interval.
    pub fn subcycled_with_fallback(tree: &'a mut Tree<Sc, S, Mem>) -> symbi_xpu::Result<Self> {
        Self::build(tree, Schedule::SubcycledWithFallback)
    }

    fn build(tree: &'a mut Tree<Sc, S, Mem>, schedule: Schedule) -> symbi_xpu::Result<Self> {
        validate(tree, schedule, [1; 2])?;
        let stages = Composite::bind(std::slice::from_ref(tree))?;
        tree.prime();
        symbi_exec::engine::device_sync::<Mem>();
        Ok(Self {
            tree,
            schedule,
            stages,
        })
    }
    /// counts of complete root intervals and rejected attempts. an ordinary
    /// interval counts once here. each level counts its actual RK3 steps.
    pub fn counts(&self) -> PredictionCounts {
        self.stages.work[0].counts
    }
    pub fn state(&self) -> &Tree<Sc, S, Mem> {
        self.tree
    }

    pub fn advance_to(&mut self, stop: f64) -> symbi_xpu::Result<()> {
        if !stop.is_finite() || stop < self.tree.levels[0].state.time {
            return Err(refusal(
                "requires a finite target at or after the current time",
            ));
        }
        super::placement(&self.tree.levels[0].state)?;
        let result = self.advance(stop, |_| false);
        symbi_exec::engine::device_sync::<Mem>();
        result
    }
    fn advance(
        &mut self,
        stop: f64,
        mut stop_after: impl FnMut(&Self) -> bool,
    ) -> symbi_xpu::Result<()> {
        while self.tree.levels[0].state.time < stop {
            let root = &self.tree.levels[0].state;
            let stages = &mut self.stages;
            let remaining = stop - root.time;
            let agreed = if self.schedule != Schedule::Synchronized {
                local_timestep(
                    self.tree
                        .level_cfl_candidates()
                        .into_iter()
                        .map(|(_, dt)| dt),
                    root.max_dt,
                    remaining,
                )
            } else {
                local_timestep(
                    self.tree.levels.iter().map(|l| l.kernels.cfl(&l.state)),
                    root.max_dt,
                    remaining,
                )
            };
            let dt = agreed
                .map_err(|bad| refusal(&format!("invalid level timestep {}", bad.value)))?
                .dt;
            if self.schedule != Schedule::Synchronized {
                stages.subcycle(
                    std::slice::from_mut(self.tree),
                    dt,
                    self.schedule == Schedule::SubcycledWithFallback,
                )?;
            } else {
                use symbi_sim::step_transaction::IntervalDecision;
                let report = Tree::try_resident_interval(
                    std::slice::from_mut(self.tree),
                    dt,
                    |tiles, dt, _| {
                        stages.attempt(&mut tiles[0], dt, true).map(|accepted| {
                            if accepted {
                                IntervalDecision::Complete
                            } else {
                                IntervalDecision::Reject
                            }
                        })
                    },
                )?;
                stages.work[0].counts.retries += u64::from(report.rejected);
                let accepted = report
                    .into_result()
                    .map_err(|halt| refusal(halt.detail()))?;
                for (level, w) in self.tree.levels.iter_mut().zip(&mut stages.work) {
                    w.predicted = stages.predicted;
                    w.commit();
                    advance_state_clock(&mut level.state, accepted);
                }
            }
            if stop_after(self) {
                break;
            }
        }
        Ok(())
    }
}

impl<Sc: BlockScalar, Mem: MemorySpace> Composite<Sc, Mem> {
    fn attempt(
        &mut self,
        h: &mut Tree<Sc, impl ExecutionSpace, Mem>,
        dt: f64,
        predict: bool,
    ) -> symbi_xpu::Result<bool> {
        for (ll, w) in self.work.iter_mut().enumerate() {
            w.corrected = false;
            h.level_step_begin(ll, dt);
        }
        let plan = StepPlan::new(Timestepping::Rk3.stages(), StageStorage::ReuseStepEntry);
        for stage in plan.stages(dt) {
            if !self.run(h, stage.args, predict)? {
                return Ok(false);
            }
            h.sync_all_fine_to_coarse();
            for ll in 1..h.levels.len() {
                h.prolong_cf(ll, 1.);
                h.fill_physical_ghosts(ll);
            }
            if h.levels
                .iter()
                .any(|l| l.kernels.recovery_status(&l.state) != 0)
            {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn run(
        &mut self,
        h: &Tree<Sc, impl ExecutionSpace, Mem>,
        args: StageArgs,
        predict: bool,
    ) -> symbi_xpu::Result<bool> {
        let due: Vec<_> = h
            .levels
            .iter()
            .map(|l| fold_stage_before_update(&l.state, &l.kernels, args, None, &mut |_| {}))
            .collect();
        symbi_exec::engine::device_sync::<Mem>();
        self.predicted =
            predict && args.stage == 2 && forecast(h, &mut self.work, &self.buffers, args.dt)?;
        if !self.predicted {
            for (boundary, pair) in self.boundaries.iter().zip(self.buffers.windows(2)).rev() {
                boundary.share(
                    std::slice::from_ref(h),
                    &pair[0],
                    &pair[1].layout,
                    &mut super::exchange::Team::Local,
                )?;
            }
            if predict && args.stage < 2 {
                for (w, l) in self.work.iter_mut().zip(&h.levels) {
                    w.transfer(&l.state, args);
                }
            }
        }
        let mut clean = true;
        for (ll, ((level, w), update)) in h.levels.iter().zip(&mut self.work).zip(due).enumerate() {
            let outcome = w.finish(
                &level.state,
                &level.kernels,
                args,
                update,
                self.predicted.then_some((&self.buffers[ll], [0; 2])),
            )?;
            clean &= !w.corrected && outcome == StageOutcome::Accepted;
        }
        Ok(clean)
    }
}
