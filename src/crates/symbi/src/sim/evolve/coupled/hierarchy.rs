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
mod subcycle;

use super::{
    BoundaryType, CtMethod, EOS, KernelSet, PredictionCounts, Solver, StageArgs, StageOutcome,
    THETA, Timestepping, Tree, Workspace, fold_stage_before_update,
    forecast::{Buffer, forecast},
    interface::Interface,
    mesh::Mesh,
    refusal,
};
use symbi_sim::driver::{StageStorage, StepPlan, advance_state_clock, local_timestep};

/// coupled prediction on one nested patch per level. a mark anywhere
/// rejects the interval so that a local repair stays private to that attempt.
/// the plan retains the compensation between calls to advance_to.
/// the grids use Cartesian f64 CPU RMHD with the same gas, solver and
/// CT requirements as CoupledRk3. each child uses ratio-two PPM transfer
/// and leaves three parent cells of clearance in every direction.
pub struct CoupledHierarchy<'a> {
    tree: &'a mut Tree,
    stages: Composite,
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
    fn iterations(self, h: &Tree, ll: usize) -> Option<u64> {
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

struct Composite {
    work: Vec<Workspace>,
    buffers: Vec<Buffer>,
    boundaries: Vec<Interface>,
    predicted: bool,
}

fn validate(tree: &Tree, schedule: Schedule) -> symbi_xpu::Result<()> {
    if tree.levels.len() < 2 || tree.crash.is_some() {
        return Err(refusal("requires a live hierarchy with a refined level"));
    }
    if !matches!(
        tree.prolong_order,
        symbi_refinement::refinement::ProlongOrder::Ppm
    ) {
        return Err(refusal("requires PPM interpolation on refined boundaries"));
    }
    let root = &tree.levels[0].state;
    for (ll, level) in tree.levels.iter().enumerate() {
        let s = &level.state;
        let k = &level.kernels;
        let dx = s.geom.dx;
        let boundary = if ll == 0 {
            BoundaryType::Periodic
        } else {
            BoundaryType::CoarseFine
        };
        if !s.time.is_finite()
            || s.time != root.time
            || schedule.iterations(tree, ll) != Some(s.iteration)
            || s.timestepping != Timestepping::Rk3
            || s.geom.coords != symbi_geometry::Geometry::Cartesian
            || s.geom.maps.is_some()
            || s.geom.whole_span.is_some()
            || dx[0] != dx[1]
            || !dx[0].is_finite()
            || dx[0] <= 0.
            || s.boundaries.0.iter().flatten().any(|b| *b != boundary)
            || level.prim_stencil.is_some()
            || level.face_stencil.is_some()
        {
            return Err(refusal(
                "requires synchronized RK3 levels with square Cartesian cells, a periodic root and interior refined boxes",
            ));
        }
        if s.physics.eos.gamma != EOS.gamma
            || k.eos_param.value() != EOS.gamma
            || k.solver != Solver::Hlle
            || k.ct_method != CtMethod::Contact
            || k.theta != THETA
        {
            return Err(refusal(
                "requires ideal gamma 4/3, PLM theta 1.5, HLLE and contact CT on every level",
            ));
        }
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
                if patch.lo - domain.lo < 3
                    || domain.hi - patch.hi < 3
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

impl<'a> CoupledHierarchy<'a> {
    /// advance every level at the smallest CFL timestep.
    pub fn new(tree: &'a mut Tree) -> symbi_xpu::Result<Self> {
        Self::build(tree, Schedule::Synchronized)
    }

    /// take two child steps for each parent step. the last stage applies
    /// the shared space-time flux and curl. every local step requires
    /// two-sided fans and admissible provisional states. the root CFL
    /// uses each level's local limit in root units. the trial on each
    /// subtree samples descendant slopes over its parent's full interval.
    /// any failed history or correction retries the entire root interval.
    /// a resumed level's iteration must equal twice its parent's.
    pub fn subcycled(tree: &'a mut Tree) -> symbi_xpu::Result<Self> {
        Self::build(tree, Schedule::Subcycled)
    }

    /// use dyadic prediction where available. a missing history on any
    /// level restores the entry and runs the whole tree at the finest
    /// cadence with native RK3 transfers. each new interval tries prediction
    /// again. a stage failure still rejects the entire interval.
    pub fn subcycled_with_fallback(tree: &'a mut Tree) -> symbi_xpu::Result<Self> {
        Self::build(tree, Schedule::SubcycledWithFallback)
    }

    fn build(tree: &'a mut Tree, schedule: Schedule) -> symbi_xpu::Result<Self> {
        validate(tree, schedule)?;
        let work = tree
            .levels
            .iter()
            .enumerate()
            .map(|(ll, l)| Workspace::new(Mesh::new(&l.state, ll > 0)))
            .collect();
        let buffers = tree
            .levels
            .iter()
            .map(|l| Buffer::new(&l.state))
            .collect::<symbi_xpu::Result<_>>()?;
        let boundaries = tree
            .levels
            .iter()
            .filter_map(|l| l.coverage.as_ref().map(Interface::new))
            .collect();
        tree.prime();
        Ok(Self {
            tree,
            schedule,
            stages: Composite {
                work,
                buffers,
                boundaries,
                predicted: false,
            },
        })
    }
    /// counts of complete root intervals and rejected attempts. an ordinary
    /// interval counts once here. each level counts its actual RK3 steps.
    pub fn counts(&self) -> PredictionCounts {
        self.stages.work[0].counts
    }
    pub fn state(&self) -> &Tree {
        self.tree
    }

    pub fn advance_to(&mut self, stop: f64) -> symbi_xpu::Result<()> {
        if !stop.is_finite() || stop < self.tree.levels[0].state.time {
            return Err(refusal(
                "requires a finite target at or after the current time",
            ));
        }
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
                    self.tree,
                    dt,
                    self.schedule == Schedule::SubcycledWithFallback,
                )?;
                continue;
            }
            let report = self
                .tree
                .try_synchronized_interval(dt, |h, dt| stages.attempt(h, dt, true));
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
        Ok(())
    }
}

impl Composite {
    fn attempt(&mut self, h: &mut Tree, dt: f64, predict: bool) -> bool {
        for (ll, w) in self.work.iter_mut().enumerate() {
            w.corrected = false;
            h.level_step_begin(ll, dt);
        }
        let plan = StepPlan::new(Timestepping::Rk3.stages(), StageStorage::ReuseStepEntry);
        for stage in plan.stages(dt) {
            if !self.run(h, stage.args, predict) {
                return false;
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
                return false;
            }
        }
        true
    }

    fn run(&mut self, h: &Tree, args: StageArgs, predict: bool) -> bool {
        let due: Vec<_> = h
            .levels
            .iter()
            .map(|l| fold_stage_before_update(&l.state, &l.kernels, args, None, &mut |_| {}))
            .collect();
        self.predicted = predict
            && args.stage == 2
            && forecast(h, &mut self.work, &self.buffers, args.dt).is_some();
        if !self.predicted {
            for (boundary, pair) in self.boundaries.iter().zip(h.levels.windows(2)).rev() {
                boundary.exchange(&pair[0].state, &pair[1].state);
            }
            if predict && args.stage < 2 {
                for (w, l) in self.work.iter_mut().zip(&h.levels) {
                    w.transfer(&l.state, args);
                }
            }
        }
        let mut clean = true;
        for ((level, w), update) in h.levels.iter().zip(&mut self.work).zip(due) {
            let outcome = w.finish(&level.state, &level.kernels, args, update, self.predicted);
            clean &= !w.corrected && outcome == StageOutcome::Accepted;
        }
        clean
    }
}
