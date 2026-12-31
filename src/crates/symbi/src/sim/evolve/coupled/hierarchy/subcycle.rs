// =============================================================================
// subcycle.rs
//
// dyadic RK3 intervals on a nested Cartesian hierarchy. all levels at
// the same entry share the Euler transfers. a parent waits for both
// child histories before evaluating its integrated corrector.
//
// usage:
//   CoupledHierarchy::subcycled(&mut hierarchy)?.advance_to(stop)?;
// =============================================================================
use super::super::{
    exchange::{Solves, Team},
    forecast::{Patch, Window},
    history::{self, Child, History, Rim},
};
use super::{
    Composite, Interface, KernelSet, StageArgs, StageOutcome, StageStorage, StepPlan, Timestepping,
    Tree, Workspace, advance_state_clock, fold_stage_before_update, refusal,
};
use symbi_sim::distributed_checkpoint::BlockScalar;
use symbi_sim::driver::advances_clock;
use symbi_sim::step_transaction::{IntervalDecision, IntervalPass};
use symbi_xpu::{ExecutionSpace, MemorySpace};

fn stage(ii: usize, dt: f64) -> StageArgs {
    StepPlan::new(Timestepping::Rk3.stages(), StageStorage::ReuseStepEntry)
        .stage(ii, dt)
        .args
}

#[derive(Debug)]
enum Failure {
    Unavailable,
    Rejected,
    Transport(symbi_xpu::XpuError),
    Clock,
    Cfl { level: usize, limit: f64, dt: f64 },
}

impl From<symbi_xpu::XpuError> for Failure {
    fn from(e: symbi_xpu::XpuError) -> Self {
        Self::Transport(e)
    }
}

// every participant joins the verdict before entering another exchange.
// a root-only worker contributes success to each absent level.
fn agreed(team: &mut Team, local: Result<(), Failure>) -> Result<(), Failure> {
    if team.all(local.is_ok())? {
        Ok(())
    } else {
        local.and(Err(Failure::Rejected))
    }
}

// the root agreement already covers every first local step. after
// a child has advanced, the wave speeds belong to a new state.
fn check_entry<Sc: BlockScalar, Mem: MemorySpace>(
    h: &Tree<Sc, impl ExecutionSpace, Mem>,
    ll: usize,
    dt: f64,
    refresh: bool,
) -> Result<(), Failure> {
    let level = &h.levels[ll];
    let s = &level.state;
    if !advances_clock(s.time, dt) || s.iteration == u64::MAX {
        return Err(Failure::Clock);
    }
    if refresh {
        let limit = level.kernels.cfl(s);
        if limit.is_nan() || dt > limit {
            return Err(Failure::Cfl {
                level: ll,
                limit,
                dt,
            });
        }
    }
    Ok(())
}

impl<Sc: BlockScalar, Mem: MemorySpace> Composite<Sc, Mem> {
    pub(super) fn subcycle(
        &mut self,
        h: &mut [Tree<Sc, impl ExecutionSpace, Mem>],
        dt: f64,
        fallback: bool,
    ) -> symbi_xpu::Result<()> {
        self.advance_interval(h, dt, fallback, &mut Team::Local)
    }

    pub(super) fn advance_interval<S: ExecutionSpace>(
        &mut self,
        h: &mut [Tree<Sc, S, Mem>],
        dt: f64,
        fallback: bool,
        team: &mut Team,
    ) -> symbi_xpu::Result<()> {
        let mut selected = IntervalPass::Primary;
        let mut failure = None;
        let distributed = team.distributed();
        let run = |h: &mut [Tree<Sc, S, Mem>], dt, pass| {
            for w in &mut self.work {
                w.begin_attempt();
            }
            selected = pass;
            let result = match pass {
                IntervalPass::Primary => self.dyadic_interval(h, dt, team),
                IntervalPass::Alternate => self.native_interval(h, dt, team),
            };
            if let Err(Failure::Transport(e)) = result {
                return Err(e);
            }
            failure = result.err();
            Ok(match failure {
                None => IntervalDecision::Complete,
                Some(Failure::Unavailable) if fallback => IntervalDecision::Unavailable,
                Some(_) => IntervalDecision::Reject,
            })
        };
        let outcome = if distributed {
            Tree::<Sc, S, Mem>::try_worker_interval(h, dt, run)
        } else {
            Tree::<Sc, S, Mem>::try_resident_interval(h, dt, run)
        };
        let report = outcome?;
        self.work[0].counts.retries += u64::from(report.rejected);
        match report.into_result() {
            Ok(_) => {
                if selected == IntervalPass::Alternate {
                    for w in &mut self.work {
                        w.predicted = false;
                        w.commit();
                    }
                } else {
                    for w in &mut self.work {
                        w.publish_interval();
                    }
                    self.work[0].counts.predicted += 1;
                }
                Ok(())
            }
            Err(halt) => {
                let plan = if selected == IntervalPass::Alternate {
                    "synchronized fallback"
                } else {
                    "subcycling"
                };
                let cause = match failure {
                    Some(Failure::Cfl { level, limit, dt }) => {
                        format!("level {level} CFL limit {limit:e} incompatible with dt {dt:e}")
                    }
                    Some(Failure::Clock) => "requires advancing level clocks".into(),
                    Some(Failure::Unavailable) => {
                        "requires admissible two-sided histories on every level".into()
                    }
                    Some(Failure::Rejected) => "requires admissible stages on every level".into(),
                    Some(Failure::Transport(e)) => return Err(e),
                    None => "root transaction halted".into(),
                };
                Err(refusal(&format!("{plan}: {cause}. {}", halt.detail())))
            }
        }
    }

    fn dyadic_interval(
        &mut self,
        h: &mut [Tree<Sc, impl ExecutionSpace, Mem>],
        dt: f64,
        team: &mut Team,
    ) -> Result<(), Failure> {
        let patch = Patch {
            base: 0,
            dt,
            parent: None,
            buffers: &self.buffers,
        };
        let start = h[0].levels[0].state.time;
        let stop = start + dt;
        patch.begin(h, &mut self.work, &self.boundaries, team)?;
        patch.finish(h, &mut self.work, &self.boundaries, start, stop, team)?;
        self.refresh_team(h, team)?;
        Ok(())
    }

    // the candidate is in root units. each common step must respect
    // the local CFL at its own entry. anchor times to the root entry
    // so that the last step lands on the original interval endpoint.
    fn native_interval(
        &mut self,
        h: &mut [Tree<Sc, impl ExecutionSpace, Mem>],
        dt: f64,
        team: &mut Team,
    ) -> Result<(), Failure> {
        let start = h[0].levels[0].state.time;
        let count = 1_u64 << (self.work.len() - 1);
        let step = dt / count as f64;
        for ii in 1..=count {
            let end = start + ii as f64 * step;
            if end <= h[0].levels[0].state.time {
                return Err(Failure::Clock);
            }
            let entry = h.iter().try_for_each(|tile| {
                (0..tile.levels.len()).try_for_each(|ll| check_entry(tile, ll, step, ii > 1))
            });
            agreed(team, entry)?;
            for tile in &mut *h {
                for ll in 0..tile.levels.len() {
                    tile.level_step_begin(ll, step);
                }
            }
            for w in &mut self.work {
                w.corrected = false;
            }
            let patch = Patch {
                base: 0,
                dt: step,
                parent: None,
                buffers: &self.buffers,
            };
            for ss in 0..3 {
                patch.shared_stage(h, &mut self.work, &self.boundaries, Some(ss), team)?;
                for ll in (0..self.boundaries.len()).rev() {
                    self.buffers[ll].restrict(h, team)?;
                }
            }
            for level in h.iter_mut().flat_map(|tile| &mut tile.levels) {
                advance_state_clock(&mut level.state, step);
                level.state.time = end;
            }
        }
        self.refresh_team(h, team)?;
        Ok(())
    }
}

impl<Sc: BlockScalar, Mem: MemorySpace> super::Buffer<Sc, Mem> {
    fn restrict(
        &self,
        tiles: &[Tree<Sc, impl ExecutionSpace, Mem>],
        team: &mut Team,
    ) -> Result<(), Failure> {
        let ll = self.layout.level;
        for h in tiles {
            if h.levels.len() > ll + 1 {
                h.sync_fine_to_coarse(ll);
            }
        }
        self.layout.restrict_faces(tiles, self, false, team)?;
        agreed(team, self.check(tiles))
    }

    fn check(&self, tiles: &[Tree<Sc, impl ExecutionSpace, Mem>]) -> Result<(), Failure> {
        for &ii in &self.layout.active {
            let l = &tiles[ii].levels[self.layout.level];
            if l.kernels.recovery_status(&l.state) != 0 {
                return Err(Failure::Rejected);
            }
        }
        Ok(())
    }
}

impl<Sc: BlockScalar, Mem: MemorySpace> Patch<'_, Sc, Mem> {
    fn begin(
        self,
        h: &mut [Tree<Sc, impl ExecutionSpace, Mem>],
        work: &mut [Workspace<Mem, Sc>],
        seams: &[Interface],
        team: &mut Team,
    ) -> Result<(), Failure> {
        let mut dt = self.dt;
        let entry = self
            .buffers
            .iter()
            .enumerate()
            .skip(self.base)
            .try_for_each(|(ll, buf)| {
                let status = buf
                    .layout
                    .active
                    .iter()
                    .try_for_each(|&ii| check_entry(&h[ii], ll, dt, self.base > 0));
                dt *= 0.5;
                status
            });
        agreed(team, entry)?;
        self.shared_stage(h, work, seams, None, team)
    }

    // at a shared left endpoint the levels own dyadic timesteps.
    // a replay instead takes every native stage at the same cadence.
    fn shared_stage(
        self,
        h: &mut [Tree<Sc, impl ExecutionSpace, Mem>],
        work: &mut [Workspace<Mem, Sc>],
        seams: &[Interface],
        common: Option<usize>,
        team: &mut Team,
    ) -> Result<(), Failure> {
        self.fill(0., team)?;
        let mut due = Vec::new();
        let mut dt = self.dt;
        for ll in self.base..self.buffers.len() {
            let buf = &self.buffers[ll];
            if ll > self.base {
                let parent = &self.buffers[ll - 1];
                parent.prolong(buf);
            }
            buf.exchange(h, team, seams.get(ll).map_or(&[][..], |s| &s.footprint))?;
            let args = stage(common.unwrap_or(0), dt);
            let mut updates = Vec::with_capacity(buf.layout.active.len());
            for &ii in &buf.layout.active {
                if common.is_none() {
                    h[ii].level_step_begin(ll, dt);
                }
                let l = &h[ii].levels[ll];
                updates.push(fold_stage_before_update(
                    &l.state,
                    &l.kernels,
                    args,
                    None,
                    &mut |_| {},
                ));
            }
            due.push((args, updates));
            if common.is_none() {
                dt *= 0.5;
            }
        }
        for ll in (self.base..seams.len()).rev() {
            let parent = &self.buffers[ll];
            let fine = &self.buffers[ll + 1].layout;
            seams[ll].share(h, parent, fine, team)?;
        }
        let mut clean = true;
        for ((buf, w), (args, updates)) in self.buffers[self.base..].iter().zip(work).zip(due) {
            let map = &buf.layout;
            if common.is_none() {
                w.collect(args, map, h, team)?;
            }
            for (&ii, update) in map.active.iter().zip(updates) {
                let l = &h[ii].levels[map.level];
                let outcome = w.finish(&l.state, &l.kernels, args, update, None)?;
                clean &= !w.corrected
                    && outcome == StageOutcome::Accepted
                    && l.kernels.recovery_status(&l.state) == 0;
            }
        }
        team.all(clean)?.then_some(()).ok_or(Failure::Rejected)
    }

    fn history(
        self,
        h: &mut [Tree<Sc, impl ExecutionSpace, Mem>],
        work: &mut [Workspace<Mem, Sc>],
        seams: &[Interface],
        start: f64,
        stop: f64,
        team: &mut Team,
    ) -> Result<(History, Option<[Rim; 2]>), Failure> {
        let ll = self.base;
        let buf = &self.buffers[ll];
        let map = &buf.layout;
        let ghosts = self
            .parent
            .map(|window| window.ghosts(&work[0]))
            .unwrap_or_default();
        let prediction = self.predict(work, 1, &ghosts, team)?;
        if !team.all(prediction.is_some())? {
            return Err(Failure::Unavailable);
        }
        let prediction = prediction.unwrap();
        let (w, finer) = work.split_first_mut().expect("active patch owns a level");
        let path = [&w.nodes[0], &prediction.mid[0], &prediction.end[0]];
        let spans = if finer.is_empty() {
            None
        } else {
            let half = 0.5 * self.dt;
            let child = |half_index| Patch {
                base: ll + 1,
                dt: half,
                buffers: self.buffers,
                parent: Some(Window {
                    mesh: w.mesh,
                    path,
                    footprint: &seams[ll].footprint,
                    half: half_index,
                }),
            };
            let mid = start + half;
            if mid >= stop {
                return Err(Failure::Clock);
            }
            let first = Rim::take(
                child(0).finish(h, finer, seams, start, mid, team)?,
                &seams[ll],
                &self.buffers[ll + 1].layout,
            );
            child(1).begin(h, finer, seams, team)?;
            let second = Rim::take(
                child(1).finish(h, finer, seams, mid, stop, team)?,
                &seams[ll],
                &self.buffers[ll + 1].layout,
            );
            Some([first, second])
        };
        let prev = prediction.first[0].view(prediction.first.get(1));
        let child = spans.as_ref().map(|r| Child::Halves(r.each_ref()));
        let scale = self.dt / map.dx;
        let history = history::build_history(
            path,
            w.mesh,
            &ghosts,
            Some(prev),
            child,
            scale,
            Solves::on(map, team, &w.packets),
        )?;
        if !team.all(history.is_some())? {
            return Err(Failure::Unavailable);
        }
        Ok((history.unwrap(), spans))
    }

    fn finish(
        self,
        h: &mut [Tree<Sc, impl ExecutionSpace, Mem>],
        work: &mut [Workspace<Mem, Sc>],
        seams: &[Interface],
        start: f64,
        stop: f64,
        team: &mut Team,
    ) -> Result<History, Failure> {
        let ll = self.base;
        let buf = &self.buffers[ll];
        let map = &buf.layout;
        // a subcycle projects the Euler nodes from the shared entry fluxes.
        // a flat step samples the recovered Euler state in the next flux fold.
        let flat = ll == 0 && work.len() == 1;
        let mut transfers = if flat {
            None
        } else {
            Some(self.history(h, work, seams, start, stop, team)?)
        };
        for (ss, time) in [(1, 1.), (2, 0.5)] {
            self.fill(time, team)?;
            buf.exchange(h, team, &[])?;
            let args = stage(ss, self.dt);
            let due: Vec<_> = map
                .active
                .iter()
                .map(|&ii| {
                    let l = &h[ii].levels[ll];
                    fold_stage_before_update(&l.state, &l.kernels, args, None, &mut |_| {})
                })
                .collect();
            if ss == 1 {
                work[0].collect(args, map, h, team)?;
                if flat {
                    transfers = Some(self.history(h, work, seams, start, stop, team)?);
                }
            } else {
                let w = &mut work[0];
                let (history, spans) = transfers.as_ref().expect("sampled Euler state");
                let child = spans.as_ref().map(|r| Child::Halves(r.each_ref()));
                let w_resolved = w.resolve(map, h, team, history.with_child(child))?;
                team.all(w_resolved)?
                    .then_some(())
                    .ok_or(Failure::Unavailable)?;
                let published = map
                    .active
                    .iter()
                    .try_for_each(|&ii| buf.publish(w, &h[ii].levels[ll].state, map.offset(ii)));
                team.ready(published)?;
            }
            let w = &mut work[0];
            let finished = map
                .active
                .iter()
                .zip(due)
                .try_fold(true, |clean, (&ii, update)| {
                    let l = &h[ii].levels[ll];
                    let outcome = w.finish(
                        &l.state,
                        &l.kernels,
                        args,
                        update,
                        (ss == 2).then(|| (buf, map.offset(ii))),
                    )?;
                    Ok(clean
                        && outcome == StageOutcome::Accepted
                        && !w.corrected
                        && l.kernels.recovery_status(&l.state) == 0)
                });
            let clean = team.ready(finished)?;
            if !team.all(clean)? {
                return Err(Failure::Rejected);
            }
        }
        let (history, spans) = transfers.expect("completed interval");
        if spans.is_some() {
            buf.restrict(h, team)?;
        }
        for &ii in &map.active {
            let s = &mut h[ii].levels[ll].state;
            advance_state_clock(s, self.dt);
            s.time = stop;
        }
        work[0].finish_substep();
        Ok(history)
    }
}
