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
    forecast::{Patch, Window},
    history::{self, Child, History, Rim},
};
use super::{
    Composite, Interface, KernelSet, StageArgs, StageOutcome, StageStorage, StepPlan, Timestepping,
    Tree, Workspace, advance_state_clock, fold_stage_before_update, refusal,
};
use symbi_sim::driver::advances_clock;
use symbi_sim::step_transaction::{IntervalDecision, IntervalPass};

fn stage(ii: usize, dt: f64) -> StageArgs {
    StepPlan::new(Timestepping::Rk3.stages(), StageStorage::ReuseStepEntry)
        .stage(ii, dt)
        .args
}

#[derive(Debug)]
enum Failure {
    Unavailable,
    Rejected,
    Clock,
    Cfl { level: usize, limit: f64, dt: f64 },
}

// the root agreement already covers every first local step. after
// a child has advanced, the wave speeds belong to a new state.
fn check_entry(h: &Tree, ll: usize, dt: f64, refresh: bool) -> Result<(), Failure> {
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

impl Composite {
    pub(super) fn subcycle(
        &mut self,
        h: &mut Tree,
        dt: f64,
        fallback: bool,
    ) -> symbi_xpu::Result<()> {
        for w in &mut self.work {
            w.save_carry();
        }
        let mut repeated = false;
        let mut selected = IntervalPass::Primary;
        let mut failure = None;
        let report = h.try_interval_with_replay(dt, |h, dt, pass| {
            if repeated {
                for w in &mut self.work {
                    w.restore_carry();
                }
            }
            repeated = true;
            selected = pass;
            let result = match pass {
                IntervalPass::Primary => self.dyadic_interval(h, dt),
                IntervalPass::Alternate => self.native_interval(h, dt),
            };
            failure = result.err();
            match failure {
                None => IntervalDecision::Complete,
                Some(Failure::Unavailable) if fallback => IntervalDecision::Unavailable,
                Some(_) => IntervalDecision::Reject,
            }
        });
        self.work[0].counts.retries += u64::from(report.rejected);
        match report.into_result() {
            Ok(_) => {
                if selected == IntervalPass::Alternate {
                    for w in &mut self.work {
                        w.predicted = false;
                        w.commit();
                    }
                } else {
                    self.work[0].counts.predicted += 1;
                }
                Ok(())
            }
            Err(halt) => {
                for w in &mut self.work {
                    w.restore_carry();
                }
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
                    None => "root transaction halted".into(),
                };
                Err(refusal(&format!("{plan}: {cause}. {}", halt.detail())))
            }
        }
    }

    fn dyadic_interval(&mut self, h: &mut Tree, dt: f64) -> Result<(), Failure> {
        let patch = Patch {
            base: 0,
            dt,
            parent: None,
            buffers: &self.buffers,
        };
        let stop = h.levels[0].state.time + dt;
        patch.begin(h, &mut self.work, &self.boundaries)?;
        patch.finish(h, &mut self.work, &self.boundaries, stop)?;
        for ll in 1..h.levels.len() {
            h.prolong_cf(ll, 1.);
            h.fill_physical_ghosts(ll);
        }
        Ok(())
    }

    // the candidate is in root units. each common step must respect
    // the local CFL at its own entry. anchor times to the root entry
    // so that the last step lands on the original interval endpoint.
    fn native_interval(&mut self, h: &mut Tree, dt: f64) -> Result<(), Failure> {
        let start = h.levels[0].state.time;
        let count = 1_u64 << (h.levels.len() - 1);
        let step = dt / count as f64;
        for ii in 1..=count {
            let time = h.levels[0].state.time;
            let end = start + ii as f64 * step;
            if end <= time {
                return Err(Failure::Clock);
            }
            for ll in 0..h.levels.len() {
                check_entry(h, ll, step, ii > 1)?;
            }
            if !self.attempt(h, step, false) {
                return Err(Failure::Rejected);
            }
            for level in &mut h.levels {
                advance_state_clock(&mut level.state, step);
                level.state.time = end;
            }
        }
        Ok(())
    }
}

impl Patch<'_> {
    // all descendants share this left endpoint. their stage weights
    // belong to their own intervals, even at a common flux evaluation.
    fn begin(
        self,
        h: &mut Tree,
        work: &mut [Workspace],
        seams: &[Interface],
    ) -> Result<(), Failure> {
        // check every clock before opening the first stage.
        let mut dt = self.dt;
        for ll in self.base..h.levels.len() {
            check_entry(h, ll, dt, self.base > 0)?;
            dt *= 0.5;
        }
        self.fill(h, 0., None).ok_or(Failure::Unavailable)?;
        let mut due = Vec::with_capacity(work.len());
        let mut dt = self.dt;
        for ll in self.base..h.levels.len() {
            if ll > self.base {
                h.prolong_cf(ll, 1.);
            }
            h.fill_physical_ghosts(ll);
            h.level_step_begin(ll, dt);
            let l = &h.levels[ll];
            let args = stage(0, dt);
            due.push((
                args,
                fold_stage_before_update(&l.state, &l.kernels, args, None, &mut |_| {}),
            ));
            dt *= 0.5;
        }
        for ll in (self.base..seams.len()).rev() {
            seams[ll].exchange(&h.levels[ll].state, &h.levels[ll + 1].state);
        }
        let mut clean = true;
        for ((l, w), (args, update)) in h.levels[self.base..].iter().zip(work).zip(due) {
            w.transfer(&l.state, args);
            let outcome = w.finish(&l.state, &l.kernels, args, update, false);
            clean &= !w.corrected
                && outcome == StageOutcome::Accepted
                && l.kernels.recovery_status(&l.state) == 0;
        }
        clean.then_some(()).ok_or(Failure::Rejected)
    }

    fn finish(
        self,
        h: &mut Tree,
        work: &mut [Workspace],
        seams: &[Interface],
        stop: f64,
    ) -> Result<History, Failure> {
        let ll = self.base;
        let ghosts = self
            .parent
            .map(|window| window.ghosts(work[0].mesh))
            .unwrap_or_default();
        let prediction = self
            .predict(h, work, 1, &ghosts)
            .ok_or(Failure::Unavailable)?;
        let (w, finer) = work.split_first_mut().expect("active patch owns a level");
        let path = [&w.nodes[0][..], &prediction.mid[0], &prediction.end[0]];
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
            let mid = h.levels[ll].state.time + half;
            if mid >= stop {
                return Err(Failure::Clock);
            }
            let first = Rim::take(child(0).finish(h, finer, seams, mid)?, &seams[ll]);
            child(1).begin(h, finer, seams)?;
            let second = Rim::take(child(1).finish(h, finer, seams, stop)?, &seams[ll]);
            Some([first, second])
        };
        let prev = prediction.first[0].view(prediction.first.get(1));
        let child = spans.as_ref().map(|r| Child::Halves(r.each_ref()));
        let scale = self.dt / h.levels[ll].state.geom.dx[0];
        let history = history::build_history(path, w.mesh, &ghosts, Some(prev), child, scale)
            .ok_or(Failure::Unavailable)?;
        let l = &h.levels[ll];
        let s = &l.state;
        for (ii, time) in [(1, 1.), (2, 0.5)] {
            self.fill(h, time, None).ok_or(Failure::Unavailable)?;
            h.fill_physical_ghosts(ll);
            let args = stage(ii, self.dt);
            let due = fold_stage_before_update(s, &l.kernels, args, None, &mut |_| {});
            if ii == 1 {
                w.transfer(s, args);
            } else {
                w.prepare(s, history.with_child(child))
                    .then_some(())
                    .ok_or(Failure::Unavailable)?;
                w.install(s);
            }
            if w.finish(s, &l.kernels, args, due, ii == 2) != StageOutcome::Accepted
                || w.corrected
                || l.kernels.recovery_status(s) != 0
            {
                return Err(Failure::Rejected);
            }
        }
        if child.is_some() {
            h.sync_fine_to_coarse(ll);
            if l.kernels.recovery_status(s) != 0 {
                return Err(Failure::Rejected);
            }
        }
        // the root transaction owns these clocks and the carry until
        // every sibling and the sustained-reduction guard have accepted.
        let s = &mut h.levels[ll].state;
        advance_state_clock(s, self.dt);
        s.time = stop;
        w.advance_carry();
        Ok(history)
    }
}
