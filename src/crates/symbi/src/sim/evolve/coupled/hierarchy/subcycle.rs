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

fn stage(ii: usize, dt: f64) -> StageArgs {
    StepPlan::new(Timestepping::Rk3.stages(), StageStorage::ReuseStepEntry)
        .stage(ii, dt)
        .args
}

impl Composite {
    pub(super) fn subcycle(&mut self, h: &mut Tree, dt: f64) -> symbi_xpu::Result<()> {
        let Self {
            work,
            buffers,
            boundaries,
            ..
        } = self;
        for w in work.iter_mut() {
            w.save_carry();
        }
        let mut repeated = false;
        let report = h.try_synchronized_interval(dt, |h, dt| {
            if repeated {
                for w in work.iter_mut() {
                    w.restore_carry();
                }
            }
            repeated = true;
            let patch = Patch {
                base: 0,
                dt,
                parent: None,
                buffers,
            };
            let stop = h.levels[0].state.time + dt;
            if patch.begin(h, work, boundaries).is_none()
                || patch.finish(h, work, boundaries, stop).is_none()
            {
                return false;
            }
            for ll in 1..h.levels.len() {
                h.prolong_cf(ll, 1.);
                h.fill_physical_ghosts(ll);
            }
            true
        });
        work[0].counts.retries += u64::from(report.rejected);
        match report.into_result() {
            Ok(_) => {
                work[0].counts.predicted += 1;
                Ok(())
            }
            Err(halt) => {
                for w in work.iter_mut() {
                    w.restore_carry();
                }
                Err(refusal(&format!(
                    "subcycling requires advancing clocks, admissible stages and two-sided histories on every level. {}",
                    halt.detail()
                )))
            }
        }
    }
}

impl Patch<'_> {
    // all descendants share this left endpoint. their stage weights
    // belong to their own intervals, even at a common flux evaluation.
    fn begin(self, h: &mut Tree, work: &mut [Workspace], seams: &[Interface]) -> Option<()> {
        // check every clock before opening the first stage.
        let mut dt = self.dt;
        for l in &h.levels[self.base..] {
            if !advances_clock(l.state.time, dt) || l.state.iteration == u64::MAX {
                return None;
            }
            dt *= 0.5;
        }
        self.fill(h, 0., None)?;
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
        clean.then_some(())
    }

    fn finish(
        self,
        h: &mut Tree,
        work: &mut [Workspace],
        seams: &[Interface],
        stop: f64,
    ) -> Option<History> {
        let ll = self.base;
        let ghosts = self
            .parent
            .map(|window| window.ghosts(work[0].mesh))
            .unwrap_or_default();
        let prediction = self.predict(h, work, 1, &ghosts)?;
        let (w, finer) = work.split_first_mut()?;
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
                return None;
            }
            let first = Rim::take(child(0).finish(h, finer, seams, mid)?, &seams[ll]);
            child(1).begin(h, finer, seams)?;
            let second = Rim::take(child(1).finish(h, finer, seams, stop)?, &seams[ll]);
            Some([first, second])
        };
        let prev = prediction.first[0].view(prediction.first.get(1));
        let child = spans.as_ref().map(|r| Child::Halves(r.each_ref()));
        let scale = self.dt / h.levels[ll].state.geom.dx[0];
        let history = history::build_history(path, w.mesh, &ghosts, Some(prev), child, scale)?;
        let l = &h.levels[ll];
        let s = &l.state;
        for (ii, time) in [(1, 1.), (2, 0.5)] {
            self.fill(h, time, None)?;
            h.fill_physical_ghosts(ll);
            let args = stage(ii, self.dt);
            let due = fold_stage_before_update(s, &l.kernels, args, None, &mut |_| {});
            if ii == 1 {
                w.transfer(s, args);
            } else {
                w.prepare(s, history.with_child(child)).then_some(())?;
                w.install(s);
            }
            if w.finish(s, &l.kernels, args, due, ii == 2) != StageOutcome::Accepted
                || w.corrected
                || l.kernels.recovery_status(s) != 0
            {
                return None;
            }
        }
        if child.is_some() {
            h.sync_fine_to_coarse(ll);
            if l.kernels.recovery_status(s) != 0 {
                return None;
            }
        }
        // the root transaction owns these clocks and the carry until
        // every sibling and the sustained-reduction guard have accepted.
        let s = &mut h.levels[ll].state;
        advance_state_clock(s, self.dt);
        s.time = stop;
        w.advance_carry();
        Some(history)
    }
}
