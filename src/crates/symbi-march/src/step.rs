// =============================================================================
// step.rs
//
// a Shu-Osher table sets the clocks, snapshot requirements and conservation
// weights of a step. each attempt supplies its own timestep.
//
// usage:
//  let plan = StepPlan::new(table, StageStorage::Separate);
//  for stage in plan.stages(dt) { advance(stage.args); }
// =============================================================================

#[cfg(test)]
mod tests;

/// which storage the driver can use for the first stage's input.
#[derive(Clone, Copy)]
pub enum StageStorage {
    Separate,
    ReuseStepEntry,
}

/// a borrowed table also supports a refinement barrier resuming one stage by index.
#[derive(Clone, Copy)]
pub struct StepPlan<'a> {
    table: &'a [(f64, f64)],
    storage: StageStorage,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StageSpec {
    pub index: usize,
    pub a0: f64,
    pub ac: f64,
    pub entry: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StageArgs {
    pub dt: f64,
    pub a0: f64,
    pub ac: f64,
    pub stage: usize,
    pub n_stages: usize,
    /// fraction of a correction to this stage's output that reaches the step total.
    pub injection_weight: f64,
    pub allow_elision: bool,
    /// time fraction of the output used for time-dependent boundary fills.
    pub exit_fraction: f64,
}

impl StageArgs {
    /// one forward Euler evaluation of the stationary target's residual.
    pub fn equilibrium_probe(dt: f64) -> Self {
        StepPlan::new(&[(0.0, 1.0)], StageStorage::Separate)
            .stage(0, dt)
            .args
    }

    /// the first input of a multistage step already occupies the step snapshot.
    pub fn can_reuse_step_entry(self) -> bool {
        self.stage == 0 && self.n_stages > 1 && self.allow_elision
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlannedStage {
    pub args: StageArgs,
    pub entry: f64,
    /// fraction of a face flux that reaches the step total, including this stage's blend.
    pub flux_weight: f64,
}

impl PlannedStage {
    pub fn spec(self) -> StageSpec {
        let StageArgs { stage, a0, ac, .. } = self.args;
        StageSpec {
            index: stage,
            a0,
            ac,
            entry: self.entry,
        }
    }
}

impl<'a> StepPlan<'a> {
    pub fn new(table: &'a [(f64, f64)], storage: StageStorage) -> Self {
        Self { table, storage }
    }

    pub fn needs_step_snapshot(self) -> bool {
        needs_step_snapshot(self.table)
    }

    pub fn stages(self, dt: f64) -> impl ExactSizeIterator<Item = PlannedStage> + 'a {
        clocks(self.table).map(move |(spec, exit)| self.bind(spec, exit, dt))
    }

    pub fn stage(self, index: usize, dt: f64) -> PlannedStage {
        let (spec, exit) = clocks(self.table)
            .nth(index)
            .expect("stage outside the scheme");
        self.bind(spec, exit, dt)
    }

    fn bind(self, spec: StageSpec, exit: f64, dt: f64) -> PlannedStage {
        let StageSpec {
            index,
            a0,
            ac,
            entry,
        } = spec;
        let args = StageArgs {
            dt,
            a0,
            ac,
            stage: index,
            n_stages: self.table.len(),
            injection_weight: downstream_injection_weight(self.table, index),
            allow_elision: matches!(self.storage, StageStorage::ReuseStepEntry),
            exit_fraction: exit_fraction(self.table.len(), index, exit),
        };
        PlannedStage {
            args,
            entry,
            flux_weight: propagate(self.table, index, ac),
        }
    }
}

pub fn needs_step_snapshot(stages: &[(f64, f64)]) -> bool {
    stages.len() > 1
}

// a face flux enters before the blend, a correction after it. multiply in
// stage order so the register keeps the same rounding as successive blends.
fn propagate(stages: &[(f64, f64)], stage: usize, weight: f64) -> f64 {
    stages[stage + 1..]
        .iter()
        .fold(weight, |w, &(_, ac)| w * ac)
}

pub fn downstream_injection_weight(stages: &[(f64, f64)], stage: usize) -> f64 {
    propagate(stages, stage, 1.0)
}

// blending the stage increment with step entry advances the output clock
// to ac * (entry + 1). RK3 therefore visits 0, 1, 1/2 before ending at 1.
fn clocks(table: &[(f64, f64)]) -> impl ExactSizeIterator<Item = (StageSpec, f64)> + '_ {
    let mut time = 0.0;
    table.iter().enumerate().map(move |(index, &(a0, ac))| {
        let spec = StageSpec {
            index,
            a0,
            ac,
            entry: time,
        };
        time = ac * (time + 1.0);
        (spec, time)
    })
}

fn exit_fraction(count: usize, index: usize, exit: f64) -> f64 {
    if index + 1 == count { 1.0 } else { exit }
}

pub fn stage_exit_fraction(stages: &[(f64, f64)], stage: usize) -> f64 {
    let (_, exit) = clocks(stages).nth(stage).expect("stage outside the scheme");
    exit_fraction(stages.len(), stage, exit)
}

/// the output clocks obtained from the stage recurrence, including the final blend.
pub fn stage_time_fractions(stages: &[(f64, f64)]) -> Vec<f64> {
    clocks(stages).map(|(_, exit)| exit).collect()
}

/// the input clocks and coefficients for callers that retain a schedule.
pub fn stage_schedule(stages: &[(f64, f64)]) -> Vec<StageSpec> {
    clocks(stages).map(|(spec, _)| spec).collect()
}

/// CT distinguishes Euler, predictor, corrector and interior stages.
/// the interior tag lets the CT hook refuse unsupported schemes.
pub fn stage_tag(ii: usize, n: usize) -> u8 {
    if n == 1 {
        0
    } else if ii == 0 {
        1
    } else if ii == n - 1 {
        2
    } else {
        3
    }
}
