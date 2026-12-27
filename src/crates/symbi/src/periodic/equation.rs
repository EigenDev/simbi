// =============================================================================
// equation.rs
//
// lower a periodic potential and its convergence criterion into reusable
// operations on a single resident line. an integral at a right face includes
// the cell, while an integral at a left face ends just before it.
//
// usage:
//   let program = Equation::for_method(method);
// =============================================================================

use crate::poisson::Method;
use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Face {
    Left,
    Right,
}

// one field version per expression. a trial is the scratch field produced
// by the previous residual evaluation.
enum Field<'a> {
    Source,
    Zero,
    Trial,
    Integral(&'a Self, Face),
    Centered(&'a Self),
}

// the two comparisons have a common input. source statistics live for
// the solve, while each residual belongs to one potential.
enum Criterion<'a> {
    Compatible,
    Converged(&'a Field<'a>),
}

enum Statistic<'a> {
    SourceMean,
    SourcePeak,
    ResidualPeak(&'a Field<'a>),
}

impl<'a> Criterion<'a> {
    fn reads(self) -> [Statistic<'a>; 2] {
        use Statistic::*;
        match self {
            Self::Compatible => [SourceMean, SourcePeak],
            Self::Converged(potential) => [SourcePeak, ResidualPeak(potential)],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Action {
    SourceMean,
    SourcePeak,
    CheckCompatibility,
    PromoteTrial,
    Scale,
    Prefix(Face),
    CheckFinite,
    ProjectMean,
    ResidualPeak,
}

pub(super) struct Equation {
    pub first: Box<[Action]>,
    pub repeat: Box<[Action]>,
}

impl Equation {
    pub fn for_method(method: Method) -> &'static Self {
        static DIRECT: OnceLock<Equation> = OnceLock::new();
        static RELAX: OnceLock<Equation> = OnceLock::new();
        use Field::*;
        match method {
            Method::TwoScans => DIRECT.get_or_init(|| {
                let slope = Centered(&Integral(&Source, Face::Right));
                let potential = Centered(&Integral(&slope, Face::Left));
                Self::compile(&potential, None)
            }),
            Method::DampedJacobi { .. } => {
                RELAX.get_or_init(|| Self::compile(&Zero, Some(&Centered(&Trial))))
            }
        }
    }

    fn compile(initial: &Field<'_>, iterate: Option<&Field<'_>>) -> Self {
        let mut plan = Lowering::default();
        plan.require(Criterion::Compatible);
        plan.actions.push(Action::CheckCompatibility);
        plan.require(Criterion::Converged(initial));
        let first = std::mem::take(&mut plan.actions).into_boxed_slice();
        if let Some(next) = iterate {
            plan.require(Criterion::Converged(next));
        }
        Self {
            first,
            repeat: plan.actions.into_boxed_slice(),
        }
    }
}

// the comparisons consume global statistics. an integral consumes an
// ordered range of cells instead. lowering follows those operands back
// to the input field and emits each shared source read once.
#[derive(Default)]
struct Lowering {
    actions: Vec<Action>,
    source_peak: bool,
}

impl Lowering {
    fn require(&mut self, criterion: Criterion<'_>) {
        for read in criterion.reads() {
            match read {
                Statistic::SourceMean => self.actions.push(Action::SourceMean),
                Statistic::SourcePeak if self.source_peak => {}
                Statistic::SourcePeak => {
                    self.actions.push(Action::SourcePeak);
                    self.source_peak = true;
                }
                Statistic::ResidualPeak(input) => {
                    self.field(input);
                    self.consume(Action::ResidualPeak);
                }
            }
        }
    }

    fn field(&mut self, field: &Field<'_>) {
        match field {
            Field::Source | Field::Zero => {}
            Field::Trial => self.actions.push(Action::PromoteTrial),
            Field::Integral(input, end) => {
                self.field(input);
                // the source load already supplies dx times the source.
                if !matches!(input, Field::Source) {
                    self.consume(Action::Scale);
                }
                self.consume(Action::Prefix(*end));
            }
            Field::Centered(input) => {
                self.field(input);
                self.consume(Action::ProjectMean);
            }
        }
    }

    // prefix evaluation can fail locally after workers have exchanged
    // their offsets. its first consumer requires a common verdict. the
    // residual maximum already carries its own nonfinite verdict.
    fn consume(&mut self, action: Action) {
        if matches!(self.actions.last(), Some(Action::Prefix(_))) {
            self.actions.push(Action::CheckFinite);
        }
        self.actions.push(action);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use Action::*;

    #[test]
    fn only_the_first_consumer_needs_a_shared_source_peak() {
        let mut plan = Lowering::default();
        plan.require(Criterion::Converged(&Field::Zero));
        assert_eq!(plan.actions, [SourcePeak, ResidualPeak]);
        plan.actions.clear();
        plan.require(Criterion::Converged(&Field::Centered(&Field::Trial)));
        assert_eq!(plan.actions, [PromoteTrial, ProjectMean, ResidualPeak]);
    }

    #[test]
    fn each_fallible_prefix_waits_before_its_first_consumer() {
        let left = Field::Integral(&Field::Source, Face::Left);
        let both = Field::Integral(&left, Face::Right);
        let mut plan = Lowering::default();
        plan.require(Criterion::Converged(&both));
        assert_eq!(
            plan.actions,
            [
                SourcePeak,
                Prefix(Face::Left),
                CheckFinite,
                Scale,
                Prefix(Face::Right),
                CheckFinite,
                ResidualPeak,
            ]
        );
    }

    #[test]
    fn the_iteration_budget_belongs_to_the_invocation() {
        let relax = |max_sweeps| Equation::for_method(Method::DampedJacobi { max_sweeps });
        assert!(std::ptr::eq(relax(0), relax(800)));
        assert_eq!(
            relax(800).first.as_ref(),
            [SourceMean, SourcePeak, CheckCompatibility, ResidualPeak]
        );
        assert_eq!(
            relax(800).repeat.as_ref(),
            [PromoteTrial, ProjectMean, ResidualPeak]
        );
        let direct = Equation::for_method(Method::TwoScans);
        assert!(direct.repeat.is_empty());
        assert_eq!(
            direct.first.as_ref(),
            [
                SourceMean,
                SourcePeak,
                CheckCompatibility,
                Prefix(Face::Right),
                CheckFinite,
                ProjectMean,
                Scale,
                Prefix(Face::Left),
                CheckFinite,
                ProjectMean,
                ResidualPeak,
            ]
        );
    }
}
