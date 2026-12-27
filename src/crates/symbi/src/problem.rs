// =============================================================================
// problem.rs
//
// the rust scientific surface, at its smallest: a `Problem` states a regime,
// a geometry, an initial gas state, its boundaries, and its source
// contributions in physics vocabulary alone, and `realize` turns it into a
// seeded engine state plus the kernel set that steps it. the surface names
// gas, gravity, cooling and walls; the compiler's graphs, kernels and
// manifests stay behind it.
//
// admission checks each traced program against the declared reads,
// parameters and target of its law. realization reports a rejected
// contribution as `ProblemError::SourceRejected`, an invalid coefficient
// as `ProblemError::SourceParameter` and a failed primitive recovery
// as `ProblemError::InitialState` with the recovery verdict.
//
// the slice covers a one-dimensional cartesian newtonian gas. every
// realized problem runs on the host through the march `evolve` drives for
// the configured path, and books each accepted step into a timestep record
// the run owns: the step and what limited it, the labeled cfl limits, the
// stage condition of the thermal energy its cooling laws draw on, recorded
// beside the step as a strict bound or an invalid rate, and the cells each
// stage froze. the default march records the conditions. a call to
// `limit_thermal_steps` also applies them to timestep selection.
//
// usage:
//   struct Sod;
//   impl Problem for Sod { ... }
//   let mut run = realize(&Sod)?;
//   run.advance_to(0.1)?;
//   let gas = run.state();
//   let last = run.timesteps().last();
// =============================================================================

use symbi_algebra::Tensor;
use symbi_geometry::Cartesian;
use symbi_grid::Field;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::newtonian::Newtonian;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::state::Prim;
use symbi_xpu::{CpuSpace, HostMemory};

use crate::regimes::regime_substrate::SimSubstrate;
use crate::regimes::substrate_newton::AdiabaticSubstrateKernelSet;
use crate::sim::evolve::{DepletionPolicy, KernelSet, c2p_status, evolve_with_depletion_policy};
use crate::sim::state::{Boundaries as EngineBoundaries, BoundaryType, ConfigError, SimState};
pub use symbi_sim::timestep_record::{
    ReservoirCondition, ReservoirConditions, StageCondition, StepLimit, StepRecord, TimestepCandidate, TimestepCandidates,
    TimestepRecord,
};

mod cooling;
mod drains;
mod gravity;
mod inputs;
pub mod law;
mod sources;

use drains::ThermalDrains;

/// the fluid regime and its closure.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Regime {
    /// a newtonian ideal gas with adiabatic index `gamma`.
    Newtonian { gamma: f64 },
}

impl Regime {
    pub fn newtonian(gamma: f64) -> Self {
        Self::Newtonian { gamma }
    }
}

/// a one-dimensional cartesian line of `cells` uniform cells spanning
/// `[lo, hi]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Geometry {
    lo: f64,
    hi: f64,
    cells: usize,
}

impl Geometry {
    pub fn cartesian_line(lo: f64, hi: f64, cells: usize) -> Self {
        Self { lo, hi, cells }
    }

    /// the uniform cell width.
    pub fn spacing(&self) -> f64 {
        (self.hi - self.lo) / self.cells as f64
    }

    pub fn cells(&self) -> usize {
        self.cells
    }
}

/// the condition on one domain face.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Boundary {
    /// zero-gradient extrapolation: waves leave the domain.
    Outflow,
    /// a solid wall: the normal velocity mirrors.
    Reflecting,
    /// the coordinate axis of an axisymmetric chart: the normal and the azimuthal components
    /// mirror, the rest continue.
    Axis,
    /// the two faces of the axis are identified.
    Periodic,
}

/// the conditions on the low and high faces of the line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Boundaries {
    pub lo: Boundary,
    pub hi: Boundary,
}

impl Boundaries {
    pub fn new(lo: Boundary, hi: Boundary) -> Self {
        Self { lo, hi }
    }

    pub fn uniform(both: Boundary) -> Self {
        Self::new(both, both)
    }
}

/// the primitive state of the gas at one point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GasState {
    pub density: f64,
    pub velocity: f64,
    pub pressure: f64,
}

impl GasState {
    /// gas at rest.
    pub fn at_rest(density: f64, pressure: f64) -> Self {
        Self {
            density,
            velocity: 0.0,
            pressure,
        }
    }
}

/// the cell the initial-state generator samples: its centroid and width.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cell {
    pub center: f64,
    pub width: f64,
}

/// a source contribution to the gas equations.
#[derive(Clone, Copy, Debug)]
pub enum Source {
    /// a constant acceleration along the line: momentum gains
    /// `rho * acceleration`, energy gains `rho * (acceleration * v)`.
    UniformGravity { acceleration: f64 },
    /// a signed local acceleration and its mechanical work. see [`Source::acceleration`].
    Acceleration {
        name: &'static str,
        coefficient: f64,
        law: law::AccelerationLaw,
    },
    /// the thermal energy per volume `e = p / (gamma - 1)` decays at the finite nonnegative
    /// `rate`: energy gains `-rate * e`; mass and momentum receive nothing.
    LinearCooling { rate: f64 },
    /// the gas radiates `coefficient * p^2` of thermal energy per volume and time, at a finite
    /// nonnegative `coefficient`: energy gains `-coefficient * p^2`; mass and momentum receive
    /// nothing.
    PressureSquaredCooling { coefficient: f64 },
    /// a local radiative loss defined by the application. see [`Source::cooling`].
    Cooling {
        name: &'static str,
        coefficient: f64,
        power: law::Formula,
    },
}

/// a scientific problem: what the gas is, where it lives, how it starts,
/// what bounds it, and what acts on it.
pub trait Problem {
    fn regime(&self) -> Regime;
    fn geometry(&self) -> Geometry;
    fn boundaries(&self) -> Boundaries;
    fn initial_state(&self, cell: Cell) -> GasState;
    /// simultaneous contributions evaluated at the same stage input.
    /// each target sums its rates in declaration order. cooling rates
    /// share one thermal condition. an empty list gives a free gas.
    fn sources(&self) -> Vec<Source> {
        Vec::new()
    }
}

/// the failures realization surfaces ahead of any step.
#[derive(Debug)]
pub enum ProblemError {
    /// the grid the geometry describes cannot be allocated.
    Grid(ConfigError),
    /// a source contribution failed the admission door; the verdict names
    /// the offending leaf or target.
    SourceRejected(String),
    /// a source parameter lies outside the range its law holds on; the reason names the value.
    SourceParameter(String),
    /// a composed target exceeds the host evaluator input capacity.
    TooManySources(usize),
    /// the seeded state fails the conserved-to-primitive recovery every step applies; the
    /// verdict names the failed checks, combined over the refused cells.
    InitialState(String),
    /// the engine failed while stepping.
    Engine(symbi_xpu::XpuError),
}

impl std::fmt::Display for ProblemError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Grid(e) => write!(f, "grid: {e:?}"),
            Self::SourceRejected(verdict) => write!(f, "source rejected: {verdict}"),
            Self::SourceParameter(reason) => write!(f, "source parameter: {reason}"),
            Self::TooManySources(n) => write!(f, "{n} sources exceed the input capacity of a host source target"),
            Self::InitialState(verdict) => write!(f, "initial state: the recovery refuses the seed ({verdict})"),
            Self::Engine(e) => write!(f, "engine: {e:?}"),
        }
    }
}

impl std::error::Error for ProblemError {}

type Sim = SimState<Newtonian, 1, Cartesian, IdealGas<f64>, CpuSpace, HostMemory, f64>;
type Kernels = AdiabaticSubstrateKernelSet<HostMemory, f64, 1>;

fn pressure_field(
    store: &crate::sim::state::FieldStore<1, 1, HostMemory, f64>,
) -> &Field<f64, 1, HostMemory> {
    store
        .fields
        .prim
        .pre_field()
        .expect("newtonian gas carries pressure")
}

/// a problem realized on the engine: the seeded state, the kernel set that
/// steps it, the draws of its sources on the thermal energy, and the record of
/// its accepted steps.
pub struct Realized {
    sim: Sim,
    kernels: Kernels,
    drains: ThermalDrains,
    policy: DepletionPolicy,
    record: TimestepRecord,
}

impl Realized {
    /// march the gas to time `t_final`, booking every accepted step into the run's record.
    pub fn advance_to(&mut self, t_final: f64) -> Result<(), ProblemError> {
        evolve_with_depletion_policy(&mut self.sim, &self.kernels, t_final, &self.drains, self.policy, &mut self.record)
            .map_err(ProblemError::Engine)
    }

    /// the record of the accepted steps of this run.
    pub fn timesteps(&self) -> &TimestepRecord {
        &self.record
    }

    /// limit each step to `fraction` of the thermal depletion time at entry.
    /// choose a fraction strictly between zero and one. smaller fractions resolve
    /// cooling more finely. the accumulated error depends on the law and duration.
    ///
    /// a cooling step that would freeze a cell is restored and retried at a smaller
    /// timestep. each `advance_to` checks the fraction and allows `max_steps`
    /// accepted steps. the default policy only records the depletion condition.
    pub fn limit_thermal_steps(&mut self, fraction: f64, max_steps: u64) {
        self.policy = DepletionPolicy::Limit { fraction, max_steps };
        self.kernels.retry_on_freeze = self.drains.is_active();
    }

    /// keep the records of the next `capacity` accepted steps, in storage reserved here.
    pub fn keep_step_history(&mut self, capacity: usize) {
        self.record.keep_history(capacity);
    }

    pub fn time(&self) -> f64 {
        self.sim.time
    }

    pub fn steps(&self) -> u64 {
        self.sim.iteration
    }

    /// the primitive state of every interior cell, in position order.
    pub fn state(&self) -> Vec<GasState> {
        let density = self.sim.fields.prim.rho.view();
        let velocity = self.sim.fields.prim.vel[0].view();
        let pressure = pressure_field(&self.sim).view();
        self.sim
            .geom
            .interior
            .iter()
            .map(|c| GasState {
                density: *density.at(c),
                velocity: *velocity.at(c),
                pressure: *pressure.at(c),
            })
            .collect()
    }

    /// the total mass on the interior.
    pub fn mass(&self) -> f64 {
        self.integral(&self.sim.fields.cons.den)
    }

    /// the total momentum along the line on the interior.
    pub fn momentum(&self) -> f64 {
        self.integral(&self.sim.fields.cons.mom[0])
    }

    fn integral(&self, field: &Field<f64, 1, HostMemory>) -> f64 {
        let dx = self.sim.geom.cell_width([0], 0);
        let values = field.view();
        self.sim.geom.interior.iter().map(|c| *values.at(c)).sum::<f64>() * dx
    }
}

/// seed the engine from a problem and admit its source contributions.
pub fn realize(problem: &impl Problem) -> Result<Realized, ProblemError> {
    let Regime::Newtonian { gamma } = problem.regime();
    let geometry = problem.geometry();
    let width = geometry.spacing();
    let sim = Sim::build(Newtonian, IdealGas { gamma }, Cartesian)
        .cells([geometry.cells])
        .bounds([geometry.lo], [geometry.hi])
        .boundaries(engine_boundaries(problem.boundaries()))
        .allocate()
        .map_err(ProblemError::Grid)?
        .set_initial(|x| {
            let gas = problem.initial_state(Cell {
                center: x[0],
                width,
            });
            Prim::adiabatic(
                Density(gas.density),
                Tensor::new([gas.velocity]),
                Pressure(gas.pressure),
            )
        })
        .build();

    let (kernels, drains) = sources::attach(sim.substrate(), &problem.sources())?;
    // seeding writes the conserved fields; the recovery and ghost fill the march runs at its
    // entry give the primitives `state` reads before the first step, and a seed the recovery
    // refuses at any cell refuses the problem with the recovery's verdict
    kernels.c2p(&sim);
    kernels.ghost_fill(&sim);
    let verdict = c2p_status(&sim);
    if verdict.is_err() {
        return Err(ProblemError::InitialState(verdict.to_string()));
    }
    Ok(Realized { sim, kernels, drains, policy: DepletionPolicy::Record, record: TimestepRecord::default() })
}

fn engine_boundaries(b: Boundaries) -> EngineBoundaries<1> {
    let face = |side: Boundary| match side {
        Boundary::Outflow => BoundaryType::Outflow,
        Boundary::Reflecting => BoundaryType::Reflect,
        Boundary::Axis => BoundaryType::Axis,
        Boundary::Periodic => BoundaryType::Periodic,
    };
    EngineBoundaries::per_axis([[face(b.lo), face(b.hi)]])
}

#[cfg(test)]
mod tests;
