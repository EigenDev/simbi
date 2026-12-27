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
    /// `rho * acceleration`, energy gains `rho * v * acceleration`.
    UniformGravity { acceleration: f64 },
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
        let pre = self
            .sim
            .fields
            .prim
            .pre_field()
            .expect("newtonian gas carries pressure");
        self.sim
            .geom
            .interior
            .iter()
            .map(|c| GasState {
                density: *self.sim.fields.prim.rho.view().at(c),
                velocity: *self.sim.fields.prim.vel[0].view().at(c),
                pressure: *pre.view().at(c),
            })
            .collect()
    }

    /// the total mass on the interior.
    pub fn mass(&self) -> f64 {
        let dx = self.sim.geom.cell_width([0], 0);
        self.sim
            .geom
            .interior
            .iter()
            .map(|c| *self.sim.fields.cons.den.view().at(c))
            .sum::<f64>()
            * dx
    }

    /// the total momentum along the line on the interior.
    pub fn momentum(&self) -> f64 {
        let dx = self.sim.geom.cell_width([0], 0);
        self.sim
            .geom
            .interior
            .iter()
            .map(|c| *self.sim.fields.cons.mom[0].view().at(c))
            .sum::<f64>()
            * dx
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
mod tests {
    use super::cooling::{CoolingLaw, pressure_squared_cooling};
    use super::gravity::{GRAVITY_MOMENTUM, uniform_gravity_specs};
    use symbi_source_compile::{AdmittedSources, SourceSpec};
    use symbi_hydro::NEWTONIAN_SPEC;
    use super::*;
    use symbi_ir::SourceProgram;
    use symbi_source_compile::simulation_laws::CompositionError;
    use symbi_source_compile::source_spec::user_defined_source;
    use symbi_source_compile::source_spec::source_params::Read;

    // the gravity contributions pass the admission door on the newtonian
    // regime, and a program observing a leaf outside the declaration is
    // refused by the same door: the rust surface is held to the gate, so a
    // green admission here is evidence rather than a formality.
    #[test]
    fn uniform_gravity_is_admitted_and_an_undeclared_read_is_refused() {
        let specs = uniform_gravity_specs();
        let refs: Vec<&SourceSpec> = specs.iter().collect();
        let admitted =
            AdmittedSources::admit_specs(&refs, &NEWTONIAN_SPEC, 1).expect("declared gravity");
        let targets: Vec<&str> = admitted.pairs().iter().map(|(t, _)| t.as_str()).collect();
        assert_eq!(targets, ["mom", "nrg"]);

        fn reads_pressure(_d: usize) -> SourceProgram {
            SourceProgram::trace(|cx| vec![cx.scalar("rho") * cx.scalar("pre")])
        }
        let off_declaration = user_defined_source("mom", GRAVITY_MOMENTUM, reads_pressure);
        match AdmittedSources::admit_specs(&[&off_declaration], &NEWTONIAN_SPEC, 1) {
            Err(CompositionError::UndeclaredRead { read, target, .. }) => {
                assert_eq!(read, Read::Pre);
                assert_eq!(target, "mom");
            }
            other => panic!("expected UndeclaredRead, got {other:?}"),
        }
    }

    /// a periodic column whose density and velocity vary from cell to cell as polynomials of
    /// the cell center, under a uniform acceleration
    struct MovingColumn {
        acceleration: f64,
        /// the factor on the velocity
        sense: f64,
        sources: usize,
    }

    impl Problem for MovingColumn {
        fn regime(&self) -> Regime {
            Regime::newtonian(1.4)
        }
        fn geometry(&self) -> Geometry {
            Geometry::cartesian_line(0.0, 1.0, 64)
        }
        fn boundaries(&self) -> Boundaries {
            Boundaries::uniform(Boundary::Periodic)
        }
        fn initial_state(&self, cell: Cell) -> GasState {
            let bump = cell.center * (1.0 - cell.center);
            GasState {
                density: 1.0 + bump,
                velocity: self.sense * (0.25 + 0.5 * bump),
                pressure: 1.0,
            }
        }
        fn sources(&self) -> Vec<Source> {
            vec![Source::UniformGravity { acceleration: self.acceleration }; self.sources]
        }
    }

    const STEP: f64 = 1.0e-3;

    /// the conserved density, momentum and energy of every interior cell
    fn conserved(run: &Realized) -> Vec<[f64; 3]> {
        run.sim
            .geom
            .interior
            .iter()
            .map(|c| {
                [
                    *run.sim.fields.cons.den.view().at(c),
                    *run.sim.fields.cons.mom[0].view().at(c),
                    *run.sim.fields.cons.nrg.as_ref().expect("the adiabatic gas carries an energy").view().at(c),
                ]
            })
            .collect()
    }

    fn totals(cells: &[[f64; 3]]) -> [f64; 3] {
        std::array::from_fn(|ff| cells.iter().map(|cell| cell[ff]).sum::<f64>())
    }

    /// the 64-bit FNV-1a hash of the bit patterns of every value, in cell then field order
    fn fingerprint(cells: &[[f64; 3]]) -> u64 {
        cells.iter().flatten().fold(0xcbf2_9ce4_8422_2325u64, |hash, value| {
            value.to_bits().to_le_bytes().iter().fold(hash, |hash, byte| (hash ^ *byte as u64).wrapping_mul(0x0000_0100_0000_01b3))
        })
    }

    /// the acceleration of the column
    const G: f64 = 0.3;

    fn column(sense: f64, sources: usize) -> MovingColumn {
        MovingColumn { acceleration: G, sense, sources }
    }

    /// the body line of a program rendered as source text: the arithmetic and its grouping
    fn arithmetic(program: &SourceProgram) -> String {
        let text = program.cuda_source_kernel("program");
        let line = text.lines().find(|line| line.contains("out_0[i] =")).expect("one output line");
        line.trim().to_string()
    }

    // the declaration lowers to two programs, momentum then energy. each lists its inputs in
    // first-use order and keeps the grouping of its products; the energy program multiplies
    // the acceleration by the velocity, then by the density. the standalone source kernel built from
    // the admitted pair reads the stage state and adds to the conserved fields in place.
    #[test]
    fn uniform_gravity_lowers_to_two_programs_with_a_fixed_input_order() {
        let specs = uniform_gravity_specs();
        let refs: Vec<&SourceSpec> = specs.iter().collect();
        let admitted = AdmittedSources::admit_specs(&refs, &NEWTONIAN_SPEC, 1).expect("declared gravity");
        let [(momentum_target, momentum), (energy_target, energy)] = admitted.pairs() else {
            panic!("{} admitted programs", admitted.pairs().len());
        };
        assert_eq!((momentum_target.as_str(), energy_target.as_str()), ("mom", "nrg"));
        assert_eq!(momentum.params(), ["rho", "p0"]);
        assert_eq!(energy.params(), ["rho", "vel_0", "p0"]);
        assert_eq!((momentum.outputs().len(), energy.outputs().len()), (1, 1));

        // the evaluator built from the admitted pair keeps the grouping of the shared work
        // lift: at (0.1, 0.2, 0.3) the product rho (g vel) lies one ulp from (rho vel) g
        let evaluator = symbi_source_compile::SourceEvaluator::from_built(&admitted);
        assert_eq!(evaluator.params_for("mom").expect("a momentum program"), ["rho", "p0"]);
        assert_eq!(evaluator.params_for("nrg").expect("an energy program"), ["rho", "vel_0", "p0"]);
        let (rho, vel, g) = (0.1_f64, 0.2, 0.3);
        let work = evaluator.eval("nrg", &[("rho", rho), ("vel_0", vel), ("p0", g)]).expect("an energy program");
        let force = evaluator.eval("mom", &[("rho", rho), ("p0", g)]).expect("a momentum program");
        assert_eq!(((rho * vel) * g).to_bits().abs_diff((rho * (vel * g)).to_bits()), 1, "the two groupings differ at this point");
        assert_eq!(work.iter().map(|value| value.to_bits()).collect::<Vec<_>>(), [(rho * (g * vel)).to_bits()]);
        assert_eq!(force.iter().map(|value| value.to_bits()).collect::<Vec<_>>(), [(rho * g).to_bits()]);

        assert_eq!(arithmetic(momentum), "out_0[i] = (rho * p0);");
        assert_eq!(arithmetic(energy), "out_0[i] = (rho * (p0 * vel_0));");

        let kernel = symbi_discretize::source_apply_gv(symbi_discretize::Coords::Cartesian, &[symbi_discretize::Spacing::Uniform], &[0], 1, 1, true, &admitted);
        let inputs: Vec<String> = kernel.kernel().field_inputs().iter().map(|(_, bind)| bind.name().to_string()).collect();
        let writes: Vec<String> = kernel.writes().iter().map(|write| write.destination.name().to_string()).collect();
        let scalars: Vec<String> = kernel.kernel().scalar_params().iter().map(|name| name.as_str().to_string()).collect();
        // the velocity enters as the stage momentum over the stage density
        assert_eq!(inputs, ["u_stage.den", "u_stage.mom_0", "cons.den", "cons.mom_0", "cons.nrg"]);
        assert_eq!(writes, ["cons.den", "cons.mom_0", "cons.nrg"]);
        assert_eq!(scalars, ["p0", "dt"]);
        assert!(symbi_jit::compile_gv_kernel(&kernel, 1).is_ok(), "the standalone source kernel compiles for the host");
    }

    // one accepted step of the moving column on the path `realize` selects: HLLE, minmod
    // slopes, two-stage runge-kutta, the source as its own pass after the flux stage.
    // over a periodic line the fluxes cancel in the sums, and the two stages give
    //   sum(mom) gains g dt M,   sum(nrg) gains g dt (P + g dt M / 2)
    // for the mass M and the momentum P of the seed. the energy source enters each stage at
    // about 4e-5 of the cell energy, so the stored bits absorb a one-ulp change of the
    // product; its grouping is held on the evaluator of the admitted programs.
    #[test]
    fn the_moving_column_takes_one_accepted_step_with_recorded_bits() {
        let mut run = realize(&column(1.0, 1)).expect("the column realizes");
        let source = run.kernels.runtime_source.as_ref().expect("a runtime source").clone();
        assert_eq!(source.params, [G]);
        assert!(!run.kernels.fuse_runtime, "the source runs as its own pass");
        assert_eq!(run.kernels.solver, crate::regimes::substrate_kernels::Solver::Hlle);
        assert_eq!((run.kernels.theta, run.kernels.cfl_number, run.sim.cfl, run.kernels.gamma), (1.0, 0.1, 0.1, 1.4));
        assert_eq!(run.sim.timestepping, crate::sim::state::Timestepping::Rk2);

        let before = conserved(&run);
        run.advance_to(STEP).expect("the column advances");
        assert_eq!((run.steps(), run.time(), run.sim.dt), (1, STEP, STEP));
        assert_eq!(source.fused_cpu_state(), None, "the fused stage stayed unbuilt");
        let after = conserved(&run);

        let (seed, stepped) = (totals(&before), totals(&after));
        let momentum_gain = G * STEP * seed[0];
        let energy_gain = G * STEP * (seed[1] + 0.5 * G * STEP * seed[0]);
        assert!((stepped[0] - seed[0]).abs() < 1.0e-13 * seed[0], "mass {} to {}", seed[0], stepped[0]);
        assert!(((stepped[1] - seed[1]) / momentum_gain - 1.0).abs() < 1.0e-11, "momentum gains {:e} against {momentum_gain:e}", stepped[1] - seed[1]);
        assert!(((stepped[2] - seed[2]) / energy_gain - 1.0).abs() < 1.0e-10, "energy gains {:e} against {energy_gain:e}", stepped[2] - seed[2]);

        println!("BITS {:#018x}", fingerprint(&after));
        for ii in [0usize, 1, 31, 32, 63] {
            println!("CELL {ii}: {:#018x} {:#018x} {:#018x}", after[ii][0].to_bits(), after[ii][1].to_bits(), after[ii][2].to_bits());
        }
        assert_eq!(fingerprint(&after), 0x14f3_e735_5cb2_f208, "the conserved state after the step");
        assert_eq!(after[0].map(f64::to_bits), [0x3ff0_2045_352b_ebe4, 0x3fd0_675f_15e9_0c1e, 0x4004_420c_9991_7c79]);
        assert_eq!(after[31].map(f64::to_bits), [0x3ff3_ffac_e8c1_e84f, 0x3fde_04e8_635f_2ed9, 0x4004_b433_7b92_cd55]);
        assert_eq!(after[63].map(f64::to_bits), [0x3ff0_21d3_c49d_2634, 0x3fd0_6a06_010c_7c66, 0x4004_43f1_4045_decf]);

        // the per-cell interpreter in place of the compiled source kernel gives the same bits
        let mut interpreted = realize(&column(1.0, 1)).expect("the column realizes");
        assert!(interpreted.kernels.runtime_source.as_ref().expect("a runtime source").interpret_on_host(), "the compiled kernel is withheld before the first step");
        interpreted.advance_to(STEP).expect("the column advances");
        assert_eq!(fingerprint(&conserved(&interpreted)), fingerprint(&after));

        // the same column with an empty source list ends elsewhere
        let mut free = realize(&column(1.0, 0)).expect("the free column realizes");
        free.advance_to(STEP).expect("the free column advances");
        assert_eq!(free.steps(), 1);
        assert_eq!(fingerprint(&conserved(&free)), 0x5490_056f_65e0_037e, "the conserved state of the free column");
    }

    // the work of the acceleration takes the sign of the velocity: the column moving along
    // the acceleration gains energy and its mirror loses it, each by g dt (P + g dt M / 2).
    #[test]
    fn gravity_work_takes_the_sign_of_the_velocity() {
        let mut gains = [0.0; 2];
        for (which, sense) in [1.0, -1.0].into_iter().enumerate() {
            let mut run = realize(&column(sense, 1)).expect("the column realizes");
            let seed = totals(&conserved(&run));
            run.advance_to(STEP).expect("the column advances");
            assert_eq!(run.steps(), 1);
            let gain = totals(&conserved(&run))[2] - seed[2];
            let expected = G * STEP * (seed[1] + 0.5 * G * STEP * seed[0]);
            assert!(seed[1] * sense > 25.0, "the seed carries the momentum {}", seed[1]);
            assert!((gain / expected - 1.0).abs() < 1.0e-10, "sense {sense}: energy gains {gain:e} against {expected:e}");
            gains[which] = gain;
        }
        println!("WORK {gains:?}");
        assert!(gains[0] > 7.0e-3 && gains[1] < -7.0e-3, "energy gains {gains:?}");
    }

    // the primitives `state` reads before the first step are the ones the march recovers at its
    // entry: a realized column and a column advanced to its own start time (no step) hold the
    // same bits, the seed is the moving gas the column states, and the stepped fingerprint is
    // unchanged
    #[test]
    fn the_state_before_the_first_step_is_the_recovered_seed() {
        let realized = realize(&column(1.0, 1)).expect("the column realizes");
        let mut entered = realize(&column(1.0, 1)).expect("the column realizes");
        entered.advance_to(0.0).expect("the column enters the march");
        assert_eq!((entered.steps(), entered.time()), (0, 0.0), "the entry takes no step");
        let (before, at_entry) = (realized.state(), entered.state());
        assert_eq!(before.len(), 64);
        for (ii, (gas, recovered)) in before.iter().zip(&at_entry).enumerate() {
            assert_eq!(
                [gas.density, gas.velocity, gas.pressure].map(f64::to_bits),
                [recovered.density, recovered.velocity, recovered.pressure].map(f64::to_bits),
                "cell {ii}"
            );
        }
        // the column states rho in (1, 1.25], v in (0.25, 0.375] and p = 1 on every cell
        for (ii, gas) in before.iter().enumerate() {
            assert!(gas.density > 1.0 && gas.density <= 1.25, "cell {ii} holds {gas:?}");
            assert!(gas.velocity > 0.25 && gas.velocity <= 0.375, "cell {ii} holds {gas:?}");
            assert!((gas.pressure - 1.0).abs() < 1.0e-14, "cell {ii} holds {gas:?}");
        }

        let mut stepped = realized;
        stepped.advance_to(STEP).expect("the column advances");
        assert_eq!(fingerprint(&conserved(&stepped)), 0x14f3_e735_5cb2_f208, "the conserved state after the step");
    }

    /// a periodic line of 16 cells holding one gas state, under the listed sources
    struct UniformLine {
        gamma: f64,
        gas: GasState,
        sources: Vec<Source>,
    }

    impl Problem for UniformLine {
        fn regime(&self) -> Regime {
            Regime::newtonian(self.gamma)
        }
        fn geometry(&self) -> Geometry {
            Geometry::cartesian_line(0.0, 1.0, 16)
        }
        fn boundaries(&self) -> Boundaries {
            Boundaries::uniform(Boundary::Periodic)
        }
        fn initial_state(&self, _cell: Cell) -> GasState {
            self.gas
        }
        fn sources(&self) -> Vec<Source> {
            self.sources.clone()
        }
    }

    // the engine adds the work of the shared force lift, rho (g v). on a uniform line at
    // (rho, v, p) = (0.1, 0.2, 0.02) under g = 4.8, one step clipped to 0.003 stores the cell
    // energy 0x3faac6da08636aa6, one ulp above the energy the grouping (rho v) g stores.
    #[test]
    fn the_engine_adds_the_work_of_the_shared_force_lift() {
        let line = UniformLine {
            gamma: 1.4,
            gas: GasState { density: 0.1, velocity: 0.2, pressure: 0.02 },
            sources: vec![Source::UniformGravity { acceleration: 4.8 }],
        };
        let mut run = realize(&line).expect("the line realizes");
        run.advance_to(0.003).expect("the line advances");
        assert_eq!((run.steps(), run.time()), (1, 0.003));
        let cells = conserved(&run);
        assert!(cells.iter().all(|cell| cell == &cells[0]), "the line stays uniform");
        println!("LINE ENERGY {:#018x}", cells[0][2].to_bits());
        assert_eq!(cells[0][2].to_bits(), 0x3faa_c6da_0863_6aa6);
    }

    /// the moving column of `column(1.0, 0)` under an optional linear cooling
    struct CooledColumn {
        rate: Option<f64>,
    }

    impl Problem for CooledColumn {
        fn regime(&self) -> Regime {
            column(1.0, 0).regime()
        }
        fn geometry(&self) -> Geometry {
            column(1.0, 0).geometry()
        }
        fn boundaries(&self) -> Boundaries {
            column(1.0, 0).boundaries()
        }
        fn initial_state(&self, cell: Cell) -> GasState {
            column(1.0, 0).initial_state(cell)
        }
        fn sources(&self) -> Vec<Source> {
            self.rate.map(|rate| Source::LinearCooling { rate }).into_iter().collect()
        }
    }

    // a rate outside the finite nonnegative range is refused at realization with the value named
    #[test]
    fn a_cooling_rate_outside_its_range_is_refused_at_realization() {
        for rate in [-1.0, f64::NAN, f64::INFINITY] {
            match realize(&CooledColumn { rate: Some(rate) }) {
                Err(error @ ProblemError::SourceParameter(_)) => {
                    let prefix = format!("source parameter: the linear cooling rate is {rate};");
                    assert!(error.to_string().starts_with(&prefix), "{error}");
                }
                Err(other) => panic!("rate {rate} refused as {other:?}"),
                Ok(_) => panic!("rate {rate} realized"),
            }
        }
    }

    // the declaration of a sibling law grants neither reads nor parameters to cooling.
    #[test]
    fn gravity_and_cooling_keep_separate_inputs_and_share_one_energy_target() {
        let line = translating_line(vec![
            Source::UniformGravity { acceleration: G },
            Source::LinearCooling { rate: 1.0 },
        ]);
        let run = realize(&line).unwrap();
        let source = run.kernels.runtime_source.as_ref().unwrap();
        assert_eq!(source.params, [G, 1.0 / (line.gamma - 1.0)]);
        assert_eq!(source.eval.params_for("mom").unwrap(), ["rho", "p0"]);
        assert_eq!(source.eval.params_for("nrg").unwrap(), ["rho", "vel_0", "p0", "pre", "p1"]);
        assert_eq!(thermal_rate(&run.drains, &run), 1.0);
    }

    // a zero rate attaches the cooling with a zero coefficient and leaves every conserved bit of
    // the free column over several steps
    #[test]
    fn a_zero_cooling_rate_leaves_the_free_column_bits() {
        let mut cooled = realize(&CooledColumn { rate: Some(0.0) }).expect("a zero rate realizes");
        let parameters = &cooled.kernels.runtime_source.as_ref().expect("the cooling attaches a runtime source").params;
        assert_eq!(parameters.iter().map(|value| value.to_bits()).collect::<Vec<_>>(), [0.0_f64.to_bits()]);
        let mut free = realize(&CooledColumn { rate: None }).expect("the free column realizes");
        assert!(free.kernels.runtime_source.is_none(), "the free column carries no source");
        let seed = fingerprint(&conserved(&free));
        for run in [&mut cooled, &mut free] {
            run.advance_to(5.0 * STEP).expect("the column advances");
        }
        assert!(cooled.steps() > 1 && cooled.steps() == free.steps(), "steps {} and {}", cooled.steps(), free.steps());
        assert_ne!(fingerprint(&conserved(&free)), seed, "the free column moved");
        assert_eq!(fingerprint(&conserved(&cooled)), fingerprint(&conserved(&free)));
    }

    // the energy program of n accelerations reads density, velocity and n coefficients.
    #[test]
    fn source_capacity_is_checked_on_the_composed_target_before_stepping() {
        let capacity = crate::regimes::substrate_kernels::RuntimeSource::MAX_INPUTS;
        let count = capacity - 2;
        let mut full = realize(&column(1.0, count)).unwrap();
        let energy = full.kernels.runtime_source.as_ref().unwrap().eval.params_for("nrg").unwrap();
        assert_eq!(energy.len(), capacity);
        full.advance_to(STEP).unwrap();
        assert_eq!(full.time(), STEP);
        match realize(&column(1.0, count + 1)) {
            Err(error @ ProblemError::TooManySources(n)) => {
                assert_eq!(n, count + 1);
                assert_eq!(error.to_string(), format!("{n} sources exceed the input capacity of a host source target"));
            }
            Err(other) => panic!("refused as {other:?}"),
            Ok(_) => panic!("oversized target admitted"),
        }
    }

    /// the line of 16 cells at (rho, v, p) = (1, 0.5, 1) under the listed sources
    fn translating_line(sources: Vec<Source>) -> UniformLine {
        UniformLine { gamma: 1.4, gas: GasState { density: 1.0, velocity: 0.5, pressure: 1.0 }, sources }
    }

    // the host can place the same law in a separate pass or in the godunov kernel.
    // the entry limit binds before the final time and the corrector sees cooled gas.
    #[test]
    fn fusing_cooling_preserves_the_conserved_bits_and_step_history() {
        let linear = Source::LinearCooling { rate: 400.0 };
        let squared = Source::PressureSquaredCooling { coefficient: 1000.0 };
        let two_body = Source::cooling("two-body", 1000.0, |gas, c| c * gas.density() * gas.pressure());
        for sources in [
            vec![two_body],
            vec![Source::UniformGravity { acceleration: -8.0 }, two_body, linear],
            vec![linear],
            vec![squared],
            vec![linear, squared],
            vec![Source::UniformGravity { acceleration: -8.0 }, squared, linear],
        ] {
            let line = translating_line(sources.clone());
            let march = |fuse| {
                let mut run = realize(&line).unwrap();
                run.kernels.fuse_runtime = fuse;
                if fuse {
                    // the dispatcher prefers a compiled standalone pass when available.
                    // withholding it selects fusion for this run alone.
                    assert!(run.kernels.runtime_source.as_ref().unwrap().interpret_on_host());
                }
                run.limit_thermal_steps(0.2, 16);
                run.keep_step_history(16);
                run.advance_to(0.003).unwrap();

                let runtime = run.kernels.runtime_source.as_ref().unwrap();
                assert_eq!(runtime.fused_cpu_state(), fuse.then_some(true), "{sources:?}");
                let steps = run.timesteps().history().unwrap();
                assert_eq!((run.time(), steps.len() as u64), (0.003, run.steps()));
                assert!(steps.len() > 1);
                assert_eq!(steps[0].limit, StepLimit::Candidate("thermal energy"));
                assert_eq!(run.timesteps().frozen_cell_stages(), 0);
                assert!(run.state().iter().all(|gas| gas.pressure > 0.0 && gas.pressure < 1.0));
                let bits: Vec<_> = conserved(&run).into_iter().map(|cell| cell.map(f64::to_bits)).collect();
                (bits, steps.to_vec())
            };
            assert_eq!(march(false), march(true), "{sources:?}");
        }
    }

    fn depletions(drains: &ThermalDrains, run: &Realized) -> Vec<symbi_sim::timestep_record::Depletion> {
        use symbi_sim::timestep_record::DepletionSource;
        let mut seen = Vec::new();
        drains.depletions(&run.sim, &mut |depletion| seen.push(depletion));
        seen
    }

    fn processes(candidates: &TimestepCandidates) -> Vec<&'static str> {
        candidates.as_slice().iter().map(|candidate| candidate.process).collect()
    }

    /// simultaneous draws on a gas at gamma = 1.4
    fn thermal(laws: &[CoolingLaw]) -> ThermalDrains {
        let run = realize(&translating_line(vec![])).unwrap();
        sources::attach_cooling(run.sim.substrate(), laws).1
    }

    pub(super) fn cooling_fixture(law: CoolingLaw, pressure: f64) -> Realized {
        let mut line = translating_line(vec![]);
        line.gas.pressure = pressure;
        let mut run = realize(&line).unwrap();
        (run.kernels, run.drains) = sources::attach_cooling(run.sim.substrate(), &[law]);
        run
    }

    /// the one thermal depletion rate `drains` reports on `run`
    pub(super) fn thermal_rate(drains: &ThermalDrains, run: &Realized) -> f64 {
        let seen = depletions(drains, run);
        assert!(seen.len() == 1 && seen[0].reservoir == "thermal energy", "{seen:?}");
        seen[0].rate
    }

    /// the pressure-squared law whose depletion rate is `rate` at p = 2 on a gas at gamma = 1.4
    fn squared_at_two(rate: f64) -> CoolingLaw {
        pressure_squared_cooling(rate / (0.4 * 2.0))
    }

    // two laws drawing on the thermal energy at once add their rates. at the unequal rates 150 and
    // 250 the reservoir empties at 400, which neither rate alone, twice either, nor the larger
    // reaches, so a draw bound to the other law's rate fails; the equal rates 200 and 200 give the
    // same 400. each draw alone reports its own rate. the rates and their sums are integers below
    // 2^53, so every value is exact
    #[test]
    fn simultaneous_draws_on_the_thermal_energy_add_their_rates() {
        let run = realize(&translating_line(vec![Source::LinearCooling { rate: 150.0 }])).expect("the line realizes");
        let law = |rate: f64| CoolingLaw::Linear { rate };
        let rates = |drains: &ThermalDrains| -> Vec<(&'static str, f64)> {
            depletions(drains, &run).iter().map(|depletion| (depletion.reservoir, depletion.rate)).collect()
        };
        for (first, second) in [(150.0, 250.0), (250.0, 150.0), (200.0, 200.0)] {
            let (one, other) = (law(first), law(second));
            assert_eq!(rates(&thermal(&[one, other])), [("thermal energy", 400.0)], "{first} + {second}");
            assert_eq!(rates(&thermal(&[one])), [("thermal energy", first)]);
            assert_eq!(rates(&thermal(&[other])), [("thermal energy", second)]);
        }
        assert!(rates(&ThermalDrains::None).is_empty(), "no law, no depletion");
        assert!(rates(&thermal(&[])).is_empty(), "an empty law list, no depletion");
    }

    // a depletion rate outside the positive normal range reaches the record through the method's
    // condition as stated: two admissible rates of 1e308 sum past the largest finite value to an
    // infinite rate, which the condition keeps as invalid; a zero rate sets none
    #[test]
    fn an_overflowing_rate_sum_reports_an_infinite_rate_as_invalid() {
        // gamma = 2 keeps the coefficient of each draw finite.
        let line = UniformLine { gamma: 2.0, ..translating_line(vec![]) };
        let run = realize(&line).expect("the line realizes");
        let thermal = |laws: &[CoolingLaw]| sources::attach_cooling(run.sim.substrate(), laws).1;
        let law = CoolingLaw::Linear { rate: 1.0e308 };
        let [depletion] = depletions(&thermal(&[law, law]), &run)[..] else {
            panic!("one depletion");
        };
        assert_eq!(depletion.rate, f64::INFINITY);
        let scheme = run.sim.timestepping;
        assert_eq!(scheme.depletion_condition(depletion.rate), Some(StageCondition::InvalidRate(f64::INFINITY)));
        let [zero] = depletions(&thermal(&[CoolingLaw::Linear { rate: 0.0 }]), &run)[..] else {
            panic!("one depletion");
        };
        assert_eq!((zero.rate, scheme.depletion_condition(zero.rate)), (0.0, None));
    }

    // a uniform and a state-dependent law drawing at once add their rates, and the
    // pressure-squared rate (gamma - 1) c p follows the cell pressure. on a line at p = 2 the
    // linear rate 150 beside a pressure-squared rate of 250 empties the reservoir at 400, and so
    // do the swapped rates and the equal pair; neither rate alone, twice either, nor the larger
    // reaches 400. the pressure-squared draw alone reports its rate at p = 2 and half of it at
    // p = 1. the state rate is a product over the thermal energy, a few roundings from its value,
    // so 1e-14 holds with a margin above ten
    #[test]
    fn a_uniform_and_a_state_dependent_draw_add_their_rates() {
        let hot = UniformLine { gamma: 1.4, gas: GasState { density: 1.0, velocity: 0.5, pressure: 2.0 }, sources: vec![] };
        let (hot, warm) = (realize(&hot).expect("the line realizes"), realize(&translating_line(vec![])).expect("the line realizes"));
        for (linear, quadratic) in [(150.0, 250.0), (250.0, 150.0), (200.0, 200.0)] {
            let (one, other) = (CoolingLaw::Linear { rate: linear }, squared_at_two(quadratic));
            let both = thermal_rate(&thermal(&[one, other]), &hot);
            assert!((both / (linear + quadratic) - 1.0).abs() < 1.0e-14, "{linear} + {quadratic}: {both}");
            let alone = thermal(&[other]);
            let (at_two, at_one) = (thermal_rate(&alone, &hot), thermal_rate(&alone, &warm));
            assert!((at_two / quadratic - 1.0).abs() < 1.0e-14, "{quadratic} at p = 2: {at_two}");
            assert!((at_one / (0.5 * quadratic) - 1.0).abs() < 1.0e-14, "{quadratic} at p = 1: {at_one}");
        }
    }

    // two state-dependent laws add their rates cell by cell, each bound to its own coefficient.
    // on the line at p = 2 the pressure-squared rates 150 and 250 empty the reservoir at 400,
    // which a draw bound to the other law's coefficient misses (300 or 500); the equal rates 200
    // and 200 give the same 400 under either binding
    #[test]
    fn two_state_dependent_draws_add_their_rates() {
        let hot = UniformLine { gamma: 1.4, gas: GasState { density: 1.0, velocity: 0.5, pressure: 2.0 }, sources: vec![] };
        let hot = realize(&hot).expect("the line realizes");
        for (first, second) in [(150.0, 250.0), (250.0, 150.0), (200.0, 200.0)] {
            let both = thermal_rate(&thermal(&[squared_at_two(first), squared_at_two(second)]), &hot);
            assert!((both / (first + second) - 1.0).abs() < 1.0e-14, "{first} + {second}: {both}");
        }
    }

    // a state-dependent draw reports the largest rate over the cells, and a NaN at any cell stands
    // in it: a NaN pressure in the first or the last cell gives a NaN rate, and so does a zero
    // pressure in one cell, whose rate and thermal energy are both zero. the recovery admits
    // positive finite pressure alone, so a recovered state holds neither. a uniform law reads no
    // state and keeps its rate
    #[test]
    fn a_nan_or_zero_pressure_cell_gives_a_nan_state_rate() {
        let run = realize(&translating_line(vec![])).expect("the line realizes");
        let squared = thermal(&[pressure_squared_cooling(2.5)]);
        let linear = thermal(&[CoolingLaw::Linear { rate: 150.0 }]);
        let cells: Vec<[isize; 1]> = run.sim.geom.interior.iter().collect();
        let pre = run.sim.fields.prim.pre_field().expect("newtonian gas carries pressure");
        assert!(thermal_rate(&squared, &run).is_finite(), "premise: the seeded line gives a finite rate");
        for (ii, value) in [(0, f64::NAN), (cells.len() - 1, f64::NAN), (3, 0.0)] {
            pre.view_mut().set(cells[ii], value);
            assert!(thermal_rate(&squared, &run).is_nan(), "pressure {value} in cell {ii}");
            assert_eq!(thermal_rate(&linear, &run), 150.0, "pressure {value} in cell {ii}");
            pre.view_mut().set(cells[ii], 1.0);
        }
    }

    // a pressure-squared coefficient outside its range is refused at realization with the value
    // named
    #[test]
    fn a_pressure_squared_coefficient_outside_its_range_is_refused_at_realization() {
        for coefficient in [-1.0, f64::NAN, f64::INFINITY] {
            match realize(&translating_line(vec![Source::PressureSquaredCooling { coefficient }])) {
                Err(error @ ProblemError::SourceParameter(_)) => {
                    let prefix = format!("source parameter: the pressure-squared cooling coefficient is {coefficient};");
                    assert!(error.to_string().starts_with(&prefix), "{error}");
                }
                Err(other) => panic!("coefficient {coefficient} refused as {other:?}"),
                Ok(_) => panic!("coefficient {coefficient} realized"),
            }
        }
    }

    // a run drawing nothing on the thermal energy records no stage condition beside its step: the
    // free line, the line under gravity, and the line under a zero cooling rate
    #[test]
    fn a_run_without_a_thermal_draw_records_no_condition() {
        for sources in [vec![], vec![Source::UniformGravity { acceleration: 1.0 }], vec![Source::LinearCooling { rate: 0.0 }]] {
            let mut run = realize(&translating_line(sources.clone())).expect("the line realizes");
            run.advance_to(0.003).expect("the line advances");
            let step = run.timesteps().last().expect("one accepted step");
            assert!(step.conditions.as_slice().is_empty(), "{sources:?}: {:?}", step.conditions.as_slice());
            assert_eq!(processes(&step.candidates), ["wave speed"], "{sources:?}");
            assert_eq!((run.timesteps().steps_violating_conditions(), run.timesteps().steps_with_invalid_rates()), (0, 0), "{sources:?}");
        }
    }

    // the newtonian set states its limits with their processes, in the order its cfl folds them,
    // and their fold is the cfl bit for bit. the inviscid line states the wave speed alone; under
    // the viscosity nu = 0.5 the momentum-diffusion cap 0.1 dx^2 / nu follows it, lies below it,
    // and sets the cfl
    #[test]
    fn the_newtonian_limits_carry_their_processes_and_fold_to_the_cfl() {
        use crate::sim::substrate_seam::WithViscosity;
        let run = realize(&translating_line(vec![])).expect("the line realizes");
        let inviscid = run.kernels.cfl_candidates(&run.sim);
        assert_eq!(processes(&inviscid), ["wave speed"]);
        assert_eq!(inviscid.folded().map(f64::to_bits), Some(run.kernels.cfl(&run.sim).to_bits()));
        let viscous = run.sim.substrate().with_viscosity(0.5);
        let limits = viscous.cfl_candidates(&run.sim);
        assert_eq!(processes(&limits), ["wave speed", "viscosity"]);
        let [wave, viscosity] = limits.as_slice() else { unreachable!() };
        let dx = 1.0_f64 / 16.0;
        assert_eq!(viscosity.dt.to_bits(), (0.1 * dx * dx / 0.5).to_bits());
        assert!(viscosity.dt < wave.dt, "{viscosity:?} against {wave:?}");
        assert_eq!(viscous.cfl(&run.sim).to_bits(), viscosity.dt.to_bits());
    }
}
