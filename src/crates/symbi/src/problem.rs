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
// a source contribution reaches the engine through the source admission door
// every configured source passes: it is lowered to a declared `SourceSpec`
// and `AdmittedSources::admit_specs` holds the built program to that
// declaration on the regime before any step runs. a rejected contribution
// surfaces as `ProblemError::SourceRejected` at realization, and a parameter
// outside its law's range as `ProblemError::SourceParameter`.
//
// the slice covers a one-dimensional cartesian newtonian gas. every
// realized problem runs on the host through the same `evolve` loop the
// configured path drives.
//
// usage:
//   struct Sod;
//   impl Problem for Sod { ... }
//   let mut run = realize(&Sod)?;
//   run.advance_to(0.1)?;
//   let gas = run.state();
// =============================================================================

use symbi_algebra::Tensor;
use symbi_geometry::Cartesian;
use symbi_hydro::NEWTONIAN_SPEC;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::newtonian::Newtonian;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::state::Prim;
use symbi_source_compile::AdmittedSources;
use symbi_source_compile::source_spec::SourceSpec;
use symbi_xpu::{CpuSpace, HostMemory};

use crate::regimes::regime_substrate::SimSubstrate;
use crate::regimes::substrate_newton::AdiabaticSubstrateKernelSet;
use crate::sim::evolve::{KernelSet, evolve};
use crate::sim::state::{Boundaries as EngineBoundaries, BoundaryType, ConfigError, SimState};

mod cooling;
mod gravity;

use cooling::{linear_cooling_parameters, linear_cooling_specs};
use gravity::{uniform_gravity_parameters, uniform_gravity_specs};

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
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Source {
    /// a constant acceleration along the line: momentum gains
    /// `rho * acceleration`, energy gains `rho * v * acceleration`.
    UniformGravity { acceleration: f64 },
    /// the thermal energy per volume `e = p / (gamma - 1)` decays at the finite nonnegative
    /// `rate`: energy gains `-rate * e`; mass and momentum receive nothing.
    LinearCooling { rate: f64 },
}

/// a scientific problem: what the gas is, where it lives, how it starts,
/// what bounds it, and what acts on it.
pub trait Problem {
    fn regime(&self) -> Regime;
    fn geometry(&self) -> Geometry;
    fn boundaries(&self) -> Boundaries;
    fn initial_state(&self, cell: Cell) -> GasState;
    /// the source contributions; empty for a free gas.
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
    /// the slice carries at most one source contribution.
    TooManySources(usize),
    /// the engine failed while stepping.
    Engine(symbi_xpu::XpuError),
}

impl std::fmt::Display for ProblemError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Grid(e) => write!(f, "grid: {e:?}"),
            Self::SourceRejected(verdict) => write!(f, "source rejected: {verdict}"),
            Self::SourceParameter(reason) => write!(f, "source parameter: {reason}"),
            Self::TooManySources(n) => write!(f, "{n} sources; the slice admits at most one"),
            Self::Engine(e) => write!(f, "engine: {e:?}"),
        }
    }
}

impl std::error::Error for ProblemError {}

type Sim = SimState<Newtonian, 1, Cartesian, IdealGas<f64>, CpuSpace, HostMemory, f64>;
type Kernels = AdiabaticSubstrateKernelSet<HostMemory, f64, 1>;

/// a problem realized on the engine: the seeded state and the kernel set
/// that steps it.
pub struct Realized {
    sim: Sim,
    kernels: Kernels,
}

impl Realized {
    /// march the gas to time `t_final`.
    pub fn advance_to(&mut self, t_final: f64) -> Result<(), ProblemError> {
        evolve(&mut self.sim, &self.kernels, t_final).map_err(ProblemError::Engine)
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

    let sources = problem.sources();
    let kernels = match sources.as_slice() {
        [] => sim.substrate(),
        [Source::UniformGravity { acceleration }] => sim.substrate().with_runtime_source(
            admit(&uniform_gravity_specs())?,
            uniform_gravity_parameters(*acceleration),
        ),
        [Source::LinearCooling { rate }] => {
            let parameters =
                linear_cooling_parameters(*rate, gamma).map_err(ProblemError::SourceParameter)?;
            sim.substrate()
                .with_runtime_source(admit(&linear_cooling_specs())?, parameters)
        }
        more => return Err(ProblemError::TooManySources(more.len())),
    };
    // seeding writes the conserved fields; the recovery and ghost fill the march runs at its
    // entry give the primitives `state` reads before the first step
    kernels.c2p(&sim);
    kernels.ghost_fill(&sim);
    Ok(Realized { sim, kernels })
}

/// the contributions of one source, held to their declarations on the newtonian line.
fn admit(specs: &[SourceSpec]) -> Result<AdmittedSources, ProblemError> {
    let refs: Vec<&SourceSpec> = specs.iter().collect();
    AdmittedSources::admit_specs(&refs, &NEWTONIAN_SPEC, 1)
        .map_err(|verdict| ProblemError::SourceRejected(format!("{verdict:?}")))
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
    use super::gravity::GRAVITY_MOMENTUM;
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
        gas: GasState,
        sources: Vec<Source>,
    }

    impl Problem for UniformLine {
        fn regime(&self) -> Regime {
            Regime::newtonian(1.4)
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

    // the one-source restriction counts contributions of every kind
    #[test]
    fn cooling_beside_gravity_is_refused_by_the_count() {
        let line = UniformLine {
            gas: GasState::at_rest(1.0, 1.0),
            sources: vec![Source::UniformGravity { acceleration: G }, Source::LinearCooling { rate: 1.0 }],
        };
        assert!(matches!(realize(&line), Err(ProblemError::TooManySources(2))));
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

    // a second declared source is refused by the count of declarations, ahead of admission
    #[test]
    fn a_second_source_is_refused_at_realization() {
        match realize(&column(1.0, 2)) {
            Err(error @ ProblemError::TooManySources(2)) => {
                assert_eq!(error.to_string(), "2 sources; the slice admits at most one");
            }
            Err(other) => panic!("refused as {other:?}"),
            Ok(_) => panic!("two sources realized"),
        }
    }
}
