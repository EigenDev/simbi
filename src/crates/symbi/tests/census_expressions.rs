// =============================================================================
// census_expressions.rs
//
// the user-facing half of a binned reduction: a census whose bin axes and accumulators
// are expressions, lowered from the serialized wire form the python front door emits and
// compiled through the same path a source term takes.
//
// what these gates establish:
//   - the cell-volume leaf resolves to the block geometry's lab-frame measure, so
//     `density * cell_volume` summed over a spherical grid is the conservation
//     diagnostic's total mass. this is the dV leaf's only binding, and the spherical
//     r^2 dr measure is what makes the check non-vacuous.
//   - an accumulator can reconstruct a conserved quantity from primitives — the
//     energy census below is p/(gamma-1) + rho v^2/2, written as a dag.
//   - the bin axes and the values share one graph, so a coordinate used by both is
//     evaluated once.
//   - a cell outside the bin edges, and a ghost cell, are excluded distinctly.
// =============================================================================

use symbi::regimes::substrate_gpu::field_segmented_reduce;
use symbi::regimes::substrate_newton::AdiabaticSubstrateKernelSet;
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_geometry::{Cartesian, Spherical};
use symbi_hydro::eos::IdealGas;
use symbi_hydro::newtonian::Newtonian;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::state::Prim;
use symbi_sim::census::{CensusEvaluator, SEGMENT_EXCLUDED_OFFSET};
use symbi_sim::substrate_seam::KernelSet;
use symbi_source_compile::CensusConfig;
use symbi_xpu::{CpuSpace, HostMemory};

type SimSph = SimState<Newtonian, 1, Spherical, IdealGas<f64>, CpuSpace, HostMemory>;
type SimCart = SimState<Newtonian, 1, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>;

const GAMMA: f64 = 1.4;
const N: usize = 256;
const R_LO: f64 = 0.5;
const R_HI: f64 = 4.5;
const DR: f64 = (R_HI - R_LO) / N as f64;

/// a steeply falling atmosphere: the density spans orders of magnitude across the shell
/// while the cell volume grows as r^2, so the two weightings pull in opposite directions
/// so only the correct measure lands on the right total; a wrong one misses by orders.
fn density_at(r: f64) -> f64 {
    r.powi(-3)
}

fn pressure_at(r: f64) -> f64 {
    0.1 * density_at(r)
}

fn build_sim() -> SimSph {
    let sim = SimSph::build(Newtonian, IdealGas { gamma: GAMMA }, Spherical)
        .cells([N])
        .origin([R_LO])
        .spacing([DR])
        .boundaries(Boundaries::uniform(BoundaryType::Outflow))
        .allocate()
        .expect("spherical sim construction failed")
        .set_initial(|x| {
            Prim::adiabatic(
                Density(density_at(x[0])),
                Tensor::new([0.0]),
                Pressure(pressure_at(x[0])),
            )
        })
        .build();
    // seeding writes the conserved state; the primitives a census reads are produced by
    // the conserved-to-primitive recovery, which the evolve loop runs each stage. recover
    // once here so the sampled state is the live one a census sees in production.
    let sub =
        AdiabaticSubstrateKernelSet::<HostMemory, f64, 1>::new(GAMMA, 0.4, &sim.geom.allocated);
    sub.c2p(&sim.store);
    sim
}

/// the mass census: one accumulator, `rho * dv`, no bin axes.
fn mass_census() -> CensusConfig {
    CensusConfig::from_json(
        r#"{
            "name": "conservation",
            "axes": [],
            "values": [2],
            "value_names": ["mass"],
            "op": "add",
            "params": [],
            "nodes": [
                {"op": "VARIABLE_RHO"},
                {"op": "VARIABLE_DV"},
                {"op": "MULTIPLY", "left": 0, "right": 1}
            ]
        }"#,
    )
    .expect("census config parses")
}

#[test]
fn a_mass_expression_census_reproduces_the_conservation_diagnostic() {
    // the dV leaf's binding, end to end: `density * cell_volume` accumulated over a
    // spherical grid reproduces the conservation diagnostic's total mass exactly.
    let sim = build_sim();
    let diag = sim.conservation_diag().expect("conservation diagnostic");

    let ev = CensusEvaluator::new(&mass_census()).expect("census compiles");
    assert_eq!(ev.spec().n_segments(), 1, "no axes means one bucket");
    assert!(
        ev.params_for().iter().any(|p| p == "dv"),
        "the census must declare the cell-volume leaf, else it is not weighting by the measure"
    );

    let fields = sim.census_fields(&ev, None).expect("host-resident sim");
    let refs: Vec<_> = fields.values.iter().collect();
    let census = field_segmented_reduce(
        &refs,
        &fields.segment,
        &sim.geom.interior,
        ev.spec().n_segments(),
        ev.spec().op(),
    );

    assert_eq!(census.dropped, 0, "a census with no axes drops nothing");
    let tol = 1.0e-12 * diag.mass.abs();
    assert!(
        (census.values[0] - diag.mass).abs() <= tol,
        "expression census mass {:e} != conservation diagnostic {:e}",
        census.values[0],
        diag.mass
    );

    // non-vacuity: on this r^2 grid an unweighted sum is a different number, so the
    // agreement above is a statement about the measure and not about a flat geometry.
    let unweighted: f64 = sim
        .geom
        .interior
        .iter()
        .map(|c| *sim.fields.prim.rho.view().at(c))
        .sum();
    assert!(
        (unweighted - diag.mass).abs() > 0.1 * diag.mass.abs(),
        "the r^2 measure must matter here (unweighted {unweighted:e} vs weighted {:e})",
        diag.mass
    );
}

#[test]
fn an_accumulator_can_reconstruct_the_conserved_energy_from_primitives() {
    // the census leaves are the primitives, so an extensive conserved total is written as
    // the expression that defines it: E = p/(gamma-1) + rho v^2 / 2, times the measure.
    // this is what makes the mechanism a language rather than a fixed set of diagnostics.
    let sim = build_sim();
    let diag = sim.conservation_diag().expect("conservation diagnostic");
    let diag_energy = diag.energy.expect("Newtonian carries an energy equation");

    let cfg = CensusConfig::from_json(
        r#"{
            "name": "energy",
            "axes": [],
            "values": [11],
            "value_names": ["energy"],
            "op": "add",
            "params": [0.4],
            "nodes": [
                {"op": "VARIABLE_PRESSURE"},
                {"op": "PARAMETER", "param_idx": 0},
                {"op": "DIVIDE", "left": 0, "right": 1},
                {"op": "VARIABLE_RHO"},
                {"op": "VARIABLE_VEL1"},
                {"op": "MULTIPLY", "left": 4, "right": 4},
                {"op": "MULTIPLY", "left": 3, "right": 5},
                {"op": "CONSTANT", "value": 0.5},
                {"op": "MULTIPLY", "left": 7, "right": 6},
                {"op": "ADD", "left": 2, "right": 8},
                {"op": "VARIABLE_DV"},
                {"op": "MULTIPLY", "left": 9, "right": 10}
            ]
        }"#,
    )
    .expect("census config parses");

    let ev = CensusEvaluator::new(&cfg).expect("census compiles");
    let fields = sim.census_fields(&ev, None).expect("host-resident sim");
    let refs: Vec<_> = fields.values.iter().collect();
    let census = field_segmented_reduce(
        &refs,
        &fields.segment,
        &sim.geom.interior,
        ev.spec().n_segments(),
        ev.spec().op(),
    );

    let tol = 1.0e-12 * diag_energy.abs();
    assert!(
        (census.values[0] - diag_energy).abs() <= tol,
        "reconstructed energy {:e} != conservation diagnostic {:e}",
        census.values[0],
        diag_energy
    );
}

#[test]
fn a_binned_expression_census_partitions_the_total() {
    // a radial axis and a mass accumulator sharing one dag. the shells must sum back to
    // the global total, which is the check that catches a bucket assignment that
    // double-counts or loses cells.
    let sim = build_sim();
    let diag = sim.conservation_diag().expect("conservation diagnostic");

    let cfg = CensusConfig::from_json(
        r#"{
            "name": "shells",
            "axes": [{"name": "r", "expr": 0, "edges": [0.5, 1.0, 2.0, 3.0, 4.5]}],
            "values": [3],
            "value_names": ["mass"],
            "op": "add",
            "params": [],
            "nodes": [
                {"op": "VARIABLE_X1"},
                {"op": "VARIABLE_RHO"},
                {"op": "VARIABLE_DV"},
                {"op": "MULTIPLY", "left": 1, "right": 2}
            ]
        }"#,
    )
    .expect("census config parses");

    let ev = CensusEvaluator::new(&cfg).expect("census compiles");
    assert_eq!(ev.spec().n_segments(), 4, "four shells from five edges");

    let fields = sim.census_fields(&ev, None).expect("host-resident sim");
    let refs: Vec<_> = fields.values.iter().collect();
    let census = field_segmented_reduce(
        &refs,
        &fields.segment,
        &sim.geom.interior,
        ev.spec().n_segments(),
        ev.spec().op(),
    );

    assert_eq!(
        census.dropped, 0,
        "the shell edges span the domain, so no interior cell is outside the binning"
    );
    for (s, v) in census.values.iter().enumerate() {
        assert!(
            *v > 0.0,
            "shell {s} is empty; the binning does not tile the gas"
        );
    }
    // the shells fall off steeply, so the inner one must dominate — a binning that
    // scattered cells into the wrong shells could still sum correctly.
    assert!(
        census.values[0] > census.values[3],
        "an r^-3 atmosphere puts more mass in the inner shell than the outer one"
    );

    let binned: f64 = census.values.iter().sum();
    let tol = 1.0e-12 * diag.mass.abs();
    assert!(
        (binned - diag.mass).abs() <= tol,
        "shell masses sum to {binned:e}, global total is {:e}",
        diag.mass
    );
}

#[test]
fn ghost_cells_are_excluded_rather_than_binned() {
    // a ghost cell holds halo state rather than physical gas, so it carries the excluded
    // marker, which is distinct from the marker for a cell that was to be reduced and fell
    // outside the edges — otherwise the halo would be reported as a shortfall of the binning.
    let sim = build_sim();
    let ev = CensusEvaluator::new(&mass_census()).expect("census compiles");
    let fields = sim.census_fields(&ev, None).expect("host-resident sim");

    let interior: std::collections::HashSet<[isize; 1]> = sim.geom.interior.iter().collect();
    let mut n_ghost = 0usize;
    for c in sim.geom.allocated.iter() {
        let seg = *fields.segment.view().at(c);
        if interior.contains(&c) {
            assert_eq!(
                seg, 0.0,
                "an interior cell bins into the single bucket at {c:?}"
            );
        } else {
            n_ghost += 1;
            // the excluded marker sits past the last bucket and past the outside-the-edges
            // marker: a ghost sits outside the reduction entirely, which is a stronger
            // statement than gas that failed to bin.
            let excluded = (ev.spec().n_segments() + SEGMENT_EXCLUDED_OFFSET as usize) as f64;
            assert_eq!(seg, excluded, "ghost cell {c:?} must be excluded");
            assert!(
                seg > ev.spec().n_segments() as f64,
                "the excluded marker must sit strictly above the dropped marker, else a ghost \
                 would be counted as a cell that fell outside the bin edges"
            );
        }
    }
    assert!(
        n_ghost > 0,
        "the grid must have a halo for this to mean anything"
    );
}

#[test]
fn a_census_sampled_before_the_recovery_fails_loudly() {
    // seeding writes the conserved state; the primitives a census reads come from the
    // conserved-to-primitive recovery. sampling before that ran would report a total
    // mass of zero with no complaint, which reads as physics rather than as a mistake.
    let sim = SimSph::build(Newtonian, IdealGas { gamma: GAMMA }, Spherical)
        .cells([N])
        .origin([R_LO])
        .spacing([DR])
        .boundaries(Boundaries::uniform(BoundaryType::Outflow))
        .allocate()
        .expect("spherical sim construction failed")
        .set_initial(|x| {
            Prim::adiabatic(
                Density(density_at(x[0])),
                Tensor::new([0.0]),
                Pressure(pressure_at(x[0])),
            )
        })
        .build();
    assert!(
        !sim.store.has_recovered_primitives(),
        "a freshly seeded store has not recovered its primitives"
    );

    let ev = CensusEvaluator::new(&mass_census()).expect("census compiles");
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        sim.census_fields(&ev, None)
    }))
    .is_err();
    assert!(
        panicked,
        "sampling before the recovery must fail loudly, not report zeros"
    );

    // and after the recovery the same census samples normally.
    let sub =
        AdiabaticSubstrateKernelSet::<HostMemory, f64, 1>::new(GAMMA, 0.4, &sim.geom.allocated);
    sub.c2p(&sim.store);
    assert!(sim.store.has_recovered_primitives());
    assert!(sim.census_fields(&ev, None).is_some());
}

#[test]
fn a_forward_referencing_dag_is_refused_with_a_readable_error() {
    // the wire format is a topologically ordered dag. a node whose operand comes later is
    // malformed, and it must be reported against the config rather than surfacing as an
    // out-of-bounds inside a graph pass, where nothing points back at the cause.
    let cfg = CensusConfig::from_json(
        r#"{
            "name": "bad", "axes": [], "values": [0], "value_names": ["v"],
            "op": "add", "params": [],
            "nodes": [
                {"op": "MULTIPLY", "left": 1, "right": 2},
                {"op": "VARIABLE_RHO"},
                {"op": "VARIABLE_DV"}
            ]
        }"#,
    )
    .expect("census config parses as json");
    // CensusEvaluator holds compiled kernels and omits Debug, so the error is matched out by hand.
    let err = match CensusEvaluator::new(&cfg) {
        Err(e) => e,
        Ok(_) => panic!("a forward reference must be refused"),
    };
    assert!(
        err.contains("topologically ordered"),
        "the error must name the ordering rule, got: {err}"
    );
}

#[test]
fn a_census_reading_pressure_is_refused_on_a_regime_without_one() {
    // an isothermal regime carries no pressure field. reading `pre` there would silently
    // accumulate zeros, which is a wrong answer rather than a missing one.
    use symbi_hydro::energy::IsoModel;
    use symbi_hydro::eos::Isothermal;
    use symbi_hydro::isothermal::IsoNewtonian;
    use symbi_hydro::state::PrimG;

    type SimIso = SimState<IsoNewtonian, 1, Spherical, Isothermal<f64>, CpuSpace, HostMemory>;
    let sim = SimIso::build(IsoNewtonian, Isothermal { cs: 1.0 }, Spherical)
        .cells([N])
        .origin([R_LO])
        .spacing([DR])
        .boundaries(Boundaries::uniform(BoundaryType::Outflow))
        .allocate()
        .expect("iso sim construction failed")
        .set_initial(|x| {
            PrimG::<f64, 1, IsoModel>::isothermal(Density(density_at(x[0])), Tensor::new([0.0]))
        })
        .build();

    let cfg = CensusConfig::from_json(
        r#"{
            "name": "thermal", "axes": [], "values": [2], "value_names": ["p_dv"],
            "op": "add", "params": [],
            "nodes": [
                {"op": "VARIABLE_PRESSURE"},
                {"op": "VARIABLE_DV"},
                {"op": "MULTIPLY", "left": 0, "right": 1}
            ]
        }"#,
    )
    .expect("census config parses");
    let ev = CensusEvaluator::new(&cfg).expect("census compiles");
    assert!(ev.reads_pressure());

    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        sim.census_fields(&ev, None)
    }))
    .is_err();
    assert!(
        panicked,
        "a census reading pressure on an isothermal regime must fail loudly, not read zeros"
    );
}

#[test]
fn a_covered_region_is_excluded_so_a_refined_grid_counts_it_once() {
    // the leaf predicate. on a refined hierarchy the coarse cells a finer level resolves are
    // not the coarse level's to count: the finer level contributes the same physical volume at
    // its own resolution. counting both inflates every extensive total by exactly the refined
    // volume — smooth, positive, of the right order, and wrong.
    //
    // exercised here on a single store by handing the same census a covered region directly, which
    // isolates the predicate from the hierarchy's level bookkeeping.
    let sim = build_sim();
    let ev = CensusEvaluator::new(&mass_census()).expect("census compiles");

    let total = |covered: Option<&symbi_algebra::Domain<1>>| {
        let fields = sim.census_fields(&ev, covered).expect("host-resident sim");
        let refs: Vec<_> = fields.values.iter().collect();
        field_segmented_reduce(
            &refs,
            &fields.segment,
            &sim.geom.interior,
            ev.spec().n_segments(),
            ev.spec().op(),
        )
        .values[0]
    };

    let whole = total(None);
    // cover the inner half of the interior.
    let sp = &sim.geom.interior.spaces[0];
    let mid = sp.lo + (sp.hi - sp.lo) / 2;
    let covered = symbi_algebra::Domain::new([symbi_algebra::Space {
        name: sp.name,
        lo: sp.lo,
        hi: mid,
    }]);
    let leaves = total(Some(&covered));

    // the premise: the covered region must actually hold mass, or excluding it proves nothing.
    assert!(
        whole > 0.0 && leaves > 0.0,
        "degenerate totals (whole {whole:e}, leaves {leaves:e})"
    );
    assert!(
        leaves < 0.99 * whole,
        "excluding half the interior did not reduce the total ({leaves:e} vs {whole:e}); the \
         covered region is not being skipped, so a refined run would count it twice"
    );

    // and the split is exact: what the covered region holds plus what the leaves hold is the
    // whole. a predicate that dropped or duplicated a cell at the boundary would miss this.
    let complement = symbi_algebra::Domain::new([symbi_algebra::Space {
        name: sp.name,
        lo: mid,
        hi: sp.hi,
    }]);
    let inner = total(Some(&complement));
    assert!(
        (inner + leaves - whole).abs() <= 1.0e-12 * whole,
        "the covered and leaf halves do not partition the total: {inner:e} + {leaves:e} != {whole:e}"
    );
}

/// the atmosphere on a cartesian line over the same span, where a cell's centroid is its midpoint
/// on both engines, so a comparison of them measures the ops alone
fn build_cartesian_sim() -> SimCart {
    let sim = SimCart::build(Newtonian, IdealGas { gamma: GAMMA }, Cartesian)
        .cells([N])
        .origin([R_LO])
        .spacing([DR])
        .boundaries(Boundaries::uniform(BoundaryType::Outflow))
        .allocate()
        .expect("cartesian sim construction failed")
        .set_initial(|x| Prim::adiabatic(Density(density_at(x[0])), Tensor::new([0.0]), Pressure(pressure_at(x[0]))))
        .build();
    let sub = AdiabaticSubstrateKernelSet::<HostMemory, f64, 1>::new(GAMMA, 0.4, &sim.geom.allocated);
    sub.c2p(&sim.store);
    sim
}

/// a census of signs and truncated remainders: the compiled map, the one tiles and workers run,
/// writes every accumulator cell bit for bit as the per-cell interpreter does. the signs meet
/// both zeros (the gas is at rest, so `-v` is a negative zero) and the remainders take dividends
/// of either sign and a zero divisor
#[test]
fn a_census_of_signs_and_remainders_compiles_to_the_interpreters_values() {
    let sim = build_cartesian_sim();
    let cfg = CensusConfig::from_json(
        r#"{
            "name": "signs",
            "axes": [],
            "values": [3, 7, 10, 12],
            "value_names": ["side", "phase", "rest", "undefined"],
            "op": "add",
            "params": [],
            "nodes": [
                {"op": "VARIABLE_X1"},
                {"op": "CONSTANT", "value": 2.0},
                {"op": "SUBTRACT", "left": 0, "right": 1},
                {"op": "SGN", "left": 2},
                {"op": "CONSTANT", "value": 0.37},
                {"op": "CONSTANT", "value": 2.5},
                {"op": "SUBTRACT", "left": 0, "right": 5},
                {"op": "MOD", "left": 6, "right": 4},
                {"op": "VARIABLE_VEL1"},
                {"op": "NEG", "left": 8},
                {"op": "SGN", "left": 9},
                {"op": "CONSTANT", "value": 0.0},
                {"op": "MOD", "left": 0, "right": 11}
            ]
        }"#,
    )
    .expect("census config parses");
    let ev = CensusEvaluator::new(&cfg).expect("census compiles");
    ev.lower().expect("signs and remainders lower to a compiled map");
    let interpreted = sim.census_fields(&ev, None).expect("host-resident sim");
    let compiled = sim.store.census_scratch(&ev).expect("host-resident sim");
    assert!(
        symbi::regimes::substrate_kernels::census_compiled::census_map_compiled(&sim.store, &ev, &compiled.values, &compiled.segment, &compiled.widened_inputs, true),
        "the compiled map declined the census"
    );
    let (mut negative, mut positive, mut zero) = (0, 0, 0);
    for c in sim.geom.interior.iter() {
        for (k, (want, got)) in interpreted.values.iter().zip(&compiled.values).enumerate() {
            let (want, got) = (*want.view().at(c), *got.view().at(c));
            assert_eq!(got.to_bits(), want.to_bits(), "value {k} at {c:?}: interpreted {want} compiled {got}");
        }
        let phase = *interpreted.values[1].view().at(c);
        match phase.partial_cmp(&0.0) {
            Some(std::cmp::Ordering::Less) => negative += 1,
            Some(std::cmp::Ordering::Greater) => positive += 1,
            _ => zero += 1,
        }
        assert_eq!(*interpreted.values[2].view().at(c), 0.0, "the sign of a resting gas");
        assert!(interpreted.values[3].view().at(c).is_nan(), "a remainder by zero");
    }
    assert!(negative > 0 && positive > 0, "the remainders take one sign ({negative} below, {positive} above, {zero} zero); the gate is vacuous");
}

/// every expression op compiles into the census map and evaluates there bit for bit as the
/// interpreter does: a census that constructs runs compiled, the form tiles and workers sample.
/// each op takes arguments inside its domain; the comparisons and logic select between two
/// constants, as a census accumulates scalars
#[test]
fn every_expression_op_compiles_into_the_census_map_as_the_interpreter_evaluates_it() {
    let sim = build_cartesian_sim();
    let mut nodes: Vec<String> = Vec::new();
    let mut push = |node: String| -> usize {
        nodes.push(node);
        nodes.len() - 1
    };
    let x = push(r#"{"op": "VARIABLE_X1"}"#.into());
    let rho = push(r#"{"op": "VARIABLE_RHO"}"#.into());
    let pre = push(r#"{"op": "VARIABLE_PRESSURE"}"#.into());
    let vel = push(r#"{"op": "VARIABLE_VEL1"}"#.into());
    let dv = push(r#"{"op": "VARIABLE_DV"}"#.into());
    let t = push(r#"{"op": "VARIABLE_T"}"#.into());
    let p0 = push(r#"{"op": "PARAMETER", "param_idx": 0}"#.into());
    let c = |v: f64| format!(r#"{{"op": "CONSTANT", "value": {v:?}}}"#);
    let (fifth, one, zero, two) = (push(c(0.2)), push(c(1.0)), push(c(0.0)), push(c(2.5)));
    let un = |op: &str, a: usize| format!(r#"{{"op": "{op}", "left": {a}}}"#);
    let bin = |op: &str, a: usize, b: usize| format!(r#"{{"op": "{op}", "left": {a}, "right": {b}}}"#);
    // u in (0.1, 0.9) for the inverse trigonometric and hyperbolic ops; w = x + 1 > 1 for acosh
    let u = push(bin("MULTIPLY", x, fifth));
    let w = push(bin("ADD", x, one));
    let mut values: Vec<usize> = vec![x, rho, pre, vel, dv, t, p0];
    for op in ["ADD", "SUBTRACT", "MULTIPLY", "DIVIDE", "POW", "MIN", "MAX", "MOD", "ATAN2"] {
        values.push(push(bin(op, x, two)));
    }
    for op in ["NEG", "LOG", "LOG10", "ABS", "SIN", "COS", "TAN", "ATAN", "EXP", "SQRT", "SINH", "COSH", "TANH", "ASINH", "CEIL", "FLOOR", "SGN"] {
        values.push(push(un(op, x)));
    }
    for op in ["ASIN", "ACOS", "ATANH"] {
        values.push(push(un(op, u)));
    }
    values.push(push(un("ACOSH", w)));
    let gt = push(bin("GT", x, two));
    let lt = push(bin("LT", x, two));
    let masks = [
        gt,
        lt,
        push(bin("GE", x, two)),
        push(bin("LE", x, two)),
        push(bin("EQ", x, x)),
        push(bin("AND", gt, lt)),
        push(bin("OR", gt, lt)),
        push(un("NOT", gt)),
    ];
    for m in masks {
        values.push(push(format!(r#"{{"op": "IF_THEN_ELSE", "condition": {m}, "true_case": {one}, "false_case": {zero}}}"#)));
    }
    let names: Vec<String> = (0..values.len()).map(|k| format!("\"v{k}\"")).collect();
    let json = format!(
        r#"{{"name": "every_op", "axes": [], "values": {values:?}, "value_names": [{}], "op": "add", "params": [0.75], "nodes": [{}]}}"#,
        names.join(", "),
        nodes.join(", ")
    );
    let cfg = CensusConfig::from_json(&json).expect("census config parses");
    let ev = CensusEvaluator::new(&cfg).expect("census compiles");
    let interpreted = sim.census_fields(&ev, None).expect("host-resident sim");
    let compiled = sim.store.census_scratch(&ev).expect("host-resident sim");
    assert!(
        symbi::regimes::substrate_kernels::census_compiled::census_map_compiled(&sim.store, &ev, &compiled.values, &compiled.segment, &compiled.widened_inputs, true),
        "the compiled map declined a census of every op"
    );
    for c in sim.geom.interior.iter() {
        for (k, (want, got)) in interpreted.values.iter().zip(&compiled.values).enumerate() {
            let (want, got) = (*want.view().at(c), *got.view().at(c));
            assert_eq!(got.to_bits(), want.to_bits(), "value {k} at {c:?}: interpreted {want} compiled {got}");
        }
    }
}
