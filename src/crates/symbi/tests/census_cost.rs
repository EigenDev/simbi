// =============================================================================
// census_cost.rs
//
// what a census actually costs, as a fraction of the step it rides on.
//
// the cost is reported as a number, and the assertion is placed elsewhere: a wall-clock
// threshold is either so loose it stays silent or so tight it fails on another machine, and
// neither figure is something a run can be planned around.
//
// the asserted property is where the work lives: a registration whose accumulators all store one
// expression evaluates that expression once per cell, in one launch of the compiled map, and
// every accumulator receives its value. the gate reads the scalar form the map is compiled from,
// counts the map's launches and compares every accumulator's cell values against the product of
// the stored density and the cell volume.
//
// the time of a whole sample is reported beside it, split into the map and the exact segmented
// reduction, for 1, 2, 4, 8 and 16 accumulators. the reduction sums every accumulator exactly,
// so it grows with their count while the map stays flat; measured on 4096 cells (apple m4 pro,
// warmed, run alone):
//
//   accumulators   map ms          exact reduction ms   sample ms         (debug / release)
//    1             0.12 / 0.09     1.21 / 0.016          1.43 / 0.12
//    2             0.12 / 0.09     2.09 / 0.028          2.36 / 0.16
//    4             0.12 / 0.08     3.75 / 0.053          4.00 / 0.19
//    8             0.15 / 0.09     7.18 / 0.184          7.44 / 0.36
//   16             0.16 / 0.13    14.15 / 0.275         14.60 / 0.49
//
// the hydro step on the same grid takes 2.4 ms in debug and 0.9 to 1.3 ms in release, so a
// release sample taken at every step is 13% of the step with one accumulator and 35 to 54% with
// sixteen; a registration sampled every k-th step costs that fraction over k.
//
// a bound on the ratio of whole-sample times therefore measures the reduction: eight
// accumulators cost 5.05 to 5.14 times one in a debug build with the product evaluated once.
//
// two failure modes this measurement discriminates: a compiled map that re-runs the jit on every
// sample (4.3 ms per sample over 4096 cells, exceeding the step it observes), and a kernel cache
// keyed on the census name — unique within a run, and naturally reused across a parameter sweep in
// one process, so the second run is handed the first one's kernel.
// =============================================================================

use symbi::regimes::substrate_newton::AdiabaticSubstrateKernelSet;
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::newtonian::Newtonian;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::state::Prim;
use symbi_sim::census::{CensusEvaluator, RegisteredCensus};
use symbi_sim::substrate_seam::KernelSet;
use symbi_source_compile::CensusConfig;
use symbi_xpu::{CpuSpace, HostMemory};

type Sim = SimStateGeneric<Newtonian, 1, 1, Spherical, IdealGas<f64>, CpuSpace, HostMemory>;
use symbi_geometry::Spherical;

const N: usize = 4096;
const GAMMA: f64 = 5.0 / 3.0;

/// `n_values` accumulators over a single shared graph: each is the same `rho * dv` product
/// re-emitted, so the graph holds a constant size while the output count grows. that separation
/// is what the cost claim rests on.
fn census_with(n_values: usize) -> CensusConfig {
    let names: Vec<String> = (0..n_values).map(|k| format!("\"m{k}\"")).collect();
    let outs: Vec<String> = (0..n_values).map(|_| "2".to_string()).collect();
    CensusConfig::from_json(&format!(
        r#"{{
            "name": "cost", "op": "add", "axes": [],
            "value_names": [{}], "values": [{}], "params": [],
            "nodes": [
                {{"op": "VARIABLE_RHO"}},
                {{"op": "VARIABLE_DV"}},
                {{"op": "MULTIPLY", "left": 0, "right": 1}}
            ]
        }}"#,
        names.join(","),
        outs.join(",")
    ))
    .expect("census parses")
}

fn build() -> Sim {
    Sim::build(Newtonian, IdealGas { gamma: GAMMA }, Spherical)
        .cells([N])
        .origin([1.0])
        .spacing([0.001])
        .boundaries(Boundaries::uniform(BoundaryType::Outflow))
        .cfl(0.4)
        .allocate()
        .expect("sim")
        .set_initial(|x| {
            Prim::adiabatic(
                Density(1.0 + 0.2 * x[0].sin()),
                Tensor::new([0.0]),
                Pressure(0.5),
            )
        })
        .build()
}

fn sample_ms(n_values: usize, reps: usize) -> f64 {
    let sim = build();
    let sub =
        AdiabaticSubstrateKernelSet::<HostMemory, f64, 1>::new(GAMMA, 0.4, &sim.geom.allocated);
    sub.c2p(&sim.store);
    let mut sim = sim;
    sim.store.censuses.push(RegisteredCensus::new(
        CensusEvaluator::new(&census_with(n_values)).expect("census compiles"),
    ));
    // warm the compile cache and the pages before timing.
    symbi_substrate::census_sample::sample_censuses(&mut sim, Default::default());
    let t0 = std::time::Instant::now();
    for _ in 0..reps {
        symbi_substrate::census_sample::sample_censuses(&mut sim, Default::default());
    }
    t0.elapsed().as_secs_f64() * 1e3 / reps as f64
}

/// milliseconds per accepted hydro step on the same grid — the thing a census cost is a fraction
/// of. measured through the production driver so it carries the whole step: stages, flux, godunov,
/// recovery, boundaries.
fn hydro_step_ms(window: f64) -> f64 {
    use symbi_refinement::refinement::Hierarchy;
    let sim = build();
    let sub =
        AdiabaticSubstrateKernelSet::<HostMemory, f64, 1>::new(GAMMA, 0.4, &sim.geom.allocated);
    let mut hier = Hierarchy::single(sim, sub);
    // a warmup step pages the fields in and warms the dispatch caches, then the timed window is a
    // bounded slice of simulation time — the step count that falls out is whatever the cfl gives,
    // and dividing by it makes the result per-step regardless.
    hier.evolve(1.0e-9).expect("warmup step");
    let t_start = hier.levels[0].state.time;
    let n0 = hier.levels[0].state.iteration;
    let t0 = std::time::Instant::now();
    hier.evolve(t_start + window).expect("timed window");
    let taken = hier.levels[0].state.iteration - n0;
    assert!(taken > 0, "the hydro reference took no step");
    t0.elapsed().as_secs_f64() * 1e3 / taken as f64
}

#[test]
fn a_census_sample_is_a_fraction_of_the_step_it_rides_on() {
    // the census sample and the hydro step measured on one grid, in one profile, through the
    // production driver — so the two sides are commensurable.
    let census = sample_ms(1, 20);
    let step = hydro_step_ms(2.0e-3);
    let pct = 100.0 * census / step;
    println!(
        "[{} profile, {N} cells] hydro step {step:.4} ms, census sample {census:.4} ms => census \
         is {pct:.1}% of a step",
        if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        }
    );
    assert!(
        step > 0.0 && census > 0.0,
        "one of the two did not register on the clock"
    );
}

/// a state with `registrations` attached and its primitives recovered
fn registered(counts: &[usize]) -> Sim {
    let mut sim = build();
    let sub =
        AdiabaticSubstrateKernelSet::<HostMemory, f64, 1>::new(GAMMA, 0.4, &sim.geom.allocated);
    sub.c2p(&sim.store);
    for n_values in counts {
        sim.store.censuses.push(RegisteredCensus::new(
            CensusEvaluator::new(&census_with(*n_values)).expect("census compiles"),
        ));
    }
    sim
}

/// the count of `pattern` in the scalar form of a census map: its shared bindings and its writes
fn occurrences(lowered: &symbi_ir::passes::scalarize::KernelScalarized, pattern: &str) -> usize {
    format!("{:?} {:?}", lowered.body, lowered.outputs).matches(pattern).count()
}

/// the arithmetic the scalar form carries: every binary and unary operation, call and select
fn operations(lowered: &symbi_ir::passes::scalarize::KernelScalarized) -> usize {
    ["BinOp(", "UnaryOp(", "MethodCall", "FreeCall", "Select"].iter().map(|kind| occurrences(lowered, kind)).sum()
}

const DENSITY_PRODUCT: &str = "BinOp(Mul, Var(\"rho\")";

#[test]
fn accumulators_of_one_product_share_its_evaluation() {
    use symbi_substrate::regimes::substrate_kernels::census_compiled::{census_map_lowered, census_map_runs};
    // one accumulator and eight: the registrations at indices 0 and 1
    let mut sim = registered(&[1, 8]);
    // a census of the cell volume alone, the reference each product is checked against
    let volume = CensusConfig::from_json(
        r#"{"name": "volume", "op": "add", "axes": [], "value_names": ["v"], "values": [0], "params": [],
            "nodes": [{"op": "VARIABLE_DV"}]}"#,
    )
    .expect("census parses");
    sim.store.censuses.push(RegisteredCensus::new(CensusEvaluator::new(&volume).expect("census compiles")));

    // the scalar form the production map is compiled from, with and without the bucket write
    for write_segment in [false, true] {
        let one = census_map_lowered(&sim.store, &sim.store.censuses[0].evaluator, write_segment).expect("the map lowers");
        let eight = census_map_lowered(&sim.store, &sim.store.censuses[1].evaluator, write_segment).expect("the map lowers");
        let writes = 8 + usize::from(write_segment);
        assert_eq!(eight.outputs.len(), writes, "the eight-accumulator map writes {} outputs", eight.outputs.len());
        // the premise: the product is in the form at all, and the cell volume costs arithmetic
        assert_eq!(occurrences(&one, DENSITY_PRODUCT), 1, "the one-accumulator map carries no density product: {:?}", one.outputs);
        assert!(operations(&one) > 4, "the cell volume costs {} operations; the count comparison is empty", operations(&one));
        assert_eq!(
            occurrences(&eight, DENSITY_PRODUCT),
            1,
            "eight accumulators of one product carry it {} times in the map's scalar form",
            occurrences(&eight, DENSITY_PRODUCT)
        );
        assert_eq!(operations(&eight), operations(&one), "eight accumulators carry other arithmetic than one");
        let first = format!("{:?}", eight.outputs[0]);
        assert!(first.starts_with("Var("), "an accumulator write evaluates {first}; it reads the shared binding");
        assert!(eight.outputs[..8].iter().all(|out| format!("{out:?}") == first), "the eight writes read different values: {:?}", eight.outputs);
    }

    // one launch of the compiled map per registration per sample
    let before = census_map_runs();
    symbi_substrate::census_sample::sample_censuses(&mut sim, Default::default());
    let first_sample = census_map_runs() - before;
    symbi_substrate::census_sample::sample_censuses(&mut sim, Default::default());
    let second_sample = census_map_runs() - before - first_sample;
    assert_eq!((first_sample, second_sample), (3, 3), "three registrations launched the compiled map (first, second sample) times");

    // every accumulator of every cell holds the product of the stored density and the cell volume
    let scratch = |index: usize| sim.census_scratch_pooled(&sim.store.censuses, index).expect("a host store pools its census scratch");
    let (one, eight, volume) = (scratch(0), scratch(1), scratch(2));
    assert_eq!(eight.values.len(), 8);
    let mut cells = 0;
    for c in sim.geom.interior.iter() {
        let want = *sim.fields.prim.rho.view().at(c) * *volume.values[0].view().at(c);
        assert!(want > 0.0, "cell {c:?} holds the product {want}");
        assert_eq!(one.values[0].view().at(c).to_bits(), want.to_bits(), "the single accumulator at {c:?}");
        for (kk, values) in eight.values.iter().enumerate() {
            assert_eq!(values.view().at(c).to_bits(), want.to_bits(), "accumulator {kk} at {c:?}");
        }
        cells += 1;
    }
    assert_eq!(cells, N);
    // the eight sums are the single accumulator's sum
    let row = |index: usize| sim.store.censuses[index].history.values().to_vec();
    let single = row(0).last().copied().expect("a sample");
    let last_eight: Vec<u64> = row(1)[row(1).len() - 8..].iter().map(|v| v.to_bits()).collect();
    assert_eq!(last_eight, vec![single.to_bits(); 8], "the eight sums against the single accumulator's");
}

/// milliseconds of the compiled map, of the exact segmented reduction and of the whole sample for
/// `n_values` accumulators, each warmed and averaged over `reps`
fn split_ms(n_values: usize, reps: usize) -> (f64, f64, f64) {
    use symbi_substrate::regimes::substrate_kernels::census_compiled::census_map_compiled;
    let mut sim = registered(&[n_values]);
    symbi_substrate::census_sample::sample_censuses(&mut sim, Default::default());
    let timed = |work: &mut dyn FnMut()| {
        work();
        let t0 = std::time::Instant::now();
        for _ in 0..reps {
            work();
        }
        t0.elapsed().as_secs_f64() * 1e3 / reps as f64
    };
    let (map, reduction) = {
        let ev = &sim.store.censuses[0].evaluator;
        let scratch = sim.census_scratch_pooled(&sim.store.censuses, 0).expect("a host store pools its census scratch");
        let map = timed(&mut || {
            assert!(census_map_compiled(&sim.store, ev, &scratch.values, &scratch.segment, &scratch.widened_inputs, false), "the compiled map declined");
        });
        let values: Vec<_> = scratch.values.iter().collect();
        let reduction = timed(&mut || {
            let (sums, dropped) = symbi_exec::engine::field_segmented_sum_exact(&values, &scratch.segment, &sim.geom.interior, ev.spec().n_segments());
            assert!(dropped == 0 && sums.len() == n_values);
        });
        (map, reduction)
    };
    let sample = timed(&mut || symbi_substrate::census_sample::sample_censuses(&mut sim, Default::default()));
    (map, reduction, sample)
}

#[test]
fn the_census_sample_cost_by_accumulator_count() {
    let profile = if cfg!(debug_assertions) { "debug" } else { "release" };
    let step = hydro_step_ms(2.0e-3);
    println!("census over {N} cells [{profile} profile]; hydro step {step:.4} ms");
    for n_values in [1, 2, 4, 8, 16] {
        let (map, reduction, sample) = split_ms(n_values, 20);
        println!(
            "COST {profile} n={n_values}: map {map:.4} ms, exact reduction {reduction:.4} ms, sample {sample:.4} ms ({:.1}% of a step)",
            100.0 * sample / step
        );
        assert!(map > 0.0 && reduction > 0.0 && sample > 0.0, "a part of the sample of {n_values} accumulators did not register on the clock");
    }
}

#[test]
fn the_scratch_is_allocated_once_and_reused_across_samples() {
    // the artifacts of a census have a fixed shape for the life of a run — one full-grid field per
    // accumulator plus the bucket — so reallocating them per sample moves that memory for no
    // information. at three million cells with sixteen accumulators that is order 384 mb churned
    // per sample, which is the reason this is a gate and not a preference.
    //
    // identity rather than wall-clock: an allocator that happened to hand back the same pages would
    // make a timing threshold pass while the buffers were genuinely being rebuilt.
    let mut sim = build();
    let sub =
        AdiabaticSubstrateKernelSet::<HostMemory, f64, 1>::new(GAMMA, 0.4, &sim.geom.allocated);
    sub.c2p(&sim.store);
    sim.store.censuses.push(RegisteredCensus::new(
        CensusEvaluator::new(&census_with(3)).expect("census compiles"),
    ));

    let addr = |sim: &Sim| {
        let f = sim
            .census_scratch_pooled(&sim.store.censuses, 0)
            .expect("host-resident sim has pooled scratch");
        (
            f.values
                .iter()
                .map(|v| v.view().at([0]) as *const f64 as usize)
                .collect::<Vec<_>>(),
            f.segment.view().at([0]) as *const f64 as usize,
        )
    };

    symbi_substrate::census_sample::sample_censuses(&mut sim, Default::default());
    let first = addr(&sim);
    symbi_substrate::census_sample::sample_censuses(&mut sim, Default::default());
    let second = addr(&sim);
    assert_eq!(
        first, second,
        "the census scratch was reallocated between samples; its shape is fixed for the run, so \
         the buffers must persist"
    );
    assert_eq!(first.0.len(), 3, "one value buffer per accumulator");

    // the premise: a genuinely fresh allocation must be distinguishable from the pooled one, or
    // the equality above holds for reasons that have nothing to do with reuse.
    let fresh = sim
        .census_scratch(&sim.store.censuses[0].evaluator)
        .expect("host-resident sim allocates scratch");
    assert_ne!(
        fresh.segment.view().at([0]) as *const f64 as usize,
        first.1,
        "a freshly allocated scratch landed on the pooled buffer's address, so comparing addresses \
         cannot tell reuse from reallocation here"
    );
}

#[test]
fn a_reused_scratch_carries_nothing_from_the_previous_sample() {
    // the hazard reuse introduces. a fill that wrote only some cells would leave the rest holding
    // the previous sample's values and buckets, and the reduction would fold them again — a total
    // that is stale rather than wrong-shaped, so every downstream check still passes.
    let mut sim = build();
    let sub =
        AdiabaticSubstrateKernelSet::<HostMemory, f64, 1>::new(GAMMA, 0.4, &sim.geom.allocated);
    sub.c2p(&sim.store);
    sim.store.censuses.push(RegisteredCensus::new(
        CensusEvaluator::new(&census_with(1)).expect("census compiles"),
    ));

    symbi_substrate::census_sample::sample_censuses(&mut sim, Default::default());
    let before = sim.store.censuses[0].history.values()[0];

    // triple the density everywhere, so a sample that reflects the new state is exactly 3x and one
    // that reflects the stale scratch is unchanged. the two outcomes are 3x apart.
    for c in sim.geom.allocated.iter() {
        let rho = *sim.fields.prim.rho.view().at(c);
        sim.fields.prim.rho.view_mut().set(c, 3.0 * rho);
    }
    sim.time += 1.0;
    symbi_substrate::census_sample::sample_censuses(&mut sim, Default::default());
    let after = *sim.store.censuses[0]
        .history
        .values()
        .last()
        .expect("second sample");

    assert!(
        (after / before - 3.0).abs() < 1.0e-12,
        "the second sample is {after} against a first of {before} (ratio {:.6}); tripling the \
         density must triple the mass. a ratio of 1 means the reused scratch was never refilled",
        after / before
    );
}

#[test]
fn a_cell_that_becomes_covered_is_excluded_on_the_reused_scratch() {
    // the specific way a skip-based fill breaks under reuse. a covered cell belongs to the finer
    // level, so it must carry the exclusion marker — but if the fill skips it rather than marking
    // it, the scratch still holds the bucket that cell was assigned when it was a leaf, and the
    // reduction counts that volume on both levels. the total is wrong by exactly the refined
    // volume and otherwise entirely plausible.
    let mut sim = build();
    let sub =
        AdiabaticSubstrateKernelSet::<HostMemory, f64, 1>::new(GAMMA, 0.4, &sim.geom.allocated);
    sub.c2p(&sim.store);
    sim.store.censuses.push(RegisteredCensus::new(
        CensusEvaluator::new(&census_with(1)).expect("census compiles"),
    ));
    let sp = sim.geom.interior.spaces[0].clone();
    let mid = sp.lo + (sp.hi - sp.lo) / 2;
    let span = |lo, hi| {
        symbi_algebra::Domain::new([symbi_algebra::Space {
            name: sp.name,
            lo,
            hi,
        }])
    };

    // uncovered first, which is what leaves a live bucket in every cell of the scratch.
    let full =
        symbi_substrate::census_sample::level_partials(&sim, &sim.store.censuses, 0, None, None, Default::default(), sim.time);
    let half = span(mid, sp.hi);
    let masked = symbi_substrate::census_sample::level_partials(
        &sim,
        &sim.store.censuses,
        0,
        None,
        Some(&half),
        Default::default(),
        sim.time,
    );

    let (total, part) = (full[0].0[0], masked[0].0[0]);
    assert!(
        part < total * 0.999,
        "covering the outer half changed the total from {total} to {part}; on a reused scratch \
         those cells still hold the bucket they were assigned as leaves"
    );

    // and the complement closes it: the two halves must sum back to the whole, so the masked
    // sample dropped exactly the covered volume rather than an arbitrary amount.
    let outer = span(sp.lo, mid);
    let other = symbi_substrate::census_sample::level_partials(
        &sim,
        &sim.store.censuses,
        0,
        None,
        Some(&outer),
        Default::default(),
        sim.time,
    );
    let sum = part + other[0].0[0];
    assert!(
        (sum / total - 1.0).abs() < 1.0e-12,
        "the two complementary coverings sum to {sum}, not the uncovered total {total}"
    );
}
