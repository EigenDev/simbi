// =============================================================================
// census_field_precision.rs
//
// a census of single-precision fields is the census of the stored values, each
// widened exactly to f64 where the census reads it: the expressions, the
// comparisons against the bin edges and the accumulators run in f64.
// a relativistic MHD plane holds, in single precision, densities placed on the
// two representable f32 values around every interior edge of a density axis,
// each edge a quarter of the way from the lower value to the upper; a second
// store holds the same values in double precision. on both stores:
// - the count per density bin, the summed product of density and pressure and
//   the largest product per bin are equal bit for bit
// - the counts are the ones a host count of the widened values against the f64
//   edges gives, and differ from the count against the edges rounded to f32
// - the largest product is the f64 product of the widened operands, which no
//   f32 product of the stored values equals
// - a census whose axis lies outside the stored values counts every cell
//   dropped on both stores
// - the widened copies of the fields the census reads are allocated at the
//   first sample and rewritten in place by every later one; a store of f64
//   fields holds none
//
// run: cargo test -p symbi --test census_field_precision
// =============================================================================
use symbi::prelude::SimSubstrate;
use symbi::sim::evolve::KernelSet;
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_geometry::Cartesian;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::mhd_state::MhdPrim;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::rmhd::Rmhd;
use symbi_hydro::state::Prim;
use symbi_sim::census::{CensusEvaluator, RegisteredCensus};
use symbi_source_compile::CensusConfig;
use symbi_xpu::{CpuSpace, HostMemory};

type Single = SimStateGeneric<Rmhd, 2, 3, Cartesian, IdealGas<f32>, CpuSpace, HostMemory, f32>;
type Double = SimStateGeneric<Rmhd, 2, 3, Cartesian, IdealGas<f64>, CpuSpace, HostMemory, f64>;

const N: [usize; 2] = [16, 12];
const BINS: usize = 6;

/// the f32 value an interior edge sits just above: 1, 1.25, ...
fn below_edge(kk: usize) -> f32 {
    1.0 + 0.25 * kk as f32
}

/// the next f32 above `x`
fn up(x: f32) -> f32 {
    f32::from_bits(x.to_bits() + 1)
}

/// the edges of the density axis: an outer pair around every stored value, and each interior
/// edge a quarter of the way from an f32 value to the next, so the edge rounds to the lower
/// value in f32 and lies above it in f64
fn edges() -> Vec<f64> {
    let mut all = vec![0.5];
    all.extend((0..BINS - 1).map(|kk| {
        let (lo, hi) = (below_edge(kk) as f64, up(below_edge(kk)) as f64);
        lo + 0.25 * (hi - lo)
    }));
    all.push(4.0);
    all
}

/// the stored density of interior cell `flat`: the value below an interior edge or the one above
fn stored_density(flat: usize) -> f32 {
    let base = below_edge(flat % (BINS - 1));
    if (flat / (BINS - 1)) % 2 == 0 { base } else { up(base) }
}

/// the stored pressure of interior cell `flat`, a value whose product with the density carries
/// more significant bits than an f32 holds
fn stored_pressure(flat: usize) -> f32 {
    0.3 + 0.01 * (flat % 37) as f32
}

fn flat_of(sim_lo: [isize; 2], c: [isize; 2]) -> usize {
    (c[0] - sim_lo[0]) as usize + N[0] * (c[1] - sim_lo[1]) as usize
}

macro_rules! plane {
    ($name:ident, $sim:ty, $s:ty) => {
        fn $name() -> $sim {
            let sim = <$sim>::build(Rmhd, IdealGas { gamma: 5.0 / 3.0 }, Cartesian)
                .cells(N)
                .spacing([1.0 / N[0] as f64, 1.0 / N[1] as f64])
                .boundaries(Boundaries::uniform(BoundaryType::Periodic))
                .allocate()
                .expect("a periodic plane")
                .set_initial(|_| MhdPrim::new(Prim::adiabatic(Density(1.0), Tensor::new([0.0, 0.0, 0.0]), Pressure(1.0)), Tensor::new([0.1, 0.1, 0.1])))
                .seed_faces(|_, _| 0.1)
                .build();
            let low = [sim.geom.interior.spaces[0].lo, sim.geom.interior.spaces[1].lo];
            let pressure = sim.fields.prim.pre_field().expect("an energy regime");
            for c in sim.geom.interior.iter() {
                let flat = flat_of(low, c);
                sim.fields.prim.rho.set(c, <$s>::from(stored_density(flat)));
                pressure.set(c, <$s>::from(stored_pressure(flat)));
            }
            sim
        }
    };
}

plane!(single, Single, f32);
plane!(double, Double, f64);

fn registered(json: &str) -> RegisteredCensus {
    let cfg = CensusConfig::from_json(json).expect("the census wire");
    RegisteredCensus::new(CensusEvaluator::new(&cfg).expect("the census compiles"))
}

fn edge_list(edges: &[f64]) -> String {
    edges.iter().map(|e| format!("{e:?}")).collect::<Vec<_>>().join(",")
}

/// the count and the summed density-pressure product per density bin, and the largest product
fn censuses(edges: &[f64]) -> Vec<RegisteredCensus> {
    let nodes = r#"[{"op":"VARIABLE_RHO"},{"op":"VARIABLE_PRESSURE"},{"op":"MULTIPLY","left":0,"right":1},{"op":"CONSTANT","value":1.0}]"#;
    let axes = format!(r#"[{{"name":"rho","expr":0,"edges":[{}]}}]"#, edge_list(edges));
    vec![
        registered(&format!(r#"{{"name":"budget","op":"add","params":[],"axes":{axes},"values":[3,2],"value_names":["cells","product"],"nodes":{nodes}}}"#)),
        registered(&format!(r#"{{"name":"peak","op":"max","params":[],"axes":{axes},"values":[2],"value_names":["product"],"nodes":{nodes}}}"#)),
    ]
}

/// each registration's sample on `store` as bits, with its dropped count
fn sampled<const DOF: usize, Sc, K>(store: &FieldStore<2, DOF, HostMemory, Sc>, kernels: &K, registrations: &[RegisteredCensus]) -> Vec<(Vec<u64>, u64)>
where
    Sc: symbi_sim::checkpoint::FieldScalar,
    K: KernelSet<2, DOF, HostMemory, Sc>,
{
    kernels
        .census_partials(store, registrations, 0, None, None, store.time)
        .expect("the kernel set samples censuses")
        .iter()
        .map(|partial| {
            let (values, dropped) = partial.round();
            assert!(!values.is_empty(), "a registration was not due");
            (values.iter().map(|v| v.to_bits()).collect(), dropped)
        })
        .collect()
}

/// the bin of `x` among `edges`, bins [e_k, e_k+1), by comparison
fn bin(edges: &[f64], x: f64) -> usize {
    edges.partition_point(|e| *e <= x) - 1
}

#[test]
fn a_census_of_single_precision_fields_is_the_census_of_the_stored_values_widened() {
    let edges = edges();
    let registrations = censuses(&edges);
    let (narrow, wide) = (single(), double());
    let got = sampled(&narrow.store, &narrow.substrate(), &registrations);
    let want = sampled(&wide.store, &wide.substrate(), &registrations);
    assert_eq!(got, want, "the census of the single-precision store differs from the census of its values held in double precision");

    // the host count of the widened values against the f64 edges, and the largest f64 product
    let cells = N[0] * N[1];
    let mut counts = vec![0u64; BINS];
    let mut rounded_counts = vec![0u64; BINS];
    let mut peaks = vec![f64::NEG_INFINITY; BINS];
    let rounded_edges: Vec<f64> = edges.iter().map(|e| *e as f32 as f64).collect();
    let mut inexact_products = 0;
    for flat in 0..cells {
        let (rho, pre) = (stored_density(flat) as f64, stored_pressure(flat) as f64);
        counts[bin(&edges, rho)] += 1;
        rounded_counts[bin(&rounded_edges, rho)] += 1;
        peaks[bin(&edges, rho)] = peaks[bin(&edges, rho)].max(rho * pre);
        inexact_products += usize::from(((stored_density(flat) * stored_pressure(flat)) as f64) != rho * pre);
    }
    // the premises: the edges separate the two evaluations, and the product needs f64
    assert!(counts.iter().all(|n| *n > 0), "a density bin holds no cell: {counts:?}");
    assert_ne!(counts, rounded_counts, "the edges rounded to f32 bin the stored values as the f64 edges do; the comparison is empty");
    assert!(inexact_products > cells / 2, "{inexact_products} of {cells} products differ between f32 and f64 arithmetic");

    let (budget, budget_dropped) = &got[0];
    let counted: Vec<u64> = budget.chunks(2).map(|pair| f64::from_bits(pair[0]) as u64).collect();
    assert_eq!(counted, counts, "the census counts differ from the host count against the f64 edges");
    assert_eq!(*budget_dropped, 0);
    let (peak, _) = &got[1];
    assert_eq!(peak, &peaks.iter().map(|p| p.to_bits()).collect::<Vec<_>>(), "the largest product per bin differs from the f64 product of the widened values");
}

#[test]
fn a_census_axis_outside_the_stored_values_drops_every_cell_in_each_precision() {
    let registrations = censuses(&[10.0, 20.0, 30.0]);
    let (narrow, wide) = (single(), double());
    let got = sampled(&narrow.store, &narrow.substrate(), &registrations);
    assert_eq!(got, sampled(&wide.store, &wide.substrate(), &registrations));
    assert_eq!(got[0].1, (N[0] * N[1]) as u64, "the cells outside the edges are counted dropped");
}


#[test]
fn the_widened_inputs_are_allocated_once_and_rewritten_by_every_sample() {
    let registrations = censuses(&edges());
    let narrow = single();
    let kernels = narrow.substrate();
    let addresses = |sim: &Single| -> Vec<Vec<usize>> {
        (0..registrations.len())
            .map(|index| {
                let scratch = sim.store.census_scratch_pooled(&registrations, index).expect("a host store pools its census scratch");
                scratch.widened_inputs.lock().unwrap().iter().map(|field| field.as_ptr() as usize).collect()
            })
            .collect()
    };
    let first = sampled(&narrow.store, &kernels, &registrations);
    let held = addresses(&narrow);
    // one buffer per field the map binds: the density, the three velocities and the pressure
    assert!(held.iter().all(|inputs| inputs.len() == 5), "the widened inputs per registration: {held:?}");
    // a later sample of another state rewrites the same buffers
    let low = [narrow.geom.interior.spaces[0].lo, narrow.geom.interior.spaces[1].lo];
    narrow.fields.prim.rho.set(low, 3.5);
    let second = sampled(&narrow.store, &kernels, &registrations);
    assert_ne!(first, second, "the second sample read the first sample's values");
    assert_eq!(addresses(&narrow), held, "a later sample allocated its widened inputs anew");

    let wide = double();
    sampled(&wide.store, &wide.substrate(), &registrations);
    let scratch = wide.store.census_scratch_pooled(&registrations, 0).expect("a host store pools its census scratch");
    assert!(scratch.widened_inputs.lock().unwrap().is_empty(), "a store of f64 fields holds widened copies");
}
