// =============================================================================
// wire_float_roundtrip.rs
//
// a finite f64 written as its shortest round-trip decimal arrives from the json
// wire with the bits it was written from. the frontend writes every float this
// way (python's `repr`), so the edges of a census axis, the constants of an
// expression and the runtime parameters of a registration are, after the parse,
// the floats the user's script held:
// - the edges 10^(-2 + 0.2 k) of a logarithmic axis, as census edges, runtime
//   parameters and expression constants
// - four thousand floats spread over three hundred decades and both signs
// - the wire a parsed configuration serializes reads back to the same bits
// - the constants and parameters of a source expression
//
// run: cargo test -p symbi-expr --test wire_float_roundtrip
// =============================================================================
use symbi_expr::load::{CensusConfig, SourceConfig};

/// the shortest decimal that reads back as `x`, as the frontend writes a float
fn shortest(x: f64) -> String {
    let text = format!("{x:?}");
    assert_eq!(text.parse::<f64>().expect("a decimal").to_bits(), x.to_bits(), "{text} is no round-trip form of {x:e}");
    text
}

/// the edges of a logarithmic axis over four decades
fn log_edges() -> Vec<f64> {
    (0..21).map(|kk| 10f64.powf(-2.0 + 0.2 * kk as f64)).collect()
}

/// floats spread over three hundred decades and both signs, from a fixed linear congruence
fn spread() -> Vec<f64> {
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    (0..4000)
        .map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let mantissa = 1.0 + (state >> 11) as f64 / (1u64 << 53) as f64;
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let decade = ((state >> 33) % 300) as i32 - 150;
            let sign = if (state >> 20) & 1 == 0 { 1.0 } else { -1.0 };
            sign * mantissa * 10f64.powi(decade)
        })
        .collect()
}

fn decimals(floats: &[f64]) -> String {
    floats.iter().map(|x| shortest(*x)).collect::<Vec<_>>().join(",")
}

fn constant_nodes(floats: &[f64]) -> String {
    floats.iter().map(|x| format!(r#"{{"op":"CONSTANT","value":{}}}"#, shortest(*x))).collect::<Vec<_>>().join(",")
}

/// a census whose one axis holds `floats` as edges, whose runtime parameters are `floats`, and
/// whose dag holds each as a constant
fn census_wire(floats: &[f64]) -> String {
    format!(
        r#"{{"name":"shells","op":"add","params":[{list}],"axes":[{{"name":"rho","expr":0,"edges":[{list}]}}],
            "values":[0],"value_names":["rho"],"sample_interval":{first},
            "nodes":[{{"op":"VARIABLE_RHO"}},{constants}]}}"#,
        list = decimals(floats),
        constants = constant_nodes(floats),
        first = shortest(floats[0].abs()),
    )
}

/// the floats a parsed census holds, in the order `census_wire` wrote them: edges, parameters,
/// constants, interval
fn parsed(cfg: &CensusConfig) -> (Vec<u64>, Vec<u64>, Vec<u64>, u64) {
    let bits = |xs: &[f64]| xs.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let constants: Vec<f64> = cfg.nodes[1..].iter().map(|n| n.value.expect("a constant node")).collect();
    (bits(&cfg.axes[0].edges), bits(&cfg.params), bits(&constants), cfg.sample_interval.expect("the interval").to_bits())
}

fn assert_arrives(floats: &[f64], label: &str) {
    let want: Vec<u64> = floats.iter().map(|x| x.to_bits()).collect();
    let cfg = CensusConfig::from_json(&census_wire(floats)).expect("the census wire");
    let (edges, params, constants, interval) = parsed(&cfg);
    let off = |got: &[u64]| got.iter().zip(&want).filter(|(g, w)| g != w).count();
    assert_eq!(edges.len(), want.len());
    assert_eq!(off(&edges), 0, "{label}: {} of {} edges arrived with other bits", off(&edges), want.len());
    assert_eq!(off(&params), 0, "{label}: {} of {} parameters arrived with other bits", off(&params), want.len());
    assert_eq!(off(&constants), 0, "{label}: {} of {} constants arrived with other bits", off(&constants), want.len());
    assert_eq!(interval, floats[0].abs().to_bits(), "{label}: the sample interval arrived with other bits");
    // the wire the parsed configuration writes reads back to the same floats
    let again = CensusConfig::from_json(&serde_json::to_string(&cfg).expect("the wire")).expect("the rewritten wire");
    assert_eq!(parsed(&again), parsed(&cfg), "{label}: the rewritten wire reads back other floats");
}

#[test]
fn the_edges_of_a_logarithmic_axis_arrive_with_the_bits_they_were_written_from() {
    assert_arrives(&log_edges(), "logarithmic edges");
}

#[test]
fn floats_over_three_hundred_decades_arrive_with_the_bits_they_were_written_from() {
    let floats = spread();
    assert!(floats.iter().any(|x| x.abs() < 1e-100) && floats.iter().any(|x| x.abs() > 1e100) && floats.iter().any(|x| *x < 0.0), "the spread misses a range");
    assert_arrives(&floats, "spread floats");
}

#[test]
fn a_source_constant_arrives_with_the_bits_it_was_written_from() {
    let floats = log_edges();
    let wire = format!(r#"{{"kind":"raw","dim":1,"target":"den","outputs":[0],"params":[{}],"nodes":[{}]}}"#, decimals(&floats), constant_nodes(&floats));
    let cfg = SourceConfig::from_json(&wire).expect("the source wire");
    assert_eq!(cfg.nodes.len(), floats.len());
    for (ii, want) in floats.iter().enumerate() {
        assert_eq!(cfg.nodes[ii].value.expect("a constant").to_bits(), want.to_bits(), "constant {ii} = {want:e}");
        assert_eq!(cfg.params[ii].to_bits(), want.to_bits(), "parameter {ii} = {want:e}");
    }
}
