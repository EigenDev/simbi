// =============================================================================
// tests.rs
//
// JIT compiler checks.
//
// usage:
//   cargo test -p symbi-jit --lib tests::
// =============================================================================

use super::*;

use symbi_ir::backends::interp::{Backend, Cpu};

use symbi_ir::graph::{ElementWiseOp, Graph, NodeId};

use symbi_ir::passes::scalarize::{LoweredParam, scalarize};

/// build a graph (the closure adds its own params + returns the output node), scalarize,
/// and assert the Cranelift-compiled fn is bit-identical to the interpreter over many
/// random input vectors. inputs are passed in `LoweredFn::params` order
/// to both paths, so the exact param order is irrelevant.
fn assert_jit_matches_interp(build: impl Fn(&mut Graph) -> NodeId) {
    let mut g = Graph::new();
    let out = build(&mut g);
    let lowered = scalarize(&g, out, "jit_test");
    let compiled = compile(&lowered).expect("jit compile");
    let single = compile_for::<f32>(&lowered).unwrap();
    let n = lowered.params.len();
    assert_eq!(compiled.n_inputs(), n);
    assert_eq!(compiled.n_outputs(), 1);

    // deterministic xorshift inputs (no rng dep). the domain is deliberately harsh — negatives,
    // the zero-crossing, signed zeros, and magnitude extremes — to stress the native CLIF ops
    // (fcmp/select/div/sqrt/neg) at the edges a narrow positive range never reaches. interp ==
    // cranelift must hold on NaN/Inf too: every native op is IEEE-754 on both sides, every
    // MethodCall routes through the same std shim. (this reference check catches a
    // codegen divergence; a narrow fuzz domain is exactly how a min/max-style NaN bug hides.)
    let mut state = 0x2545F4914F6CDD1Du64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let u = (state >> 11) as f64 / (1u64 << 53) as f64; // [0, 1)
        match (state >> 5) & 0x7 {
            0 => 0.0,
            1 => -0.0,
            2 => 1e15 * (u - 0.5),  // huge magnitude, both signs
            3 => 1e-15 * (u - 0.5), // tiny magnitude (denormal-ish), both signs
            _ => 4.0 * u - 2.0,     // broad [-2, 2): negatives + zero-crossing
        }
    };

    for _ in 0..4000 {
        let inputs: Vec<f64> = (0..n).map(|_| next()).collect();
        let narrow: Vec<_> = inputs.iter().map(|&value| value as f32).collect();
        let expected = Cpu.eval_at(&lowered, &narrow)[0];
        let mut actual = [0.0_f32];
        single.call(&narrow, &mut actual);
        assert!(
            expected.to_bits() == actual[0].to_bits() || (expected.is_nan() && actual[0].is_nan()),
            "f32 inputs {narrow:?}, interpreter {expected}, native {actual:?}",
        );
        let want = Cpu.eval_elemental(&lowered, &inputs)[0];
        let mut got = [0.0f64];
        compiled.call(&inputs, &mut got);
        // bit-equal, or both NaN (a NaN output is correct on either side; the payload may differ).
        let ok = want.to_bits() == got[0].to_bits() || (want.is_nan() && got[0].is_nan());
        assert!(
            ok,
            "JIT != interp: inputs={inputs:?} interp={} ({:#018x}) jit={} ({:#018x})",
            want,
            want.to_bits(),
            got[0],
            got[0].to_bits(),
        );
    }
}

fn p(g: &mut Graph, name: &str) -> NodeId {
    g.add_scalar_param(name, ElementTy::F64)
}

mod expression;

mod stencil;

mod parallel;
