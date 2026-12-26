// =============================================================================
// trace_scope_laws.rs
//
// trace scope laws checks for gv.
//
// usage:
//   cargo test -p symbi-ir --lib trace_scope_laws::
// =============================================================================

use super::*;
use std::panic::{AssertUnwindSafe, catch_unwind};

#[test]
fn scoped_trace_restores_outer_trace_after_panic() {
    let (kernel, root) = trace(|cx: TraceCx| {
        let outer = cx.param("outer");

        let panic = catch_unwind(AssertUnwindSafe(|| {
            let _ = trace(|inner: TraceCx| {
                let v = inner.param("inner");
                let _ = v + inner.lit(1.0);
                panic!("deliberate inner-trace failure");
            });
        }));
        assert!(panic.is_err());

        // an operation after the caught panic must append to the restored
        // outer graph, not to the discarded inner graph or an empty slot.
        (outer + cx.lit(2.0)).node()
    });
    assert!(kernel.graph.param(&Symbol::intern("outer")).is_some());
    assert!(kernel.graph.param(&Symbol::intern("inner")).is_none());
    assert!((root.0 as usize) < kernel.graph.len());
}

#[test]
fn nested_trace_is_isolated_from_outer_graph() {
    let (outer_kernel, inner_kernel) = trace(|cx: TraceCx| {
        let _outer = cx.param("outer");
        let (inner_kernel, ()) = trace(|inner: TraceCx| {
            let _ = inner.param("inner");
        });
        inner_kernel
    });
    assert!(outer_kernel.graph.param(&Symbol::intern("outer")).is_some());
    assert!(outer_kernel.graph.param(&Symbol::intern("inner")).is_none());
    assert!(inner_kernel.graph.param(&Symbol::intern("inner")).is_some());
    assert!(inner_kernel.graph.param(&Symbol::intern("outer")).is_none());
}

#[test]
fn cross_trace_value_use_panics_at_recording() {
    let _ = trace(|cx: TraceCx| {
        let outer = cx.param("outer");
        let panicked = catch_unwind(AssertUnwindSafe(|| {
            let _ = trace(move |_inner: TraceCx| {
                // `outer + outer` shares one brand, so it compiles; the
                // generation stamp catches the foreign graph at runtime.
                let _ = outer + outer;
            });
        }));
        assert!(
            panicked.is_err(),
            "an enclosing-trace value recorded inside a nested trace must panic"
        );
    });
}
