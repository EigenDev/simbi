// =============================================================================
// lifetime.rs
//
// count the page-aligned allocations held by independent native programs.
// one test per process isolates the live allocation count on Unix.
//
// usage:
//   cargo test -p symbi-jit --test lifetime
// =============================================================================
#![cfg(unix)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicIsize, Ordering::SeqCst};
use symbi_ir::ElementTy;
use symbi_ir::graph::Graph;
use symbi_ir::passes::scalarize::scalarize;

struct Pages;
static LIVE: AtomicIsize = AtomicIsize::new(0);

#[global_allocator]
static ALLOCATOR: Pages = Pages;

// safety: each operation forwards the original size, alignment and address
// to the system allocator. counting uses a fixed atomic in static storage.
unsafe impl GlobalAlloc for Pages {
    // safety: the allocator caller supplies a valid nonzero layout, which is forwarded unchanged
    // to System.
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // safety: the allocator caller supplies a valid nonzero layout, which is forwarded
        // unchanged to System.
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() && layout.align() >= 4096 {
            LIVE.fetch_add(1, SeqCst);
        }
        ptr
    }

    // safety: the caller transfers a live System allocation and its original layout exactly once.
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if layout.align() >= 4096 {
            LIVE.fetch_sub(1, SeqCst);
        }
        // safety: the caller transfers a live System allocation and its original layout exactly
        // once.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[test]
fn releasing_a_plan_returns_its_code_pages_while_a_second_plan_stays_callable() {
    let mut graph = Graph::new();
    let input = graph.add_scalar_param("rho", ElementTy::F64);
    let expr = scalarize(&graph, input, "identity");
    let retained = symbi_jit::compile(&expr).unwrap();
    let base = LIVE.load(SeqCst);
    for ii in 1..=8 {
        let temporary = symbi_jit::compile(&expr).unwrap();
        assert!(
            LIVE.load(SeqCst) > base,
            "allocator missed the executable mapping"
        );
        drop(temporary);
        assert_eq!(LIVE.load(SeqCst), base, "source retained its code pages");
        let stencil = symbi_jit::compile_kernel(
            &graph,
            &["rho".into()],
            &[],
            &[symbi_ir::KernelWrite::new("out", "out", input)],
            1,
        )
        .unwrap();
        assert!(LIVE.load(SeqCst) > base);
        drop(stencil);
        let mut out = [0.];
        retained.call(&[ii as f64], &mut out);
        assert_eq!(out, [ii as f64]);
        assert_eq!(LIVE.load(SeqCst), base, "plan retained its code pages");
    }
}
