// =============================================================================
// kernel_program_laws.rs
//
// kernel program laws checks for gv.
//
// usage:
//   cargo test -p symbi-ir --lib kernel_program_laws::
// =============================================================================

use super::*;
use symbi_abi::FieldRef;
use symbi_algebra::{Space, domain};

fn a_grade() -> LaunchGrade {
    LaunchGrade::from_domain(&domain([Space {
        name: "i",
        lo: 0,
        hi: 4,
    }]))
}

fn one_write_kernel() -> (GvKernel, KernelWrites) {
    trace(|cx: TraceCx| {
        let x = cx.field("x", FieldRef::cons_den());
        vec![KernelWrite::new("out", FieldRef::Scratch, x.node())]
    })
}

#[test]
fn a_valid_pairing_owns_the_graph_and_its_writes_in_order() {
    let (k, w) = one_write_kernel();
    let n = w.len();
    let dest0 = w[0].destination.clone();
    let program = KernelProgram::new(k, w);
    assert!(!program.has_no_outputs());
    assert_eq!(program.writes().len(), n);
    // the write order and destinations survive the pairing unchanged.
    assert_eq!(program.writes()[0].destination, dest0);
}

#[test]
fn a_program_with_no_writes_is_lawful() {
    let program = KernelProgram::noop(a_grade());
    assert!(program.has_no_outputs());
}

#[test]
#[should_panic(expected = "out of bounds")]
fn a_write_root_out_of_bounds_is_rejected() {
    // noop carries an empty graph, so any node id is out of bounds for it.
    let k = GvKernel::noop(a_grade());
    let writes = vec![KernelWrite::new("out", FieldRef::Scratch, NodeId(0))];
    let _ = KernelProgram::new(k, writes);
}

#[test]
#[should_panic(expected = "duplicate output key")]
fn two_writes_to_one_output_key_are_rejected() {
    let (k, mut w) = one_write_kernel();
    let node = w[0].value;
    // a second write reusing the key but a distinct destination isolates the
    // output-key check from the destination check.
    w.push(KernelWrite::new("out", FieldRef::PrimRho, node));
    let _ = KernelProgram::new(k, w);
}

#[test]
#[should_panic(expected = "duplicate write destination")]
fn two_writes_to_one_destination_are_rejected() {
    let (k, mut w) = one_write_kernel();
    let node = w[0].value;
    let dest = w[0].destination.clone();
    // a distinct output key targeting the same buffer is output aliasing.
    w.push(KernelWrite::new("out2", dest, node));
    let _ = KernelProgram::new(k, w);
}
