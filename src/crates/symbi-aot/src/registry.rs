// =============================================================================
// registry.rs
//
// select a generated CPU function, launch manifest or neutral IR by name.
// all three tables follow the bake's registration order.
//
// usage:
//  let function = cpu_kernel_by_name::<f64>(name)?;
//  let fields = &manifest_by_name(name)?.fields;
// =============================================================================

use std::sync::OnceLock;

use symbi_ir::KernelManifest;

use crate::{IR_BLOBS, KERNEL_NAMES, KernelFn, MANIFESTS, OrderedNumeric, Scalar, cpu_table};

fn slot(name: &str) -> Option<usize> {
    let ii = KERNEL_NAMES
        .binary_search_by_key(&name, |&(key, _)| key)
        .ok()?;
    Some(KERNEL_NAMES[ii].1)
}

/// check admission against the names emitted by the bake.
pub fn kernel_exists(name: &str) -> bool {
    slot(name).is_some()
}

/// resolve the host entry point for one scalar type.
pub fn cpu_kernel_by_name<S: Scalar + OrderedNumeric>(name: &str) -> Option<KernelFn<S>> {
    Some(cpu_table::<S>()[slot(name)?])
}

/// read the launch ABI once per kernel, shared across precisions.
pub fn manifest_by_name(name: &str) -> Option<&'static KernelManifest> {
    static CACHE: [OnceLock<KernelManifest>; MANIFESTS.len()] =
        [const { OnceLock::new() }; MANIFESTS.len()];
    let ii = slot(name)?;
    Some(CACHE[ii].get_or_init(|| KernelManifest::from_json(MANIFESTS[ii])))
}

/// resolve the prepared graph for device rendering or inspection.
pub fn ir_by_name(name: &str) -> Option<&'static str> {
    Some(IR_BLOBS[slot(name)?].1)
}

#[test]
fn both_precisions_resolve_the_registered_cpu_functions() {
    let singles = cpu_table::<f32>();
    let doubles = cpu_table::<f64>();
    assert!(!IR_BLOBS.is_empty());
    assert_eq!(singles.len(), IR_BLOBS.len());
    assert_eq!(doubles.len(), IR_BLOBS.len());
    for (ii, &(name, ir)) in IR_BLOBS.iter().enumerate() {
        assert_eq!(ir_by_name(name), Some(ir), "{name}");
        let single = cpu_kernel_by_name::<f32>(name).unwrap_or_else(|| panic!("missing {name}"));
        let double = cpu_kernel_by_name::<f64>(name).unwrap_or_else(|| panic!("missing {name}"));
        assert!(std::ptr::fn_addr_eq(single, singles[ii]), "{name}");
        assert!(std::ptr::fn_addr_eq(double, doubles[ii]), "{name}");
    }
}
