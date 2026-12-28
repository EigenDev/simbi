// =============================================================================
// artifacts/mod.rs
//
// resolve a CPU law and its independent IR for numerical and structural tests.
//
// usage:
//  let (kernel, ir) = artifacts::law(name);
// =============================================================================

pub fn law(name: &str) -> (symbi_aot::KernelFn<f64>, &'static str) {
    let cpu =
        symbi_aot::cpu_kernel_by_name(name).unwrap_or_else(|| panic!("missing CPU kernel {name}"));
    let ir = symbi_aot::ir_by_name(name).unwrap_or_else(|| panic!("missing IR for {name}"));
    (cpu, ir)
}
