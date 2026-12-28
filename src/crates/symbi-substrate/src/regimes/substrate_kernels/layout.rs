// =============================================================================
// regimes/substrate_kernels/layout.rs
//
// shared kernel names, execution layouts and CPU registry lookup.
// =============================================================================

pub use symbi_exec::layout::{alloc_layout, exec_layout, expect_kernel};

// the kernel-name suffix protocol is defined once in symbi-discretize::kernel_slug and shared with
// the AOT bake (build.rs), so bake and dispatch cannot drift. re-exported here so the substrate's
// `super::layout::{coord_suffix, geom_suffix, ...}` paths resolve unchanged.
pub use symbi_discretize::kernel_slug::{
    coord_suffix, dof_lift_suffix, fofc_project_name, geom_suffix, gr_chart_dof_tag,
    mhd_flux_suffix, mhd_geom_suffix, penalize_name, plane_suffix, spacetime_slug, viscous_ortho_name,
};

/// check that the CPU entry point resolves for the default precision.
/// this concrete lookup lets downstream solver crates reuse the f64 kernels
/// compiled into the substrate when a problem definition changes.
pub fn kernel_exists(name: &str) -> bool {
    symbi_aot::cpu_kernel_by_name::<f64>(name).is_some()
}
