// =============================================================================
// regimes/substrate_kernels/layout.rs
//
// shared kernel names and execution layouts.
// =============================================================================

pub use symbi_exec::layout::{alloc_layout, exec_layout};

// the kernel-name suffix protocol is defined once in symbi-discretize::kernel_slug and shared with
// the AOT bake (build.rs), so bake and dispatch cannot drift. re-exported here so the substrate's
// `super::layout::{coord_suffix, geom_suffix, ...}` paths resolve unchanged.
pub use symbi_discretize::kernel_slug::{
    coord_suffix, dof_lift_suffix, fofc_project_name, geom_suffix, gr_chart_dof_tag,
    mhd_flux_suffix, mhd_geom_suffix, penalize_name, plane_suffix, spacetime_slug, viscous_ortho_name,
};
