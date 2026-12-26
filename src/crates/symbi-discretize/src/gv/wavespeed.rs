// =============================================================================
// wavespeed.rs
//
// cfl wave-speed map + per-cell wave-speed kernel builders (the geometry-folded characteristic speed).
// =============================================================================

mod constraints;
pub use constraints::{constraint_projection_gv, fofc_source_theta_gr_mhd_gv};

mod gas_gravity;
pub use gas_gravity::rhd_source_cfl_gr_gv;

mod gas_projection;
pub use gas_projection::fofc_project_gr_gv;

mod magnetic_gravity;
pub use magnetic_gravity::rmhd_source_cfl_gr_gv;

mod magnetic_projection;
pub use magnetic_projection::fofc_project_gr_mhd_gv;

mod newtonian;
pub use newtonian::{
    nmhd_wave_speed_map_gv, imhd_wave_speed_map_gv, euler_wave_speed_map_gv,
    iso_wave_speed_map_gv, nmhd_wave_speeds_cell_gv, imhd_wave_speeds_cell_gv,
};

mod relativistic;
pub use relativistic::{
    gr_light_cone_wave_speed_map_gv, rmhd_magnetosonic_cfl_map_gr_gv, kerr_wave_speed_map_gv,
    rhd_wave_speed_map_gv, rmhd_wave_speed_map_gv, rmhd_wave_speeds_cell_gr_gv,
    rmhd_wave_speeds_cell_gv,
};

use super::*;

use symbi_algebra::Matrix;

use symbi_algebra::Normalized;

use symbi_carrier::Dual;

use symbi_geometry::grhd_source::{grhd_covariant_source, grmhd_covariant_source};

use symbi_geometry::{
    KerrKS, KerrKSCartesian, KerrKSCylindrical, Metric, SchwarzschildKS, SchwarzschildKSCartesian,
    SchwarzschildKSCylindrical,
};

use symbi_hydro::quantity::{Density, Pressure};

use symbi_ir::{KernelProgram, KernelWrite, KernelWrites, trace_kernel};

// =============================================================================
// CFL wave-speed map — symbi-hydro's `Regime::wave_speeds_axis` traced at S=Gv into the
// complete timestep kernel: per gridded axis the characteristic speed `s_d = max(|sl|,|sr|)`,
// folded against the per-cell inverse physical width into `lambda = max_d (s_d * inv_w_d)`.
// one gv trace owns physics + geometry + reduction — the regime supplies
// `wave_speeds_axis` (the same function the flux's HLLE uses), the geometry is the in-kernel
// Gv metric (`cfl_inv_widths_gv`). the Expr quartic, the splice, and the hand-written iso
// speed are all subsumed by that single graph.
//
// `axes[d]` is the coordinate gridded axis `d` maps to: identity for cartesian/spherical,
// `[0, 2]` for the cyl r-z swirl. the euler map reads the normal velocity `vel[axes[d]]`
// directly (`wave_speeds_axis` reads the normal alone) and leaves the non-gridded velocity
// slots at zero — the swirl CFL prices v_r and v_z, the folded v_phi stays outside it, and the
// zeroed slots are dead in the graph. the host reduces `lambda` by max -> dt = cfl/lambda_max.
// =============================================================================

/// the per-gridded-axis inverse physical width `1/(h_d*width_d)` for the CFL — the length a
/// wave crosses in one step. curvilinear: the per-cell width from the index
/// (`cell_inv_phys_widths_gv`, so log zones + angular `h_d=r` are tracked). this is the sole
/// writer of the width — the regime supplies wave speeds alone — so the two stay in sync.
///
/// on cartesian every lame factor is 1, so the physical width equals the coordinate width, and
/// which width a cell has is a runtime property of the axis (`map_kind_d`). branching on the
/// bake-time spacing instead would price `dt` off a single uniform width on a graded axis: too
/// long a step where cells are narrow, a stability violation well past a loss of accuracy. the
/// uniform arm reads the host's precomputed reciprocal, so an unmapped run evaluates exactly
/// the plain `inv_dx_d`, and `map_kind` is per-launch-uniform so every lane takes one branch.
fn cfl_inv_widths_gv<'t>(
    cx: TraceCx<'t>,
    coords: Coords,
    spacing: &[Spacing],
    axes: &[usize],
    ndim: usize,
) -> Vec<Gv<'t>> {
    if coords != Coords::Cartesian {
        return cell_inv_phys_widths_gv(cx, coords, spacing, axes, ndim);
    }
    (0..ndim)
        .map(|d| {
            let map_kind = cx.scalar(&format!("map_kind_{d}"));
            Gv::cond(
                map_kind.cmp_gt(Gv::from_f64(0.5)),
                || {
                    let lo = gv_axis_face_at(cx, d, spacing[d], 0);
                    let hi = gv_axis_face_at(cx, d, spacing[d], 1);
                    Gv::ONE / (hi - lo)
                },
                || cx.scalar(&format!("inv_dx_{d}")),
            )
        })
        .collect()
}

/// the lambda write list every wave-speed map returns: one scratch output `lambda`.
fn wave_speed_map_writes(root: NodeId) -> KernelWrites {
    vec![KernelWrite::new("lambda", FieldRef::Scratch, root)]
}

/// the gridded cell-center coordinate on axis `d`, spacing-aware: the geometric mean of the bounding
/// faces on a `Log` axis, the arithmetic midpoint on a `Uniform` one. every GR wave-speed map
/// evaluates the metric (lapse alpha, shift beta^r, the h_c = sqrt(gamma_cc) scale factors) at this
/// radius. the uniform `x_lo + (i + 1/2) dx` formula places every cell of a log grid at ~r_min
/// (alpha^2/beta^r/scale factors suppressed by f(r_min)/f(r)), overestimating dt into a
/// silent CFL violation. bit-identical to the plain uniform formula on a `Uniform` axis
/// (`face_at(0) + 1/2 dx = x_lo + (i + 1/2) dx`). single source shared by every wave-speed map.
fn gv_cell_center<'t>(cx: TraceCx<'t>, d: usize, spacing: &[Spacing]) -> Gv<'t> {
    let half = Gv::from_f64(0.5);
    let lo = gv_axis_face_at(cx, d, spacing[d], 0);
    let hi = gv_axis_face_at(cx, d, spacing[d], 1);
    // each map's own center convention, selected at runtime by `map_kind_d` so one kernel serves
    // every spacing: the geometric mean on a logarithmic axis (the point that sits midway in
    // log-space, where the arithmetic mean sits far outward and overestimates dt), the arithmetic
    // mean of the bounding faces on a geometrically graded one, and the plain `face + dx/2` on an
    // unmapped axis — which the face difference reproduces exactly, so a uniform run is unchanged.
    let map_kind = cx.scalar(&format!("map_kind_{d}"));
    Gv::cond(
        map_kind.cmp_gt(Gv::from_f64(1.5)),
        || (lo + hi) * half,
        || {
            Gv::cond(
                map_kind.cmp_gt(Gv::from_f64(0.5)),
                || (lo * hi).sqrt(),
                || lo + half * cx.scalar(&format!("dx_{d}")),
            )
        },
    )
}

#[cfg(test)]
mod log_radius_tests;

#[cfg(test)]
mod projection_ledger_tests;
