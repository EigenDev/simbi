// =============================================================================
// geometry.rs
//
// in-kernel geometry: index->physical metric, finite-volume factors, and the divergence operators.
// =============================================================================

use super::*;

use symbi_algebra::Tensor;

use symbi_geometry::{
    Geometry, KerrKS, KerrKSCartesian, KerrKSCylindrical, SchwarzschildKS,
    SchwarzschildKSCartesian, SchwarzschildKSCylindrical, volume_weighted_centroid,
};

use symbi_ir::{KernelProgram, KernelWrite, TraceCx, trace_kernel};

/// the single statement of which chart expression realizes which curved background.
/// selects the kerr-schild metric struct for a `(spacetime, chart)` pair -- spherical
/// (the bare names), cartesian, or cylindrical, each computing its own radius from the
/// chart's coordinates -- creates its runtime scalars (`schwarzschild_mass`, and
/// `kerr_spin` on the spinning arms) in trace order, and hands the struct to `$body`.
/// the six structs are distinct types, so the selection is a macro; every gr
/// kernel builder (flux fan, c2p, wave speeds, ct emf, cell geometry) expands this
/// macro with a small `Metric<Gv, 3>`-generic adapter as the body, and adding a chart
/// is one new arm here, shared by every builder. `$kernel` names the caller in the
/// flat-spacetime unreachable message.
macro_rules! with_ks_metric {
    ($cx:expr, $spacetime:expr, $coords:expr, $kernel:literal, |$m:ident| $body:expr) => {{
        let cx = $cx;
        let mass = cx.scalar("schwarzschild_mass");
        match ($spacetime, $coords) {
            (Spacetime::SchwarzschildKS, $crate::coords::Coords::Cartesian) => {
                let $m = ::symbi_geometry::SchwarzschildKSCartesian { mass };
                $body
            }
            (Spacetime::SchwarzschildKS, $crate::coords::Coords::Cylindrical) => {
                let $m = ::symbi_geometry::SchwarzschildKSCylindrical { mass };
                $body
            }
            (Spacetime::SchwarzschildKS, _) => {
                let $m = ::symbi_geometry::SchwarzschildKS { mass };
                $body
            }
            (Spacetime::KerrKS, $crate::coords::Coords::Cartesian) => {
                let $m = ::symbi_geometry::KerrKSCartesian {
                    mass,
                    spin: cx.scalar("kerr_spin"),
                };
                $body
            }
            (Spacetime::KerrKS, $crate::coords::Coords::Cylindrical) => {
                let $m = ::symbi_geometry::KerrKSCylindrical {
                    mass,
                    spin: cx.scalar("kerr_spin"),
                };
                $body
            }
            (Spacetime::KerrKS, _) => {
                let $m = ::symbi_geometry::KerrKS {
                    mass,
                    spin: cx.scalar("kerr_spin"),
                };
                $body
            }
            (Spacetime::Minkowski, _) => {
                unreachable!(concat!($kernel, " is baked only for a curved spacetime"))
            }
        }
    }};
}

pub(crate) use with_ks_metric;

/// `true` iff the flat unweighted `(F_hi-F_lo)/dx` divergence applies — a cartesian chart on
/// uniform spacing, where the grid scalars carry the whole geometry.
pub(crate) fn is_cartesian_uniform(coords: Coords, spacing: &[Spacing]) -> bool {
    coords == Coords::Cartesian && spacing.iter().all(|&s| s == Spacing::Uniform)
}

// =============================================================================
// in-kernel geometry — the substrate metric expressed in Gv. `cx.coord` is the
// index->physical bridge; the coordinate-system formulas are a build-time `match` on
// `Coords` (the kernel is generated per geometry, so the branch is resolved at trace
// time). this is the foundation every curvilinear operator (CFL
// widths, godunov divergence, geometric sources, CT curl) traces through.
// =============================================================================

/// the face at `coord + offset` along axis `ax` as a physical position (offset 0 = lo face,
/// 1 = hi face). `x_lo_{ax}` + `dx_{ax}` are the grid scalars (dx = width for Uniform, the
/// log-slope for Log). the integer coord promotes to f64 against the scalars at lowering.
pub(crate) fn gv_axis_face_at<'t>(
    cx: TraceCx<'t>,
    ax: usize,
    spacing: Spacing,
    offset: i64,
) -> Gv<'t> {
    let coord = cx.coord(ax as u8);
    let i = if offset == 0 {
        coord
    } else {
        coord + Gv::from_f64(offset as f64)
    };
    gv_axis_face_at_index(cx, ax, spacing, i)
}

/// physical coordinate width of the current cell on one logical grid axis.
/// the runtime map selector makes this local on uniform, logarithmic, and
/// geometrically graded meshes.
pub(crate) fn gv_axis_width<'t>(cx: TraceCx<'t>, ax: usize, spacing: Spacing) -> Gv<'t> {
    let map_kind = cx.scalar(&format!("map_kind_{ax}"));
    Gv::cond(
        map_kind.cmp_gt(Gv::from_f64(0.5)),
        || gv_axis_face_at(cx, ax, spacing, 1) - gv_axis_face_at(cx, ax, spacing, 0),
        || cx.scalar(&format!("dx_{ax}")),
    )
}

/// the lower face position of the cell at an arbitrary integer index expression `i` along
/// grid axis `ax` — the index-general form of [`gv_axis_face_at`] (which passes the thread
/// coord). the lattice-map ghost fill evaluates metric coefficients at the source cell,
/// whose index is a runtime map expression.
pub(crate) fn gv_axis_face_at_index<'t>(
    cx: TraceCx<'t>,
    ax: usize,
    _spacing: Spacing,
    i: Gv<'t>,
) -> Gv<'t> {
    let start = cx.scalar(&format!("x_lo_{ax}"));
    let param = cx.scalar(&format!("dx_{ax}"));
    // the index of this cell on the whole grid: a tile of a decomposed grid carries the grid's
    // own origin and spacing and the offset of its first cell, so its positions are the
    // whole grid's positions bitwise. the offset is a small integer and the sum is exact.
    let i = i + cx.scalar(&format!("idx_off_{ax}"));
    // spacing is a runtime per-axis value: `map_kind_{ax}` selects the face-
    // position map (0 = uniform, 1 = log, 2 = geometric cell widths), so one kernel per
    // (regime, geometry) serves every spacing (log-r, log-theta, ...) and a moving mesh updates
    // `x_lo`/`dx` on the fly while the map kind stays fixed. the face position comes from the
    // runtime map alone; the bake-time `spacing` enum stays in the signature through the
    // transition.
    //
    // the two graded maps are one closed form. writing E = exp(D),
    //
    //   log       : x(i) = x_lo 10^(i dx)           = x_lo E^i,      D = dx ln 10
    //   geometric : x(i) = x_lo + dx (r^i - 1)/(r-1)
    //                    = [x_lo - dx/(r-1)] + [dx/(r-1)] E^i,       D = ln r
    //
    // so every graded map is `A + C E^i` with the triple (A, C, D) fixed by the axis
    // parameters alone, and one exponential serves both gradings. the uniform map sits
    // in the select's then-arm as the plain line: that placement is load-bearing for the
    // symbolic conservation proofs, whose rational extractor resolves a select to its
    // then-arm and so reasons in the uniform algebra, where the face positions are the
    // affine expressions the divergence identities were derived over. the coefficients
    // are launch-uniform, so every lane of a launch takes one arm.
    let map_kind = cx.scalar(&format!("map_kind_{ax}"));
    let ratio = cx.scalar(&format!("map_param_{ax}"));
    let is_uniform = map_kind.cmp_lt(Gv::from_f64(0.5));
    let is_geometric = map_kind.cmp_gt(Gv::from_f64(1.5));
    // the geometric lever dx/(r-1). the denominator is selected to one off the geometric
    // arm, so a uniform or log axis, whose map_param carries no ratio, feeds the division
    // a harmless operand rather than a zero.
    let lever = param / Gv::select(is_geometric, ratio - Gv::ONE, Gv::ONE);
    let a = Gv::select(is_geometric, start - lever, Gv::ZERO);
    let c = Gv::select(is_geometric, lever, start);
    let d = Gv::select(
        is_geometric,
        ratio.ln(),
        param * Gv::from_f64(std::f64::consts::LN_10),
    );
    Gv::select(is_uniform, start + i * param, a + c * (i * d).exp())
}

/// the cell-center position between the bracketing faces `lo` and `hi` on grid axis `ax`,
/// per the runtime spacing map: a log axis (`map_kind = 1`) centers at the geometric mean
/// `sqrt(lo*hi)`, every other map at the arithmetic midpoint `(lo + hi)/2`. this is the
/// in-kernel mirror of the host `AxisMap::center` — the single position definition
/// `stagger_coord(Center)` reports and `set_initial` seeds primitives at. the well-balanced
/// ladder must use this definition: its machine-exactness is the statement that the body
/// potential is evaluated at the exact positions where the seeded column satisfies its
/// discrete equilibrium, and an arithmetic midpoint on a log axis sits O((dr/r)^2 r) off
/// every cell — the balance would then hold a column displaced from the evolved one.
/// `map_kind` is per-launch-uniform, so every lane takes one arm; on a uniform or
/// geometric map the selected arm is the arithmetic midpoint, value-identical to the
/// unconditional spelling.
pub(crate) fn gv_axis_center_between<'t>(
    cx: TraceCx<'t>,
    ax: usize,
    lo: Gv<'t>,
    hi: Gv<'t>,
) -> Gv<'t> {
    let map_kind = cx.scalar(&format!("map_kind_{ax}"));
    let is_log = map_kind.cmp_gt(Gv::from_f64(0.5)) & map_kind.cmp_lt(Gv::from_f64(1.5));
    Gv::cond(
        is_log,
        || (lo * hi).sqrt(),
        || (lo + hi) * Gv::from_f64(0.5),
    )
}

/// the diagonal scale factor `h_dir(pos)` — the metric lame coefficient. cartesian: 1;
/// spherical: (1, r, r*sin(theta)); cylindrical: (1, r, 1). `pos` is coordinate-indexed
/// (pos[0]=r, pos[1]=theta). the `match` is build-time (Coords is the codegen geometry).
pub(crate) fn gv_scale_factor<'t>(coords: Coords, dir: usize, pos: &[Gv<'t>]) -> Gv<'t> {
    match (coords, dir) {
        (Coords::Cartesian, _) => Gv::ONE,
        (Coords::Spherical, 1) => pos[0],                // r
        (Coords::Spherical, 2) => pos[0] * pos[1].sin(), // r*sin(theta)
        (Coords::Spherical, _) => Gv::ONE,
        (Coords::Cylindrical, 1) => pos[0], // r (phi direction)
        (Coords::Cylindrical, _) => Gv::ONE,
    }
}

/// the coordinate value for an ungridded metric slot `c` — the symmetry default the GR kernels
/// fill in for a coordinate the grid leaves out. spherical: the polar angle defaults to the equator
/// (theta = pi/2, sin theta = 1); the azimuth and every cartesian / cylindrical suppressed axis
/// default to 0. this is the single chart authority for ungridded fills — the GR flux / c2p /
/// wave-speed / godunov position builders all read it, so
/// spherical stays bit-identical (same values) and cartesian / cylindrical fall out at zero.
pub(crate) fn gv_ungridded_slot<'t>(coords: Coords, c: usize) -> Gv<'t> {
    match (coords, c) {
        (Coords::Spherical, 1) => Gv::from_f64(std::f64::consts::FRAC_PI_2),
        _ => Gv::ZERO,
    }
}

/// the momentum slot whose geometric source a planar reduction sets to zero, when the chart is one.
///
/// the equatorial (R, phi) disk of a nonrotating hole is a planar reduction: every field is a
/// function of (t, R, phi) and the metric is that of the plane z = 0 at every height. the reduced
/// metric is invariant under translation in z, so its source (1/2) T^{mu nu} d_z g_{mu nu} is
/// zero and the vertical momentum sqrt(-g) T^t_z changes by the in-plane fluxes sqrt(-g) T^R_z
/// and sqrt(-g) T^phi_z alone. the contraction at the full 3D position returns
/// (H / R)(T^{tz} + T^{Rz}), H = 2M / R, for that slot: the z derivative of the hole's metric
/// at z = 0, which the reduced metric lacks. a grid that resolves z keeps the full contraction.
pub(crate) fn planar_vertical_slot(
    spacetime: Spacetime,
    coords: Coords,
    axes: &[usize],
) -> Option<usize> {
    (spacetime == Spacetime::SchwarzschildKS && coords == Coords::Cylindrical && axes == [0, 1])
        .then_some(2)
}

/// per-cell physical inverse widths `1 / (h_d * width_d)` per gridded axis — the metric-
/// correct CFL length scale (the wave crosses the physical extent `h_d * \Delta coord_d`, the
/// coordinate width scaled by the lame factor `h_d`), computed in-kernel from the cell index.
/// `axes[d]` is the coordinate gridded axis `d` maps to.
/// (the cartesian-uniform CFL still uses the host's precomputed `inv_dx_d` scalar — this is
/// the curvilinear / non-uniform path.)
pub fn cell_inv_phys_widths_gv<'t>(
    cx: TraceCx<'t>,
    coords: Coords,
    spacing: &[Spacing],
    axes: &[usize],
    ndim: usize,
) -> Vec<Gv<'t>> {
    let half = Gv::from_f64(0.5);
    let lo: Vec<Gv> = (0..ndim)
        .map(|d| gv_axis_face_at(cx, d, spacing[d], 0))
        .collect();
    let hi: Vec<Gv> = (0..ndim)
        .map(|d| gv_axis_face_at(cx, d, spacing[d], 1))
        .collect();
    let width: Vec<Gv> = (0..ndim).map(|d| hi[d] - lo[d]).collect();
    // coordinate-indexed cell center: scale_factor reads pos by coordinate, so place each
    // gridded axis's center at its coordinate slot (symmetry slots stay 0, and the scale
    // factor reads the gridded ones).
    let mut center = vec![Gv::ZERO; 3];
    for d in 0..ndim {
        center[axes[d]] = (lo[d] + hi[d]) * half;
    }
    (0..ndim)
        .map(|d| {
            let h = gv_scale_factor(coords, axes[d], &center); // h of the coordinate this axis is
            Gv::ONE / (h * width[d]) // 1 / (h_d * width_d)
        })
        .collect()
}

#[cfg(test)]
mod local_width_tests;

mod cell;
pub use cell::{CellGeometryGv, cell_geometry_gv, cell_geometry_covariant_gv, geometry_probe_gv};
pub(crate) use cell::{
    coordinate_slots, gv_faces, oop_curl_geometry_sph_rtheta_gv, oop_curl_geometry_sph_r_gv,
};

mod divergence;
pub(in crate::gv) use divergence::FaceFlux::Induction as InductionFlux;
pub(crate) use divergence::{GasFluxes, gv_divergence_axisymmetric_torque};

mod metric;
pub(crate) use metric::{
    gv_lapse_weight, gv_cell_midpoints, gv_metric_volume_factor_at, gv_metric_lapse_at,
    gv_metric_lapse_sq_at, gv_metric_shift_r_at,
};
