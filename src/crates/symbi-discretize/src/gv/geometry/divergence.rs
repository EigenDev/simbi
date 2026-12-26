// =============================================================================
// divergence.rs
//
// trace the divergence of face fluxes on a chart.
//
// usage:
//   cargo check -p symbi-discretize
// =============================================================================

use symbi_algebra::Numeric;
use symbi_carrier::Scalar;
use super::{CellGeometryGv, Coords, Gv, Spacing, TraceCx, gv_axis_width, gv_faces};

/// one cartesian-uniform finite-volume divergence sum over the gridded axes:
/// `sum_i (F_i[coord+e_i] - F_i[coord]) / dx_i`. `base` names the per-direction flux field
/// (`{base}_{i}`, runtime `{base}[{i}]`) — `mass_flux` / `mom_flux_{k}` / `nrg_flux`. the lo
/// read is the direct cell read, the hi a `+e_i` field_shifted (LoadAt); dt is the caller's.
fn gv_divergence_cartesian<'t>(
    cx: TraceCx<'t>,
    base: &str,
    ndim: u8,
    spacing: &[Spacing],
) -> Gv<'t> {
    let mut acc: Option<Gv> = None;
    for ii in 0..ndim {
        let key = format!("{base}_{ii}");
        let rt = format!("{base}[{ii}]");
        let f_lo = cx.field_shifted(&key, &rt, ndim, ii, 0); // == cx.field (offset 0)
        let f_hi = cx.field_shifted(&key, &rt, ndim, ii, 1);
        // the width is the cell's own: on a graded axis every cell carries its own face
        // separation, and differencing over a single `dx` would misplace the divergence in every
        // cell whose width differs from it. `gv_axis_width` reduces to the `dx_i` scalar on an
        // unmapped axis.
        let dx = gv_axis_width(cx, ii as usize, spacing[ii as usize]);
        let term = (f_hi - f_lo) / dx;
        acc = Some(match acc {
            None => term,
            Some(a) => a + term,
        });
    }
    acc.expect("godunov divergence needs ndim >= 1")
}

/// the analytic area-weighted curvilinear divergence: `(1/V) sum_i (F_i[+e_i]*A_hi_i -
/// F_i*A_lo_i)` — each face flux weighted by its face area ahead of the telescope, the cell sum
/// scaled by `1/V`. the gv mirror of `finite_volume::divergence_sum_weighted`; `geo` carries
/// the in-kernel per-cell areas + inverse volume from `cell_geometry_gv`.
fn gv_divergence_weighted<'t>(
    cx: TraceCx<'t>,
    base: &str,
    ndim: u8,
    geo: &CellGeometryGv<'t>,
) -> Gv<'t> {
    let mut acc: Option<Gv> = None;
    for ii in 0..ndim {
        let key = format!("{base}_{ii}");
        let rt = format!("{base}[{ii}]");
        let f_lo = cx.field_shifted(&key, &rt, ndim, ii, 0);
        let f_hi = cx.field_shifted(&key, &rt, ndim, ii, 1);
        let d = ii as usize;
        let diff = f_hi * geo.area_hi[d] - f_lo * geo.area_lo[d];
        acc = Some(match acc {
            None => diff,
            Some(a) => a + diff,
        });
    }
    acc.expect("godunov divergence needs ndim >= 1") * geo.inv_volume
}

/// the azimuthal momentum's divergence on an axisymmetric plane, in torque form:
/// `(1 / (V R_c)) sum_i (F_i[+e_i] A_hi_i R_hi_i - F_i A_lo_i R_lo_i)`, `R` the distance from the
/// symmetry axis at the cell centroid and at each face center. the two cells sharing a face take
/// one torque, so `sum V R_c M_phi` telescopes to the boundary faces and carries no geometric
/// source. `axes` selects the plane: [0, 1] spherical (r, theta), [0, 2] cylindrical (R, z)
pub(crate) fn gv_divergence_axisymmetric_torque<'t>(
    cx: TraceCx<'t>,
    base: &str,
    coords: Coords,
    spacing: &[Spacing],
    geo: &CellGeometryGv<'t>,
) -> Gv<'t> {
    let (lo, hi, _) = gv_faces(cx, spacing, 2);
    let (r_c, x_c) = (geo.centroid[0], geo.centroid[1]);
    let (lever_c, lever_lo, lever_hi): (Gv, [Gv; 2], [Gv; 2]) = match coords {
        Coords::Spherical => {
            let sin_c = x_c.sin();
            (r_c * sin_c, [lo[0] * sin_c, r_c * lo[1].sin()], [hi[0] * sin_c, r_c * hi[1].sin()])
        }
        Coords::Cylindrical => (r_c, [lo[0], r_c], [hi[0], r_c]),
        Coords::Cartesian => panic!("the azimuthal torque divergence is an axisymmetric plane's"),
    };
    let mut acc = Gv::ZERO;
    for ii in 0..2u8 {
        let key = format!("{base}_{ii}");
        let rt = format!("{base}[{ii}]");
        let f_lo = cx.field_shifted(&key, &rt, 2, ii, 0);
        let f_hi = cx.field_shifted(&key, &rt, 2, ii, 1);
        let d = ii as usize;
        acc = acc + f_hi * geo.area_hi[d] * lever_hi[d] - f_lo * geo.area_lo[d] * lever_lo[d];
    }
    acc * geo.inv_volume / lever_c
}

/// the plain coordinate divergence `sum_i (F_i[+e_i] - F_i) / width_i` — the raw face
/// difference over the cell width on every chart. this is the divergence of a fully densitized
/// conservation law `d_t U + d_j F^j = S`, where the measure `sqrt(-g)` rides inside both `U`
/// and `F` and already carries every geometric factor. the widths come from the per-cell index
/// map, so a log-spaced axis is exact.
pub(crate) fn gv_divergence_coord<'t>(
    cx: TraceCx<'t>,
    base: &str,
    ndim: u8,
    spacing: &[Spacing],
) -> Gv<'t> {
    let (_, _, width) = gv_faces(cx, spacing, ndim as usize);
    let mut acc: Option<Gv> = None;
    for ii in 0..ndim {
        let key = format!("{base}_{ii}");
        let rt = format!("{base}[{ii}]");
        let f_lo = cx.field_shifted(&key, &rt, ndim, ii, 0);
        let f_hi = cx.field_shifted(&key, &rt, ndim, ii, 1);
        let term = (f_hi - f_lo) / width[ii as usize];
        acc = Some(match acc {
            None => term,
            Some(a) => a + term,
        });
    }
    acc.expect("godunov divergence needs ndim >= 1")
}

/// the per-direction inverse divergence operator for `base`: cartesian-uniform `(F_hi -
/// F_lo)/dx_i`, else the area-weighted `(1/V)(F_hi*A_hi - F_lo*A_lo)` from `geo`.
pub(crate) fn gv_divergence<'t>(
    cx: TraceCx<'t>,
    base: &str,
    ndim: u8,
    geo: &Option<CellGeometryGv<'t>>,
    spacing: &[Spacing],
) -> Gv<'t> {
    match geo {
        None => gv_divergence_cartesian(cx, base, ndim, spacing),
        Some(g) => gv_divergence_weighted(cx, base, ndim, g),
    }
}
