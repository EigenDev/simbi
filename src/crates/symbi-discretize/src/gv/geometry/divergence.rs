// =============================================================================
// divergence.rs
//
// trace the divergence of face fluxes on a chart.
//
// usage:
//   cargo check -p symbi-discretize
// =============================================================================

use super::{CellGeometryGv, Coords, Gv, Spacing, TraceCx, gv_axis_width, gv_faces, gv_field_at};
use crate::finite_volume::FacePair;
use symbi_algebra::Numeric;
use symbi_carrier::Scalar;

/// gas buffers use a field per axis. the induction tensor also indexes
/// the magnetic component and binds both faces as staggered loads.
#[derive(Clone, Copy)]
pub(crate) enum FaceFlux<'a> {
    Gas(&'a str),
    Induction(usize),
}

impl FaceFlux<'_> {
    fn read<'t>(self, cx: TraceCx<'t>, ndim: usize, axis: usize) -> FacePair<Gv<'t>> {
        match self {
            Self::Gas(base) => {
                let key = format!("{base}_{axis}");
                let field = format!("{base}[{axis}]");
                let read = |shift| cx.field_shifted(&key, &field, ndim as u8, axis as u8, shift);
                FacePair {
                    low: read(0),
                    high: read(1),
                }
            }
            Self::Induction(component) => {
                let key = format!("bf_{axis}_{component}");
                let mut offset = [0; 3];
                let low = gv_field_at(cx, &key, &key, ndim, &offset[..ndim]);
                offset[axis] = 1;
                let high = gv_field_at(cx, &key, &key, ndim, &offset[..ndim]);
                FacePair { low, high }
            }
        }
    }

    /// accumulate in grid order, starting with the first axis.
    fn sum<'t>(
        self,
        cx: TraceCx<'t>,
        ndim: usize,
        term: impl Fn(usize, FacePair<Gv<'t>>) -> Gv<'t>,
    ) -> Gv<'t> {
        (0..ndim)
            .map(|dd| term(dd, self.read(cx, ndim, dd)))
            .reduce(|sum, value| sum + value)
            .expect("a divergence needs at least one grid axis")
    }

    /// difference per coordinate width for cartesian fluxes,
    /// densitized currents and curls with unit transverse factors.
    pub(crate) fn per_width<'t>(
        self,
        cx: TraceCx<'t>,
        ndim: usize,
        width: impl Fn(usize) -> Gv<'t>,
    ) -> Gv<'t> {
        self.sum(cx, ndim, |dd, flux| flux.divergence(width(dd)))
    }

    /// integrate each face once. keep the gas and induction operand
    /// orders stable in the traced programs.
    pub(crate) fn weighted<'t>(
        self,
        cx: TraceCx<'t>,
        ndim: usize,
        geo: &CellGeometryGv<'t>,
    ) -> Gv<'t> {
        let outflow = self.sum(cx, ndim, |dd, flux| {
            let area = FacePair {
                low: geo.area_lo[dd],
                high: geo.area_hi[dd],
            };
            match self {
                Self::Gas(_) => flux.product_difference(area),
                Self::Induction(_) => area.product_difference(flux),
            }
        });
        match self {
            Self::Gas(_) => outflow * geo.inv_volume,
            Self::Induction(_) => geo.inv_volume * outflow,
        }
    }
}

/// the fully densitized gas state carries sqrt(-g) on both sides
/// of its conservation law. use the coordinate width on every chart.
pub(crate) fn gv_divergence_coord<'t>(
    cx: TraceCx<'t>,
    base: &str,
    ndim: u8,
    spacing: &[Spacing],
) -> Gv<'t> {
    let (_, _, width) = gv_faces(cx, spacing, ndim as usize);
    FaceFlux::Gas(base).per_width(cx, ndim as usize, |dd| width[dd])
}

pub(crate) fn gv_divergence<'t>(
    cx: TraceCx<'t>,
    base: &str,
    ndim: u8,
    geo: &Option<CellGeometryGv<'t>>,
    spacing: &[Spacing],
) -> Gv<'t> {
    let flux = FaceFlux::Gas(base);
    match geo {
        Some(cell) => flux.weighted(cx, ndim as usize, cell),
        None => flux.per_width(cx, ndim as usize, |dd| gv_axis_width(cx, dd, spacing[dd])),
    }
}

/// the azimuthal momentum's divergence on an axisymmetric plane, in torque form:
/// `(1 / (V R_c)) sum_i (F_i[+e_i] A_hi_i R_hi_i - F_i A_lo_i R_lo_i)`, `R` the distance from the
/// symmetry axis at the cell centroid and at each face center. the two cells sharing a face take
/// one torque, so `sum V R_c M_phi` telescopes to the boundary faces and carries no geometric
/// source. the planes are spherical (r, theta) and cylindrical (R, z).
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
            (
                r_c * sin_c,
                [lo[0] * sin_c, r_c * lo[1].sin()],
                [hi[0] * sin_c, r_c * hi[1].sin()],
            )
        }
        Coords::Cylindrical => (r_c, [lo[0], r_c], [hi[0], r_c]),
        Coords::Cartesian => panic!("the azimuthal torque divergence is an axisymmetric plane's"),
    };
    let mut acc = Gv::ZERO;
    for dd in 0..2 {
        let flux = FaceFlux::Gas(base).read(cx, 2, dd);
        acc = acc + flux.high * geo.area_hi[dd] * lever_hi[dd]
            - flux.low * geo.area_lo[dd] * lever_lo[dd];
    }
    acc * geo.inv_volume / lever_c
}
