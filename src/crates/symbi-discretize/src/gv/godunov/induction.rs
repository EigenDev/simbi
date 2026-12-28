// =============================================================================
// induction.rs
//
// evolve cell magnetic fields from magnetic flux divergence.
//
// usage:
//   cargo check -p symbi-discretize
// =============================================================================

use crate::gv::ports::Magnetic;
use symbi_ir::{PhysComp, SweepAxis};
use super::{
    CellGeometryGv, Coords, Gv, InductionFlux, KernelProgram, Spacetime, Spacing,
    TraceCx, coordinate_slots, gv_axis_face_at, gv_axis_width, gv_lapse_weight,
    oop_curl_geometry_sph_r_gv, oop_curl_geometry_sph_rtheta_gv, trace_kernel,
};
use symbi_algebra::Numeric;

/// a physical magnetic component carries the two transverse scale
/// factors of its curl. contravariant components use the cell measure.
enum InductionMeasure<'t> {
    Cell,
    Coordinate,
    Curl(CellGeometryGv<'t>),
}

fn induction_measure<'t>(
    cx: TraceCx<'t>,
    coords: Coords,
    spacetime: Spacetime,
    spacing: &[Spacing],
    axes: &[usize],
    Magnetic(component): Magnetic,
) -> InductionMeasure<'t> {
    use InductionMeasure::*;
    match (spacetime, coords, axes, component.index()) {
        // B_phi integrates over dR dz. B_z on the same radial line
        // carries the cell's R dR measure.
        (Spacetime::Minkowski, Coords::Cylindrical, [0, 2] | [0], 1) => Coordinate,
        // the spherical transverse curl carries one power of radius.
        (Spacetime::Minkowski, Coords::Spherical, [0, 1], 2) => {
            Curl(oop_curl_geometry_sph_rtheta_gv(cx, spacing))
        }
        (Spacetime::Minkowski, Coords::Spherical, [0], _) => {
            Curl(oop_curl_geometry_sph_r_gv(cx, spacing))
        }
        _ => Cell,
    }
}

/// trace geometry before loading any flux. flat cartesian components
/// share the local widths. the covariant law multiplies the divergence
/// by the lapse at the cell centroid.
fn bcell_flux_divs_gv<'t>(
    cx: TraceCx<'t>,
    coords: Coords,
    spacetime: Spacetime,
    spacing: &[Spacing],
    axes: &[usize],
    components: &[Magnetic],
) -> Vec<Gv<'t>> {
    let ndim = axes.len();
    if coords == Coords::Cartesian && spacetime == Spacetime::Minkowski {
        let widths: Vec<_> = (0..ndim)
            .map(|dd| gv_axis_width(cx, dd, spacing[dd]))
            .collect();
        return components
            .iter()
            .map(|&cc| InductionFlux(cc).per_width(cx, ndim, |dd| widths[dd]))
            .collect();
    }

    let cell = CellGeometryGv::for_spacetime(cx, coords, spacetime, spacing, axes, ndim);
    let measures: Vec<_> = components
        .iter()
        .map(|&cc| {
            let measure = induction_measure(cx, coords, spacetime, spacing, axes, cc);
            (InductionFlux(cc), measure)
        })
        .collect();
    let position = coordinate_slots(axes, &cell.centroid);
    let lapse = gv_lapse_weight(cx, coords, spacetime, &position);
    measures
        .into_iter()
        .map(|(flux, measure)| {
            let div = match measure {
                InductionMeasure::Cell => flux.weighted(cx, ndim, &cell),
                InductionMeasure::Coordinate => flux.per_width(cx, ndim, |dd| {
                    gv_axis_face_at(cx, dd, spacing[dd], 1)
                        - gv_axis_face_at(cx, dd, spacing[dd], 0)
                }),
                InductionMeasure::Curl(curl) => flux.weighted(cx, ndim, &curl),
            };
            lapse.map_or(div, |alpha| alpha * div)
        })
        .collect()
}

/// the out-of-plane (non-CT) magnetic components for a chart: the B-vector slots whose coordinate
/// lies outside the grid axes. the in-plane slots live on staggered faces and are re-derived
/// cell-centered by `bcell_from_bface = interp(bface)`, so the predictor leaves them alone; the
/// complement — the out-of-plane components — live purely at cell centers and are evolved here as
/// conserved variables. cartesian `[0..ndim)` grid -> `[ndim..ncomp)`; cyl r-z (axes [0,2])
/// -> {phi=1}; sph r-theta (axes [0,1]) -> {phi=2}; a fully-gridded 3D chart -> empty.
fn oop_components(ncomp: usize, axes: &[usize]) -> Vec<Magnetic> {
    (0..ncomp)
        .filter(|cc| !axes.contains(cc))
        .map(|cc| Magnetic(PhysComp::new(cc)))
        .collect()
}

/// the induction update for magnetic components perpendicular to the
/// grid. constrained transport supplies the components on grid axes.
#[derive(Clone, Copy)]
pub enum CellFieldStage {
    Euler,
    Rk2,
    Blend,
}

impl CellFieldStage {
    /// the bake and the dispatcher share the same field layout for each stage.
    pub fn kernel_name(self, suffix: &str, ndim: usize) -> String {
        let stage = match self {
            Self::Euler => "euler",
            Self::Rk2 => "rk2",
            Self::Blend => "blend",
        };
        format!("rmhd_bcell_godunov_{stage}{suffix}_{ndim}d")
    }

    /// the step snapshot and the Euler result take the gas stage weights.
    /// the trapezoidal row adds before scaling to preserve its rounding.
    pub fn trace(
        self,
        coords: Coords,
        spacetime: Spacetime,
        spacing: &[Spacing],
        ncomp: usize,
        axes: &[usize],
    ) -> KernelProgram {
        let ndim = axes.len();
        trace_kernel(|cx| {
            let oop = oop_components(ncomp, axes);
            let snapshot = match self {
                Self::Euler => None,
                Self::Rk2 | Self::Blend => Some(
                    oop.iter()
                        .map(|&cc| cc.snapshot().read(cx))
                        .collect::<Vec<_>>(),
                ),
            };
            let bc: Vec<_> = oop
                .iter()
                .map(|&cc| cc.cell().read(cx))
                .collect();
            // the positional flux bindings run in axis-major order.
            for dd in 0..ndim {
                for &cc in &oop {
                    cc.flux_on(SweepAxis::new(dd, ndim)).register(cx);
                }
            }
            let dt = cx.scalar("dt");
            let corrector = snapshot.map(|start| {
                let weights = match self {
                    Self::Blend => (cx.scalar("a0"), cx.scalar("ac")),
                    _ => {
                        let half = Gv::from_f64(0.5);
                        (half, half)
                    }
                };
                (start, weights)
            });
            let divs = bcell_flux_divs_gv(cx, coords, spacetime, spacing, axes, &oop);
            oop.iter()
                .enumerate()
                .map(|(ii, &cc)| {
                    let euler = bc[ii] - dt * divs[ii];
                    let field = match &corrector {
                        None => euler,
                        Some((start, (half, _))) if matches!(self, Self::Rk2) => *half * (start[ii] + euler),
                        Some((start, (a0, ac))) => *a0 * start[ii] + *ac * euler,
                    };
                    cc.cell().replace(field)
                })
                .collect()
        })
    }
}
