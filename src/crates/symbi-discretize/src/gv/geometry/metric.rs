// =============================================================================
// metric.rs
//
// evaluate metric coefficients at grid locations.
//
// usage:
//   cargo check -p symbi-discretize
// =============================================================================

use symbi_algebra::Numeric;
use symbi_geometry::Metric;
use super::{
    Coords, Gv, KerrKS, KerrKSCartesian, KerrKSCylindrical, SchwarzschildKS,
    SchwarzschildKSCartesian, SchwarzschildKSCylindrical, Spacetime, Spacing, Tensor, TraceCx,
    gv_faces,
};

/// the GR lapse weight `alpha(x)` for the spatial-RHS densitization (valencia 3+1). the conserved
/// update `d_t(sqrt(gamma) U) + d_i(sqrt(-g) F) = sqrt(-g) S` reduces, on a static diagonal
/// background, to weighting the flux divergence + the geometric momentum source by the lapse
/// (`sqrt(-g) = alpha sqrt(gamma)`; in schwarzschild coordinates `sqrt(-g) = sqrt(gamma_flat)`,
/// which leaves the face areas flat and folds `1/sqrt(gamma) = alpha/sqrt(gamma_flat)` into a single
/// `alpha` on the RHS). a flat spacetime has `alpha = 1` -> `None`,
/// so the RHS is left as written and bit-identical on a flat metric. a GR metric (schwarzschild)
/// returns `Some(alpha)` dispatched `Coords -> concrete Metric -> metric.lapse(centroid)` as a
/// traced Gv expression in the cell coordinate (the coordinate-dispatch pattern).
pub(crate) fn gv_lapse_weight<'t>(
    cx: TraceCx<'t>,
    coords: Coords,
    spacetime: Spacetime,
    coord_centroid: &[Gv<'t>],
) -> Option<Gv<'t>> {
    match (spacetime, coords) {
        // flat (minkowski) lapse alpha = 1: the densitization is the identity, so the weight is
        // elided from the graph (the unity multiply stays out) -> bit-identical.
        (Spacetime::Minkowski, _) => None,
        // cartesian kerr-schild is gridded on cartesian axes: alpha = 1/sqrt(1 + 2M/|x|) is
        // evaluated at the full cartesian position (the metric computes r = |x| internally). the
        // spherical shortcut r = coord_centroid[0] would use the x-coordinate as the radius —
        // wrong, and asymmetric under x <-> y.
        (Spacetime::SchwarzschildKS, Coords::Cartesian) => {
            let x = Tensor::<Gv, 3>::new(std::array::from_fn(|c| {
                coord_centroid.get(c).copied().unwrap_or(Gv::ZERO)
            }));
            Some(
                SchwarzschildKSCartesian {
                    mass: cx.scalar("schwarzschild_mass"),
                }
                .lapse(x),
            )
        }
        // cylindrical kerr-schild: alpha = 1/sqrt(1 + 2M/r), r = sqrt(R^2 + z^2) the spherical radius
        // at the full (R, phi, z) position — the metric reads both slots 0 and 2 (the cylindrical
        // R and z). the same radial-shortcut trap the cartesian arm names above.
        (Spacetime::SchwarzschildKS, Coords::Cylindrical) => {
            let x = Tensor::<Gv, 3>::new(std::array::from_fn(|c| {
                coord_centroid.get(c).copied().unwrap_or(Gv::ZERO)
            }));
            Some(
                SchwarzschildKSCylindrical {
                    mass: cx.scalar("schwarzschild_mass"),
                }
                .lapse(x),
            )
        }
        // cartesian spinning kerr: alpha = 1/sqrt(1 + 2H |l|^2) at the full cartesian position
        // (the metric solves the oblate-spheroidal radius internally); the radius on this chart
        // is a function of all three cartesian slots.
        (Spacetime::KerrKS, Coords::Cartesian) => {
            let x = Tensor::<Gv, 3>::new(std::array::from_fn(|c| {
                coord_centroid.get(c).copied().unwrap_or(Gv::ZERO)
            }));
            let mass = cx.scalar("schwarzschild_mass");
            let spin = cx.scalar("kerr_spin");
            Some(KerrKSCartesian { mass, spin }.lapse(x))
        }
        (Spacetime::KerrKS, Coords::Cylindrical) => {
            let x = Tensor::<Gv, 3>::new(std::array::from_fn(|c| {
                coord_centroid.get(c).copied().unwrap_or(Gv::ZERO)
            }));
            let mass = cx.scalar("schwarzschild_mass");
            let spin = cx.scalar("kerr_spin");
            Some(KerrKSCylindrical { mass, spin }.lapse(x))
        }
        // spherical charts: r = the radial centroid (coordinate slot 0). the schwarzschild /
        // kerr-schild lapses are radial-only; the spinning-kerr lapse also reads the polar centroid
        // (slot 1) through Sigma = r^2 + a^2 cos^2(theta).
        _ => Some(gv_metric_lapse_at(
            cx,
            spacetime,
            coord_centroid[0],
            coord_centroid.get(1).copied(),
        )),
    }
}

/// the per-axis arithmetic cell midpoints. a cell's stored value is its cell average, and the
/// point where a smooth field's average equals its point value to second order depends on the
/// measure the average is taken against: the area-weighted law integrates against the chart's
/// volume element and reads the volume-weighted centroid, while the densitized law integrates
/// against the plain coordinate volume — its measure rides inside the conserved variable — and
/// reads the midpoint. on a spherical radial axis the two differ by `dr^2/(6r)`, which offsets a
/// pointwise connection source from the flux difference it must balance at exactly the order of
/// the truncation error.
pub(crate) fn gv_cell_midpoints<'t>(
    cx: TraceCx<'t>,
    spacing: &[Spacing],
    ndim: usize,
) -> Vec<Gv<'t>> {
    let (lo, hi, _) = gv_faces(cx, spacing, ndim);
    let half = Gv::from_f64(0.5);
    (0..ndim).map(|d| (lo[d] + hi[d]) * half).collect()
}

/// the full-chart spatial measure `sqrt(det gamma)` at a 3-slot coordinate position, dispatched
/// `(Spacetime, Coords) -> concrete Metric -> Metric::volume_factor`. always evaluated at the
/// metric's full spatial dimension, so a reduced grid still carries the suppressed directions: on a
/// 1D radial spherical grid the measure is `r^2 sin(theta) sqrt(gamma_rr)`, of which the 1x1 radial
/// block alone would keep only `sqrt(gamma_rr)`. paired with the lapse it gives the four-volume
/// densitization `sqrt(-g) = alpha sqrt(det gamma)`. curved spacetimes alone reach this; the
/// flat measure is the coordinate volume element.
pub(crate) fn gv_metric_volume_factor_at<'t>(
    cx: TraceCx<'t>,
    spacetime: Spacetime,
    coords: Coords,
    x: Tensor<Gv<'t>, 3>,
) -> Gv<'t> {
    let mass = cx.scalar("schwarzschild_mass");
    match (spacetime, coords) {
        (Spacetime::SchwarzschildKS, Coords::Cartesian) => {
            SchwarzschildKSCartesian { mass }.volume_factor(x)
        }
        (Spacetime::SchwarzschildKS, Coords::Cylindrical) => {
            SchwarzschildKSCylindrical { mass }.volume_factor(x)
        }
        (Spacetime::SchwarzschildKS, _) => SchwarzschildKS { mass }.volume_factor(x),
        (Spacetime::KerrKS, Coords::Cartesian) => KerrKSCartesian {
            mass,
            spin: cx.scalar("kerr_spin"),
        }
        .volume_factor(x),
        (Spacetime::KerrKS, Coords::Cylindrical) => KerrKSCylindrical {
            mass,
            spin: cx.scalar("kerr_spin"),
        }
        .volume_factor(x),
        (Spacetime::KerrKS, _) => KerrKS {
            mass,
            spin: cx.scalar("kerr_spin"),
        }
        .volume_factor(x),
        (Spacetime::Minkowski, _) => {
            unreachable!("the flat measure is the coordinate volume element")
        }
    }
}

/// the analytic lapse alpha(r) as a traced Gv, dispatched `Spacetime -> concrete Metric ->
/// Metric::lapse` — the single codegen seam for the GR lapse. every consumer (the densitization cell
/// weight `gv_lapse_weight`, the CFL/shift kernels) reads the lapse here, so a new analytic background
/// is a new `Metric` impl + one arm. `M` rides as the
/// host-filled scalar `schwarzschild_mass` so the kernel stays M-agnostic. curved spacetimes alone
/// reach this (the flat weight is elided by the caller); a flat call is a bug.
/// `theta` is required by the spinning-kerr arm (Sigma depends on the polar angle); the
/// radial-only backgrounds read `r` alone, and a theta-less caller requesting kerr is a
/// bake-time bug.
pub(crate) fn gv_metric_lapse_at<'t>(
    cx: TraceCx<'t>,
    spacetime: Spacetime,
    r: Gv<'t>,
    theta: Option<Gv<'t>>,
) -> Gv<'t> {
    let mass = cx.scalar("schwarzschild_mass");
    match spacetime {
        // alpha = sqrt(1 - 2M/r) (schwarzschild coords) / alpha = 1/sqrt(1 + 2M/r) (kerr-schild),
        // each from its `Metric` impl (the single source of the lapse expression).
        Spacetime::SchwarzschildKS => SchwarzschildKS { mass }.lapse(Tensor::new([r])),
        Spacetime::KerrKS => {
            let spin = cx.scalar("kerr_spin");
            let th = theta.expect("the kerr lapse requires the polar coordinate");
            KerrKS { mass, spin }.lapse(Tensor::new([r, th, Gv::ZERO]))
        }
        Spacetime::Minkowski => unreachable!("flat lapse is elided by the densitization caller"),
    }
}

/// the analytic lapse square alpha^2(r) from `Metric::lapse_sq` — the CFL radial coordinate-speed
/// factor alpha sqrt(gamma^{rr}) = alpha^2 for the det-g-flat family (schwarzschild alpha^2 = f;
/// kerr-schild alpha^2 = 1/(1 + 2M/r)). the closed form, so the genericized wave-speed map
/// reproduces the pre-refactor `f` node bitwise (squaring `lapse()` rounds differently). curved
/// spacetimes alone reach this.
pub(crate) fn gv_metric_lapse_sq_at<'t>(
    cx: TraceCx<'t>,
    spacetime: Spacetime,
    r: Gv<'t>,
    theta: Option<Gv<'t>>,
) -> Gv<'t> {
    let mass = cx.scalar("schwarzschild_mass");
    match spacetime {
        Spacetime::SchwarzschildKS => SchwarzschildKS { mass }.lapse_sq(Tensor::new([r])),
        Spacetime::KerrKS => {
            let spin = cx.scalar("kerr_spin");
            let th = theta.expect("the kerr lapse-square requires the polar coordinate");
            KerrKS { mass, spin }.lapse_sq(Tensor::new([r, th, Gv::ZERO]))
        }
        Spacetime::Minkowski => unreachable!("flat lapse-square is elided by the CFL caller"),
    }
}

/// the analytic radial shift beta^r(r) from `Metric::shift` — nonzero on a shifted background
/// (kerr-schild beta^r = 2M/(r + 2M)); the static diagonal cases (minkowski, schwarzschild) have
/// beta = 0 -> None, so the caller elides the shift term and the arithmetic stays bit-identical
/// (the `- 0` stays out of the graph).
pub(crate) fn gv_metric_shift_r_at<'t>(
    cx: TraceCx<'t>,
    spacetime: Spacetime,
    r: Gv<'t>,
    theta: Option<Gv<'t>>,
) -> Option<Gv<'t>> {
    match spacetime {
        Spacetime::Minkowski => None,
        Spacetime::SchwarzschildKS => {
            let mass = cx.scalar("schwarzschild_mass");
            Some(SchwarzschildKS { mass }.shift(Tensor::new([r]))[0])
        }
        Spacetime::KerrKS => {
            let mass = cx.scalar("schwarzschild_mass");
            let spin = cx.scalar("kerr_spin");
            let th = theta.expect("the kerr shift requires the polar coordinate");
            Some(KerrKS { mass, spin }.shift(Tensor::new([r, th, Gv::ZERO]))[0])
        }
    }
}
