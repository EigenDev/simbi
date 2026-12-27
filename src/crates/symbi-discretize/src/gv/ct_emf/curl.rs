// =============================================================================
// curl.rs
//
// trace the staggered face update with the chart-specific circulation weights.
//
// usage:
//   use crate::gv::rmhd_ct_curl_2d_dir_gv;
// =============================================================================

use symbi_algebra::algebra::Numeric;
use symbi_carrier::Scalar;

use super::super::{
    Coords, Gv, Spacetime, Spacing, Tensor, TraceCx, ct_field, ct_field_at, gv_axis_face_at,
    gv_scale_factor,
};
use super::{gr_adm_at, gr_plane_pos, incident_key};
use crate::constrained_transport::{Axis, Edge, Face, advance_plane};
use symbi_ir::{
    CtFaceCt, CtScratchKey, CtWireName, KernelProgram, KernelWrite, SweepAxis, trace_kernel,
};

/// the orthogonal-curl scale-factor weights for the
/// curvilinear induction curl (h_p edge weights + the 1/(h_p1c h_p2c) face-center prefactor + the
/// transverse inverse widths). all Gv, from the cell index via gv_axis_face_at / gv_scale_factor.
struct CtCurlMetricGv<'t> {
    h1_here: Gv<'t>,
    h1_p2: Gv<'t>,
    h2_here: Gv<'t>,
    h2_p1: Gv<'t>,
    inv_pref: Gv<'t>,
    inv_dx_p1: Gv<'t>,
    inv_dx_p2: Gv<'t>,
}

fn ct_curl_metric_gv<'t>(
    cx: TraceCx<'t>,
    coords: Coords,
    spacing: &[Spacing],
    face: Face,
) -> CtCurlMetricGv<'t> {
    let dir = face.normal.index();
    let [p1, p2] = face.tangents().map(Axis::index);
    let [(_, u_high), (v_high, _)] = face.boundary();
    let pos_at =
        |off: [usize; 3]| [0, 1, 2].map(|aa| gv_axis_face_at(cx, aa, spacing[aa], off[aa] as i64));
    let pos_here = pos_at(face.at);
    let pos_p2 = pos_at(u_high.at);
    let pos_p1 = pos_at(v_high.at);
    let h1_here = gv_scale_factor(coords, p1, &pos_here);
    let h1_p2 = gv_scale_factor(coords, p1, &pos_p2);
    let h2_here = gv_scale_factor(coords, p2, &pos_here);
    let h2_p1 = gv_scale_factor(coords, p2, &pos_p1);

    let half = Gv::from_f64(0.5);
    let center: Vec<Gv> = (0..3)
        .map(|ax| {
            if ax == dir {
                gv_axis_face_at(cx, ax, spacing[ax], 0)
            } else {
                (gv_axis_face_at(cx, ax, spacing[ax], 0) + gv_axis_face_at(cx, ax, spacing[ax], 1))
                    * half
            }
        })
        .collect();
    // a face lying on the coordinate axis or at the origin has zero area: the spherical theta
    // face at a pole (h_phi = r sin theta = 0), the cylindrical R face at R = 0 (h_phi = R = 0)
    // and the spherical radial face at r = 0 (h_theta h_phi = r^2 sin theta = 0). the EMF loop
    // around such a face vanishes: on the axis its azimuthal edges have no length and its two
    // remaining edges are the same axis segment traversed both ways, and at the origin all
    // four edges have no length. the face-normal field there holds its value and the update is
    // zero in place of a division by the vanishing scale factor. the pole is detected on the
    // face position itself, since a theta bound computed as pi carries sin(theta) at roundoff
    // rather than zero.
    let pref = gv_scale_factor(coords, p1, &center) * gv_scale_factor(coords, p2, &center);
    let on_axis = match (coords, dir) {
        (Coords::Spherical, 1) => {
            let s = center[1].sin();
            (s * s).cmp_lt(Gv::from_f64(1.0e-18))
        }
        (Coords::Cylindrical, 0) | (Coords::Spherical, 0) => {
            (center[0] * center[0]).cmp_lt(Gv::from_f64(1.0e-24))
        }
        _ => Gv::ZERO.cmp_gt(Gv::ONE),
    };
    let inv_pref = Gv::select(on_axis, Gv::ZERO, Gv::ONE / pref);
    let inv_dx_p1 = Gv::ONE
        / (gv_axis_face_at(cx, p1, spacing[p1], 1) - gv_axis_face_at(cx, p1, spacing[p1], 0));
    let inv_dx_p2 = Gv::ONE
        / (gv_axis_face_at(cx, p2, spacing[p2], 1) - gv_axis_face_at(cx, p2, spacing[p2], 0));
    CtCurlMetricGv {
        h1_here,
        h1_p2,
        h2_here,
        h2_p1,
        inv_pref,
        inv_dx_p1,
        inv_dx_p2,
    }
}

// register the full positional geometry ABI even on faces whose weight
// needs only one coordinate.
fn pin_spacing(cx: TraceCx, spacing: &[Spacing], ndim: usize) {
    for aa in 0..ndim {
        let _ = gv_axis_face_at(cx, aa, spacing[aa], 0);
        let _ = gv_axis_face_at(cx, aa, spacing[aa], 1);
    }
}

// defer the far read until the chart has traced its geometry.
struct PlaneEdge<'t> {
    cx: TraceCx<'t>,
    near: Gv<'t>,
    dt: Gv<'t>,
    offset: [i32; 2],
}

impl<'t> PlaneEdge<'t> {
    fn far(&self) -> Gv<'t> {
        ct_field_at(
            self.cx,
            CtScratchKey::spelled(CtWireName::Ez),
            2,
            &self.offset,
        )
    }
}

fn plane_curl(
    axes: [usize; 2],
    dir: usize,
    spacing: Option<&[Spacing]>,
    change: impl for<'t> FnOnce(PlaneEdge<'t>, usize) -> Gv<'t>,
) -> KernelProgram {
    trace_kernel(|cx| {
        let b = ct_field(cx, CtFaceCt::BFaceSweep);
        let near = ct_field(cx, CtScratchKey::spelled(CtWireName::Ez));
        let dt = cx.scalar("dt");
        if let Some(spacing) = spacing {
            pin_spacing(cx, spacing, 2);
        }
        let next = advance_plane(axes, dir, b, |across, offset| {
            change(
                PlaneEdge {
                    cx,
                    near,
                    dt,
                    offset,
                },
                across,
            )
        });
        vec![KernelWrite::new("b_new", CtFaceCt::BFaceSweep, next.node())]
    })
}

/// Cartesian in-plane induction from the two z-directed edges of each face.
pub fn rmhd_ct_curl_2d_dir_gv(dir: SweepAxis) -> KernelProgram {
    plane_curl([0, 1], dir.index(), None, |edge, across| {
        let inv = edge.cx.scalar(["idx", "idy"][across]);
        let far = edge.far();
        edge.dt * inv * (far - edge.near)
    })
}

/// the R-z plane uses azimuthal edge lengths R and axial lengths one.
pub fn rmhd_ct_curl_cyl_rz_gv(dir: SweepAxis, spacing: &[Spacing]) -> KernelProgram {
    plane_curl([0, 2], dir.index(), Some(spacing), |edge, across| {
        let coord = |side| gv_axis_face_at(edge.cx, across, spacing[across], side);
        let inv = Gv::ONE / (coord(1) - coord(0));
        if across == 1 {
            let far = edge.far();
            edge.dt * inv * (far - edge.near)
        } else {
            let lo = coord(0);
            let hi = coord(1);
            let center = (lo + hi) * Gv::HALF;
            let far = edge.far();
            edge.dt * (Gv::ONE / center) * inv * (hi * far - lo * edge.near)
        }
    })
}

/// the R-phi plane uses a physical azimuthal width R_face dphi.
pub fn rmhd_ct_curl_cyl_rphi_gv(dir: SweepAxis, spacing: &[Spacing]) -> KernelProgram {
    plane_curl([0, 1], dir.index(), Some(spacing), |edge, across| {
        let coord = |side| gv_axis_face_at(edge.cx, across, spacing[across], side);
        let radius = (across == 1).then(|| gv_axis_face_at(edge.cx, 0, spacing[0], 0));
        let inv = Gv::ONE / (coord(1) - coord(0));
        let far = edge.far();
        if let Some(radius) = radius {
            edge.dt * (Gv::ONE / radius) * inv * (far - edge.near)
        } else {
            edge.dt * inv * (far - edge.near)
        }
    })
}

/// spherical poloidal fluxes use r sin(theta) on azimuthal edges and
/// midpoint quadrature in the transverse face measure.
pub fn rmhd_ct_curl_2d_sph_gv(dir: SweepAxis, spacing: &[Spacing]) -> KernelProgram {
    plane_curl([0, 1], dir.index(), Some(spacing), |edge, across| {
        let half = Gv::from_f64(0.5);
        let radius = (across == 1).then(|| gv_axis_face_at(edge.cx, 0, spacing[0], 0));
        let lo = gv_axis_face_at(edge.cx, across, spacing[across], 0);
        let hi = gv_axis_face_at(edge.cx, across, spacing[across], 1);
        let center = (lo + hi) * half;
        let inv = Gv::ONE / (hi - lo);
        let far = edge.far();
        if let Some(radius) = radius {
            edge.dt
                * (Gv::ONE / (radius * center.sin()))
                * inv
                * (hi.sin() * far - lo.sin() * edge.near)
        } else {
            edge.dt * (Gv::ONE / center) * inv * (hi * far - lo * edge.near)
        }
    })
}

/// curved planes carry densitized corner EMFs. the face measure uses
/// sqrt(gamma) at the face center and the coordinate width across it.
pub fn rmhd_ct_curl_2d_sph_gr_gv(
    dir: usize,
    spacetime: Spacetime,
    coords: Coords,
    spacing: &[Spacing],
    axes: &[usize],
) -> KernelProgram {
    plane_curl([axes[0], axes[1]], dir, Some(spacing), |edge, across| {
        let half = Gv::from_f64(0.5);
        let coord = |aa: usize, side| gv_axis_face_at(edge.cx, aa, spacing[aa], side);
        let x = coord(0, 0);
        let x_hi = (across == 0).then(|| coord(0, 1));
        let y = coord(1, 0);
        let (pos, lo, hi) = if let Some(hi) = x_hi {
            let pos = gr_plane_pos(coords, axes, (x + hi) * half, y);
            (pos, x, hi)
        } else {
            let hi = coord(1, 1);
            let pos = gr_plane_pos(coords, axes, x, (y + hi) * half);
            (pos, y, hi)
        };
        let sqrtg = gr_adm_at(edge.cx, spacetime, coords, pos).1;
        let area = sqrtg * (hi - lo);
        edge.dt * (edge.far() - edge.near) / area
    })
}

fn incident<'t>(cx: TraceCx<'t>, face: Face, edge: Edge) -> Gv<'t> {
    ct_field_at(
        cx,
        incident_key(face, edge, 3),
        3,
        &edge.at.map(|ii| ii as i32),
    )
}

/// Cartesian and orthogonal 3D faces use the same cyclic stencil.
/// orthogonal fields carry edge scale factors inside each difference.
pub fn rmhd_ct_curl_3d_dir_gv(coords: Coords, spacing: &[Spacing], dir: usize) -> KernelProgram {
    let face = Face::at_origin(dir);
    trace_kernel(|cx| {
        let b = ct_field(cx, CtFaceCt::BFaceSweep);
        let dt = cx.scalar("dt");
        let [u, _] = face.tangents();
        let curl = if coords == Coords::Cartesian {
            let inv_u = cx.scalar("id_p1");
            let inv_v = cx.scalar("id_p2");
            face.induction_rate(|across, low, high| {
                let inv = if across == u { inv_u } else { inv_v };
                let near = incident(cx, face, low);
                inv * (incident(cx, face, high) - near)
            })
        } else {
            let m = ct_curl_metric_gv(cx, coords, spacing, face);
            m.inv_pref
                * face.induction_rate(|across, low, high| {
                    let (w0, w1, inv) = if across == u {
                        (m.h2_here, m.h2_p1, m.inv_dx_p1)
                    } else {
                        (m.h1_here, m.h1_p2, m.inv_dx_p2)
                    };
                    let near = incident(cx, face, low);
                    let far = incident(cx, face, high);
                    (w1 * far - w0 * near) * inv
                })
        };
        let next = b + dt * curl;
        vec![KernelWrite::new("b_new", CtFaceCt::BFaceSweep, next.node())]
    })
}

/// densitized edge samples already include the metric. divide the
/// coordinate curl by the face value of sqrt(gamma) once.
pub fn rmhd_ct_curl_3d_gr_dir_gv(
    dir: usize,
    spacetime: Spacetime,
    coords: Coords,
    spacing: &[Spacing],
) -> KernelProgram {
    let face = Face::at_origin(dir);
    trace_kernel(|cx| {
        let b = ct_field(cx, CtFaceCt::BFaceSweep);
        let dt = cx.scalar("dt");
        pin_spacing(cx, spacing, 3);
        let half = Gv::from_f64(0.5);
        let a_f = |aa: usize, side| gv_axis_face_at(cx, aa, spacing[aa], side);
        let a_c = |aa: usize| (a_f(aa, 0) + a_f(aa, 1)) * half;
        let [p1, p2] = face.tangents().map(Axis::index);
        let mut x = [Gv::ZERO; 3];
        x[dir] = a_f(dir, 0);
        x[p1] = a_c(p1);
        x[p2] = a_c(p2);
        let sqrtg = gr_adm_at(cx, spacetime, coords, Tensor::new(x)).1;
        let curl = face.induction_rate(|across, low, high| {
            let near = incident(cx, face, low);
            let far = incident(cx, face, high);
            let aa = across.index();
            (far - near) * (Gv::ONE / (a_f(aa, 1) - a_f(aa, 0)))
        });
        let next = b + dt * curl / sqrtg;
        vec![KernelWrite::new("b_new", CtFaceCt::BFaceSweep, next.node())]
    })
}
