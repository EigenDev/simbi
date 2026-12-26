// =============================================================================
// mask.rs
//
// assign body masks from signed distances.
//
// usage:
//   cargo check -p symbi-discretize
// =============================================================================

use symbi_algebra::Numeric;
use super::{Coords, Gv, ParamExpr, SdfExpr, TraceCx, is_cyl_rz};

/// the mask geometry with an optional config CSG. `None`: a sphere of runtime radius
/// `body_0_racc` (the AOT kernel). `Some(shape)`: the shape — authored in the body-local
/// frame as f64 constants — lifted to Gv constants and translated to the runtime center. so a
/// moving body rides the same kernel: only `body_0_pos_*` changes per step; the shape geometry
/// is baked in as constants. (rotation would compose a runtime orientation transform on
/// `x` before the shape; translation alone is the moving-body core.)
///
/// `center` is the body's center of mass and its mask/geometric center at once — they coincide for
/// a symmetric body (sphere, symmetric CSG). everything dynamical (translation, gravity, the
/// omega x r wall velocity, the torque moment arm `x - center`) is referenced to the com, so an
/// asymmetric mass distribution would offset the mask placement alone.
/// the drain rate for a spherical accretor: the faster of one acoustic-cell
/// crossing and free fall through the mask,
/// `max(signal_speed / (c_drain dx), sqrt(GM / r_acc^3))`.
///
/// `c_drain = 1` gives one signal-crossing time and the gravitational arm
/// prevents a resolved accretor from becoming less absorbing than free fall.
/// The state-dependent acoustic arm is non-self-amplifying under the pure
/// drain: uniform conserved scaling preserves velocity, specific internal
/// energy, and hence sound speed exactly.
pub(super) fn body_mask_sdf_shaped<'t>(
    cx: TraceCx<'t>,
    center: [Gv<'t>; 3],
    shape: Option<&SdfExpr<f64, 3>>,
) -> SdfExpr<Gv<'t>, 3> {
    match shape {
        None => SdfExpr::<Gv, 3>::Sphere {
            center,
            radius: cx.scalar("body_0_racc"),
        },
        Some(s) => s.lift(&|c| Gv::from_f64(c)).translated(center),
    }
}

/// the spinning body's mask: the shape lifted to Gv constants, rotated by the runtime orientation
/// matrix `R` (the body's full 3D orientation, integrated on the CPU from its angular velocity and
/// read here as the 9 row-major scalars `body_0_rot_0..8`), then translated to the runtime body
/// position. one kernel handles any orientation, so a freely-tumbling body reuses it; the mask + its
/// Dual-autodiff normal track `R` as it evolves.
pub(super) fn body_mask_sdf_spinning<'t>(
    cx: TraceCx<'t>,
    center: [Gv<'t>; 3],
    shape: &SdfExpr<f64, 3>,
) -> SdfExpr<Gv<'t>, 3> {
    let rot: [[Gv; 3]; 3] = std::array::from_fn(|i| {
        std::array::from_fn(|j| cx.scalar(&format!("body_0_rot_{}", i * 3 + j)))
    });
    shape
        .lift(&|c| Gv::from_f64(c))
        .rotated(rot)
        .translated(center)
}

/// the saturation lemma at the mask seam: `chi = 0.5(1 - tanh(phi/w))` is
/// exactly zero in f64 once `phi > DRAIN_SUPPORT_WIDTHS * w`, so the mask is
/// supported by its geometry's bounding ball padded by that many cell widths.
/// tagging chi where the mask is built lets `with_derived_support`
/// propagate the ball to every write, keeping support and mask in step.
/// the ball is a coordinate-space region: the identity chart alone can spell
/// the cartesian mask ball in grid coordinates, so curvilinear kernels stay
/// untagged and derive Everywhere (dispatch already falls back to the whole
/// interior off-cartesian). a spinning shape sweeps every orientation about
/// the body position, so its ball is position-centered with the body-local
/// offset folded into the radius.
pub(super) fn tag_body_mask<'t>(
    cx: TraceCx<'t>,
    chi: &Gv<'t>,
    coords: Coords,
    ndim: usize,
    axes: &[usize],
    shape: Option<&SdfExpr<f64, 3>>,
    spin: bool,
) {
    // the (r, z) section's on-axis mask region is a genuine coordinate ball
    // (identity embedding), so the sphere mask tags there too; every other
    // curvilinear chart derives Everywhere. shaped CSG stays cartesian-only.
    let rz_sphere = is_cyl_rz(coords, ndim, axes) && shape.is_none();
    if coords != Coords::Cartesian && !rz_sphere {
        return;
    }
    let pad = ParamExpr::constant(crate::ibm::DRAIN_SUPPORT_WIDTHS)
        * ParamExpr::min_of(
            (0..ndim)
                .map(|a| ParamExpr::param(&format!("dx_{a}")))
                .collect(),
        );
    let pos = |a: usize| ParamExpr::param(&format!("body_0_pos_{a}"));
    let (center, radius) = match shape {
        None => (
            (0..ndim).map(pos).collect(),
            ParamExpr::param("body_0_racc") + pad,
        ),
        Some(s) => {
            let (lc, lr) = s.bounding_ball().expect(
                "a shaped immersed body must be bounded (a complement has no support ball)",
            );
            if spin {
                let lc_norm = (lc[0] * lc[0] + lc[1] * lc[1] + lc[2] * lc[2]).sqrt();
                (
                    (0..ndim).map(pos).collect(),
                    ParamExpr::constant(lr + lc_norm) + pad,
                )
            } else {
                (
                    (0..ndim)
                        .map(|a| pos(a) + ParamExpr::constant(lc[a]))
                        .collect(),
                    ParamExpr::constant(lr) + pad,
                )
            }
        }
    };
    cx.tag_support_ball(chi, center, radius);
}
