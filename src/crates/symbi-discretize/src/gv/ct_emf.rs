// =============================================================================
// ct_emf.rs
//
// rmhd constrained-transport stack: staggered curl, edge-emf (uct hll/hllc/hlld), face->cell b, cell-b predictors.
// =============================================================================

use super::*;
use symbi_algebra::{FaceNormal, Normalized, Physical};
use symbi_hydro::energy::{Adiabatic, EnergyModel, IsoModel};
use symbi_hydro::mhd_state::MhdPrimG;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::state::PrimFromSlots;
use symbi_ir::{
    CtCellCt, CtEdgeCt, CtFaceCt, CtScratchKey, CtWireName, PhysComp, PlaneComp, SweepAxis,
    Transverse,
};
use symbi_ir::{KernelProgram, KernelWrite, KernelWrites, trace_kernel};

/// chart-generic ADM data (lapse alpha, sqrt(det gamma), full shift beta) at a world position, for
/// the curved-spacetime CT stack. one (spacetime, coords) match selects the KS-family metric of the
/// active chart. the shift is the full 3-vector: a chart with a transverse in-plane shift (cartesian
/// carries it on every axis, cylindrical on r and z) contributes both plane components to the
/// transport EMF; the spherical polar chart has beta only along r, so its second plane component
/// vanishes identically and the generic form reduces to the single-shift spherical EMF.
fn gr_adm_at<'t>(
    cx: TraceCx<'t>,
    spacetime: Spacetime,
    coords: Coords,
    x: Tensor<Gv<'t>, 3>,
) -> (Gv<'t>, Gv<'t>, Tensor<Gv<'t>, 3>) {
    use symbi_geometry::Metric;
    // spinning kerr on the cartesian chart: the rank-1 kerr-schild update with the
    // oblate-spheroidal radius; non-diagonal gamma + shift on every axis.
    fn adm<'t, M: Metric<Gv<'t>, 3>>(
        m: &M,
        x: Tensor<Gv<'t>, 3>,
    ) -> (Gv<'t>, Gv<'t>, Tensor<Gv<'t>, 3>) {
        (m.lapse(x), m.sqrt_det_gamma(x), m.shift(x))
    }
    with_ks_metric!(cx, spacetime, coords, "the GR CT stack", |m| adm(&m, x))
}

/// the chart-generic spatial metric (gamma + gamma^{-1}) at a world position — the tetrad-frame
/// HLLD fan needs the full metric beyond the ADM scalars. same (spacetime, coords) selection as
/// [`gr_adm_at`]; the orthonormal_basis(dir) gram-schmidt of this gamma is the tetrad.
fn gr_spatial_metric_at<'t>(
    cx: TraceCx<'t>,
    spacetime: Spacetime,
    coords: Coords,
    x: Tensor<Gv<'t>, 3>,
) -> SpatialMetric<Gv<'t>, 3> {
    use symbi_geometry::Metric;
    // spinning kerr on the cartesian chart: the rank-1 kerr-schild update with the
    // oblate-spheroidal radius; non-diagonal gamma + shift on every axis.
    fn adm<'t, M: Metric<Gv<'t>, 3>>(m: &M, x: Tensor<Gv<'t>, 3>) -> SpatialMetric<Gv<'t>, 3> {
        SpatialMetric::new(
            Gamma::new(m.spatial_metric(x)),
            GammaInv::new(m.spatial_metric_inv(x)),
        )
    }
    with_ks_metric!(cx, spacetime, coords, "the GR CT stack", |m| adm(&m, x))
}

/// the poloidal CT plane's in-plane physical components `(p1, p2)` in the cyclic order that fixes
/// the corner-EMF sign, and the grid axes `(g1, g2) = (pos(p1), pos(p2))` carrying them. the
/// out-of-plane component is `k = 3 - a0 - a1`; `p1 = (k+1) % 3`, `p2 = (k+2) % 3`. contiguous
/// identity axes (spherical/cartesian/disk `[0,1]`) give `(0, 1, 0, 1)`, so the shift indexing and
/// the +/-2 face reconstruction address grid axes 0/1 directly; the gapped cylindrical `(R, z)` set
/// `[0,2]` gives `(2, 0, 1, 0)` — phi is out-of-plane, `p1 = z` on grid axis 1, `p2 = R` on axis 0 —
/// so the shift pairs with the right velocity component and the reconstruction reads the axis whose
/// transverse halo the staggered field actually carries. matches the runtime `ct_edges` mapping.
fn gr_ct_plane(axes: &[usize]) -> (usize, usize, usize, usize) {
    let k = 3 - axes[0] - axes[1];
    let (p1, p2) = ((k + 1) % 3, (k + 2) % 3);
    let pos = |c: usize| {
        axes.iter()
            .position(|&a| a == c)
            .expect("an in-plane component is a grid axis")
    };
    (p1, p2, pos(p1), pos(p2))
}

/// the world position (3-vector) of a 2D CT-plane point: the two in-plane grid axes `axes = [a0, a1]`
/// take the coordinate values `(p0, p1)`; the ungridded slot takes the chart default (the equatorial
/// pi/2 for the spherical polar angle, zero elsewhere). one builder for every corner / face / cell
/// metric point of the poloidal CT, so the metric reads the true world position of each chart.
fn gr_plane_pos<'t>(coords: Coords, axes: &[usize], p0: Gv<'t>, p1: Gv<'t>) -> Tensor<Gv<'t>, 3> {
    Tensor::<Gv, 3>::new(std::array::from_fn(|c| {
        if c == axes[0] {
            p0
        } else if c == axes[1] {
            p1
        } else {
            gv_ungridded_slot(coords, c)
        }
    }))
}

/// the gardiner & stone CT-contact edge EMF (the soft-sign blend), carrier-generic at S=Gv.
/// a pointwise function of the 4 face EMFs, 4 cell-corner
/// EMFs, and 4 density fluxes: `s = f/(|f|+eps)`; `0.5*((a+b) + s*(a-b))`, transitions
/// continuously through f=0 (= a hard 3-way sign in the |f|>>eps limit). div(B) unaffected.
/// `band`, where given, holds each face's mass-flux roundoff in the order of `dflux`: a face
/// whose |f| lies within its band takes s = 0 exactly, the centered derivative.
/// the four face EMFs sum as (south + north) + (west + east) and the four derivatives as
/// (west - east) + (south - north). a mirror across either in-plane axis sends each pair to plus
/// or minus itself, so the edge EMFs of mirror-image inputs are mirror images to the last bit.
fn ct_contact_emf_gv<'t>(face_e: [Gv<'t>; 4], cell_e: [Gv<'t>; 4], dflux: [Gv<'t>; 4], band: Option<[Gv<'t>; 4]>) -> Gv<'t> {
    let [en, es, ee, ew] = face_e;
    let [ene, enw, ese, esw] = cell_e;
    let [fnf, fs, fe, fw] = dflux;
    let two = Gv::from_f64(2.0);
    let flux_scale = fnf.abs().max(fs.abs()).max(fe.abs()).max(fw.abs());
    let eps = Gv::from_f64(32.0 * f64::EPSILON) * flux_scale;
    let eavg = Gv::from_f64(0.25) * ((es + en) + (ew + ee));
    let soft = |f: Gv<'t>, resolved_above: Option<Gv<'t>>, a: Gv<'t>, b: Gv<'t>| {
        let denominator = f.abs() + eps;
        let nonzero = denominator.cmp_gt(Gv::ZERO);
        let divisor = Gv::select(nonzero, denominator, Gv::ONE);
        let s = Gv::select(nonzero, f / divisor, Gv::ZERO);
        let s = match resolved_above {
            Some(roundoff) => Gv::select(f.abs().cmp_gt(roundoff), s, Gv::ZERO),
            None => s,
        };
        Gv::from_f64(0.5) * ((a + b) + s * (a - b))
    };
    let [band_n, band_s, band_e, band_w] = match band {
        Some(b) => b.map(Some),
        None => [None; 4],
    };
    let de_jl = soft(fw, band_w, two * (es - esw), two * (en - enw)); // west
    let de_jr = soft(fe, band_e, two * (ese - es), two * (ene - en)); // east
    let de_kl = soft(fs, band_s, two * (ew - esw), two * (ee - ese)); // south
    let de_kr = soft(fnf, band_n, two * (enw - ew), two * (ene - ee)); // north
    eavg + Gv::from_f64(0.125) * ((de_jl - de_jr) + (de_kl - de_kr))
}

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
    dir: usize,
) -> CtCurlMetricGv<'t> {
    let p1 = (dir + 1) % 3;
    let p2 = (dir + 2) % 3;
    let pos_at = |off: [i64; 3]| {
        (0..3)
            .map(|ax| gv_axis_face_at(cx, ax, spacing[ax], off[ax]))
            .collect::<Vec<_>>()
    };
    let pos_here = pos_at([0, 0, 0]);
    let mut op2 = [0, 0, 0];
    op2[p2] = 1;
    let pos_p2 = pos_at(op2);
    let mut op1 = [0, 0, 0];
    op1[p1] = 1;
    let pos_p1 = pos_at(op1);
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
        (Coords::Cylindrical, 0) | (Coords::Spherical, 0) => (center[0] * center[0]).cmp_lt(Gv::from_f64(1.0e-24)),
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

/// the 2.5D in-plane CT curl B-update along a single face axis `dir` from the single
/// out-of-plane corner EMF Ez (cartesian), in-place on `b` (bface[dir]). one kernel per dir
/// (mirroring the 3D `rmhd_ct_curl_3d_dir`) because bx lives on x-faces and by on
/// y-faces — distinct staggered domains, each updated over its own face domain so
/// the high boundary face is covered. dir=0: dBx/dt = -dEz/dy -> b -= dt*idy*(Ez[j+1]-Ez);
/// dir=1: dBy/dt = +dEz/dx -> b += dt*idx*(Ez[i+1]-Ez). div(B)=0 preserved.
/// (the out-of-plane Bz rides the induction-flux divergence.)
pub fn rmhd_ct_curl_2d_dir_gv(dir: SweepAxis) -> KernelProgram {
    let dir = dir.index();
    trace_kernel(|cx| {
        let b = ct_field(cx, CtFaceCt::BFaceSweep);
        let ez = ct_field(cx, CtScratchKey::edge(CtEdgeCt::Emf, CtWireName::Ez));
        let dt = cx.scalar("dt");
        let b_new = if dir == 0 {
            let idy = cx.scalar("idy");
            let ez_jp = ct_field_at(
                cx,
                CtScratchKey::edge(CtEdgeCt::Emf, CtWireName::Ez),
                2,
                &[0, 1],
            );
            b - dt * idy * (ez_jp - ez)
        } else {
            let idx = cx.scalar("idx");
            let ez_ip = ct_field_at(
                cx,
                CtScratchKey::edge(CtEdgeCt::Emf, CtWireName::Ez),
                2,
                &[1, 0],
            );
            b + dt * idx * (ez_ip - ez)
        };
        vec![KernelWrite::new(
            "b_new",
            CtFaceCt::BFaceSweep,
            b_new.node(),
        )]
    })
}

/// the 2.5D cartesian ohmic resistive edge EMF: adds the anomalous/ohmic contribution `eta * J_z`
/// to the out-of-plane edge EMF `ez` (efield[0]) in place, where `J_z = dB_y/dx - dB_x/dy` is the
/// current on the z-edge from the staggered face field (`bx` = bface[0], `by` = bface[1]). the
/// difference stencil is the adjoint of the `E -> B` induction curl (`rmhd_ct_curl_2d_dir_gv`): its
/// `+1` neighbor offsets become the `-1` offsets here, so the composed `curl(eta * curl(B))` is a
/// negative-definite discrete laplacian and the field diffuses, decaying as `exp(-eta k^2 t)`.
/// the same div-B-clean curl then consumes `ez`, so the update holds div(B) at machine zero
/// (`div(curl) = 0` — the symbolic proof covers it). `eta = 0` is an exact no-op.
pub fn rmhd_resistive_emf_2d_gv() -> KernelProgram {
    trace_kernel(|cx| {
        let ez = ct_field(cx, CtScratchKey::edge(CtEdgeCt::Emf, CtWireName::Ez));
        let eta = cx.scalar("eta");
        let idx = cx.scalar("idx");
        let idy = cx.scalar("idy");
        let bx = ct_field(
            cx,
            CtScratchKey::face(CtFaceCt::BFace(Transverse::A), CtWireName::Bx),
        );
        let by = ct_field(
            cx,
            CtScratchKey::face(CtFaceCt::BFace(Transverse::B), CtWireName::By),
        );
        let bx_jm = ct_field_at(
            cx,
            CtScratchKey::face(CtFaceCt::BFace(Transverse::A), CtWireName::Bx),
            2,
            &[0, -1],
        ); // B_x at the neighbor below in y
        let by_im = ct_field_at(
            cx,
            CtScratchKey::face(CtFaceCt::BFace(Transverse::B), CtWireName::By),
            2,
            &[-1, 0],
        ); // B_y at the neighbor behind in x
        let jz = idx * (by - by_im) - idy * (bx - bx_jm);
        let ez_new = ez + eta * jz;
        vec![KernelWrite::new(
            "ez_new",
            CtScratchKey::edge(CtEdgeCt::Emf, CtWireName::Ez),
            ez_new.node(),
        )]
    })
}

/// the 3D cartesian ohmic resistive edge EMF along edge `dir`: adds `eta * J_dir` to that edge's EMF
/// (`emf` = efield[slot]) in place, where `J_dir = dB_p2/dx_p1 - dB_p1/dx_p2` is the current on the
/// dir-edge from the two transverse face components (`b_p1` = bface[p1], `b_p2` = bface[p2],
/// p1=(dir+1)%3, p2=(dir+2)%3). the `-1` difference offsets are the adjoint of the per-dir induction
/// curl `rmhd_ct_curl_3d_dir_gv` (whose `+1` reads they mirror), so the composed
/// `curl(eta * curl(B))` is the negative-definite discrete laplacian and the field diffuses.
/// the same div-B-clean 3D curl consumes the augmented EMF. `eta = 0` is a no-op.
pub fn rmhd_resistive_emf_3d_dir_gv(dir: SweepAxis) -> KernelProgram {
    let dir = dir.index();
    trace_kernel(|cx| {
        let p1 = (dir + 1) % 3;
        let p2 = (dir + 2) % 3;
        let emf = ct_field(cx, CtEdgeCt::Emf);
        let eta = cx.scalar("eta");
        let id_p1 = cx.scalar("id_p1");
        let id_p2 = cx.scalar("id_p2");
        let b_p1 = ct_field(
            cx,
            CtScratchKey::face(CtFaceCt::BFace(Transverse::A), CtWireName::BP1),
        );
        let b_p2 = ct_field(
            cx,
            CtScratchKey::face(CtFaceCt::BFace(Transverse::B), CtWireName::BP2),
        );
        let back = |ax: usize| -> [i32; 3] {
            let mut o = [0, 0, 0];
            o[ax] = -1;
            o
        };
        let b_p1_m = ct_field_at(
            cx,
            CtScratchKey::face(CtFaceCt::BFace(Transverse::A), CtWireName::BP1),
            3,
            &back(p2),
        ); // dB_p1/dx_p2, backward
        let b_p2_m = ct_field_at(
            cx,
            CtScratchKey::face(CtFaceCt::BFace(Transverse::B), CtWireName::BP2),
            3,
            &back(p1),
        ); // dB_p2/dx_p1, backward
        let j = id_p1 * (b_p2 - b_p2_m) - id_p2 * (b_p1 - b_p1_m);
        let emf_new = emf + eta * j;
        vec![KernelWrite::new("emf_new", CtEdgeCt::Emf, emf_new.node())]
    })
}

/// the 2.5D cylindrical r-z (axisymmetric) CT curl from the single out-of-plane edge EMF
/// E_phi (efield[0]), in-place on `b` (bface[dir]). derived from the 3D cyl curl restricted
/// to E_phi with d/dphi = 0 (verified to reproduce the 3D-cyl ct_curl_metric formula):
///   dir=0 (B_r, r-face):  dB_r/dt = +d_z E_phi            (z = grid axis 1; flat, no metric)
///   dir=1 (B_z, z-face):  dB_z/dt = -(1/r) d_r(r E_phi)   (r = grid axis 0; cylindrical metric)
/// r is computed per-cell from gv_axis_face_at(cx, 0, ..) (the geom scalars x_lo_0/dx_0). E_phi is
/// the corner field at offsets [0,0]/[+grid]. div(B)=0 preserved by the discrete d-of-d.
pub fn rmhd_ct_curl_cyl_rz_gv(dir: SweepAxis, spacing: &[Spacing]) -> KernelProgram {
    let dir = dir.index();
    trace_kernel(|cx| {
        let b = ct_field(cx, CtFaceCt::BFaceSweep);
        let ez = ct_field(cx, CtScratchKey::edge(CtEdgeCt::Emf, CtWireName::Ez)); // the out-of-plane corner EMF E_phi
        let dt = cx.scalar("dt");
        // positional scalar ABI: the runtime curl dispatch pushes `[dt] ++ push_curvilinear_geom`
        // = [dt, x_lo_0, dx_0, x_lo_1, dx_1] (all grid axes, every dir). scalar_params is fixed at
        // registration order and keeps every registered slot, so each dir branch registers the full
        // geom set in that order — else dir=0 (which only touches axis 1) would bind x_lo_1 to the
        // runtime's x_lo_0 slot. this prelude pins the canonical order; the body's reads dedupe in.
        for ax in 0..2 {
            let _ = gv_axis_face_at(cx, ax, spacing[ax], 0);
            let _ = gv_axis_face_at(cx, ax, spacing[ax], 1);
        }
        let b_new = if dir == 0 {
            // dB_r/dt = +d_z E_phi : finite difference along grid axis 1 (z). no metric (h_z = 1).
            let inv_dz = Gv::ONE
                / (gv_axis_face_at(cx, 1, spacing[1], 1) - gv_axis_face_at(cx, 1, spacing[1], 0));
            let ez_zp = ct_field_at(
                cx,
                CtScratchKey::edge(CtEdgeCt::Emf, CtWireName::Ez),
                2,
                &[0, 1],
            );
            b + dt * inv_dz * (ez_zp - ez)
        } else {
            // dB_z/dt = -(1/r_c) d_r(r E_phi) : the cylindrical metric on the radial derivative.
            // r at the cell's two r-faces (= the corner radii bounding this z-face), cell-center r_c.
            // minus because (curl E)_z = +(1/r) d_r(r E_phi) and dB/dt = -curl(E) — opposite sign to
            // the spherical-poloidal B_theta update (curl_theta carries its own minus). the plus form
            // leaks div(B) secularly (d/dt div(B) != 0); the rotor div(B) blows to O(1) in one step.
            let inv_dr = Gv::ONE
                / (gv_axis_face_at(cx, 0, spacing[0], 1) - gv_axis_face_at(cx, 0, spacing[0], 0));
            let r_lo = gv_axis_face_at(cx, 0, spacing[0], 0);
            let r_hi = gv_axis_face_at(cx, 0, spacing[0], 1);
            let r_c = (r_lo + r_hi) * Gv::from_f64(0.5);
            let ez_rp = ct_field_at(
                cx,
                CtScratchKey::edge(CtEdgeCt::Emf, CtWireName::Ez),
                2,
                &[1, 0],
            );
            b - dt * (Gv::ONE / r_c) * inv_dr * (r_hi * ez_rp - r_lo * ez)
        };
        vec![KernelWrite::new(
            "b_new",
            CtFaceCt::BFaceSweep,
            b_new.node(),
        )]
    })
}

/// the 2.5D cylindrical r-z ohmic resistive edge EMF: adds `eta * J_phi` to the out-of-plane edge
/// EMF `ephi` (efield[0]) in place, where `J_phi` is the mimetic adjoint of the cylindrical induction
/// curl `rmhd_ct_curl_cyl_rz_gv` — so `-curl(eta * J)` is a negative-definite laplacian (stable
/// diffusion). metric-free form, from `J = W_E^-1 C^T W_F` with the natural cyl weights
/// `w_r \propto r_edge, w_z \propto r_c, w_E \propto r_edge`, whose r-factors cancel; the discrete
/// adjoint identity `<C E, B>_F = <E, J B>_E` pins it to machine precision. `B_r` = bface[0],
/// `B_z` = bface[1]. `eta = 0` is an exact no-op.
pub fn rmhd_resistive_emf_cyl_rz_gv(spacing: &[Spacing]) -> KernelProgram {
    trace_kernel(|cx| {
        let ephi = ct_field(cx, CtScratchKey::edge(CtEdgeCt::Emf, CtWireName::Ephi));
        let eta = cx.scalar("eta");
        // register the geom scalars in the canonical order (both r and z faces), matching the curl ABI.
        for ax in 0..2 {
            let _ = gv_axis_face_at(cx, ax, spacing[ax], 0);
            let _ = gv_axis_face_at(cx, ax, spacing[ax], 1);
        }
        let inv_dr = Gv::ONE
            / (gv_axis_face_at(cx, 0, spacing[0], 1) - gv_axis_face_at(cx, 0, spacing[0], 0));
        let inv_dz = Gv::ONE
            / (gv_axis_face_at(cx, 1, spacing[1], 1) - gv_axis_face_at(cx, 1, spacing[1], 0));
        let br = ct_field(
            cx,
            CtScratchKey::face(CtFaceCt::BFace(Transverse::A), CtWireName::Br),
        );
        let bz = ct_field(
            cx,
            CtScratchKey::face(CtFaceCt::BFace(Transverse::B), CtWireName::Bz),
        );
        let br_zm = ct_field_at(
            cx,
            CtScratchKey::face(CtFaceCt::BFace(Transverse::A), CtWireName::Br),
            2,
            &[0, -1],
        ); // B_r at the neighbor below in z (axis 1)
        let bz_rm = ct_field_at(
            cx,
            CtScratchKey::face(CtFaceCt::BFace(Transverse::B), CtWireName::Bz),
            2,
            &[-1, 0],
        ); // B_z at the neighbor behind in r (axis 0)
        // J_phi = (curl B)_phi = dB_r/dz - dB_z/dr (backward differences). this sign makes -curl(eta J) a
        // negative-definite laplacian (magnetic energy decays); the flipped sign would grow it. matches
        // the cartesian resistive convention J = +(curl B).
        let jphi = inv_dz * (br - br_zm) - inv_dr * (bz - bz_rm);
        let ephi_new = ephi + eta * jphi;
        vec![KernelWrite::new(
            "ephi_new",
            CtScratchKey::edge(CtEdgeCt::Emf, CtWireName::Ephi),
            ephi_new.node(),
        )]
    })
}

/// the covariant 2.5D orthogonal-chart ohmic resistive edge EMF: adds `eta * J_out` to the
/// out-of-plane corner EMF, where `J_out = (1/(h_i h_j)) [d_i(h_j B_j) - d_j(h_i B_i)]` is the physical
/// curl of the poloidal field in the running orthogonal chart, `h_i` the chart's lame scale factors
/// (`Metric::scale_factors`). this is the dec codifferential — the mimetic adjoint of the induction
/// curl — written through the scale factors, so a single kernel covers every 2.5D orthogonal chart:
/// cyl r-z (`h = (1, 1)`) recovers the metric-free `d_z B_r - d_r B_z`; cyl r-phi and spherical r-theta
/// (`h_2 = r`) grow the `(1/r) d_r(r .)` factor. the geometry-agnostic adjoint reference validates each
/// chart; `-curl(eta J)` is negative-definite (magnetic energy decays). `eta = 0` is an exact no-op.
/// `B_i` = bface[i]; scale factors are sampled at the staggered face/corner positions of each term.
pub fn rmhd_resistive_emf_ortho_gv(coords: Coords, spacing: &[Spacing]) -> KernelProgram {
    trace_kernel(|cx| {
        let e = ct_field(cx, CtScratchKey::edge(CtEdgeCt::Emf, CtWireName::E)); // the out-of-plane corner EMF
        let eta = cx.scalar("eta");
        // pin the geom scalars in canonical order (both axes' faces), matching the curl ABI.
        for ax in 0..2 {
            let _ = gv_axis_face_at(cx, ax, spacing[ax], 0);
            let _ = gv_axis_face_at(cx, ax, spacing[ax], 1);
        }
        let dx0 = gv_axis_face_at(cx, 0, spacing[0], 1) - gv_axis_face_at(cx, 0, spacing[0], 0);
        let dx1 = gv_axis_face_at(cx, 1, spacing[1], 1) - gv_axis_face_at(cx, 1, spacing[1], 0);
        let inv_dx0 = Gv::ONE / dx0;
        let inv_dx1 = Gv::ONE / dx1;
        let b0 = ct_field(
            cx,
            CtScratchKey::face(CtFaceCt::BFace(Transverse::A), CtWireName::B0),
        ); // bface[0], normal to in-plane axis 0
        let b1 = ct_field(
            cx,
            CtScratchKey::face(CtFaceCt::BFace(Transverse::B), CtWireName::B1),
        ); // bface[1], normal to in-plane axis 1
        let b0_jm = ct_field_at(
            cx,
            CtScratchKey::face(CtFaceCt::BFace(Transverse::A), CtWireName::B0),
            2,
            &[0, -1],
        ); // B_0 one cell back in axis 1
        let b1_im = ct_field_at(
            cx,
            CtScratchKey::face(CtFaceCt::BFace(Transverse::B), CtWireName::B1),
            2,
            &[-1, 0],
        ); // B_1 one cell back in axis 0
        // the coordinate centroid; the corner (edge) sits half a cell below it on each axis, and the
        // staggered face positions are fixed coordinate offsets from it (scale factors read there).
        let geo = cell_geometry_gv(cx, coords, spacing, &[0usize, 1usize], 2);
        let (c0, c1) = (geo.centroid[0], geo.centroid[1]);
        let half = Gv::from_f64(0.5);
        let sf = |x0, x1| crate::gv_viscous::scale_factors_at(coords, 2, &[x0, x1]);
        // prefactor 1/(h0 h1) at the corner (x0_face, x1_face).
        let hc = sf(c0 - half * dx0, c1 - half * dx1);
        let inv_h = Gv::ONE / (hc[0] * hc[1]);
        // d_0(h1 B1): B1 lives at (x0_center, x1_face); sample h1 there, difference along axis 0.
        let h1_ij = sf(c0, c1 - half * dx1)[1];
        let h1_im = sf(c0 - dx0, c1 - half * dx1)[1];
        let d0 = inv_dx0 * (h1_ij * b1 - h1_im * b1_im);
        // d_1(h0 B0): B0 lives at (x0_face, x1_center); sample h0 there, difference along axis 1.
        let h0_ij = sf(c0 - half * dx0, c1)[0];
        let h0_jm = sf(c0 - half * dx0, c1 - dx1)[0];
        let d1 = inv_dx1 * (h0_ij * b0 - h0_jm * b0_jm);
        let jout = inv_h * (d0 - d1);
        // E += eta*jout: the adjoint sign for a right-handed (axis0, axis1, out-of-plane) triple — cyl
        // r-phi `(r, phi, z)` and spherical r-theta `(r, theta, phi)`. (cyl r-z's `(r, z, phi)` triple is
        // left-handed and uses its own oppositely-signed kernel.) sign-pinned to make -curl(eta J)
        // negative-definite so the magnetic energy decays.
        let e_new = e + eta * jout;
        vec![KernelWrite::new(
            "e_new",
            CtScratchKey::edge(CtEdgeCt::Emf, CtWireName::E),
            e_new.node(),
        )]
    })
}

/// the 2.5D cylindrical r-phi disk CT curl from the single out-of-plane edge EMF E_z
/// (efield[0]), in-place on `b` (bface[dir]). derived from the cyl curl restricted to E_z with
/// d/dz = 0 (verified to preserve the staggered cyl div(B) = (1/r)d_r(r B_r) + (1/r)d_phi B_phi):
///   dir=0 (B_r, r-face):   dB_r/dt   = -(1/r) d_phi E_z   (phi = grid axis 1; 1/r metric, r = the r-face radius)
///   dir=1 (B_phi, phi-face): dB_phi/dt = +d_r E_z         (r = grid axis 0; flat, metric-free — mirror of r-z)
/// r is the r-face radius (where B_r lives) via gv_axis_face_at(cx, 0, .., 0). E_z is the corner field
/// at offsets [0,0]/[+grid]. div(B)=0 preserved by the discrete d-of-d (mixed partials cancel).
pub fn rmhd_ct_curl_cyl_rphi_gv(dir: SweepAxis, spacing: &[Spacing]) -> KernelProgram {
    let dir = dir.index();
    trace_kernel(|cx| {
        let b = ct_field(cx, CtFaceCt::BFaceSweep);
        let ez = ct_field(cx, CtScratchKey::edge(CtEdgeCt::Emf, CtWireName::Ez)); // the out-of-plane corner EMF E_z
        let dt = cx.scalar("dt");
        // positional scalar ABI: the runtime curl dispatch pushes [dt, x_lo_0, dx_0, x_lo_1, dx_1]
        // every dir (see rmhd_ct_curl_cyl_rz_gv). pin the full geom set in canonical order up front.
        for ax in 0..2 {
            let _ = gv_axis_face_at(cx, ax, spacing[ax], 0);
            let _ = gv_axis_face_at(cx, ax, spacing[ax], 1);
        }
        let b_new = if dir == 0 {
            // dB_r/dt = -(1/r) d_phi E_z : the 1/r metric on the phi-derivative (grid axis 1). r is
            // the r-face radius (B_r lives on the r-face = the cell's low r-face, offset 0).
            let r_face = gv_axis_face_at(cx, 0, spacing[0], 0);
            let inv_dphi = Gv::ONE
                / (gv_axis_face_at(cx, 1, spacing[1], 1) - gv_axis_face_at(cx, 1, spacing[1], 0));
            let ez_phip = ct_field_at(
                cx,
                CtScratchKey::edge(CtEdgeCt::Emf, CtWireName::Ez),
                2,
                &[0, 1],
            );
            b - dt * (Gv::ONE / r_face) * inv_dphi * (ez_phip - ez)
        } else {
            // dB_phi/dt = +d_r E_z : finite difference along grid axis 0 (r). the phi-component of the
            // cyl curl is metric-free, and the discrete d-of-d still cancels (proven).
            let inv_dr = Gv::ONE
                / (gv_axis_face_at(cx, 0, spacing[0], 1) - gv_axis_face_at(cx, 0, spacing[0], 0));
            let ez_rp = ct_field_at(
                cx,
                CtScratchKey::edge(CtEdgeCt::Emf, CtWireName::Ez),
                2,
                &[1, 0],
            );
            b + dt * inv_dr * (ez_rp - ez)
        };
        vec![KernelWrite::new(
            "b_new",
            CtFaceCt::BFaceSweep,
            b_new.node(),
        )]
    })
}

/// the 2.5D spherical (r-theta plane, out-of-plane phi) CT curl from the single corner EMF
/// E_phi (efield[0]), in-place on `b` (bface[dir]). faraday dB/dt = -curl E with E = E_phi phi-hat
/// (axisymmetric) gives the spherical-metric in-plane update:
///   dir=0 (B_r,   r-face):     dB_r/dt   = -(1/(r_f sin th_c)) d_th(sin th * E_phi)   (th = grid axis 1)
///   dir=1 (B_th, theta-face):  dB_th/dt  = +(1/r_c) d_r(r * E_phi)                     (r  = grid axis 0)
/// r_f is the r-face radius (where B_r lives); r_c / th_c are the staggered cell centers. mirrors
/// `rmhd_ct_curl_cyl_rz_gv` with the added sin(theta) area weight on the B_r update (and the
/// opposite B_theta sign vs the cylinder's B_z). div(B)=0 preservation for a nontrivial poloidal
/// (B_r, B_theta) field is pinned by tests/rmhd_ct_curl_2d_sph_poloidal_divb.rs: B = curl(A_phi)
/// through this kernel, area-weighted div machine-zero both before and after a curl(E_phi) step.
pub fn rmhd_ct_curl_2d_sph_gv(dir: SweepAxis, spacing: &[Spacing]) -> KernelProgram {
    let dir = dir.index();
    trace_kernel(|cx| {
        let b = ct_field(cx, CtFaceCt::BFaceSweep);
        let ez = ct_field(cx, CtScratchKey::edge(CtEdgeCt::Emf, CtWireName::Ez)); // the out-of-plane corner EMF E_phi
        let dt = cx.scalar("dt");
        // positional scalar ABI: the runtime curl dispatch pushes [dt, x_lo_0, dx_0, x_lo_1, dx_1]
        // every dir (see rmhd_ct_curl_cyl_rz_gv). pin the full geom set in canonical order up front.
        for ax in 0..2 {
            let _ = gv_axis_face_at(cx, ax, spacing[ax], 0);
            let _ = gv_axis_face_at(cx, ax, spacing[ax], 1);
        }
        let half = Gv::from_f64(0.5);
        let b_new = if dir == 0 {
            // dB_r/dt = -(1/(r_f sin th_c)) d_th(sin th E_phi). r_f = the low r-face (B_r lives there);
            // th_lo/th_hi are the corner thetas bounding this r-face, th_c the cell-center theta.
            let r_f = gv_axis_face_at(cx, 0, spacing[0], 0);
            let th_lo = gv_axis_face_at(cx, 1, spacing[1], 0);
            let th_hi = gv_axis_face_at(cx, 1, spacing[1], 1);
            let th_c = (th_lo + th_hi) * half;
            let inv_dth = Gv::ONE / (th_hi - th_lo);
            let ez_thp = ct_field_at(
                cx,
                CtScratchKey::edge(CtEdgeCt::Emf, CtWireName::Ez),
                2,
                &[0, 1],
            );
            b - dt
                * (Gv::ONE / (r_f * th_c.sin()))
                * inv_dth
                * (th_hi.sin() * ez_thp - th_lo.sin() * ez)
        } else {
            // dB_th/dt = +(1/r_c) d_r(r E_phi). r_lo/r_hi are the corner radii bounding this theta-face,
            // r_c the cell-center radius (opposite sign to the cylinder's B_z update).
            let r_lo = gv_axis_face_at(cx, 0, spacing[0], 0);
            let r_hi = gv_axis_face_at(cx, 0, spacing[0], 1);
            let r_c = (r_lo + r_hi) * half;
            let inv_dr = Gv::ONE / (r_hi - r_lo);
            let ez_rp = ct_field_at(
                cx,
                CtScratchKey::edge(CtEdgeCt::Emf, CtWireName::Ez),
                2,
                &[1, 0],
            );
            b + dt * (Gv::ONE / r_c) * inv_dr * (r_hi * ez_rp - r_lo * ez)
        };
        vec![KernelWrite::new(
            "b_new",
            CtFaceCt::BFaceSweep,
            b_new.node(),
        )]
    })
}

/// the 2.5D curved-spacetime (r-theta plane) CT curl from the single densitized corner EMF
/// `Etilde_phi` (efield[0]), in-place on the physical `b` (bface[dir]). the update evolves the
/// densitized field Btilde^i = sqrt(gamma) B^i with the coordinate curl — the form whose
/// discrete divergence d_i Btilde^i telescopes to zero for arbitrary per-face constant weights —
/// then divides back by this face's own weight `w = sqrt(gamma)(face center) x coordinate
/// length` so the stored value stays the physical B every consumer reads. with the two in-plane
/// grid axes `axes = [a0, a1]` (spherical [r, theta], cartesian [x, y], cylindrical r-z [R, z]):
///   dir=0 (B_a0, a0-face):  B_a0 -= s dt (Etilde(a1_hi) - Etilde(a1_lo)) / (sqrtg(a0_f, a1_c) da1)
///   dir=1 (B_a1, a1-face):  B_a1 += s dt (Etilde(a0_hi) - Etilde(a0_lo)) / (sqrtg(a0_c, a1_f) da0)
/// from d_t Btilde^i = -eps^{ijk} d_j Etilde_k with k the out-of-plane component: s is the
/// orientation eps(a0, a1, k) of the grid pair, +1 where the grid axes carry the cyclic pair
/// (spherical [r, theta], cartesian [x, y], the disk [R, phi]) and -1 on the cylindrical [R, z]
/// plane, whose cyclic in-plane pair is (z, R). sqrt(gamma) comes from the metric
/// trait at the face center via [`gr_adm_at`] / [`gr_plane_pos`], so one builder serves every
/// KS-family chart. div preservation for a nontrivial poloidal field is pinned by
/// tests/rmhd_ct_curl_2d_sph_gr_divb.rs (the w-weighted divergence, machine-zero).
pub fn rmhd_ct_curl_2d_sph_gr_gv(
    dir: usize,
    spacetime: Spacetime,
    coords: Coords,
    spacing: &[Spacing],
    axes: &[usize],
) -> KernelProgram {
    trace_kernel(|cx| {
        let b = ct_field(cx, CtFaceCt::BFaceSweep);
        let ez = ct_field(cx, CtScratchKey::edge(CtEdgeCt::Emf, CtWireName::Ez)); // the out-of-plane densitized corner EMF Etilde
        let dt = cx.scalar("dt");
        // positional scalar ABI mirror of the flat curl: pin [x_lo_0, dx_0, x_lo_1, dx_1] up front.
        for ax in 0..2 {
            let _ = gv_axis_face_at(cx, ax, spacing[ax], 0);
            let _ = gv_axis_face_at(cx, ax, spacing[ax], 1);
        }
        let half = Gv::from_f64(0.5);
        let sqrtg = |p0, p1| gr_adm_at(cx, spacetime, coords, gr_plane_pos(coords, axes, p0, p1)).1;
        // the grid pair is cyclic when the first cyclic in-plane component lies on grid axis 0
        let cyclic = gr_ct_plane(axes).2 == 0;
        let b_new = if dir == 0 {
            // B_a0 lives on the low a0-face; a1_lo/a1_hi are the bounding corners of the a1 axis.
            let a0_f = gv_axis_face_at(cx, 0, spacing[0], 0);
            let a1_lo = gv_axis_face_at(cx, 1, spacing[1], 0);
            let a1_hi = gv_axis_face_at(cx, 1, spacing[1], 1);
            let a1_c = (a1_lo + a1_hi) * half;
            let w = sqrtg(a0_f, a1_c) * (a1_hi - a1_lo);
            let ez_a1p = ct_field_at(
                cx,
                CtScratchKey::edge(CtEdgeCt::Emf, CtWireName::Ez),
                2,
                &[0, 1],
            );
            let change = dt * (ez_a1p - ez) / w;
            if cyclic { b - change } else { b + change }
        } else {
            // B_a1 lives on the low a1-face; a0_lo/a0_hi are the bounding corners of the a0 axis.
            let a0_lo = gv_axis_face_at(cx, 0, spacing[0], 0);
            let a0_hi = gv_axis_face_at(cx, 0, spacing[0], 1);
            let a1_f = gv_axis_face_at(cx, 1, spacing[1], 0);
            let a0_c = (a0_lo + a0_hi) * half;
            let w = sqrtg(a0_c, a1_f) * (a0_hi - a0_lo);
            let ez_a0p = ct_field_at(
                cx,
                CtScratchKey::edge(CtEdgeCt::Emf, CtWireName::Ez),
                2,
                &[1, 0],
            );
            let change = dt * (ez_a0p - ez) / w;
            if cyclic { b + change } else { b - change }
        };
        vec![KernelWrite::new(
            "b_new",
            CtFaceCt::BFaceSweep,
            b_new.node(),
        )]
    })
}

/// the 3D CT curl B-update along face axis `dir` (in-place on `b`), mirror of
/// `rmhd::rmhd_ct_curl_3d_dir`: `B_dir += dt*curl`, `curl = dE_p1/dx_p2 - dE_p2/dx_p1`
/// (cartesian, uniform `id_p1`/`id_p2`) or the orthogonal h-weighted curl (curvilinear, via
/// `ct_curl_metric_gv`). reads e_p1/e_p2 at the cell + `+e_p2`/`+e_p1`. div(B)=0 preserved.
pub fn rmhd_ct_curl_3d_dir_gv(coords: Coords, spacing: &[Spacing], dir: usize) -> KernelProgram {
    trace_kernel(|cx| {
        let p1 = (dir + 1) % 3;
        let p2 = (dir + 2) % 3;
        let cartesian = coords == Coords::Cartesian;
        let b = ct_field(cx, CtFaceCt::BFaceSweep);
        let dt = cx.scalar("dt");
        let ids = cartesian.then(|| (cx.scalar("id_p1"), cx.scalar("id_p2")));
        let metric = (!cartesian).then(|| ct_curl_metric_gv(cx, coords, spacing, dir));
        // unit offset on a single axis (the +e_p read).
        let off = |ax: usize| -> [i32; 3] {
            let mut o = [0, 0, 0];
            o[ax] = 1;
            o
        };
        let curl = if let Some(m) = metric {
            // (1/(h_p1c h_p2c)) [ d(h_p1 E_p1)/dx_p2 - d(h_p2 E_p2)/dx_p1 ], h-weighted edge EMFs.
            let de = |key: &str, runtime: CtEdgeCt, ax: usize, w_here, w_plus, inv_dx| {
                let e_h = gv_field_at(cx, key, runtime, 3, &[0, 0, 0]);
                let e_p = gv_field_at(cx, key, runtime, 3, &off(ax));
                (w_plus * e_p - w_here * e_h) * inv_dx
            };
            let de1 = de(
                &CtWireName::EP1.render(),
                CtEdgeCt::EmfIncident(Transverse::A),
                p2,
                m.h1_here,
                m.h1_p2,
                m.inv_dx_p2,
            );
            let de2 = de(
                &CtWireName::EP2.render(),
                CtEdgeCt::EmfIncident(Transverse::B),
                p1,
                m.h2_here,
                m.h2_p1,
                m.inv_dx_p1,
            );
            m.inv_pref * (de1 - de2)
        } else {
            let (id_p1, id_p2) = ids.expect("cartesian CT curl needs id scalars");
            let ddx = |key: &str, runtime: CtEdgeCt, ax: usize, inv| {
                let h = gv_field_at(cx, key, runtime, 3, &[0, 0, 0]);
                let p = gv_field_at(cx, key, runtime, 3, &off(ax));
                inv * (p - h)
            };
            let de1 = ddx(
                &CtWireName::EP1.render(),
                CtEdgeCt::EmfIncident(Transverse::A),
                p2,
                id_p2,
            );
            let de2 = ddx(
                &CtWireName::EP2.render(),
                CtEdgeCt::EmfIncident(Transverse::B),
                p1,
                id_p1,
            );
            de1 - de2
        };
        let b_new = b + dt * curl;
        vec![KernelWrite::new(
            "b_new",
            CtFaceCt::BFaceSweep,
            b_new.node(),
        )]
    })
}

/// the isothermal CT face->cell B interpolation — `bcell_c = 0.5*(bface_c + bface_c[+e_c])`,
/// a bare arithmetic average: isothermal MHD carries no energy variable, so the 1/2|B|^2
/// energy correction is absent. reads bface only, writes bcell only.
pub fn imhd_bcell_from_bface_gv(ndim: usize) -> KernelProgram {
    trace_kernel(|cx| {
        let half = Gv::from_f64(0.5);
        let off = |ax: usize| -> Vec<i32> {
            let mut o = vec![0i32; ndim];
            o[ax] = 1;
            o
        };
        // interpolate the ndim in-plane (face-staggered) components; out-of-plane components
        // (if any) are carried cell-centered and untouched here (2.5D / 1.5D).
        let bf: Vec<Gv> = (0..ndim)
            .map(|c| cx.field(&format!("bf_{c}"), CtFaceCt::BFaceComp(PhysComp::new(c))))
            .collect();
        let writes = (0..ndim)
            .map(|c| {
                let bcc_n = (bf[c]
                    + gv_field_at(
                        cx,
                        &format!("bf_{c}"),
                        CtFaceCt::BFaceComp(PhysComp::new(c)),
                        ndim,
                        &off(c),
                    ))
                    * half;
                KernelWrite::new(
                    format!("bc_{c}_new"),
                    FieldRef::BCell(c as u8),
                    bcc_n.node(),
                )
            })
            .collect();
        writes
    })
}

/// the CT face->cell B interpolation `bcell_c = 0.5*(bface_c + bface_c[+e_c])`, in place on the
/// in-plane cell B (mag rows only). the cell field is a derived quantity — the arithmetic average of
/// its two bounding faces — used for reconstruction + the c2p magnetic-energy subtraction. the
/// interpolation leaves the energy untouched: `cons.nrg` (tau) already carries the magnetic energy
/// and is conserved by the godunov flux (the poynting term), so a `nrg += 0.5 d|bcell|^2` patch
/// would double-account it and break the telescoping.
pub fn rmhd_bcell_from_bface_gv(ndim: usize) -> KernelProgram {
    trace_kernel(|cx| {
        let half = Gv::from_f64(0.5);
        let off = |ax: usize| -> Vec<i32> {
            let mut o = vec![0i32; ndim];
            o[ax] = 1;
            o
        };
        let bf: Vec<Gv> = (0..ndim)
            .map(|c| cx.field(&format!("bf_{c}"), CtFaceCt::BFaceComp(PhysComp::new(c))))
            .collect();
        // interpolate the ndim in-plane components from their faces; out-of-plane components
        // (Bz in 2.5D) are untouched here.
        let bc_n: Vec<Gv> = (0..ndim)
            .map(|c| {
                (bf[c]
                    + gv_field_at(
                        cx,
                        &format!("bf_{c}"),
                        CtFaceCt::BFaceComp(PhysComp::new(c)),
                        ndim,
                        &off(c),
                    ))
                    * half
            })
            .collect();
        let writes: KernelWrites = (0..ndim)
            .map(|c| {
                KernelWrite::new(
                    format!("bc_{c}_new"),
                    FieldRef::BCell(c as u8),
                    bc_n[c].node(),
                )
            })
            .collect();
        writes
    })
}

/// the CT edge EMF along edge axis `dir`, mirror of `rmhd::rmhd_edge_emf`: gather the 12
/// contact-formula inputs by integer-offset `load_at` (corner cell EMFs v_p2*b_p1 - v_p1*b_p2
/// at coord / -e_p1 / -e_p2 / -e_p1-e_p2; face EMFs from -bflux_a / +bflux_b; density fluxes),
/// then the `ct_contact_emf_gv` soft blend. 8 generic inputs the dispatch binds per edge.
pub fn rmhd_edge_emf_gv(ndim: usize, g1: usize, g2: usize) -> KernelProgram {
    trace_kernel(|cx| {
        let (face_e, cell_e, dflux) = contact_edge_inputs(cx, ndim, g1, g2);
        let emf = ct_contact_emf_gv(face_e, cell_e, dflux, None);
        vec![KernelWrite::new(
            CtWireName::Emf.render(),
            CtEdgeCt::Emf,
            emf.node(),
        )]
    })
}

/// the contact formula's inputs at one edge: the face EMFs [n, s, e, w], the corner-cell EMFs
/// [ne, nw, se, sw] and the face mass fluxes [n, s, e, w]. the n and s faces are normal to grid
/// axis `g1`, between the west and east cells of the upper and lower rows; the e and w faces are
/// normal to `g2`, between the lower and upper cells of the east and west columns.
fn contact_edge_inputs<'t>(cx: TraceCx<'t>, ndim: usize, g1: usize, g2: usize) -> ([Gv<'t>; 4], [Gv<'t>; 4], [Gv<'t>; 4]) {
    {
        // g1/g2 are the two grid offset axes the corner stencil walks (the edge's perpendicular
        // grid plane). they are decoupled from the in-plane physical components p1/p2 the runtime
        // binds to vel_p1/bcell_p1/...: for identity geometries grid axis == component (3D: g1/g2 =
        // (dir+1)%3/(dir+2)%3), but for cyl r-z the grid axes are {0,1} while the components are
        // {r=0, z=2}. the kernel is component-agnostic — only the gather offsets are geometric.
        // pin the 8 inputs in the dispatch's order (vel_p1/p2, bcell_p1/p2, bflux_a/b, fden_p1/p2);
        // the actual values are read at the gather offsets below (gv_field_at, deduped).
        gv_register_field(cx, "edge_vp1", CtCellCt::Vel(PlaneComp::P1));
        gv_register_field(cx, "edge_vp2", CtCellCt::Vel(PlaneComp::P2));
        gv_register_field(cx, "edge_bp1", CtCellCt::BCell(PlaneComp::P1));
        gv_register_field(cx, "edge_bp2", CtCellCt::BCell(PlaneComp::P2));
        gv_register_field(cx, "edge_bflux_a", CtFaceCt::BFlux(Transverse::A));
        gv_register_field(cx, "edge_bflux_b", CtFaceCt::BFlux(Transverse::B));
        gv_register_field(cx, "edge_fden_p1", CtFaceCt::FDen(Transverse::A));
        gv_register_field(cx, "edge_fden_p2", CtFaceCt::FDen(Transverse::B));
        // -1 on the listed grid axes (ndim-length offset; the 2.5D corner walks grid axes 0/1).
        let cm = |axes: &[usize]| -> Vec<i32> {
            let mut o = vec![0i32; ndim];
            for &ax in axes {
                o[ax] = -1;
            }
            o
        };
        let zero = vec![0i32; ndim];
        // cell edge-EMF E_dir = v_p2*b_p1 - v_p1*b_p2 at the given offset.
        let cell = |o: &[i32]| {
            let vp1 = gv_field_at(cx, "edge_vp1", CtCellCt::Vel(PlaneComp::P1), ndim, o);
            let vp2 = gv_field_at(cx, "edge_vp2", CtCellCt::Vel(PlaneComp::P2), ndim, o);
            let bp1 = gv_field_at(cx, "edge_bp1", CtCellCt::BCell(PlaneComp::P1), ndim, o);
            let bp2 = gv_field_at(cx, "edge_bp2", CtCellCt::BCell(PlaneComp::P2), ndim, o);
            vp2 * bp1 - vp1 * bp2
        };
        let ene = cell(&zero);
        let enw = cell(&cm(&[g1]));
        let ese = cell(&cm(&[g2]));
        let esw = cell(&cm(&[g1, g2]));
        // face EMFs: en=-bflux_a[coord], es=-bflux_a[-e_g2], ee=+bflux_b[coord], ew=+bflux_b[-e_g1].
        let en = Gv::ZERO
            - gv_field_at(
                cx,
                "edge_bflux_a",
                CtFaceCt::BFlux(Transverse::A),
                ndim,
                &zero,
            );
        let es = Gv::ZERO
            - gv_field_at(
                cx,
                "edge_bflux_a",
                CtFaceCt::BFlux(Transverse::A),
                ndim,
                &cm(&[g2]),
            );
        let ee = gv_field_at(
            cx,
            "edge_bflux_b",
            CtFaceCt::BFlux(Transverse::B),
            ndim,
            &zero,
        );
        let ew = gv_field_at(
            cx,
            "edge_bflux_b",
            CtFaceCt::BFlux(Transverse::B),
            ndim,
            &cm(&[g1]),
        );
        // density fluxes: fn/fs = fden_p1 at coord / -e_g2; fe/fw = fden_p2 at coord / -e_g1.
        let fnf = gv_field_at(
            cx,
            "edge_fden_p1",
            CtFaceCt::FDen(Transverse::A),
            ndim,
            &zero,
        );
        let fs = gv_field_at(
            cx,
            "edge_fden_p1",
            CtFaceCt::FDen(Transverse::A),
            ndim,
            &cm(&[g2]),
        );
        let fe = gv_field_at(
            cx,
            "edge_fden_p2",
            CtFaceCt::FDen(Transverse::B),
            ndim,
            &zero,
        );
        let fw = gv_field_at(
            cx,
            "edge_fden_p2",
            CtFaceCt::FDen(Transverse::B),
            ndim,
            &cm(&[g1]),
        );
        ([en, es, ee, ew], [ene, enw, ese, esw], [fnf, fs, fe, fw])
    }
}

/// the number of unit roundoffs of rho times the signal speed that bounds the rounding of a
/// face's mass flux: an HLL-family flux sums four products of a density or a density flux with a
/// wave speed and divides by the wave-speed spread, each operation rounding by half a unit of
/// terms of size rho times the signal speed
const MASS_FLUX_ROUNDOFF_UNITS: f64 = 8.0;

/// the contact edge EMF of the newtonian magnetized gas with a three-way upwind decision at each
/// face. a face's mass flux carries rounding of `MASS_FLUX_ROUNDOFF_UNITS` unit roundoffs of
/// rho (|v_n| + c_f), with rho the mean of the two cells the face separates and the signal
/// speed the larger of theirs, c_f^2 = c_s^2 + B^2 / rho. a flux within that band selects the
/// centered derivative exactly; a flux outside it keeps the soft-sign blend. the band depends on
/// the face's own two cells, so the two edges sharing a face decide alike.
fn newtonian_edge_emf_contact_impl<E: UctHlldFan>(ndim: usize, g1: usize, g2: usize) -> KernelProgram {
    trace_kernel(|cx| {
        let (face_e, cell_e, dflux) = contact_edge_inputs(cx, ndim, g1, g2);
        gv_register_field(cx, "edge_rho", CtCellCt::Rho);
        if E::HAS_ENERGY {
            gv_register_field(cx, "edge_pre", CtCellCt::Pre);
        }
        gv_register_field(cx, "edge_bout", CtCellCt::BCell(PlaneComp::Out));
        let [ne, nw, se, sw] = edge_corner_offsets(ndim, g1, g2);
        let eos = E::eos_at(cx, ndim, &[ne.clone(), nw.clone(), se.clone(), sw.clone()]);
        let unit = cx.scalar("roundoff_unit");
        // a cell's density and its signal speed along each in-plane direction
        let cell = |o: &[i32]| {
            let rho = gv_field_at(cx, "edge_rho", CtCellCt::Rho, ndim, o);
            let cs2 = if E::HAS_ENERGY { eos * gv_field_at(cx, "edge_pre", CtCellCt::Pre, ndim, o) / rho } else { eos * eos };
            let b1 = gv_field_at(cx, "edge_bp1", CtCellCt::BCell(PlaneComp::P1), ndim, o);
            let b2 = gv_field_at(cx, "edge_bp2", CtCellCt::BCell(PlaneComp::P2), ndim, o);
            let b3 = gv_field_at(cx, "edge_bout", CtCellCt::BCell(PlaneComp::Out), ndim, o);
            let fast = (cs2 + (b1 * b1 + b2 * b2 + b3 * b3) / rho).sqrt();
            let v1 = gv_field_at(cx, "edge_vp1", CtCellCt::Vel(PlaneComp::P1), ndim, o);
            let v2 = gv_field_at(cx, "edge_vp2", CtCellCt::Vel(PlaneComp::P2), ndim, o);
            (rho, [v1.abs() + fast, v2.abs() + fast])
        };
        let (c_ne, c_nw, c_se, c_sw) = (cell(&ne), cell(&nw), cell(&se), cell(&sw));
        fn roundoff<'t>(unit: Gv<'t>, a: (Gv<'t>, [Gv<'t>; 2]), b: (Gv<'t>, [Gv<'t>; 2]), normal: usize) -> Gv<'t> {
            Gv::from_f64(0.5 * MASS_FLUX_ROUNDOFF_UNITS) * unit * (a.0 + b.0) * a.1[normal].max(b.1[normal])
        }
        let band = [roundoff(unit, c_nw, c_ne, 0), roundoff(unit, c_sw, c_se, 0), roundoff(unit, c_se, c_ne, 1), roundoff(unit, c_sw, c_nw, 1)];
        let emf = ct_contact_emf_gv(face_e, cell_e, dflux, Some(band));
        vec![KernelWrite::new(
            CtWireName::Emf.render(),
            CtEdgeCt::Emf,
            emf.node(),
        )]
    })
}

/// the contact edge EMF of the adiabatic newtonian magnetized gas
pub fn nmhd_edge_emf_gv(ndim: usize, g1: usize, g2: usize) -> KernelProgram {
    newtonian_edge_emf_contact_impl::<Adiabatic>(ndim, g1, g2)
}

/// the contact edge EMF of the isothermal newtonian magnetized gas
pub fn imhd_edge_emf_gv(ndim: usize, g1: usize, g2: usize) -> KernelProgram {
    newtonian_edge_emf_contact_impl::<IsoModel>(ndim, g1, g2)
}

/// the curved-spacetime CT edge EMF for the 2.5D (r, theta) poloidal plane (edge = phi) — the
/// contact assembly of [`rmhd_edge_emf_gv`] producing the densitized corner EMF
/// `Etilde_phi = vtilde_theta Btilde_r - vtilde_r Btilde_theta` (vtilde = alpha v - beta,
/// Btilde = sqrt(gamma) B) that the GR curl consumes:
///   cell terms:  sqrt(gamma)|cell x [(alpha v_p2 - beta_p2) b_p1 - (alpha v_p1 - beta_p1) b_p2]
///   face terms:  alpha sqrt(gamma)|face x (raw mag-row flux) — the raw flux times the face
///                measure equals the exact coordinate-form flux vtilde^n Btilde^i - vtilde^i Btilde^n,
///                so the edge EMF stays flux-consistent (the UCT-checkerboard lesson).
/// every gather point carries the metric factors at its own position (cells at the arithmetic
/// centers matching the curl's prefactor convention, each face flux at the center of the face
/// that carries it: (r_f, th_c)/(r_c, th_f) on (r, theta), (R_c, z_f)/(R_f, z_c) on (R, z)). the
/// density fluxes stay raw — the soft-sign blend uses only their signs, and the alpha
/// sqrt(gamma) measure is positive. baked per (spacetime, spacing) for the (r, theta) grid.
pub fn rmhd_edge_emf_gr_gv(
    spacetime: Spacetime,
    coords: Coords,
    spacing: &[Spacing],
    axes: &[usize],
) -> KernelProgram {
    trace_kernel(|cx| {
        let ndim = 2usize;
        let (pc1, pc2, g1, g2) = gr_ct_plane(axes);
        gv_register_field(cx, "edge_vp1", CtCellCt::Vel(PlaneComp::P1));
        gv_register_field(cx, "edge_vp2", CtCellCt::Vel(PlaneComp::P2));
        gv_register_field(cx, "edge_bp1", CtCellCt::BCell(PlaneComp::P1));
        gv_register_field(cx, "edge_bp2", CtCellCt::BCell(PlaneComp::P2));
        gv_register_field(cx, "edge_bflux_a", CtFaceCt::BFlux(Transverse::A));
        gv_register_field(cx, "edge_bflux_b", CtFaceCt::BFlux(Transverse::B));
        gv_register_field(cx, "edge_fden_p1", CtFaceCt::FDen(Transverse::A));
        gv_register_field(cx, "edge_fden_p2", CtFaceCt::FDen(Transverse::B));
        let cm = |axes: &[usize]| -> Vec<i32> {
            let mut o = vec![0i32; ndim];
            for &ax in axes {
                o[ax] = -1;
            }
            o
        };
        let zero = vec![0i32; ndim];
        let half = Gv::from_f64(0.5);
        // the thread coord is the corner (a0_f, a1_f); cell centers/faces at integer offsets.
        let a0_f = gv_axis_face_at(cx, 0, spacing[0], 0);
        let a1_f = gv_axis_face_at(cx, 1, spacing[1], 0);
        let a0_c = |o: i64| {
            (gv_axis_face_at(cx, 0, spacing[0], o) + gv_axis_face_at(cx, 0, spacing[0], o + 1))
                * half
        };
        let a1_c = |o: i64| {
            (gv_axis_face_at(cx, 1, spacing[1], o) + gv_axis_face_at(cx, 1, spacing[1], o + 1))
                * half
        };
        // (alpha, sqrt(gamma), beta_p1, beta_p2) at an in-plane point: the transport velocity of the
        // densitized EMF is alpha v - beta on each in-plane axis, the shift taken at the same physical
        // component as the paired velocity (beta_p1 = shift of the p1 component carried by vel_p1, etc).
        // spherical r maps to p1 with beta_theta = 0 on p2; cartesian carries both; cylindrical (R, z)
        // carries both with (p1, p2) = (z, R) (phi out-of-plane), so the shift addresses the true axes.
        let adm = |c0, c1| {
            let (alpha, sqrtg, beta) =
                gr_adm_at(cx, spacetime, coords, gr_plane_pos(coords, axes, c0, c1));
            (alpha, sqrtg, beta[pc1], beta[pc2])
        };
        // densitized cell EMF at the cell whose low corner offset is (o_a0, o_a1). the transport EMF is
        // sqrt(gamma) [ (alpha v_p2 - beta_p2) B_p1 - (alpha v_p1 - beta_p1) B_p2 ].
        let cell = |o: &[i32]| {
            let (alpha, sqrtg, beta_p1, beta_p2) = adm(a0_c(o[0] as i64), a1_c(o[1] as i64));
            let vp1 = gv_field_at(cx, "edge_vp1", CtCellCt::Vel(PlaneComp::P1), ndim, o);
            let vp2 = gv_field_at(cx, "edge_vp2", CtCellCt::Vel(PlaneComp::P2), ndim, o);
            let bp1 = gv_field_at(cx, "edge_bp1", CtCellCt::BCell(PlaneComp::P1), ndim, o);
            let bp2 = gv_field_at(cx, "edge_bp2", CtCellCt::BCell(PlaneComp::P2), ndim, o);
            sqrtg * ((alpha * vp2 - beta_p2) * bp1 - (alpha * vp1 - beta_p1) * bp2)
        };
        let ene = cell(&zero);
        let enw = cell(&cm(&[g1]));
        let ese = cell(&cm(&[g2]));
        let esw = cell(&cm(&[g1, g2]));
        // densitized face EMFs, each flux times alpha sqrt(gamma) at the center of the face that
        // carries it. bflux_a lies on the faces normal to grid axis g1, at the corner's g1
        // coordinate and at the cell centers either side along g2; bflux_b lies on the faces normal
        // to g2, at the cell centers either side along g1. `o` is the cell offset along the other
        // axis. on (r, theta) g1 is the radial axis; on the cylindrical (R, z) plane g1 is the z axis.
        let asg = |normal: usize, o: i64| {
            let (alpha, sqrtg, ..) = if normal == 0 { adm(a0_f, a1_c(o)) } else { adm(a0_c(o), a1_f) };
            alpha * sqrtg
        };
        let en = Gv::ZERO
            - asg(g1, 0)
                * gv_field_at(
                    cx,
                    "edge_bflux_a",
                    CtFaceCt::BFlux(Transverse::A),
                    ndim,
                    &zero,
                );
        let es = Gv::ZERO
            - asg(g1, -1)
                * gv_field_at(
                    cx,
                    "edge_bflux_a",
                    CtFaceCt::BFlux(Transverse::A),
                    ndim,
                    &cm(&[g2]),
                );
        let ee = asg(g2, 0)
            * gv_field_at(
                cx,
                "edge_bflux_b",
                CtFaceCt::BFlux(Transverse::B),
                ndim,
                &zero,
            );
        let ew = asg(g2, -1)
            * gv_field_at(
                cx,
                "edge_bflux_b",
                CtFaceCt::BFlux(Transverse::B),
                ndim,
                &cm(&[g1]),
            );
        let fnf = gv_field_at(
            cx,
            "edge_fden_p1",
            CtFaceCt::FDen(Transverse::A),
            ndim,
            &zero,
        );
        let fs = gv_field_at(
            cx,
            "edge_fden_p1",
            CtFaceCt::FDen(Transverse::A),
            ndim,
            &cm(&[g2]),
        );
        let fe = gv_field_at(
            cx,
            "edge_fden_p2",
            CtFaceCt::FDen(Transverse::B),
            ndim,
            &zero,
        );
        let fw = gv_field_at(
            cx,
            "edge_fden_p2",
            CtFaceCt::FDen(Transverse::B),
            ndim,
            &cm(&[g1]),
        );
        let emf = ct_contact_emf_gv([en, es, ee, ew], [ene, enw, ese, esw], [fnf, fs, fe, fw], None);
        vec![KernelWrite::new(
            CtWireName::Emf.render(),
            CtEdgeCt::Emf,
            emf.node(),
        )]
    })
}

/// the curved-spacetime CT face->cell B interpolation: each in-plane cell component is the
/// arithmetic average of its two bounding faces, exactly as in the flat
/// [`rmhd_bcell_from_bface_gv`]. the magnetic energy is left to tau, which carries it and is
/// conserved by the godunov flux; a `nrg += 1/2 d(gamma_ij B^i B^j)` patch would double-account
/// it and break the telescoping.
pub fn rmhd_bcell_from_bface_gr_gv(
    // the interpolation is metric-free; the chart args are kept for call-site symmetry with the
    // other GR kernels.
    _spacetime: Spacetime,
    _coords: Coords,
    _spacing: &[Spacing],
    axes: &[usize],
) -> KernelProgram {
    trace_kernel(|cx| {
        let ndim = axes.len();
        let half = Gv::from_f64(0.5);
        let off = |ax: usize| -> Vec<i32> {
            let mut o = vec![0i32; ndim];
            o[ax] = 1;
            o
        };
        let bf: Vec<Gv> = (0..ndim)
            .map(|c| cx.field(&format!("bf_{c}"), CtFaceCt::BFaceComp(PhysComp::new(c))))
            .collect();
        // interpolate each in-plane cell component from its two bounding faces (arithmetic average;
        // metric-free — the cell field is a derived reconstruction / c2p quantity holding no conserved
        // status). the energy stays with tau, which carries the magnetic energy and is conserved by the
        // godunov flux; a metric-weighted `nrg += 1/2 d(gamma_ij B^i B^j)` would double-account it
        // non-conservatively.
        let writes: KernelWrites = axes
            .iter()
            .enumerate()
            .map(|(d, &c)| {
                let interp = (bf[d]
                    + gv_field_at(cx, &format!("bf_{d}"), &format!("bf_{d}"), ndim, &off(d)))
                    * half;
                KernelWrite::new(format!("bc_{c}_new"), format!("bc_{c}"), interp.node())
            })
            .collect();
        writes
    })
}

/// the per-direction UCT flux/diffusion coefficients at the edge — the (a^L, a^R, d^L, d^R) of the
/// master formula (mignone & del zanna 2020, Eq. 30). `al`/`ar` are the advective flux weights of the
/// upwind/downwind states (a^L + a^R = 1); `dl`/`dr` the dissipative diffusion coefficients (equal
/// for HLL/HLLC's symmetric advection, distinct for HLLD). this struct is the only solver-specific
/// piece: HLL fills it from the fast speeds (regime-generic); HLLC/HLLD swap it for the
/// contact/alfven-aware coefficients (Eq. 38 / 44), and one master EMF kernel consumes either.
struct UctDir<'t> {
    al: Gv<'t>,
    ar: Gv<'t>,
    dl: Gv<'t>,
    dr: Gv<'t>,
}

fn weighted_average<'t>(ap: Gv<'t>, vp: Gv<'t>, am: Gv<'t>, vm: Gv<'t>) -> Gv<'t> {
    let sum = ap + am;
    let nonzero = sum.cmp_gt(Gv::ZERO);
    let divisor = Gv::select(nonzero, sum, Gv::ONE);
    Gv::select(nonzero, (ap * vp + am * vm) / divisor, Gv::ZERO)
}

/// HLL coefficients (Eq. 32) from the edge signal speeds `ap = max(0, lambda_max)`,
/// `am = max(0, -lambda_min)`: a^L = ap/(ap+am), a^R = am/(ap+am), d^L = d^R = ap*am/(ap+am).
fn uct_hll_coeffs<'t>(ap: Gv<'t>, am: Gv<'t>) -> UctDir<'t> {
    let sum = ap + am;
    let nonzero = sum.cmp_gt(Gv::ZERO);
    let divisor = Gv::select(nonzero, sum, Gv::ONE);
    let d = Gv::select(nonzero, ap * am / divisor, Gv::ZERO);
    UctDir {
        al: Gv::select(nonzero, ap / divisor, Gv::from_f64(0.5)),
        ar: Gv::select(nonzero, am / divisor, Gv::from_f64(0.5)),
        dl: d,
        dr: d,
    }
}

/// HLLC coefficients (Eq. 37-38). the three-wave fan (two fast `ll<=0<=lr` + the contact `lstar`)
/// gives a^L = a^R = 1/2 and the contact-aware diffusion
///   chi^s = -(vx^s - lambda^s)/(lambda^s - lstar),   d^s = ((|lstar|-|lambda^s|)/2) chi^s + |lambda^s|/2
/// (s = L,R). less dissipative than HLL because the transverse-field jump is resolved across the
/// contact wave. `vxl`/`vxr` are the L/R normal velocities. classical & relativistic
/// share this algebra; only `lstar` (the contact speed) is regime-specific (computed upstream).
fn uct_hllc_coeffs<'t>(
    ll: Gv<'t>,
    lr: Gv<'t>,
    lstar: Gv<'t>,
    vxl: Gv<'t>,
    vxr: Gv<'t>,
) -> UctDir<'t> {
    let half = Gv::from_f64(0.5);
    let speed_scale = ll
        .abs()
        .max(lr.abs())
        .max(lstar.abs())
        .max(vxl.abs())
        .max(vxr.abs());
    let eps = Gv::from_f64(32.0 * f64::EPSILON) * speed_scale;
    // guard the (lambda^s - lstar) denominators away from zero (preserve sign).
    let den_l = ll - lstar;
    let den_r = lr - lstar;
    let den_l = guard_denominator(den_l, eps);
    let den_r = guard_denominator(den_r, eps);
    let chi_l = (Gv::ZERO - (vxl - ll)) / den_l;
    let chi_r = (Gv::ZERO - (vxr - lr)) / den_r;
    // Eq. 38: d^s = ((|lstar| - |lambda^s|)/2) chi^s + |lstar|/2  (the final term is |lstar|, the
    // contact speed; a common transcription slip writes |lambda^s| here). this is the B_x = 0 degenerate case (for B_x != 0 HLLC == HLL);
    // it is the building block for the HLLD singular limit (Eq. 46, v* = 0), used only within that composition.
    let dl = ((lstar.abs() - ll.abs()) * half) * chi_l + lstar.abs() * half;
    let dr = ((lstar.abs() - lr.abs()) * half) * chi_r + lstar.abs() * half;
    // the stable range is [0, d_HLL]: the HLL diffusion is the upper bound, holding HLLC at or below
    // HLL dissipation, and 0 is the lower bound that keeps the coefficient dissipative. bounding
    // also tames the fan degeneracy lambda^s -> lstar where chi^s blows up (an approximate
    // edge-level lstar can push d^s hugely negative -> anti-diffusion -> blow-up; a proper per-face
    // lstar stays positive there, and the guard covers the approximate one regardless).
    // floor (d >= 0): the diffusion coefficient stays dissipative. with the per-face lstar, d^s can
    // still dip slightly negative where lstar approaches lambda^s (chi^s grows); left unfloored,
    // that anti-diffusion yields an unphysically "sharp" result along the checkerboard-prone
    // direction. flooring at 0 is the correct physical guard, and the coefficient runs uncapped
    // above — HLLC's d legitimately differs from HLL's, and capping at d_HLL artificially
    // over-diffuses.
    let floor = |d| Gv::ZERO.max(d);
    UctDir {
        al: half,
        ar: half,
        dl: floor(dl),
        dr: floor(dr),
    }
}

/// the UCT edge EMF in master form (mignone & del zanna 2020, Eq. 33) — the structure that
/// generalizes across riemann solvers by swapping only the per-direction (a^L, a^R, d) coefficients
/// (`uct_*_coeffs`). for the out-of-plane (z) edge:
/// ```text
///   Ez = -vbar_x (a^L_x B_y^E + a^R_x B_y^W) + d_x (B_y^E - B_y^W)   [x: advect + diffuse B_y]
///       + vbar_y (a^L_y B_x^N + a^R_y B_x^S) - d_y (B_x^N - B_x^S)   [y: advect + diffuse B_x]
/// ```
/// `vbar_t` is the upwind transverse velocity (Eq. 29, from the edge speeds); the `B` are the
/// staggered div-free face fields (B_y on y-faces E/W, B_x on x-faces N/S); the edge speeds are the
/// max over the 4 surrounding cells (the paper-sanctioned maximal-diffusion edge reconstruction).
/// reduces to `v_y B_x - v_x B_y` in the symmetric-speed limit; the diffusion matches the verified
/// compact Eq. 27. div(B)=0 preserved (a CT curl of one edge EMF, independent of the coefficients).
/// component-agnostic: only the gather offsets are geometric (g1/g2 = the perpendicular grid plane).
pub fn rmhd_edge_emf_uct_gv(ndim: usize, g1: usize, g2: usize) -> KernelProgram {
    trace_kernel(|cx| {
        gv_register_field(cx, "edge_vp1", CtCellCt::Vel(PlaneComp::P1));
        gv_register_field(cx, "edge_vp2", CtCellCt::Vel(PlaneComp::P2));
        gv_register_field(cx, "edge_bface_a", CtFaceCt::BFace(Transverse::A));
        gv_register_field(cx, "edge_bface_b", CtFaceCt::BFace(Transverse::B));
        gv_register_field(cx, "edge_wsr1", CtFaceCt::WaveR(Transverse::A));
        gv_register_field(cx, "edge_wsl1", CtFaceCt::WaveL(Transverse::A));
        gv_register_field(cx, "edge_wsr2", CtFaceCt::WaveR(Transverse::B));
        gv_register_field(cx, "edge_wsl2", CtFaceCt::WaveL(Transverse::B));
        let cm = |axes: &[usize]| -> Vec<i32> {
            let mut o = vec![0i32; ndim];
            for &ax in axes {
                o[ax] = -1;
            }
            o
        };
        let zero = vec![0i32; ndim];
        let half = Gv::from_f64(0.5);
        let zero_g = Gv::ZERO;
        // cell velocity gathers. corners about the edge (lower-left of cell NE): NE=0, NW=-g1, SE=-g2,
        // SW=-g1-g2. the side velocities are the 2-cell averages straddling the edge.
        let vp1 = |o: &[i32]| gv_field_at(cx, "edge_vp1", CtCellCt::Vel(PlaneComp::P1), ndim, o);
        let vp2 = |o: &[i32]| gv_field_at(cx, "edge_vp2", CtCellCt::Vel(PlaneComp::P2), ndim, o);
        let vx_e = (vp1(&zero) + vp1(&cm(&[g2]))) * half; // East cells (NE, SE)
        let vx_w = (vp1(&cm(&[g1])) + vp1(&cm(&[g1, g2]))) * half; // West (NW, SW)
        let vy_n = (vp2(&zero) + vp2(&cm(&[g1]))) * half; // North (NE, NW)
        let vy_s = (vp2(&cm(&[g2])) + vp2(&cm(&[g1, g2]))) * half; // South (SE, SW)
        // edge signal speeds: max over the 4 surrounding cells (maximal-diffusion edge reconstruction).
        let max4 = |key: &str, path: CtFaceCt| {
            let v0 = gv_field_at(cx, key, path, ndim, &zero);
            let v1 = gv_field_at(cx, key, path, ndim, &cm(&[g1]));
            let v2 = gv_field_at(cx, key, path, ndim, &cm(&[g2]));
            let v3 = gv_field_at(cx, key, path, ndim, &cm(&[g1, g2]));
            v0.max(v1).max(v2).max(v3)
        };
        let neg_min4 = |key: &str, path: CtFaceCt| {
            let v0 = zero_g - gv_field_at(cx, key, path, ndim, &zero);
            let v1 = zero_g - gv_field_at(cx, key, path, ndim, &cm(&[g1]));
            let v2 = zero_g - gv_field_at(cx, key, path, ndim, &cm(&[g2]));
            let v3 = zero_g - gv_field_at(cx, key, path, ndim, &cm(&[g1, g2]));
            v0.max(v1).max(v2).max(v3)
        };
        let apx = zero_g.max(max4("edge_wsr1", CtFaceCt::WaveR(Transverse::A)));
        let amx = zero_g.max(neg_min4("edge_wsl1", CtFaceCt::WaveL(Transverse::A)));
        let apy = zero_g.max(max4("edge_wsr2", CtFaceCt::WaveR(Transverse::B)));
        let amy = zero_g.max(neg_min4("edge_wsl2", CtFaceCt::WaveL(Transverse::B)));
        // the solver-specific coefficients; HLL here, and the only piece an hllc/hlld variant replaces.
        let ux = uct_hll_coeffs(apx, amx);
        let uy = uct_hll_coeffs(apy, amy);
        // upwind transverse velocities (Eq. 29): vbar_x upwind in x (alpha^+ carries the West/left state),
        // vbar_y upwind in y (alpha^+ carries the South/lower state).
        let vbar_x = weighted_average(apx, vx_w, amx, vx_e);
        let vbar_y = weighted_average(apy, vy_s, amy, vy_n);
        // staggered face B PLM-reconstructed a half-cell to the edge (M&DZ: the staggered transverse
        // field reconstructed from the adjacent interface — the load-bearing 2nd-order piece). geometry
        // verified vs the CT curl: Ez[i,j] is the corner (i-1/2,j-1/2); B_y is at the corner's y but
        // offset +-1/2 in x (recon along x = its transverse), B_x at the corner's x offset +-1/2 in y.
        // one-sided minmod-theta extrapolation: +1/2 toward the edge from the lower face, -1/2 from the
        // upper. needs the 2nd transverse neighbor -> bface allocated with +-2 transverse halo.
        let theta = cx.scalar("theta");
        let recon = |key: &str, rt: CtFaceCt, base: &[i32], axis: usize, sign: f64| {
            let off = |d: i32| -> Vec<i32> {
                let mut o = base.to_vec();
                o[axis] += d;
                o
            };
            let q0 = gv_field_at(cx, key, rt, ndim, base);
            let qm = gv_field_at(cx, key, rt, ndim, &off(-1));
            let qp = gv_field_at(cx, key, rt, ndim, &off(1));
            let slope = minmod3((q0 - qm) * theta, half * (qp - qm), (qp - q0) * theta);
            q0 + Gv::from_f64(0.5 * sign) * slope
        };
        let by_e = recon(
            "edge_bface_b",
            CtFaceCt::BFace(Transverse::B),
            &zero,
            g1,
            -1.0,
        ); // B_y[i,j],   recon -1/2 in x
        let by_w = recon(
            "edge_bface_b",
            CtFaceCt::BFace(Transverse::B),
            &cm(&[g1]),
            g1,
            1.0,
        ); // B_y[i-1,j], recon +1/2 in x
        let bx_n = recon(
            "edge_bface_a",
            CtFaceCt::BFace(Transverse::A),
            &zero,
            g2,
            -1.0,
        ); // B_x[i,j],   recon -1/2 in y
        let bx_s = recon(
            "edge_bface_a",
            CtFaceCt::BFace(Transverse::A),
            &cm(&[g2]),
            g2,
            1.0,
        ); // B_x[i,j-1], recon +1/2 in y
        let emf = uct_master_emf(&ux, &uy, vbar_x, vbar_y, by_e, by_w, bx_n, bx_s);
        vec![KernelWrite::new(
            CtWireName::Emf.render(),
            CtEdgeCt::Emf,
            emf.node(),
        )]
    })
}

/// the curved-spacetime UCT-HLL edge EMF for the 2.5D (r, theta) poloidal plane — the master
/// form [`rmhd_edge_emf_uct_gv`] producing the densitized corner EMF `Etilde_phi` the GR curl
/// consumes. generalization (GR-UCT): (1) the edge signal speeds are the shifted
/// coordinate speeds materialized by `rmhd_wave_speeds_cell_gr_gv` (the exact quartic roots of
/// the local orthonormal frame minus the shift, the fields the HLL face flux reads too); (2) the advective velocity is
/// the transport velocity `vtilde = alpha v - beta` at the corner (the upwound physical v
/// transformed there); (3) the whole master EMF is densitized by `sqrt(gamma)(corner)` — since
/// reconstruction co-locates all four staggered fields at the corner, one metric factor scales
/// the entire (advective + dissipative) EMF, and div(B)=0 is preserved (a CT curl of one scalar
/// corner EMF, coefficient-independent). reduces to the flat master form at gamma = id, alpha =
/// 1, beta = 0. baked per (spacetime, spacing).
pub fn rmhd_edge_emf_uct_gr_gv(
    spacetime: Spacetime,
    coords: Coords,
    spacing: &[Spacing],
    axes: &[usize],
) -> KernelProgram {
    trace_kernel(|cx| {
        let ndim = 2usize;
        let (pc1, pc2, g1, g2) = gr_ct_plane(axes);
        gv_register_field(cx, "edge_vp1", CtCellCt::Vel(PlaneComp::P1));
        gv_register_field(cx, "edge_vp2", CtCellCt::Vel(PlaneComp::P2));
        gv_register_field(cx, "edge_bface_a", CtFaceCt::BFace(Transverse::A));
        gv_register_field(cx, "edge_bface_b", CtFaceCt::BFace(Transverse::B));
        gv_register_field(cx, "edge_wsr1", CtFaceCt::WaveR(Transverse::A));
        gv_register_field(cx, "edge_wsl1", CtFaceCt::WaveL(Transverse::A));
        gv_register_field(cx, "edge_wsr2", CtFaceCt::WaveR(Transverse::B));
        gv_register_field(cx, "edge_wsl2", CtFaceCt::WaveL(Transverse::B));
        let cm = |axes: &[usize]| -> Vec<i32> {
            let mut o = vec![0i32; ndim];
            for &ax in axes {
                o[ax] = -1;
            }
            o
        };
        let zero = vec![0i32; ndim];
        let half = Gv::from_f64(0.5);
        let zero_g = Gv::ZERO;
        let vp1 = |o: &[i32]| gv_field_at(cx, "edge_vp1", CtCellCt::Vel(PlaneComp::P1), ndim, o);
        let vp2 = |o: &[i32]| gv_field_at(cx, "edge_vp2", CtCellCt::Vel(PlaneComp::P2), ndim, o);
        let vx_e = (vp1(&zero) + vp1(&cm(&[g2]))) * half;
        let vx_w = (vp1(&cm(&[g1])) + vp1(&cm(&[g1, g2]))) * half;
        let vy_n = (vp2(&zero) + vp2(&cm(&[g1]))) * half;
        let vy_s = (vp2(&cm(&[g2])) + vp2(&cm(&[g1, g2]))) * half;
        let max4 = |key: &str, path: CtFaceCt| {
            let v0 = gv_field_at(cx, key, path, ndim, &zero);
            let v1 = gv_field_at(cx, key, path, ndim, &cm(&[g1]));
            let v2 = gv_field_at(cx, key, path, ndim, &cm(&[g2]));
            let v3 = gv_field_at(cx, key, path, ndim, &cm(&[g1, g2]));
            v0.max(v1).max(v2).max(v3)
        };
        let neg_min4 = |key: &str, path: CtFaceCt| {
            let v0 = zero_g - gv_field_at(cx, key, path, ndim, &zero);
            let v1 = zero_g - gv_field_at(cx, key, path, ndim, &cm(&[g1]));
            let v2 = zero_g - gv_field_at(cx, key, path, ndim, &cm(&[g2]));
            let v3 = zero_g - gv_field_at(cx, key, path, ndim, &cm(&[g1, g2]));
            v0.max(v1).max(v2).max(v3)
        };
        let apx = zero_g.max(max4("edge_wsr1", CtFaceCt::WaveR(Transverse::A)));
        let amx = zero_g.max(neg_min4("edge_wsl1", CtFaceCt::WaveL(Transverse::A)));
        let apy = zero_g.max(max4("edge_wsr2", CtFaceCt::WaveR(Transverse::B)));
        let amy = zero_g.max(neg_min4("edge_wsl2", CtFaceCt::WaveL(Transverse::B)));
        let ux = uct_hll_coeffs(apx, amx);
        let uy = uct_hll_coeffs(apy, amy);
        let vbar_x = weighted_average(apx, vx_w, amx, vx_e);
        let vbar_y = weighted_average(apy, vy_s, amy, vy_n);
        // the transport velocity at the corner: vtilde = alpha v - beta on each in-plane axis (beta_p1
        // vanishes on the spherical polar angle but not on cartesian y / cylindrical z). the metric at
        // the corner (a0_f, a1_f) also densitizes the whole EMF below.
        let a0_f = gv_axis_face_at(cx, 0, spacing[0], 0);
        let a1_f = gv_axis_face_at(cx, 1, spacing[1], 0);
        let (alpha_c, sqrtg_c, beta_c) = gr_adm_at(
            cx,
            spacetime,
            coords,
            gr_plane_pos(coords, axes, a0_f, a1_f),
        );
        let vtilde_r = alpha_c * vbar_x - beta_c[pc1];
        let vtilde_th = alpha_c * vbar_y - beta_c[pc2];
        let theta = cx.scalar("theta");
        let recon = |key: &str, rt: CtFaceCt, base: &[i32], axis: usize, sign: f64| {
            let off = |d: i32| -> Vec<i32> {
                let mut o = base.to_vec();
                o[axis] += d;
                o
            };
            let q0 = gv_field_at(cx, key, rt, ndim, base);
            let qm = gv_field_at(cx, key, rt, ndim, &off(-1));
            let qp = gv_field_at(cx, key, rt, ndim, &off(1));
            let slope = minmod3((q0 - qm) * theta, half * (qp - qm), (qp - q0) * theta);
            q0 + Gv::from_f64(0.5 * sign) * slope
        };
        let by_e = recon(
            "edge_bface_b",
            CtFaceCt::BFace(Transverse::B),
            &zero,
            g1,
            -1.0,
        );
        let by_w = recon(
            "edge_bface_b",
            CtFaceCt::BFace(Transverse::B),
            &cm(&[g1]),
            g1,
            1.0,
        );
        let bx_n = recon(
            "edge_bface_a",
            CtFaceCt::BFace(Transverse::A),
            &zero,
            g2,
            -1.0,
        );
        let bx_s = recon(
            "edge_bface_a",
            CtFaceCt::BFace(Transverse::A),
            &cm(&[g2]),
            g2,
            1.0,
        );
        // the physical master EMF with transport velocities, densitized at the corner -> Etilde_phi.
        let emf_phys = uct_master_emf(&ux, &uy, vtilde_r, vtilde_th, by_e, by_w, bx_n, bx_s);
        let emf = sqrtg_c * emf_phys;
        vec![KernelWrite::new(
            CtWireName::Emf.render(),
            CtEdgeCt::Emf,
            emf.node(),
        )]
    })
}

/// the full-3D densitized UCT-HLL corner EMF for the cartesian GR charts: the same
/// master-formula combination as the 2d builder, per edge direction `dir` — the edge
/// runs along `dir`, the transverse plane is (g1, g2) = (dir+1, dir+2) mod 3, and the
/// corner metric sits at (cell center on `dir`, faces on g1/g2). the dispatch binds
/// the per-edge slots (vel/bface/wave-speed pairs) exactly as it does the 2d family.
/// cartesian only: the physical components coincide with the grid axes, so the
/// transport velocity is vtilde = alpha v - beta on g1/g2 directly.
pub fn rmhd_edge_emf_uct_gr_3d_gv(
    dir: usize,
    spacetime: Spacetime,
    coords: Coords,
    spacing: &[Spacing],
) -> KernelProgram {
    trace_kernel(|cx| {
        assert!(
            coords == Coords::Cartesian,
            "the 3d GR UCT EMF is baked for the cartesian charts"
        );
        let ndim = 3usize;
        let g1 = (dir + 1) % 3;
        let g2 = (dir + 2) % 3;
        gv_register_field(cx, "edge_vp1", CtCellCt::Vel(PlaneComp::P1));
        gv_register_field(cx, "edge_vp2", CtCellCt::Vel(PlaneComp::P2));
        gv_register_field(cx, "edge_bface_a", CtFaceCt::BFace(Transverse::A));
        gv_register_field(cx, "edge_bface_b", CtFaceCt::BFace(Transverse::B));
        gv_register_field(cx, "edge_wsr1", CtFaceCt::WaveR(Transverse::A));
        gv_register_field(cx, "edge_wsl1", CtFaceCt::WaveL(Transverse::A));
        gv_register_field(cx, "edge_wsr2", CtFaceCt::WaveR(Transverse::B));
        gv_register_field(cx, "edge_wsl2", CtFaceCt::WaveL(Transverse::B));
        let cm = |axes: &[usize]| -> Vec<i32> {
            let mut o = vec![0i32; ndim];
            for &ax in axes {
                o[ax] = -1;
            }
            o
        };
        let zero = vec![0i32; ndim];
        let half = Gv::from_f64(0.5);
        let zero_g = Gv::ZERO;
        let vp1 = |o: &[i32]| gv_field_at(cx, "edge_vp1", CtCellCt::Vel(PlaneComp::P1), ndim, o);
        let vp2 = |o: &[i32]| gv_field_at(cx, "edge_vp2", CtCellCt::Vel(PlaneComp::P2), ndim, o);
        let vx_e = (vp1(&zero) + vp1(&cm(&[g2]))) * half;
        let vx_w = (vp1(&cm(&[g1])) + vp1(&cm(&[g1, g2]))) * half;
        let vy_n = (vp2(&zero) + vp2(&cm(&[g1]))) * half;
        let vy_s = (vp2(&cm(&[g2])) + vp2(&cm(&[g1, g2]))) * half;
        let max4 = |key: &str, path: CtFaceCt| {
            let v0 = gv_field_at(cx, key, path, ndim, &zero);
            let v1 = gv_field_at(cx, key, path, ndim, &cm(&[g1]));
            let v2 = gv_field_at(cx, key, path, ndim, &cm(&[g2]));
            let v3 = gv_field_at(cx, key, path, ndim, &cm(&[g1, g2]));
            v0.max(v1).max(v2).max(v3)
        };
        let neg_min4 = |key: &str, path: CtFaceCt| {
            let v0 = zero_g - gv_field_at(cx, key, path, ndim, &zero);
            let v1 = zero_g - gv_field_at(cx, key, path, ndim, &cm(&[g1]));
            let v2 = zero_g - gv_field_at(cx, key, path, ndim, &cm(&[g2]));
            let v3 = zero_g - gv_field_at(cx, key, path, ndim, &cm(&[g1, g2]));
            v0.max(v1).max(v2).max(v3)
        };
        let apx = zero_g.max(max4("edge_wsr1", CtFaceCt::WaveR(Transverse::A)));
        let amx = zero_g.max(neg_min4("edge_wsl1", CtFaceCt::WaveL(Transverse::A)));
        let apy = zero_g.max(max4("edge_wsr2", CtFaceCt::WaveR(Transverse::B)));
        let amy = zero_g.max(neg_min4("edge_wsl2", CtFaceCt::WaveL(Transverse::B)));
        let ux = uct_hll_coeffs(apx, amx);
        let uy = uct_hll_coeffs(apy, amy);
        let vbar_x = weighted_average(apx, vx_w, amx, vx_e);
        let vbar_y = weighted_average(apy, vy_s, amy, vy_n);
        // the corner metric: the edge midpoint — cell-centered along the edge, faces on
        // the transverse pair; the transport velocity is vtilde = alpha v - beta on each
        // transverse axis, and the corner sqrt(gamma) densitizes the whole EMF.
        let a_f = |ax: usize, o: i64| gv_axis_face_at(cx, ax, spacing[ax], o);
        let a_c = |ax: usize, o: i64| (a_f(ax, o) + a_f(ax, o + 1)) * half;
        let mut xc = [Gv::ZERO; 3];
        xc[dir] = a_c(dir, 0);
        xc[g1] = a_f(g1, 0);
        xc[g2] = a_f(g2, 0);
        let (alpha_c, sqrtg_c, beta_c) = gr_adm_at(cx, spacetime, coords, Tensor::new(xc));
        let vtilde_r = alpha_c * vbar_x - beta_c[g1];
        let vtilde_th = alpha_c * vbar_y - beta_c[g2];
        let theta = cx.scalar("theta");
        let by_e = recon_face_to_edge(
            cx,
            ndim,
            theta,
            "edge_bface_b",
            CtFaceCt::BFace(Transverse::B),
            &zero,
            g1,
            -1.0,
        );
        let by_w = recon_face_to_edge(
            cx,
            ndim,
            theta,
            "edge_bface_b",
            CtFaceCt::BFace(Transverse::B),
            &cm(&[g1]),
            g1,
            1.0,
        );
        let bx_n = recon_face_to_edge(
            cx,
            ndim,
            theta,
            "edge_bface_a",
            CtFaceCt::BFace(Transverse::A),
            &zero,
            g2,
            -1.0,
        );
        let bx_s = recon_face_to_edge(
            cx,
            ndim,
            theta,
            "edge_bface_a",
            CtFaceCt::BFace(Transverse::A),
            &cm(&[g2]),
            g2,
            1.0,
        );
        let emf_phys = uct_master_emf(&ux, &uy, vtilde_r, vtilde_th, by_e, by_w, bx_n, bx_s);
        let emf = sqrtg_c * emf_phys;
        vec![KernelWrite::new(
            CtWireName::Emf.render(),
            CtEdgeCt::Emf,
            emf.node(),
        )]
    })
}

/// PLM-reconstruct a staggered face field a half-cell to the edge (M&DZ: the staggered transverse
/// field reconstructed from the adjacent interface — the 2nd-order piece that preserves smooth fields,
/// verified on the field-loop test). `base` the face offset; `axis` the reconstruction direction (the
/// face's transverse: x for B_y on y-faces, y for B_x on x-faces); `sign` = +1 reconstructs +1/2
/// toward the edge from the lower face, -1 reconstructs -1/2 from the upper. minmod-theta slope;
/// needs the 2nd transverse neighbor, hence bface's +-2 transverse halo.
fn recon_face_to_edge<'t>(
    cx: TraceCx<'t>,
    ndim: usize,
    theta: Gv<'t>,
    key: &str,
    rt: CtFaceCt,
    base: &[i32],
    axis: usize,
    sign: f64,
) -> Gv<'t> {
    let half = Gv::from_f64(0.5);
    let off = |d: i32| -> Vec<i32> {
        let mut o = base.to_vec();
        o[axis] += d;
        o
    };
    let q0 = gv_field_at(cx, key, rt, ndim, base);
    let qm = gv_field_at(cx, key, rt, ndim, &off(-1));
    let qp = gv_field_at(cx, key, rt, ndim, &off(1));
    let a = q0 - qm;
    let b = qp - q0;
    let mm = minmod3(a * theta, half * (a + b), b * theta);
    let slope = Gv::select(theta.cmp_lt(Gv::ZERO), van_leer(a, b), mm);
    q0 + Gv::from_f64(0.5 * sign) * slope
}

/// PLM reconstruction of a cell field to one side of a face along `naxis` — identical to the gas
/// flux's plm_theta_gv (same theta, same limiter: theta<0 selects van leer). the edge-EMF fan is
/// fed the same reconstructed L/R face states the 1D gas riemann solves (Eq. 29 + the per-face
/// riemann input); feeding it cell-centered values instead makes the EMF fan inconsistent with the
/// flux at sharp reconstruction, which is the OT/field-loop checkerboard. L uses sign +1
/// (reconstruct toward the +naxis face), R uses -1.
fn recon_cell_to_face<'t>(
    cx: TraceCx<'t>,
    ndim: usize,
    theta: Gv<'t>,
    key: &str,
    rt: CtCellCt,
    base: &[i32],
    naxis: usize,
    sign: f64,
) -> Gv<'t> {
    let half = Gv::from_f64(0.5);
    let off = |d: i32| -> Vec<i32> {
        let mut o = base.to_vec();
        o[naxis] += d;
        o
    };
    let q0 = gv_field_at(cx, key, rt, ndim, base);
    let qm = gv_field_at(cx, key, rt, ndim, &off(-1));
    let qp = gv_field_at(cx, key, rt, ndim, &off(1));
    let a = q0 - qm;
    let b = qp - q0;
    let mm = minmod3(a * theta, half * (a + b), b * theta);
    let slope = Gv::select(theta.cmp_lt(Gv::ZERO), van_leer(a, b), mm);
    q0 + Gv::from_f64(0.5 * sign) * slope
}

/// the four cell offsets around a (g1, g2) edge corner, in [NE, NW, SE, SW] order: NE is the home
/// cell, NW steps -1 along g1, SE -1 along g2, SW both.
fn edge_corner_offsets(ndim: usize, g1: usize, g2: usize) -> [Vec<i32>; 4] {
    let cm = |axes: &[usize]| -> Vec<i32> {
        let mut o = vec![0i32; ndim];
        for &ax in axes {
            o[ax] = -1;
        }
        o
    };
    [vec![0i32; ndim], cm(&[g1]), cm(&[g2]), cm(&[g1, g2])]
}

/// the master-formula edge EMF combination (Eq. 33), shared by every UCT coefficient family. given
/// the per-direction coefficients + the upwind transverse velocities + the staggered face B at the
/// edge:
/// ```text
///   Ez = -vbar_x (a^L_x B_y^E + a^R_x B_y^W) + (d^R_x B_y^E - d^L_x B_y^W)
///       + vbar_y (a^L_y B_x^N + a^R_y B_x^S) - (d^R_y B_x^N - d^L_y B_x^S)
/// ```
/// (signs verified against the compact Eq. 27 diffusion + the symmetric-speed reduction v_y B_x - v_x B_y.)
fn uct_master_emf<'t>(
    ux: &UctDir<'t>,
    uy: &UctDir<'t>,
    vbar_x: Gv<'t>,
    vbar_y: Gv<'t>,
    by_e: Gv<'t>,
    by_w: Gv<'t>,
    bx_n: Gv<'t>,
    bx_s: Gv<'t>,
) -> Gv<'t> {
    let zero_g = Gv::ZERO;
    // a^L (= alpha^+/sum) weights the upwind face: west for +x (a^L -> by_w), south for +y (a^L -> bx_s)
    // — consistent with the diffusion's d^L->west/d^R->east pairing and with vbar (apx*vx_w). pairing
    // a^L to the downwind face is anti-upwind: invisible for symmetric speeds (a^L==a^R, subsonic OT)
    // but it advects the downwind state at supersonic mach -> instability (the field-loop blow-up).
    // the retained form is the single x-upwound vbar; the literal W/E-distinct Eq:UCT_HLL2 was
    // implemented and made OT noisier (the upwinding supplies smoothing the bare master form lacks).
    let adv_x = zero_g - vbar_x * (ux.al * by_w + ux.ar * by_e);
    let dif_x = ux.dr * by_e - ux.dl * by_w;
    let adv_y = vbar_y * (uy.al * bx_s + uy.ar * bx_n);
    let dif_y = zero_g - (uy.dr * bx_n - uy.dl * bx_s);
    adv_x + dif_x + adv_y + dif_y
}

/// proof entry point for the upwind-pairing invariant. traces `uct_master_emf` in isolation with
/// symbolic param leaves: the four staggered face reads {by_w, by_e, bx_n, bx_s} as the "fields"
/// and the uct coefficients {vbar_x/y, al/ar/dl/dr per dir} as opaque scalars. because the master
/// composition is linear in the faces (the wave-speed nonlinearity lives upstream, in ux/uy),
/// `symbi_ir::proof::LinForm` reads off each face's exact coefficient polynomial, and the upwind
/// invariant — a^L weights the upwind face (by_w for +x, bx_s for +y) — becomes a coefficient
/// check at graph-build time. instant, and it covers every emf kernel built on the master form
/// (`uct_master_emf`: nmhd/imhd HLL + HLLD, rmhd HLL, GR ortho). the wave-sum HLLD EMF
/// (`rmhd_edge_emf_uct_hlld_gv` / `_gr_gv`, M&DZ Eq. 39) has its own composition, and its
/// dissipation-sign pairing is proven by `hlld_wave_sum_proof_kernel` (see `hlld_wave_sum_terms`).
/// `swap` passes by_w/by_e in each other's argument slots to inject the ct_emf.rs anti-upwind bug,
/// for the negative control.
#[doc(hidden)]
pub fn uct_master_emf_proof_kernel(swap: bool) -> KernelProgram {
    trace_kernel(|cx| {
        let ux = UctDir {
            al: cx.param("al_x"),
            ar: cx.param("ar_x"),
            dl: cx.param("dl_x"),
            dr: cx.param("dr_x"),
        };
        let uy = UctDir {
            al: cx.param("al_y"),
            ar: cx.param("ar_y"),
            dl: cx.param("dl_y"),
            dr: cx.param("dr_y"),
        };
        let vbar_x = cx.param("vbar_x");
        let vbar_y = cx.param("vbar_y");
        let by_e = cx.param("by_e");
        let by_w = cx.param("by_w");
        let bx_n = cx.param("bx_n");
        let bx_s = cx.param("bx_s");
        // correct arg order is (.., by_e, by_w, bx_n, bx_s); swapping by_e<->by_w in the call
        // reproduces the anti-upwind pairing the gate must reject (a^L lands on the downwind face).
        let emf = if swap {
            uct_master_emf(&ux, &uy, vbar_x, vbar_y, by_w, by_e, bx_n, bx_s)
        } else {
            uct_master_emf(&ux, &uy, vbar_x, vbar_y, by_e, by_w, bx_n, bx_s)
        };
        vec![KernelWrite::new(
            CtWireName::Emf.render(),
            CtEdgeCt::Emf,
            emf.node(),
        )]
    })
}

/// the UN-halved HLLD wave-sum dissipation for one transverse B component across the 4-wave fan
/// (M&DZ Eq. 39): `sum_k |wave speed_k| * (jump across wave k)`. the dissipation-sign pairing is the
/// load-bearing invariant — the wave-sum analog of the upwind pairing: the left staggered endpoint
/// `bt_l` is diffused by the left fast wave `alam_l` (it enters as `- alam_l * bt_l`), the right
/// endpoint `bt_r` by the right fast wave `alam_r` (`+ alam_r * bt_r`); the star / central states
/// telescope. mispairing an endpoint with the opposite fast wave flips the dissipation sign
/// (anti-diffusion — the invisible-subsonically failure history). the 1/2 is applied by the caller
/// (kept out here so the pairing coefficients stay integral for the symbolic proof). the speeds are
/// the absolute (>= 0) fan speeds; the states are the reconstructed transverse-field values.
pub(crate) fn hlld_wave_sum_terms<'t>(
    alam_l: Gv<'t>,
    aalf_l: Gv<'t>,
    aalf_r: Gv<'t>,
    alam_r: Gv<'t>,
    bt_l: Gv<'t>,
    bstar_l: Gv<'t>,
    bc: Gv<'t>,
    bstar_r: Gv<'t>,
    bt_r: Gv<'t>,
) -> Gv<'t> {
    alam_l * (bstar_l - bt_l)
        + aalf_l * (bc - bstar_l)
        + aalf_r * (bstar_r - bc)
        + alam_r * (bt_r - bstar_r)
}

/// proof entry point for the HLLD wave-sum dissipation-sign pairing. traces `hlld_wave_sum_terms`
/// in isolation with symbolic leaves: the five staggered / star transverse fields
/// {bt_l, bstar_l, bc, bstar_r, bt_r} are the LinForm "fields", the four absolute fan speeds
/// {alam_l, aalf_l, aalf_r, alam_r} the opaque scalars. because the wave-sum is linear in the fields,
/// `LinForm` reads each field's coefficient polynomial and the pairing is a coefficient check.
/// `swap` mispairs the two fast-wave endpoints (`alam_l` <-> `alam_r`) to reproduce the anti-diffusive
/// bug for the negative control. shared by `rmhd_edge_emf_uct_hlld_gv` (flat) and `_gr_gv` (both build
/// the dissipative Phi through `hlld_wave_sum_terms`), so this one proof binds both.
#[doc(hidden)]
pub fn hlld_wave_sum_proof_kernel(swap: bool) -> KernelProgram {
    trace_kernel(|cx| {
        let alam_l = cx.param("alam_l");
        let aalf_l = cx.param("aalf_l");
        let aalf_r = cx.param("aalf_r");
        let alam_r = cx.param("alam_r");
        let bt_l = cx.param("bt_l");
        let bstar_l = cx.param("bstar_l");
        let bc = cx.param("bc");
        let bstar_r = cx.param("bstar_r");
        let bt_r = cx.param("bt_r");
        let phi = if swap {
            hlld_wave_sum_terms(
                alam_r, aalf_l, aalf_r, alam_l, bt_l, bstar_l, bc, bstar_r, bt_r,
            )
        } else {
            hlld_wave_sum_terms(
                alam_l, aalf_l, aalf_r, alam_r, bt_l, bstar_l, bc, bstar_r, bt_r,
            )
        };
        vec![KernelWrite::new("phi", "phi", phi.node())]
    })
}

/// the uct-hllc edge EMF (master Eq. 33 + HLLC coefficients Eq. 37-38). same master formula as the
/// HLL kernel, but the diffusion uses the contact speed `lstar` (the three-wave fan) -> less
/// dissipative. classical ideal-gas (NMHD): `lstar = m_n^hll/rho^hll` is the HLL-average normal
/// velocity, computed in-kernel from the cell prims with the classical momentum flux
/// `F[m_n] = rho v_n^2 + p + |B|^2/2 - B_n^2`. edge speeds & per-side states use the max-over-4-cells
/// / 2-cell-average reconstruction. (IMHD: p = cs^2*rho; RMHD: relativistic conserved/flux.)
pub fn nmhd_edge_emf_uct_hllc_gv(ndim: usize, g1: usize, g2: usize) -> KernelProgram {
    trace_kernel(|cx| {
        gv_register_field(cx, "e_rho", CtCellCt::Rho);
        gv_register_field(cx, "e_vp1", CtCellCt::Vel(PlaneComp::P1));
        gv_register_field(cx, "e_vp2", CtCellCt::Vel(PlaneComp::P2));
        gv_register_field(cx, "e_pre", CtCellCt::Pre);
        gv_register_field(cx, "e_bp1", CtCellCt::BCell(PlaneComp::P1));
        gv_register_field(cx, "e_bp2", CtCellCt::BCell(PlaneComp::P2));
        gv_register_field(cx, "e_bout", CtCellCt::BCell(PlaneComp::Out));
        gv_register_field(cx, "e_bface_a", CtFaceCt::BFace(Transverse::A));
        gv_register_field(cx, "e_bface_b", CtFaceCt::BFace(Transverse::B));
        gv_register_field(cx, "e_wsr1", CtFaceCt::WaveR(Transverse::A));
        gv_register_field(cx, "e_wsl1", CtFaceCt::WaveL(Transverse::A));
        gv_register_field(cx, "e_wsr2", CtFaceCt::WaveR(Transverse::B));
        gv_register_field(cx, "e_wsl2", CtFaceCt::WaveL(Transverse::B));
        let cm = |axes: &[usize]| -> Vec<i32> {
            let mut o = vec![0i32; ndim];
            for &ax in axes {
                o[ax] = -1;
            }
            o
        };
        let zero = vec![0i32; ndim];
        let half = Gv::from_f64(0.5);
        let zero_g = Gv::ZERO;
        let rho = |o: &[i32]| gv_field_at(cx, "e_rho", CtCellCt::Rho, ndim, o);
        let vp1 = |o: &[i32]| gv_field_at(cx, "e_vp1", CtCellCt::Vel(PlaneComp::P1), ndim, o);
        let vp2 = |o: &[i32]| gv_field_at(cx, "e_vp2", CtCellCt::Vel(PlaneComp::P2), ndim, o);
        let pre = |o: &[i32]| gv_field_at(cx, "e_pre", CtCellCt::Pre, ndim, o);
        let bp1 = |o: &[i32]| gv_field_at(cx, "e_bp1", CtCellCt::BCell(PlaneComp::P1), ndim, o);
        let bp2 = |o: &[i32]| gv_field_at(cx, "e_bp2", CtCellCt::BCell(PlaneComp::P2), ndim, o);
        let bout = |o: &[i32]| gv_field_at(cx, "e_bout", CtCellCt::BCell(PlaneComp::Out), ndim, o);
        let bsq = |o: &[i32]| {
            let a = bp1(o);
            let b = bp2(o);
            let c = bout(o);
            a * a + b * b + c * c
        };
        let avg2 = |a, b| (a + b) * half;
        // corners about the edge: NE=0, NW=-g1, SE=-g2, SW=-g1-g2.
        let ne = zero.clone();
        let nw = cm(&[g1]);
        let se = cm(&[g2]);
        let sw = cm(&[g1, g2]);
        // edge signal speeds: max over the 4 cells.
        let max4 = |key: &str, path: CtFaceCt| {
            let v0 = gv_field_at(cx, key, path, ndim, &ne);
            let v1 = gv_field_at(cx, key, path, ndim, &nw);
            let v2 = gv_field_at(cx, key, path, ndim, &se);
            let v3 = gv_field_at(cx, key, path, ndim, &sw);
            v0.max(v1).max(v2).max(v3)
        };
        let neg_min4 = |key: &str, path: CtFaceCt| {
            let v0 = zero_g - gv_field_at(cx, key, path, ndim, &ne);
            let v1 = zero_g - gv_field_at(cx, key, path, ndim, &nw);
            let v2 = zero_g - gv_field_at(cx, key, path, ndim, &se);
            let v3 = zero_g - gv_field_at(cx, key, path, ndim, &sw);
            v0.max(v1).max(v2).max(v3)
        };
        let apx = zero_g.max(max4("e_wsr1", CtFaceCt::WaveR(Transverse::A)));
        let amx = zero_g.max(neg_min4("e_wsl1", CtFaceCt::WaveL(Transverse::A)));
        let apy = zero_g.max(max4("e_wsr2", CtFaceCt::WaveR(Transverse::B)));
        let amy = zero_g.max(neg_min4("e_wsl2", CtFaceCt::WaveL(Transverse::B)));
        // per-face HLLC coefficients: each face uses its own two cells (first-order L/R) + davis face
        // speeds (s_r = max(0, ws_r^L, ws_r^R), s_l = min(0, ws_l^L, ws_l^R)) so lstar = m_n^hll/rho^hll
        // is consistent (the contact stays inside the fan -> no degeneracy blow-up). then the diffusion
        // is max-combined to the edge (the maximal-diffusion edge reconstruction). vn/bn read the normal
        // velocity / normal cell-B; wsr/wsl are the direction's per-cell speed fields.
        let face_d = |l: &[i32],
                      r: &[i32],
                      vn: (&str, CtCellCt),
                      bn: (&str, CtCellCt),
                      wsr_k: &str,
                      wsr_p: CtFaceCt,
                      wsl_k: &str,
                      wsl_p: CtFaceCt| {
            let (rl, rr) = (rho(l), rho(r));
            let (vl, vr) = (
                gv_field_at(cx, vn.0, vn.1, ndim, l),
                gv_field_at(cx, vn.0, vn.1, ndim, r),
            );
            let (pl, pr) = (pre(l), pre(r));
            let (bsl, bsr) = (bsq(l), bsq(r));
            let (bnl, bnr) = (
                gv_field_at(cx, bn.0, bn.1, ndim, l),
                gv_field_at(cx, bn.0, bn.1, ndim, r),
            );
            let sr = zero_g.max(
                gv_field_at(cx, wsr_k, wsr_p, ndim, l).max(gv_field_at(cx, wsr_k, wsr_p, ndim, r)),
            );
            let sl = zero_g.min(
                gv_field_at(cx, wsl_k, wsl_p, ndim, l).min(gv_field_at(cx, wsl_k, wsl_p, ndim, r)),
            );
            let (mxl, mxr) = (rl * vl, rr * vr);
            let fl = rl * vl * vl + pl + half * bsl - bnl * bnl;
            let fr = rr * vr * vr + pr + half * bsr - bnr * bnr;
            let wave_span = sr - sl;
            let wave_nonzero = wave_span.cmp_gt(Gv::ZERO);
            let wave_divisor = Gv::select(wave_nonzero, wave_span, Gv::ONE);
            let inv = Gv::select(wave_nonzero, Gv::ONE / wave_divisor, Gv::ZERO);
            let rho_hll = (sr * rr - sl * rl + mxl - mxr) * inv;
            let mx_hll = (sr * mxr - sl * mxl + fl - fr) * inv;
            let rho_scale = rl.abs().max(rr.abs());
            let rho_nonzero = rho_hll
                .abs()
                .cmp_gt(Gv::from_f64(32.0 * f64::EPSILON) * rho_scale);
            let rho_divisor = Gv::select(rho_nonzero, rho_hll, Gv::ONE);
            let lstar = Gv::select(rho_nonzero, mx_hll / rho_divisor, Gv::ZERO);
            let c = uct_hllc_coeffs(sl, sr, lstar, vl, vr);
            (c.dl, c.dr)
        };
        // x-faces (normal p1): North NW->NE, South SW->SE; max-combine d to the edge.
        let vn1 = ("e_vp1", CtCellCt::Vel(PlaneComp::P1));
        let bn1 = ("e_bp1", CtCellCt::BCell(PlaneComp::P1));
        let (dln, drn) = face_d(
            &nw,
            &ne,
            vn1,
            bn1,
            "e_wsr1",
            CtFaceCt::WaveR(Transverse::A),
            "e_wsl1",
            CtFaceCt::WaveL(Transverse::A),
        );
        let (dls, drs) = face_d(
            &sw,
            &se,
            vn1,
            bn1,
            "e_wsr1",
            CtFaceCt::WaveR(Transverse::A),
            "e_wsl1",
            CtFaceCt::WaveL(Transverse::A),
        );
        let ux = UctDir {
            al: half,
            ar: half,
            dl: avg2(dln, dls),
            dr: avg2(drn, drs),
        };
        // y-faces (normal p2): West SW->NW, East SE->NE.
        let vn2 = ("e_vp2", CtCellCt::Vel(PlaneComp::P2));
        let bn2 = ("e_bp2", CtCellCt::BCell(PlaneComp::P2));
        let (dlw, drw) = face_d(
            &sw,
            &nw,
            vn2,
            bn2,
            "e_wsr2",
            CtFaceCt::WaveR(Transverse::B),
            "e_wsl2",
            CtFaceCt::WaveL(Transverse::B),
        );
        let (dle, dre) = face_d(
            &se,
            &ne,
            vn2,
            bn2,
            "e_wsr2",
            CtFaceCt::WaveR(Transverse::B),
            "e_wsl2",
            CtFaceCt::WaveL(Transverse::B),
        );
        let uy = UctDir {
            al: half,
            ar: half,
            dl: avg2(dlw, dle),
            dr: avg2(drw, dre),
        };
        // upwind transverse velocities (Eq. 29) for the advective part: alpha^+ carries West / South.
        let vx_w = avg2(vp1(&nw), vp1(&sw));
        let vx_e = avg2(vp1(&ne), vp1(&se));
        let vy_s = avg2(vp2(&sw), vp2(&se));
        let vy_n = avg2(vp2(&nw), vp2(&ne));
        let vbar_x = weighted_average(apx, vx_w, amx, vx_e);
        let vbar_y = weighted_average(apy, vy_s, amy, vy_n);
        // staggered face B PLM-reconstructed a half-cell to the edge (M&DZ transverse reconstruction).
        let theta = cx.scalar("theta");
        let by_e = recon_face_to_edge(
            cx,
            ndim,
            theta,
            "e_bface_b",
            CtFaceCt::BFace(Transverse::B),
            &zero,
            g1,
            -1.0,
        );
        let by_w = recon_face_to_edge(
            cx,
            ndim,
            theta,
            "e_bface_b",
            CtFaceCt::BFace(Transverse::B),
            &nw,
            g1,
            1.0,
        );
        let bx_n = recon_face_to_edge(
            cx,
            ndim,
            theta,
            "e_bface_a",
            CtFaceCt::BFace(Transverse::A),
            &zero,
            g2,
            -1.0,
        );
        let bx_s = recon_face_to_edge(
            cx,
            ndim,
            theta,
            "e_bface_a",
            CtFaceCt::BFace(Transverse::A),
            &se,
            g2,
            1.0,
        );
        let emf = uct_master_emf(&ux, &uy, vbar_x, vbar_y, by_e, by_w, bx_n, bx_s);
        vec![KernelWrite::new(
            CtWireName::Emf.render(),
            CtEdgeCt::Emf,
            emf.node(),
        )]
    })
}

/// dispatch of the per-face UCT-HLLD edge coefficients on the energy model: the adiabatic fan is
/// the classical miyoshi-kusano five-wave one (`hlld_newtonian_coeffs`, ideal-gas `gamma`); the
/// isothermal fan is the M&DZ 2020 appendix-A form (`hlld_isothermal_coeffs`, constant `cs`: no
/// contact mode -> chi~^s from the HLL central state, a/d/nu unchanged). the eos kernel scalar
/// carries the regime's one thermodynamic parameter and is named for it.
trait UctHlldFan: EnergyModel + Sized {
    /// the regime's thermodynamic parameter at the edge: the adiabatic index scalar, or the
    /// isothermal sound speed from the closure's cs^2 averaged over the four cells sharing the
    /// edge (a uniform field gives the constant exactly).
    fn eos_at<'t>(cx: TraceCx<'t>, ndim: usize, corners: &[Vec<i32>; 4]) -> Gv<'t>;
    /// the per-face `(a^L, d^L, d^R)` coefficients (M&DZ 2020 Eq. 44-46) from reconstructed L/R prims.
    fn coeffs<'t>(
        eos_scalar: Gv<'t>,
        prim_l: &MhdPrimG<Gv<'t>, 3, Self>,
        prim_r: &MhdPrimG<Gv<'t>, 3, Self>,
        nhat: &Normalized<Physical<Gv<'t>, 3>>,
    ) -> (Gv<'t>, Gv<'t>, Gv<'t>);
}

impl UctHlldFan for Adiabatic {
    fn eos_at<'t>(cx: TraceCx<'t>, _ndim: usize, _corners: &[Vec<i32>; 4]) -> Gv<'t> {
        cx.scalar("gamma")
    }
    fn coeffs<'t>(
        eos_scalar: Gv<'t>,
        prim_l: &MhdPrimG<Gv<'t>, 3, Self>,
        prim_r: &MhdPrimG<Gv<'t>, 3, Self>,
        nhat: &Normalized<Physical<Gv<'t>, 3>>,
    ) -> (Gv<'t>, Gv<'t>, Gv<'t>) {
        hlld_newtonian_coeffs(&IdealGas { gamma: eos_scalar }, prim_l, prim_r, nhat)
    }
}

impl UctHlldFan for IsoModel {
    fn eos_at<'t>(cx: TraceCx<'t>, ndim: usize, corners: &[Vec<i32>; 4]) -> Gv<'t> {
        let at = |off: &Vec<i32>| gv_field_at(cx, "cs2", FieldRef::IsoCs2, ndim, off);
        let sum = (at(&corners[0]) + at(&corners[1])) + (at(&corners[2]) + at(&corners[3]));
        (sum * Gv::from_f64(0.25)).sqrt()
    }
    fn coeffs<'t>(
        eos_scalar: Gv<'t>,
        prim_l: &MhdPrimG<Gv<'t>, 3, Self>,
        prim_r: &MhdPrimG<Gv<'t>, 3, Self>,
        nhat: &Normalized<Physical<Gv<'t>, 3>>,
    ) -> (Gv<'t>, Gv<'t>, Gv<'t>) {
        hlld_isothermal_coeffs(&Isothermal { cs: eos_scalar }, prim_l, prim_r, nhat)
    }
}

/// the classical UCT-HLLD edge EMF traced once, generic over the energy model: the adiabatic
/// (NMHD) and isothermal (IMHD) kernels are the same master-form graph up to the per-face fan and
/// the pressure slot, so one builder carries both. `E::HAS_ENERGY` gates the `pre` field and its
/// reconstruction (the iso energy slot is zero-sized, so the iso trace is pressure-free); the
/// per-face fan is `E::coeffs`.
fn newtonian_edge_emf_uct_hlld_impl<E: UctHlldFan>(
    ndim: usize,
    g1: usize,
    g2: usize,
) -> KernelProgram {
    trace_kernel(|cx| {
        gv_register_field(cx, "h_rho", CtCellCt::Rho);
        if E::HAS_ENERGY {
            gv_register_field(cx, "h_pre", CtCellCt::Pre);
        }
        gv_register_field(cx, "h_vp1", CtCellCt::Vel(PlaneComp::P1));
        gv_register_field(cx, "h_vp2", CtCellCt::Vel(PlaneComp::P2));
        gv_register_field(cx, "h_bp1", CtCellCt::BCell(PlaneComp::P1));
        gv_register_field(cx, "h_bp2", CtCellCt::BCell(PlaneComp::P2));
        gv_register_field(cx, "h_bout", CtCellCt::BCell(PlaneComp::Out));
        gv_register_field(cx, "h_bface_a", CtFaceCt::BFace(Transverse::A));
        gv_register_field(cx, "h_bface_b", CtFaceCt::BFace(Transverse::B));
        gv_register_field(cx, "h_wsr1", CtFaceCt::WaveR(Transverse::A));
        gv_register_field(cx, "h_wsl1", CtFaceCt::WaveL(Transverse::A));
        gv_register_field(cx, "h_wsr2", CtFaceCt::WaveR(Transverse::B));
        gv_register_field(cx, "h_wsl2", CtFaceCt::WaveL(Transverse::B));
        let half = Gv::from_f64(0.5);
        let one = Gv::ONE;
        let zero_g = Gv::ZERO;
        let [ne, nw, se, sw] = edge_corner_offsets(ndim, g1, g2);
        // the fan is fed PLM-reconstructed L/R face states (recon_cell_to_face); cell-centered values
        // make the EMF fan inconsistent with the flux at sharp reconstruction (the OT/field-loop
        // checkerboard).
        let theta = cx.scalar("theta");
        let recon_cell = |key: &str, rt: CtCellCt, base: &[i32], naxis: usize, sign: f64| {
            recon_cell_to_face(cx, ndim, theta, key, rt, base, naxis, sign)
        };
        // reconstruct the 8-component MHD prim to one side of a face; override the normal B with the
        // staggered face value (M&DZ guideline 2, identical to nmhd_reconstruct). the coefficients read
        // the normal velocity + rho/p/|B| only, so the out-of-plane velocity stays zero.
        // the adiabatic prim reconstructs the pressure; the isothermal pressure slot is
        // zero-sized (pressure derives from the constant sound speed inside the fan).
        let eos_scalar = E::eos_at(cx, ndim, &[ne.clone(), nw.clone(), se.clone(), sw.clone()]);
        let face_prim = |base: &[i32], naxis: usize, nidx: usize, sign: f64, bn_face| {
            let mut mag = [
                recon_cell("h_bp1", CtCellCt::BCell(PlaneComp::P1), base, naxis, sign),
                recon_cell("h_bp2", CtCellCt::BCell(PlaneComp::P2), base, naxis, sign),
                recon_cell("h_bout", CtCellCt::BCell(PlaneComp::Out), base, naxis, sign),
            ];
            mag[nidx] = bn_face;
            let rho = recon_cell("h_rho", CtCellCt::Rho, base, naxis, sign);
            let vel = Tensor::new([
                recon_cell("h_vp1", CtCellCt::Vel(PlaneComp::P1), base, naxis, sign),
                recon_cell("h_vp2", CtCellCt::Vel(PlaneComp::P2), base, naxis, sign),
                Gv::ZERO,
            ]);
            let mut slots: Vec<Gv> = vec![rho];
            slots.extend((0..3).map(|k| vel[k]));
            if E::HAS_ENERGY {
                slots.push(recon_cell("h_pre", CtCellCt::Pre, base, naxis, sign));
            }
            MhdPrimG::<Gv, 3, E>::new(PrimG::from_slots(&slots), Tensor::new(mag))
        };
        let nhat_x = Normalized::axis(0);
        let nhat_y = Normalized::axis(1);
        // per-face UCT-HLLD coefficients (a^L, d^L, d^R) from the reconstructed L/R states
        // (eq:UCT_HLLD_ad via the regime's fan) — the EMF fan is identical to the gas flux's at
        // the same reconstructed face state, which is the CT-consistency mignone & del zanna require.
        // the coefficients pass through unclamped.
        let hlld_face = |l: &[i32], r: &[i32], naxis: usize, nidx: usize, bn_face, nhat| {
            let pl = face_prim(l, naxis, nidx, 1.0, bn_face);
            let pr = face_prim(r, naxis, nidx, -1.0, bn_face);
            E::coeffs(eos_scalar, &pl, &pr, nhat)
        };
        // advective velocity at each y/x-face: PLM-reconstruct the transverse velocity to the face (Eq. 29),
        // then average the L/R — closes D2 (was a 2-cell PCM average). x-velocities reconstruct in g2 to the
        // W/E y-faces; y-velocities in g1 to the N/S x-faces. matches the fan's recon_cell exactly.
        // cell velocity gathers + 2-cell-average face velocities, then the upwind transverse vbar (eq:vt),
        // shared with UCT-HLL. note: the literal W/E-distinct + PLM-reconstructed velocity form (Eq:UCT_HLL2
        // + line 59) was implemented and made OT noisier — the single-vbar x-upwinding supplies smoothing
        // the bare master form lacks. reverted to the validated form; the velocity stays a deviation (D2/D7).
        let vp1 = |o: &[i32]| gv_field_at(cx, "h_vp1", CtCellCt::Vel(PlaneComp::P1), ndim, o);
        let vp2 = |o: &[i32]| gv_field_at(cx, "h_vp2", CtCellCt::Vel(PlaneComp::P2), ndim, o);
        let vx_e = (vp1(&ne) + vp1(&se)) * half;
        let vx_w = (vp1(&nw) + vp1(&sw)) * half;
        let vy_n = (vp2(&ne) + vp2(&nw)) * half;
        let vy_s = (vp2(&se) + vp2(&sw)) * half;
        let max4 = |key: &str, path: CtFaceCt| {
            gv_field_at(cx, key, path, ndim, &ne)
                .max(gv_field_at(cx, key, path, ndim, &nw))
                .max(gv_field_at(cx, key, path, ndim, &se))
                .max(gv_field_at(cx, key, path, ndim, &sw))
        };
        let neg_min4 = |key: &str, path: CtFaceCt| {
            (zero_g - gv_field_at(cx, key, path, ndim, &ne))
                .max(zero_g - gv_field_at(cx, key, path, ndim, &nw))
                .max(zero_g - gv_field_at(cx, key, path, ndim, &se))
                .max(zero_g - gv_field_at(cx, key, path, ndim, &sw))
        };
        let apx = zero_g.max(max4("h_wsr1", CtFaceCt::WaveR(Transverse::A)));
        let amx = zero_g.max(neg_min4("h_wsl1", CtFaceCt::WaveL(Transverse::A)));
        let apy = zero_g.max(max4("h_wsr2", CtFaceCt::WaveR(Transverse::B)));
        let amy = zero_g.max(neg_min4("h_wsl2", CtFaceCt::WaveL(Transverse::B)));
        // upwind transverse velocity (eq:vt): alpha^+ carries the West/South state.
        let vbar_x = weighted_average(apx, vx_w, amx, vx_e);
        let vbar_y = weighted_average(apy, vy_s, amy, vy_n);
        // staggered face B reconstructed to the edge (R+/-; theta=0 => identity = zeroth order). these are the
        // dissipated transverse fields in the master composition (Eq. 16).
        let by_e = recon_face_to_edge(
            cx,
            ndim,
            theta,
            "h_bface_b",
            CtFaceCt::BFace(Transverse::B),
            &ne,
            g1,
            -1.0,
        );
        let by_w = recon_face_to_edge(
            cx,
            ndim,
            theta,
            "h_bface_b",
            CtFaceCt::BFace(Transverse::B),
            &nw,
            g1,
            1.0,
        );
        let bx_n = recon_face_to_edge(
            cx,
            ndim,
            theta,
            "h_bface_a",
            CtFaceCt::BFace(Transverse::A),
            &ne,
            g2,
            -1.0,
        );
        let bx_s = recon_face_to_edge(
            cx,
            ndim,
            theta,
            "h_bface_a",
            CtFaceCt::BFace(Transverse::A),
            &se,
            g2,
            1.0,
        );
        // per-face coefficients at the 4 faces, combined to the edge: average on a (eq:dEW), max on d
        // (paper-sanctioned "maximizing the diffusion terms"). the fan's normal B is the staggered face
        // value (guideline 2, the un-reconstructed face field). x-faces (normal g1, prim comp 0).
        let bn_n = gv_field_at(cx, "h_bface_a", CtFaceCt::BFace(Transverse::A), ndim, &ne);
        let bn_s = gv_field_at(cx, "h_bface_a", CtFaceCt::BFace(Transverse::A), ndim, &se);
        let (aln, dln, drn) = hlld_face(&nw, &ne, g1, 0, bn_n, &nhat_x);
        let (als, dls, drs) = hlld_face(&sw, &se, g1, 0, bn_s, &nhat_x);
        let ax_l = (aln + als) * half;
        let ux = UctDir {
            al: ax_l,
            ar: one - ax_l,
            dl: dln.max(dls),
            dr: drn.max(drs),
        };
        // y-faces (normal g2, prim comp 1): West SW->NW, East SE->NE.
        let bn_w = gv_field_at(cx, "h_bface_b", CtFaceCt::BFace(Transverse::B), ndim, &nw);
        let bn_e = gv_field_at(cx, "h_bface_b", CtFaceCt::BFace(Transverse::B), ndim, &ne);
        let (alw, dlw, drw) = hlld_face(&sw, &nw, g2, 1, bn_w, &nhat_y);
        let (ale, dle, dre) = hlld_face(&se, &ne, g2, 1, bn_e, &nhat_y);
        let ay_l = (alw + ale) * half;
        let uy = UctDir {
            al: ay_l,
            ar: one - ay_l,
            dl: dlw.max(dle),
            dr: drw.max(dre),
        };
        // master composition (eq:emf2D), identical to UCT-HLL.
        let emf = uct_master_emf(&ux, &uy, vbar_x, vbar_y, by_e, by_w, bx_n, bx_s);
        vec![KernelWrite::new(
            CtWireName::Emf.render(),
            CtEdgeCt::Emf,
            emf.node(),
        )]
    })
}

/// the NMHD UCT-HLLD edge EMF — mignone & del zanna (2020), reproduced verbatim and floor-free.
/// the composition is the solver-agnostic master form (eq:emf2D, = `uct_master_emf`,
/// byte-identical structure to UCT-HLL); per the paper, the sole solver-specific part is the per-face
/// (a,d) coefficients — the five-wave HLLD fan (eq:UCT_HLLD_ad, eq:UCT_HLLD_nu, eq:By_chi). edge
/// combine: max on the diffusion `d` (paper-sanctioned, "maximizing the diffusion terms"), average
/// on the advective `a` (eq:dEW). upwind transverse velocity `vbar` (eq:vt), shared with UCT-HLL.
/// rho^{*s} runs unfloored: physical states give rho^{*s} > 0, and the degenerate guard (nu* = 0
/// when the rotational waves collapse, eps = 1e-9) is the sole safeguard. zeroth order = R+/-
/// reconstruction is identity (theta = 0). mignone & del zanna method 2.
pub fn nmhd_edge_emf_uct_hlld_gv(ndim: usize, g1: usize, g2: usize) -> KernelProgram {
    newtonian_edge_emf_uct_hlld_impl::<Adiabatic>(ndim, g1, g2)
}

/// the isothermal UCT-HLLD edge EMF (IMHD). twin of `nmhd_edge_emf_uct_hlld_gv` but the per-face fan
/// is `hlld_isothermal_coeffs` (M&DZ 2020 appendix A: the isothermal fan drops the contact mode, so
/// chi~^s uses the HLL central state and a/d/nu carry over) and the prim holds the sound speed in
/// place of pressure (`Isothermal{cs}`, the zero-sized iso energy slot). everything else —
/// staggered-B recon to the edge, the single-vbar advection, the master
/// composition — matches the NMHD kernel verbatim (one shared builder).
pub fn imhd_edge_emf_uct_hlld_gv(ndim: usize, g1: usize, g2: usize) -> KernelProgram {
    newtonian_edge_emf_uct_hlld_impl::<IsoModel>(ndim, g1, g2)
}

/// the four in-plane faces feeding one edge EMF: the grid-g1-normal pair (North = the home g2 row,
/// South = one cell down g2) and the grid-g2-normal pair (West = one cell down g1, East = the home
/// g1 column).
#[derive(Clone, Copy, PartialEq, Eq)]
enum EmfFace {
    XNorth,
    XSouth,
    YWest,
    YEast,
}

impl EmfFace {
    /// stash index for per-face chart state.
    fn idx(self) -> usize {
        match self {
            EmfFace::XNorth => 0,
            EmfFace::XSouth => 1,
            EmfFace::YWest => 2,
            EmfFace::YEast => 3,
        }
    }
    /// (face grid axis, transverse cell offset): every face sits at face offset 0 along its own
    /// axis; the two faces of a pair straddle the edge in the transverse cell (0 / -1).
    fn grid(self, g1: usize, g2: usize) -> (usize, i64) {
        match self {
            EmfFace::XNorth => (g1, 0),
            EmfFace::XSouth => (g1, -1),
            EmfFace::YWest => (g2, -1),
            EmfFace::YEast => (g2, 0),
        }
    }
    /// the world component normal to the face.
    fn normal(self, pc1: usize, pc2: usize) -> usize {
        match self {
            EmfFace::XNorth | EmfFace::XSouth => pc1,
            EmfFace::YWest | EmfFace::YEast => pc2,
        }
    }
}

/// chart plumbing for [`rmhd_edge_emf_uct_hlld_impl`] — everything the wave-sum composition does
/// not own: where each riemann's geometry lives and which solver runs its fan. the builder calls
/// the tracing methods in a fixed order (corner prelude, then each face's position/ADM data ahead
/// of that face's reconstructions and its fan after them, then the corner transport factors), so
/// every chart keeps its own op sequence in the traced graph.
trait WaveSumChart {
    fn ndim(&self) -> usize;
    /// `(g1, g2, pc1, pc2, out)`: the in-plane grid axes, the world components they carry, and
    /// the out-of-plane world component. flat charts are plane-local: `(g1, g2, 0, 1, 2)`.
    fn plane(&self) -> (usize, usize, usize, usize, usize);
    /// traces the corner world position (the densitization point). nothing on the flat chart.
    fn corner_prelude<'t>(&mut self, cx: TraceCx<'t>, half: Gv<'t>);
    /// traces the face-center position + ADM data and returns the moving-interface speed
    /// `beta^n/alpha`; None on the flat chart (zero shift — no speed shift enters the fan).
    fn face_vf<'t>(&mut self, cx: TraceCx<'t>, face: EmfFace, half: Gv<'t>) -> Option<Gv<'t>>;
    /// traces the per-face riemann fan from the reconstructed L/R states along the face's world
    /// normal.
    fn face_states<'t>(
        &mut self,
        cx: TraceCx<'t>,
        face: EmfFace,
        eos: &IdealGas<Gv<'t>>,
        l: &MhdPrim<Gv<'t>, 3>,
        r: &MhdPrim<Gv<'t>, 3>,
    ) -> HlldStates<Gv<'t>, 3>;
    /// traces the corner transport factors `(alpha, sqrt(gamma), beta_pc1, beta_pc2)`; None on
    /// the flat chart (plain 2-cell-average advection, no densitization).
    fn transport<'t>(&mut self, cx: TraceCx<'t>) -> Option<(Gv<'t>, Gv<'t>, Gv<'t>, Gv<'t>)>;
}

/// the wave-sum UCT-HLLD edge-EMF graph traced once, generic over the chart plumbing: the flat,
/// schwarzschild and kerr kernels are the same wave-sum composition (M&DZ Eq. 39 dissipation +
/// Eq. 34 edge average + centered advection) up to where the geometry enters — the per-face
/// riemann fan, the moving-interface speed, and the corner transport/densitization — so one
/// builder carries all of them through [`WaveSumChart`].
fn rmhd_edge_emf_uct_hlld_impl(chart: &mut impl WaveSumChart) -> KernelProgram {
    trace_kernel(|cx| {
        let ndim = chart.ndim();
        let (g1, g2, pc1, pc2, out) = chart.plane();
        gv_register_field(cx, "e_rho", CtCellCt::Rho);
        gv_register_field(cx, "e_vp1", CtCellCt::Vel(PlaneComp::P1));
        gv_register_field(cx, "e_vp2", CtCellCt::Vel(PlaneComp::P2));
        gv_register_field(cx, "e_vout", CtCellCt::Vel(PlaneComp::Out));
        gv_register_field(cx, "e_pre", CtCellCt::Pre);
        gv_register_field(cx, "e_bp1", CtCellCt::BCell(PlaneComp::P1));
        gv_register_field(cx, "e_bp2", CtCellCt::BCell(PlaneComp::P2));
        gv_register_field(cx, "e_bout", CtCellCt::BCell(PlaneComp::Out));
        gv_register_field(cx, "e_bface_a", CtFaceCt::BFace(Transverse::A));
        gv_register_field(cx, "e_bface_b", CtFaceCt::BFace(Transverse::B));
        let half = Gv::from_f64(0.5);
        let zero_g = Gv::ZERO;
        let gamma = cx.scalar("gamma");
        let eos = IdealGas { gamma };
        let avg2 = |a, b| (a + b) * half;
        let [ne, nw, se, sw] = edge_corner_offsets(ndim, g1, g2);
        chart.corner_prelude(cx, half);
        // the per-face riemann uses the same PLM-reconstructed L/R states the gas flux solves
        // (recon_cell_to_face); a 2-cell-averaged single edge riemann uses cell states that make the
        // EMF fan inconsistent with the flux at sharp reconstruction (the plm=2 checkerboard).
        let theta = cx.scalar("theta");
        // the reconstructed face prim in world component order: vel_p1/p2/out carry the physical
        // components (pc1, pc2, out), so each lands at its world index (the flat chart is plane-local,
        // pc = 0/1/2). the face-normal and the dissipated transverse B are both overridden with the
        // staggered div-free values (constant-B_n riemann; the transverse is the staggered face that
        // gets dissipated). L uses sign +1 (toward the +naxis face), R uses -1.
        let prim_face =
            |base: &[i32], naxis: usize, sign: f64, n_phys: usize, bn, t_phys: usize, bt| {
                let r = |key: &str, rt: CtCellCt| {
                    recon_cell_to_face(cx, ndim, theta, key, rt, base, naxis, sign)
                };
                let rho = r("e_rho", CtCellCt::Rho);
                let pre = r("e_pre", CtCellCt::Pre);
                let mut v = [Gv::ZERO; 3];
                v[pc1] = r("e_vp1", CtCellCt::Vel(PlaneComp::P1));
                v[pc2] = r("e_vp2", CtCellCt::Vel(PlaneComp::P2));
                v[out] = r("e_vout", CtCellCt::Vel(PlaneComp::Out));
                let mut b = [Gv::ZERO; 3];
                b[pc1] = r("e_bp1", CtCellCt::BCell(PlaneComp::P1));
                b[pc2] = r("e_bp2", CtCellCt::BCell(PlaneComp::P2));
                b[out] = r("e_bout", CtCellCt::BCell(PlaneComp::Out));
                b[n_phys] = bn;
                b[t_phys] = bt;
                MhdPrim::<Gv, 3>::new(
                    Prim::adiabatic(Density(rho), Tensor::new(v), Pressure(pre)),
                    Tensor::new(b),
                )
            };
        // staggered face B reconstructed to the edge — the dissipated transverse fields in the wave-sum.
        let bx_n = recon_face_to_edge(
            cx,
            ndim,
            theta,
            "e_bface_a",
            CtFaceCt::BFace(Transverse::A),
            &ne,
            g2,
            -1.0,
        );
        let bx_s = recon_face_to_edge(
            cx,
            ndim,
            theta,
            "e_bface_a",
            CtFaceCt::BFace(Transverse::A),
            &se,
            g2,
            1.0,
        );
        let by_w = recon_face_to_edge(
            cx,
            ndim,
            theta,
            "e_bface_b",
            CtFaceCt::BFace(Transverse::B),
            &nw,
            g1,
            1.0,
        );
        let by_e = recon_face_to_edge(
            cx,
            ndim,
            theta,
            "e_bface_b",
            CtFaceCt::BFace(Transverse::B),
            &ne,
            g1,
            -1.0,
        );
        // the single div-free normal B at each face (the un-reconstructed staggered face value).
        let bx_n_face = gv_field_at(cx, "e_bface_a", CtFaceCt::BFace(Transverse::A), ndim, &ne);
        let bx_s_face = gv_field_at(cx, "e_bface_a", CtFaceCt::BFace(Transverse::A), ndim, &se);
        let by_w_face = gv_field_at(cx, "e_bface_b", CtFaceCt::BFace(Transverse::B), ndim, &nw);
        let by_e_face = gv_field_at(cx, "e_bface_b", CtFaceCt::BFace(Transverse::B), ndim, &ne);
        // the wave-sum dissipative flux Phi (M&DZ Eq. 39) for a riemann whose transverse component is
        // `t`, with staggered endpoints `bt_l`,`bt_r` and the single-/double-star fields from `st`.
        // gated on `success` -> HLL dissipation (NaN-safe true select; the HLL branch uses only the
        // finite lam). `vf` is the moving-interface speed (beta^n/alpha): a shifted chart evaluates
        // the fan at x/t = vf, so every wave speed enters relative to it (lambda - vf) — matching the
        // shifted gas HLLD flux, which is what keeps the edge EMF flux-consistent. the flat chart
        // passes None: zero shift, and no speed shift enters the graph.
        fn wave_sum<'t>(
            st: &HlldStates<Gv<'t>, 3>,
            t: usize,
            bt_l: Gv<'t>,
            bt_r: Gv<'t>,
            vf: Option<Gv<'t>>,
            half: Gv<'t>,
            zero_g: Gv<'t>,
        ) -> Gv<'t> {
            let (l0, a0, a1, l1) = match vf {
                Some(vf) => {
                    let (l0, l1) = (st.lam[0] - vf, st.lam[1] - vf);
                    let (a0, a1) = (st.alf[0] - vf, st.alf[1] - vf);
                    (l0, a0, a1, l1)
                }
                None => (st.lam[0], st.alf[0], st.alf[1], st.lam[1]),
            };
            let phi_hlld = half
                * hlld_wave_sum_terms(
                    l0.abs(),
                    a0.abs(),
                    a1.abs(),
                    l1.abs(),
                    bt_l,
                    st.bstar[0][t],
                    st.bc[t],
                    st.bstar[1][t],
                    bt_r,
                );
            let ap = zero_g.max(l1);
            let am = zero_g.max(zero_g - l0);
            let phi_hll = uct_hll_coeffs(ap, am).dl * (bt_r - bt_l);
            Gv::select(st.success.cmp_gt(half), phi_hlld, phi_hll)
        }
        // the grid-g1-face riemann (world normal pc1) dissipates the transverse pc2 field. per-face:
        // North (NW->NE) and South (SW->SE), each from reconstructed states (matching the gas flux);
        // Phi_x = 1/2(Phi_N + Phi_S) (M&DZ Eq. 34 edge average). normal B = the staggered face value;
        // transverse B = by_w / by_e.
        let vf_xn = chart.face_vf(cx, EmfFace::XNorth, half);
        let xn_l = prim_face(&nw, g1, 1.0, pc1, bx_n_face, pc2, by_w);
        let xn_r = prim_face(&ne, g1, -1.0, pc1, bx_n_face, pc2, by_e);
        let st_xn = chart.face_states(cx, EmfFace::XNorth, &eos, &xn_l, &xn_r);
        let vf_xs = chart.face_vf(cx, EmfFace::XSouth, half);
        let xs_l = prim_face(&sw, g1, 1.0, pc1, bx_s_face, pc2, by_w);
        let xs_r = prim_face(&se, g1, -1.0, pc1, bx_s_face, pc2, by_e);
        let st_xs = chart.face_states(cx, EmfFace::XSouth, &eos, &xs_l, &xs_r);
        let phi_x = avg2(
            wave_sum(&st_xn, pc2, by_w, by_e, vf_xn, half, zero_g),
            wave_sum(&st_xs, pc2, by_w, by_e, vf_xs, half, zero_g),
        );
        // the grid-g2-face riemann (world normal pc2) dissipates the transverse pc1 field. per-face:
        // West (SW->NW) and East (SE->NE). normal B = the staggered face value; transverse B = bx_s / bx_n.
        let vf_yw = chart.face_vf(cx, EmfFace::YWest, half);
        let yw_l = prim_face(&sw, g2, 1.0, pc2, by_w_face, pc1, bx_s);
        let yw_r = prim_face(&nw, g2, -1.0, pc2, by_w_face, pc1, bx_n);
        let st_yw = chart.face_states(cx, EmfFace::YWest, &eos, &yw_l, &yw_r);
        let vf_ye = chart.face_vf(cx, EmfFace::YEast, half);
        let ye_l = prim_face(&se, g2, 1.0, pc2, by_e_face, pc1, bx_s);
        let ye_r = prim_face(&ne, g2, -1.0, pc2, by_e_face, pc1, bx_n);
        let st_ye = chart.face_states(cx, EmfFace::YEast, &eos, &ye_l, &ye_r);
        let phi_y = avg2(
            wave_sum(&st_yw, pc1, bx_s, bx_n, vf_yw, half, zero_g),
            wave_sum(&st_ye, pc1, bx_s, bx_n, vf_ye, half, zero_g),
        );
        // advective velocities at the corner (2-cell averages straddling the edge). a curved chart
        // upgrades them to the transport velocity vtilde = alpha v - beta on each in-plane axis, and
        // densitizes the coordinate EMF to Etilde = sqrt(gamma)(corner) * E.
        let tp = chart.transport(cx);
        let vp1 = |o: &[i32]| gv_field_at(cx, "e_vp1", CtCellCt::Vel(PlaneComp::P1), ndim, o);
        let vp2 = |o: &[i32]| gv_field_at(cx, "e_vp2", CtCellCt::Vel(PlaneComp::P2), ndim, o);
        let (vx_w, vx_e, vy_s, vy_n) = match tp {
            Some((alpha_c, _, beta_x_c, beta_y_c)) => (
                alpha_c * avg2(vp1(&nw), vp1(&sw)) - beta_x_c,
                alpha_c * avg2(vp1(&ne), vp1(&se)) - beta_x_c,
                alpha_c * avg2(vp2(&sw), vp2(&se)) - beta_y_c,
                alpha_c * avg2(vp2(&nw), vp2(&ne)) - beta_y_c,
            ),
            None => (
                avg2(vp1(&nw), vp1(&sw)),
                avg2(vp1(&ne), vp1(&se)),
                avg2(vp2(&sw), vp2(&se)),
                avg2(vp2(&nw), vp2(&ne)),
            ),
        };
        // E = -1/2(v_x^E B_y^E + v_x^W B_y^W) + 1/2(v_y^N B_x^N + v_y^S B_x^S) + Phi_x - Phi_y.
        let ez = zero_g - half * (vx_e * by_e + vx_w * by_w)
            + half * (vy_n * bx_n + vy_s * bx_s)
            + phi_x
            - phi_y;
        let emf = match tp {
            Some((_, sqrtg_c, _, _)) => sqrtg_c * ez,
            None => ez,
        };
        vec![KernelWrite::new(
            CtWireName::Emf.render(),
            CtEdgeCt::Emf,
            emf.node(),
        )]
    })
}

/// the flat-spacetime chart: per-face MUB09 fans on the flat metric, unshifted speeds, no
/// densitization.
struct FlatWaveSum {
    ndim: usize,
    g1: usize,
    g2: usize,
}

impl WaveSumChart for FlatWaveSum {
    fn ndim(&self) -> usize {
        self.ndim
    }
    fn plane(&self) -> (usize, usize, usize, usize, usize) {
        (self.g1, self.g2, 0, 1, 2)
    }
    fn corner_prelude<'t>(&mut self, _cx: TraceCx<'t>, _half: Gv<'t>) {}
    fn face_vf<'t>(&mut self, _cx: TraceCx<'t>, _face: EmfFace, _half: Gv<'t>) -> Option<Gv<'t>> {
        None
    }
    fn face_states<'t>(
        &mut self,
        _cx: TraceCx<'t>,
        face: EmfFace,
        eos: &IdealGas<Gv<'t>>,
        l: &MhdPrim<Gv<'t>, 3>,
        r: &MhdPrim<Gv<'t>, 3>,
    ) -> HlldStates<Gv<'t>, 3> {
        let n = face.normal(0, 1);
        hlld_rmhd_states(
            &Rmhd,
            eos,
            l,
            r,
            &Normalized::axis(n),
            &SpatialMetric::flat(),
        )
    }
    fn transport<'t>(&mut self, _cx: TraceCx<'t>) -> Option<(Gv<'t>, Gv<'t>, Gv<'t>, Gv<'t>)> {
        None
    }
}

/// the relativistic UCT-HLLD edge EMF (RMHD). built from the wave-sum dissipative flux (mignone &
/// del zanna 2020 Eq. 39 + MUB09 star states). the classical coefficient form (Eq. 44) bakes in a
/// classical velocity-chi valid only in the newtonian limit, and it breaks the
/// energy-telescoping property, which is why the wave-sum form serves here.
///
/// the EMF is the centered advection minus the per-direction dissipative flux Phi:
/// ```text
///   E_z = -1/2 (v_x^E B_y^E + v_x^W B_y^W) + 1/2 (v_y^N B_x^N + v_y^S B_x^S) + Phi_x - Phi_y
/// ```
/// where Phi is the exact HLLD induction-flux dissipation over the true star fields (M&DZ Eq. 39):
/// ```text
///   Phi = 1/2 [ |lambda^L|(B_t^{sL}-B_t^L) + |lambda^{sL}|(B_c-B_t^{sL})
///             + |lambda^{sR}|(B_t^{sR}-B_c) + |lambda^R|(B_t^R-B_t^{sR}) ]
/// ```
/// `B_t^{sL,sR}` single-star (`hlld_rmhd_states.bstar`), `B_c` contact (`.bc`); `lambda` fast (`lam`),
/// `lambda^{s}` alfven (`alf`). bounded by construction — field differences times |speed|, a pure
/// polynomial in the star fields with no floor or clamp. reduces exactly to `-F_hlld_rmhd[B_t]` in
/// 1D (verified to machine precision). the staggered transverse face fields are the riemann L/R (CT
/// consistency, M&DZ p.8) so Phi damps the staggered checkerboard; cell velocities/rho/pre are the
/// 2-cell edge average. gated on `success`: where the secant fails, Phi falls back to the HLL
/// dissipation, which stays finite because the lam are finite.
pub fn rmhd_edge_emf_uct_hlld_gv(ndim: usize, g1: usize, g2: usize) -> KernelProgram {
    rmhd_edge_emf_uct_hlld_impl(&mut FlatWaveSum { ndim, g1, g2 })
}

/// the curved-spacetime 2.5D poloidal-plane chart (schwarzschild + spinning kerr): per-face
/// orthonormal-frame MUB09 fans at each riemann's own face metric, moving-interface speeds
/// beta^n/alpha from the face ADM data, and the corner sqrt(gamma) densitization. the prim is
/// assembled in world order (v[pc] = ..), the fan solves along the world normal (dir = pc), and
/// the shift/transverse fields address the physical axes; offsets/reconstructions stay in grid
/// space via (g1, g2). contiguous axes [0,1] give (pc1,pc2,g1,g2) = (0,1,0,1); the gapped (R,z)
/// set [0,2] gives (2,0,1,0) and rides the same indexing. positions are (grid-0, grid-1)
/// coordinate pairs mapped to world points via [`gr_plane_pos`].
struct Gr2dWaveSum<'a> {
    spacetime: Spacetime,
    coords: Coords,
    spacing: &'a [Spacing],
    axes: &'a [usize],
    g1: usize,
    g2: usize,
    pc1: usize,
    pc2: usize,
    out: usize,
    // traced positions stashed as raw graph node ids; readers rebrand them with cx.gv.
    corner: Option<(NodeId, NodeId)>,
    face_pos: [Option<(NodeId, NodeId)>; 4],
}

impl WaveSumChart for Gr2dWaveSum<'_> {
    fn ndim(&self) -> usize {
        2
    }
    fn plane(&self) -> (usize, usize, usize, usize, usize) {
        (self.g1, self.g2, self.pc1, self.pc2, self.out)
    }
    // the corner (grid-0 face, grid-1 face) — the advective-EMF densitization point.
    fn corner_prelude<'t>(&mut self, cx: TraceCx<'t>, _half: Gv<'t>) {
        let r_f = gv_axis_face_at(cx, 0, self.spacing[0], 0);
        let th_f = gv_axis_face_at(cx, 1, self.spacing[1], 0);
        self.corner = Some((r_f.node(), th_f.node()));
    }
    // the world position of the face point: the face's grid axis sits on the face (offset 0), the
    // other grid axis on a cell center — the ADM data and the fan's metric are read at each
    // riemann's own face center, matching the gas HLLD flux. vf = beta^n/alpha is zero for the
    // zero-shift schwarzschild chart and for the theta-direction fan (beta^theta = 0).
    fn face_vf<'t>(&mut self, cx: TraceCx<'t>, face: EmfFace, half: Gv<'t>) -> Option<Gv<'t>> {
        let (fa, co) = face.grid(self.g1, self.g2);
        let ca = 1 - fa;
        let cell = |d: usize, o: i64| {
            (gv_axis_face_at(cx, d, self.spacing[d], o)
                + gv_axis_face_at(cx, d, self.spacing[d], o + 1))
                * half
        };
        let mut c = [Gv::ZERO; 2];
        c[fa] = gv_axis_face_at(cx, fa, self.spacing[fa], 0);
        c[ca] = cell(ca, co);
        let (alpha, _, beta) = gr_adm_at(
            cx,
            self.spacetime,
            self.coords,
            gr_plane_pos(self.coords, self.axes, c[0], c[1]),
        );
        self.face_pos[face.idx()] = Some((c[0].node(), c[1].node()));
        Some(beta[face.normal(self.pc1, self.pc2)] / alpha)
    }
    fn face_states<'t>(
        &mut self,
        cx: TraceCx<'t>,
        face: EmfFace,
        eos: &IdealGas<Gv<'t>>,
        l: &MhdPrim<Gv<'t>, 3>,
        r: &MhdPrim<Gv<'t>, 3>,
    ) -> HlldStates<Gv<'t>, 3> {
        let (c0, c1) = self.face_pos[face.idx()].expect("face_vf traces the face position first");
        let m = gr_spatial_metric_at(
            cx,
            self.spacetime,
            self.coords,
            gr_plane_pos(self.coords, self.axes, cx.gv(c0), cx.gv(c1)),
        );
        hlld_rmhd_states_gr_ortho(eos, l, r, face.normal(self.pc1, self.pc2), &m)
    }
    fn transport<'t>(&mut self, cx: TraceCx<'t>) -> Option<(Gv<'t>, Gv<'t>, Gv<'t>, Gv<'t>)> {
        let (r_f, th_f) = self.corner.expect("corner_prelude traces the corner first");
        let (alpha_c, sqrtg_c, beta_c) = gr_adm_at(
            cx,
            self.spacetime,
            self.coords,
            gr_plane_pos(self.coords, self.axes, cx.gv(r_f), cx.gv(th_f)),
        );
        Some((alpha_c, sqrtg_c, beta_c[self.pc1], beta_c[self.pc2]))
    }
}

/// the curved-spacetime UCT-HLLD edge EMF (the wave-sum dissipative form, M&DZ Eq. 39) for the
/// 2.5D (r, theta) poloidal plane — the sharp, alfven-resolving GR-UCT EMF. mirrors the flat
/// `rmhd_edge_emf_uct_hlld_gv` with three GR generalizations (gr-hlld): (1) the per-face
/// HLLD riemann uses the orthonormal-frame MUB09 solver `hlld_rmhd_states_gr_ortho(.., &face_metric)`
/// — the flat star fields + speeds map back to the coordinate frame (fields /sqrt(g_i), speeds
/// /sqrt(g_n)) so the wave-sum telescopes exactly to the coordinate HLLD B_t flux (proven,
/// riemann/hlld.rs); (2) the advective velocity is the transport velocity vtilde = alpha v - beta
/// (spinning kerr carries a radial shift; schwarzschild is zero-shift), and the wave-sum fan speeds
/// enter relative to the moving interface vf = beta^r/alpha, matching the shifted gas HLLD flux;
/// (3) the whole coordinate EMF is densitized by sqrt(gamma)(corner) -> Etilde_phi (the same corner-
/// densitization as the gr-uct-hll EMF; the corner-averaged Phi (Eq. 34) is a corner quantity).
/// schwarzschild + spinning kerr — the kerr-schild 2D MHD row is unbaked. the per-face metrics sit at
/// each riemann's face center, matching the gas HLLD flux. baked per spacing.
pub fn rmhd_edge_emf_uct_hlld_gr_gv(
    spacetime: Spacetime,
    coords: Coords,
    spacing: &[Spacing],
    axes: &[usize],
) -> KernelProgram {
    let (pc1, pc2, g1, g2) = gr_ct_plane(axes);
    let out = 3 - pc1 - pc2;
    rmhd_edge_emf_uct_hlld_impl(&mut Gr2dWaveSum {
        spacetime,
        coords,
        spacing,
        axes,
        g1,
        g2,
        pc1,
        pc2,
        out,
        corner: None,
        face_pos: [None; 4],
    })
}

/// the curved-spacetime full-3D chart along edge axis `dir` (identity chart: world component ==
/// grid axis, so pc1/pc2 = g1/g2 and the out-of-plane prim component is `dir`). positions are
/// world 3-vectors: the edge is cell-centered along `dir` and cornered on the transverse pair;
/// per-face fans, moving-interface speeds and the corner densitization follow the 2.5D chart.
struct Gr3dWaveSum<'a> {
    dir: usize,
    spacetime: Spacetime,
    coords: Coords,
    spacing: &'a [Spacing],
    g1: usize,
    g2: usize,
    // traced positions stashed as raw graph node ids; readers rebrand them with cx.gv.
    corner: Option<[NodeId; 3]>,
    face_pos: [Option<[NodeId; 3]>; 4],
}

impl Gr3dWaveSum<'_> {
    fn a_f<'t>(&self, cx: TraceCx<'t>, ax: usize, o: i64) -> Gv<'t> {
        gv_axis_face_at(cx, ax, self.spacing[ax], o)
    }
    fn a_c<'t>(&self, cx: TraceCx<'t>, ax: usize, o: i64, half: Gv<'t>) -> Gv<'t> {
        (self.a_f(cx, ax, o) + self.a_f(cx, ax, o + 1)) * half
    }
}

impl WaveSumChart for Gr3dWaveSum<'_> {
    fn ndim(&self) -> usize {
        3
    }
    fn plane(&self) -> (usize, usize, usize, usize, usize) {
        (self.g1, self.g2, self.g1, self.g2, self.dir)
    }
    // the edge midpoint: cell-centered along `dir`, faces on the transverse pair — the
    // advective-EMF densitization point.
    fn corner_prelude<'t>(&mut self, cx: TraceCx<'t>, half: Gv<'t>) {
        let mut xc = [Gv::ZERO; 3];
        xc[self.dir] = self.a_c(cx, self.dir, 0, half);
        xc[self.g1] = self.a_f(cx, self.g1, 0);
        xc[self.g2] = self.a_f(cx, self.g2, 0);
        self.corner = Some(xc.map(|v| v.node()));
    }
    // the 3d position of the face point: the face's grid axis on the face, the other transverse
    // axis on a cell center, the edge axis cell-centered.
    fn face_vf<'t>(&mut self, cx: TraceCx<'t>, face: EmfFace, half: Gv<'t>) -> Option<Gv<'t>> {
        let (fa, co) = face.grid(self.g1, self.g2);
        let ca = if fa == self.g1 { self.g2 } else { self.g1 };
        let mut c = [Gv::ZERO; 3];
        c[self.dir] = self.a_c(cx, self.dir, 0, half);
        c[fa] = self.a_f(cx, fa, 0);
        c[ca] = self.a_c(cx, ca, co, half);
        let pos = Tensor::new(c);
        let (alpha, _, beta) = gr_adm_at(cx, self.spacetime, self.coords, pos);
        self.face_pos[face.idx()] = Some(c.map(|v| v.node()));
        Some(beta[face.normal(self.g1, self.g2)] / alpha)
    }
    fn face_states<'t>(
        &mut self,
        cx: TraceCx<'t>,
        face: EmfFace,
        eos: &IdealGas<Gv<'t>>,
        l: &MhdPrim<Gv<'t>, 3>,
        r: &MhdPrim<Gv<'t>, 3>,
    ) -> HlldStates<Gv<'t>, 3> {
        let ids = self.face_pos[face.idx()].expect("face_vf traces the face position first");
        let pos = Tensor::new(ids.map(|id| cx.gv(id)));
        let m = gr_spatial_metric_at(cx, self.spacetime, self.coords, pos);
        hlld_rmhd_states_gr_ortho(eos, l, r, face.normal(self.g1, self.g2), &m)
    }
    fn transport<'t>(&mut self, cx: TraceCx<'t>) -> Option<(Gv<'t>, Gv<'t>, Gv<'t>, Gv<'t>)> {
        let ids = self.corner.expect("corner_prelude traces the corner first");
        let corner = Tensor::new(ids.map(|id| cx.gv(id)));
        let (alpha_c, sqrtg_c, beta_c) = gr_adm_at(cx, self.spacetime, self.coords, corner);
        Some((alpha_c, sqrtg_c, beta_c[self.g1], beta_c[self.g2]))
    }
}

/// the curved-spacetime UCT-HLLD edge EMF for the full 3D grid, along edge axis `dir` — the
/// wave-sum dissipative form (M&DZ Eq. 39) with the three GR generalizations of the 2D builder
/// (`rmhd_edge_emf_uct_hlld_gr_gv`): per-face orthonormal-frame MUB09 fans at each riemann's own
/// face metric, the transport velocity vtilde = alpha v - beta with the fan speeds relative to the
/// moving interface vf = beta^n/alpha, and the corner sqrt(gamma) densitization. identity chart
/// only (physical component == grid axis): the edge is cell-centered along `dir` and cornered on
/// the transverse pair (g1, g2) = (dir+1, dir+2) mod 3; the out-of-plane prim component is `dir`.
pub fn rmhd_edge_emf_uct_hlld_gr_3d_gv(
    dir: SweepAxis,
    spacetime: Spacetime,
    coords: Coords,
    spacing: &[Spacing],
) -> KernelProgram {
    assert!(
        coords == Coords::Cartesian,
        "the 3d GR UCT-HLLD EMF is baked for the cartesian charts"
    );
    let dir = dir.index();
    rmhd_edge_emf_uct_hlld_impl(&mut Gr3dWaveSum {
        dir,
        spacetime,
        coords,
        spacing,
        g1: (dir + 1) % 3,
        g2: (dir + 2) % 3,
        corner: None,
        face_pos: [None; 4],
    })
}

/// the RK2 edge-EMF save `e_n = e` (pointwise copy; the generic 2-buffer copy the runtime also
/// reuses for the bcell^n snapshot). write root == the read field node.
pub fn rmhd_save_efield_gv() -> KernelProgram {
    trace_kernel(|cx| {
        let e = ct_field(cx, CtScratchKey::edge(CtEdgeCt::Emf, CtWireName::E));
        vec![KernelWrite::new(
            CtWireName::EN.render(),
            CtEdgeCt::EmfSaved,
            e.node(),
        )]
    })
}

/// the RK2 edge-EMF time-average `e = 0.5*(e + e_n)`, in-place on e. mirror of
/// `rmhd::rmhd_average_efield`.
pub fn rmhd_average_efield_gv() -> KernelProgram {
    trace_kernel(|cx| {
        let e = ct_field(cx, CtScratchKey::edge(CtEdgeCt::Emf, CtWireName::E));
        let en = ct_field(cx, CtEdgeCt::EmfSaved);
        let e_new = Gv::from_f64(0.5) * (e + en);
        vec![KernelWrite::new(
            "e_new",
            CtScratchKey::edge(CtEdgeCt::Emf, CtWireName::E),
            e_new.node(),
        )]
    })
}

/// the FOFC edge-EMF splice for an edge whose two transverse grid axes are `g1`, `g2`: choose the
/// first-order edge EMF (`e_fo`, the live `efield` just recomputed by the Contact/HLL corner kernel)
/// on edges touching a flagged cell, else the saved high-order EMF (`e_ho`, `efield_ho`). the edge at
/// `coord` is incident to the four corner cells `coord`, `coord - e_g1`, `coord - e_g2`,
/// `coord - e_g1 - e_g2` — the exact gather of the edge-EMF kernel (`rmhd_edge_emf_gv`), so the flag
/// is read at the same offsets and the edge is first-order iff at least one of the four incident
/// cells is flagged. `e_fo` is read+write in place. after the splice the curl of this single-valued
/// edge EMF gives flagged cells first-order (diffused, recoverable) B while leaving unflagged faces
/// at the high-order value and preserving div(B) = 0.
pub fn fofc_emf_splice_gv(ndim: usize, g1: usize, g2: usize) -> KernelProgram {
    trace_kernel(|cx| {
        let zero = vec![0i32; ndim];
        let cm = |axes: &[usize]| -> Vec<i32> {
            let mut o = vec![0i32; ndim];
            for &ax in axes {
                o[ax] = -1;
            }
            o
        };
        let flag_gt0 =
            |o: &[i32]| gv_field_at(cx, "flag", CtCellCt::FofcFlag, ndim, o).cmp_gt(Gv::ZERO);
        let edge_fo = flag_gt0(&zero)
            | flag_gt0(&cm(&[g1]))
            | flag_gt0(&cm(&[g2]))
            | flag_gt0(&cm(&[g1, g2]));
        let e_fo = ct_field(cx, CtScratchKey::edge(CtEdgeCt::Emf, CtWireName::EFo));
        let e_ho = ct_field(cx, CtEdgeCt::EmfHighOrder);
        let chosen = Gv::select(edge_fo, e_fo, e_ho);
        vec![KernelWrite::new(
            CtWireName::EFo.render(),
            CtScratchKey::edge(CtEdgeCt::Emf, CtWireName::EFo),
            chosen.node(),
        )]
    })
}

/// the curved-spacetime CT edge EMF for the full 3D grid, along edge axis `dir` — the contact
/// assembly of [`rmhd_edge_emf_gv`] producing the densitized corner EMF the GR curl consumes:
///   cell terms:  sqrt(gamma)|cell x [(alpha v_p2 - beta_p2) b_p1 - (alpha v_p1 - beta_p1) b_p2]
///   face terms:  alpha sqrt(gamma)|face x (raw mag-row flux)
/// every gather point carries the metric factors at its own 3d position: the edge is
/// cell-centered along `dir` and cornered on the transverse axes (g1, g2) = (dir+1, dir+2) mod 3;
/// cells sit at arithmetic centers, the bflux_a points on the g1-faces, the bflux_b points on the
/// g2-faces. the density fluxes stay raw (the soft-sign blend uses only their signs, and the
/// alpha sqrt(gamma) measure is positive). identity chart only: physical component == grid axis,
/// so the shift components are addressed directly by (g1, g2).
pub fn rmhd_edge_emf_gr_3d_gv(
    dir: usize,
    spacetime: Spacetime,
    coords: Coords,
    spacing: &[Spacing],
) -> KernelProgram {
    trace_kernel(|cx| {
        let ndim = 3usize;
        let g1 = (dir + 1) % 3;
        let g2 = (dir + 2) % 3;
        gv_register_field(cx, "edge_vp1", CtCellCt::Vel(PlaneComp::P1));
        gv_register_field(cx, "edge_vp2", CtCellCt::Vel(PlaneComp::P2));
        gv_register_field(cx, "edge_bp1", CtCellCt::BCell(PlaneComp::P1));
        gv_register_field(cx, "edge_bp2", CtCellCt::BCell(PlaneComp::P2));
        gv_register_field(cx, "edge_bflux_a", CtFaceCt::BFlux(Transverse::A));
        gv_register_field(cx, "edge_bflux_b", CtFaceCt::BFlux(Transverse::B));
        gv_register_field(cx, "edge_fden_p1", CtFaceCt::FDen(Transverse::A));
        gv_register_field(cx, "edge_fden_p2", CtFaceCt::FDen(Transverse::B));
        let cm = |axes: &[usize]| -> Vec<i32> {
            let mut o = vec![0i32; ndim];
            for &ax in axes {
                o[ax] = -1;
            }
            o
        };
        let zero = vec![0i32; ndim];
        let half = Gv::from_f64(0.5);
        // per-axis coordinates: faces at integer offsets, arithmetic cell centers between them.
        let a_f = |ax: usize, o: i64| gv_axis_face_at(cx, ax, spacing[ax], o);
        let a_c = |ax: usize, o: i64| (a_f(ax, o) + a_f(ax, o + 1)) * half;
        // a full 3d position: cell-centered along `dir`; the transverse coords supplied per point.
        let pos = |c_g1, c_g2| {
            let mut x = [Gv::ZERO; 3];
            x[dir] = a_c(dir, 0);
            x[g1] = c_g1;
            x[g2] = c_g2;
            Tensor::new(x)
        };
        let adm = |c_g1, c_g2| {
            let (alpha, sqrtg, beta) = gr_adm_at(cx, spacetime, coords, pos(c_g1, c_g2));
            (alpha, sqrtg, beta[g1], beta[g2])
        };
        // densitized cell EMF at the cell whose low corner offset (on g1, g2) is `o`.
        let cell = |o: &[i32]| {
            let (alpha, sqrtg, beta_p1, beta_p2) =
                adm(a_c(g1, o[g1] as i64), a_c(g2, o[g2] as i64));
            let vp1 = gv_field_at(cx, "edge_vp1", CtCellCt::Vel(PlaneComp::P1), ndim, o);
            let vp2 = gv_field_at(cx, "edge_vp2", CtCellCt::Vel(PlaneComp::P2), ndim, o);
            let bp1 = gv_field_at(cx, "edge_bp1", CtCellCt::BCell(PlaneComp::P1), ndim, o);
            let bp2 = gv_field_at(cx, "edge_bp2", CtCellCt::BCell(PlaneComp::P2), ndim, o);
            sqrtg * ((alpha * vp2 - beta_p2) * bp1 - (alpha * vp1 - beta_p1) * bp2)
        };
        let ene = cell(&zero);
        let enw = cell(&cm(&[g1]));
        let ese = cell(&cm(&[g2]));
        let esw = cell(&cm(&[g1, g2]));
        // densitized face EMFs: alpha sqrt(gamma) at the face's own point times the raw flux.
        let asg = |c_g1, c_g2| {
            let (alpha, sqrtg, ..) = adm(c_g1, c_g2);
            alpha * sqrtg
        };
        let en = Gv::ZERO
            - asg(a_f(g1, 0), a_c(g2, 0))
                * gv_field_at(
                    cx,
                    "edge_bflux_a",
                    CtFaceCt::BFlux(Transverse::A),
                    ndim,
                    &zero,
                );
        let es = Gv::ZERO
            - asg(a_f(g1, 0), a_c(g2, -1))
                * gv_field_at(
                    cx,
                    "edge_bflux_a",
                    CtFaceCt::BFlux(Transverse::A),
                    ndim,
                    &cm(&[g2]),
                );
        let ee = asg(a_c(g1, 0), a_f(g2, 0))
            * gv_field_at(
                cx,
                "edge_bflux_b",
                CtFaceCt::BFlux(Transverse::B),
                ndim,
                &zero,
            );
        let ew = asg(a_c(g1, -1), a_f(g2, 0))
            * gv_field_at(
                cx,
                "edge_bflux_b",
                CtFaceCt::BFlux(Transverse::B),
                ndim,
                &cm(&[g1]),
            );
        let fnf = gv_field_at(
            cx,
            "edge_fden_p1",
            CtFaceCt::FDen(Transverse::A),
            ndim,
            &zero,
        );
        let fs = gv_field_at(
            cx,
            "edge_fden_p1",
            CtFaceCt::FDen(Transverse::A),
            ndim,
            &cm(&[g2]),
        );
        let fe = gv_field_at(
            cx,
            "edge_fden_p2",
            CtFaceCt::FDen(Transverse::B),
            ndim,
            &zero,
        );
        let fw = gv_field_at(
            cx,
            "edge_fden_p2",
            CtFaceCt::FDen(Transverse::B),
            ndim,
            &cm(&[g1]),
        );
        let emf = ct_contact_emf_gv([en, es, ee, ew], [ene, enw, ese, esw], [fnf, fs, fe, fw], None);
        vec![KernelWrite::new(
            CtWireName::Emf.render(),
            CtEdgeCt::Emf,
            emf.node(),
        )]
    })
}

/// the curved-spacetime 3D CT face-B update along face axis `dir` from the two incident
/// densitized edge EMFs: the coordinate curl of Etilde divided by the face's own
/// sqrt(gamma) — the densitized induction d(sqrt(gamma) B)/dt = -curl(Etilde) solved for
/// B at the face point, so div(sqrt(gamma) B) is preserved exactly (the coordinate curl
/// telescopes for any weight).
pub fn rmhd_ct_curl_3d_gr_dir_gv(
    dir: usize,
    spacetime: Spacetime,
    coords: Coords,
    spacing: &[Spacing],
) -> KernelProgram {
    trace_kernel(|cx| {
        let p1 = (dir + 1) % 3;
        let p2 = (dir + 2) % 3;
        let b = ct_field(cx, CtFaceCt::BFaceSweep);
        let dt = cx.scalar("dt");
        // positional scalar ABI: pin every axis's face coords up front (the runtime pushes the
        // full geom set in axis order, and the binding holds only while every slot is registered).
        for ax in 0..3 {
            let _ = gv_axis_face_at(cx, ax, spacing[ax], 0);
            let _ = gv_axis_face_at(cx, ax, spacing[ax], 1);
        }
        let half = Gv::from_f64(0.5);
        let a_f = |ax: usize, o: i64| gv_axis_face_at(cx, ax, spacing[ax], o);
        let a_c = |ax: usize| (a_f(ax, 0) + a_f(ax, 1)) * half;
        // sqrt(gamma) at this face's center: on the low dir-face, centered transversely.
        let face_pos = {
            let mut x = [Gv::ZERO; 3];
            x[dir] = a_f(dir, 0);
            x[p1] = a_c(p1);
            x[p2] = a_c(p2);
            Tensor::new(x)
        };
        let sqrtg = gr_adm_at(cx, spacetime, coords, face_pos).1;
        let off = |ax: usize| -> [i32; 3] {
            let mut o = [0, 0, 0];
            o[ax] = 1;
            o
        };
        let inv_dx = |ax: usize| Gv::ONE / (a_f(ax, 1) - a_f(ax, 0));
        let de = |key: &str, runtime: CtEdgeCt, ax: usize| {
            let e_h = gv_field_at(cx, key, runtime, 3, &[0, 0, 0]);
            let e_p = gv_field_at(cx, key, runtime, 3, &off(ax));
            (e_p - e_h) * inv_dx(ax)
        };
        let de1 = de(
            &CtWireName::EP1.render(),
            CtEdgeCt::EmfIncident(Transverse::A),
            p2,
        );
        let de2 = de(
            &CtWireName::EP2.render(),
            CtEdgeCt::EmfIncident(Transverse::B),
            p1,
        );
        let b_new = b + dt * (de1 - de2) / sqrtg;
        vec![KernelWrite::new(
            "b_new",
            CtFaceCt::BFaceSweep,
            b_new.node(),
        )]
    })
}
