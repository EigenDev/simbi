// =============================================================================
// ct_emf.rs
//
// trace constrained transport kernels from typed field bindings.
// the shared chart data and wave weights supply the edge builders.
// the curl uses those edge fields to advance staggered magnetic flux.
//
// usage:
//   use crate::gv::rmhd_edge_emf_gv;
// =============================================================================

mod cell_field;
mod contact;
mod contact_gr;
mod curl;
mod reconstruction;
mod resistive;
mod uct_gr;
mod uct_hll;
mod uct_hllc;
mod uct_hlld;
mod uct_rmhd;

pub use cell_field::{
    imhd_bcell_from_bface_gv, rmhd_bcell_from_bface_gr_gv, rmhd_bcell_from_bface_gv,
    rmhd_poynting_transfer_gv,
};
pub use contact::{imhd_edge_emf_gv, nmhd_edge_emf_gv, rmhd_edge_emf_gv};
pub use contact_gr::{rmhd_edge_emf_gr_3d_gv, rmhd_edge_emf_gr_gv};
pub use curl::{
    rmhd_ct_curl_2d_dir_gv, rmhd_ct_curl_2d_sph_gr_gv, rmhd_ct_curl_2d_sph_gv,
    rmhd_ct_curl_3d_dir_gv, rmhd_ct_curl_3d_gr_dir_gv, rmhd_ct_curl_cyl_rphi_gv,
    rmhd_ct_curl_cyl_rz_gv,
};
pub use reconstruction::uct_master_emf_proof_kernel;
pub use resistive::{
    rmhd_resistive_emf_2d_gv, rmhd_resistive_emf_3d_dir_gv, rmhd_resistive_emf_cyl_rz_gv,
    rmhd_resistive_emf_ortho_gv,
};
use symbi_algebra::algebra::Numeric;
use symbi_carrier::Scalar;
pub use uct_gr::{rmhd_edge_emf_uct_hlld_gr_3d_gv, rmhd_edge_emf_uct_hlld_gr_gv};
pub use uct_hll::{rmhd_edge_emf_uct_gr_3d_gv, rmhd_edge_emf_uct_gr_gv, rmhd_edge_emf_uct_gv};
pub use uct_hllc::nmhd_edge_emf_uct_hllc_gv;
pub use uct_hlld::{imhd_edge_emf_uct_hlld_gv, nmhd_edge_emf_uct_hlld_gv};
pub use uct_rmhd::rmhd_edge_emf_uct_hlld_gv;

use super::{
    Coords, FieldRef, Gamma, GammaInv, Gv, HlldStates, IdealGas, Isothermal, MhdPrim, Spacetime,
    SpatialMetric, Tensor, TraceCx, ct_field, guard_denominator, gv_field_at, gv_ungridded_slot,
    hlld_isothermal_coeffs, hlld_newtonian_coeffs, with_ks_metric,
};
use reconstruction::{edge_corner_offsets, recon_cell_to_face};
use symbi_algebra::{Normalized, Physical};
use symbi_hydro::energy::{Adiabatic, EnergyModel, IsoModel};
use symbi_hydro::mhd_state::MhdPrimG;
use symbi_ir::{
    CtCellCt, CtEdgeCt, CtScratchKey, CtWireName, KernelProgram, KernelWrite, PlaneComp,
    trace_kernel,
};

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

/// reconstruct each quadrant's velocity at the corner and pair it with
/// its own staggered fields before averaging. a plane-parallel stencil then
/// retains the correlation between transverse field and normal velocity.
fn corner_advection<'t>(
    cx: TraceCx<'t>,
    ndim: usize,
    g1: usize,
    g2: usize,
    theta: Gv<'t>,
    keys: [&str; 2],
    bx: [Gv<'t>; 2],
    by: [Gv<'t>; 2],
    wx: [Gv<'t>; 2],
    wy: [Gv<'t>; 2],
) -> Gv<'t> {
    let [ne, nw, se, sw] = edge_corner_offsets(ndim, g1, g2);
    let quadrant = |base: &[i32], ii: usize, jj: usize| {
        let velocity = |key: &str, component| {
            let role = CtCellCt::Vel(component);
            let center = gv_field_at(cx, key, role, ndim, base);
            let face = |axis, side| {
                let sign = if side == 0 { 1.0 } else { -1.0 };
                recon_cell_to_face(cx, ndim, theta, key, role, base, axis, sign)
            };
            center + ((face(g1, ii) - center) + (face(g2, jj) - center))
        };
        let vx = velocity(keys[0], PlaneComp::P1);
        let vy = velocity(keys[1], PlaneComp::P2);
        (wx[ii] * wy[jj]) * (vy * bx[jj] - vx * by[ii])
    };
    (quadrant(&sw, 0, 0) + quadrant(&se, 1, 0)) + (quadrant(&nw, 0, 1) + quadrant(&ne, 1, 1))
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

/// curved charts trace metric data at the corner and each face center.
/// the interface speed and transport factors use those same locations.
trait WaveSumChart {
    fn components(&self) -> (usize, usize, usize);
    fn corner_prelude<'t>(&mut self, cx: TraceCx<'t>, half: Gv<'t>);
    /// traces the face-center ADM data and the moving-interface speed beta^n/alpha.
    fn face_vf<'t>(&mut self, cx: TraceCx<'t>, face: EmfFace, half: Gv<'t>) -> Gv<'t>;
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
    /// traces the corner transport factors (alpha, sqrt(gamma), beta_pc1, beta_pc2).
    fn transport<'t>(&mut self, cx: TraceCx<'t>) -> (Gv<'t>, Gv<'t>, Gv<'t>, Gv<'t>);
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
