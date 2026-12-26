// =============================================================================
// gv_immersed.rs
//
// the immersed-boundary body source terms traced at S = Gv:
//   - body_source_gv  (forward, bodies -> fluid): softened gravity + bondi-hoyle accretion,
//     cons -> cons in-place (`cons += dt * S`).
//   - body_feedback_gv (backward, fluid -> bodies): per-cell per-body force / torque / accreted
//     mass -> scratch fields a device reduction sums into each body's BodyDelta.
//
// generic over coordinate system: the physics is done in cartesian
// (coord-free) — `cell_scaffold` supplies the cell's cartesian position + gas velocity via the
// gv to_cartesian / vector_to_cartesian transforms; the forward source projects gravity + sink
// velocity onto the physical momentum frame (vector_from_cartesian), the feedback keeps the
// cartesian force/torque (matching symbi_ib's BodyDelta). the physics is a function of `cons`
// alone (c2p-free); the 0..n_bodies loop is branch-free (inactive body: mass=0 / sink_rate=0).
//
// this module sits outside the (already large) gv module and rides the public gv API alone —
// Gv arithmetic + the transcendentals (exp) + `cell_geometry_gv` + `trace`.
// =============================================================================

mod balanced;
pub(crate) use balanced::surface_handover_weight_gv;
pub use balanced::{stencil_potential_gv, body_source_wb_gv};

mod gas;
pub(crate) use gas::{body_evolved_gv, body_applied_gv};
pub use gas::{
    body_source_face_work_gv, body_source_gv, body_feedback_grav_gv, body_feedback_drain_gv,
    body_feedback_gv,
};
use gas::gas_state_iso;

mod isothermal;
pub use isothermal::{
    body_source_iso_gv, body_source_iso_closure_gv, body_evolved_probe_gv, body_feedback_iso_gv,
};
pub(crate) use isothermal::{body_evolved_iso_gv, body_applied_iso_gv};

use symbi_algebra::Embedded;

use symbi_algebra::algebra::Numeric;

use symbi_carrier::Scalar;

use symbi_ir::{FieldRef, KernelWrite, KernelWrites};

use super::coords::{Coords, Spacing};

use super::gv::{CellGeometryGv, cell_geometry_gv};

use symbi_ir::{Gv, KernelProgram, TraceCx, trace, trace_kernel};

#[inline]
fn sq<'t>(a: Gv<'t>) -> Gv<'t> {
    a * a
}

/// per-cell, per-body physics in cartesian (coord-free): softened gravity `g`, the well-posed
/// drain rate `drain_rate` (1/time; the fluid in the mask relaxes by `exp(-drain_rate*dt)`), and
/// `rvec = cell - body`. the drain replaces the KMK04 mass-only sink: a
/// uniform exponential scaling of every conserved component leaves the intensive primitive state
/// invariant (acoustically silent, positivity-preserving for any dt) and the accretion rate is
/// emergent (the reduced `U(1 - exp(-rate*dt))`).
struct BodyContributionGv<'t> {
    /// gravitational acceleration at the cell, in the global cartesian
    /// (lab/embedding) frame; crosses into the grid's physical frame through
    /// `vector_from_cartesian_gv`.
    g: Embedded<Gv<'t>, 3>,
    drain_rate: Gv<'t>,
    rvec: [Gv<'t>; 3],
}

/// the cartesian axes (0=x,1=y,2=z) a body's ndim-D position/velocity components map to — the
/// grid-plane convention, shared with the host through `symbi_geometry::body_cartesian_axes`.
pub(crate) fn body_cart_axes(coords: Coords, ndim: usize, axes: &[usize]) -> Vec<usize> {
    symbi_geometry::body_cartesian_axes(geometry_of(coords), ndim, axes)
}

// ---- gv coordinate transforms (the metric's to_cartesian / orthonormal frame) --------------
// only the immersed source uses these; co-located with their consumer.

/// the cell cartesian position from its coordinate-basis position (3D embedding), shared with the
/// host through `symbi_geometry::chart_to_cartesian`.
pub(crate) fn to_cartesian_gv<'t>(coords: Coords, coord: &[Gv<'t>; 3]) -> [Gv<'t>; 3] {
    symbi_geometry::chart_to_cartesian(geometry_of(coords), *coord)
}

/// the geometry tag of a kernel chart
fn geometry_of(coords: Coords) -> symbi_geometry::Geometry {
    match coords {
        Coords::Cartesian => symbi_geometry::Geometry::Cartesian,
        Coords::Cylindrical => symbi_geometry::Geometry::Cylindrical,
        Coords::Spherical => symbi_geometry::Geometry::Spherical,
    }
}

/// the orthonormal (unit) basis vector e_comp(coord) in cartesian, for coordinate index `comp`.
fn basis_vec_gv<'t>(coords: Coords, coord: &[Gv<'t>; 3], comp: usize) -> [Gv<'t>; 3] {
    let (z, o) = (Gv::ZERO, Gv::ONE);
    match (coords, comp) {
        (Coords::Cartesian, 0) => [o, z, z],
        (Coords::Cartesian, 1) => [z, o, z],
        (Coords::Cartesian, _) => [z, z, o],
        (Coords::Cylindrical, 0) => [coord[1].cos(), coord[1].sin(), z], // r_hat
        (Coords::Cylindrical, 1) => [-coord[1].sin(), coord[1].cos(), z], // phi_hat
        (Coords::Cylindrical, _) => [z, z, o],                           // z_hat
        (Coords::Spherical, 0) => {
            let (st, ct, cp, sp) = (
                coord[1].sin(),
                coord[1].cos(),
                coord[2].cos(),
                coord[2].sin(),
            );
            [st * cp, st * sp, ct] // r_hat
        }
        (Coords::Spherical, 1) => {
            let (st, ct, cp, sp) = (
                coord[1].sin(),
                coord[1].cos(),
                coord[2].cos(),
                coord[2].sin(),
            );
            [ct * cp, ct * sp, -st] // theta_hat
        }
        (Coords::Spherical, _) => [-coord[2].sin(), coord[2].cos(), z], // phi_hat
    }
}

/// project a cartesian vector `w` onto the orthonormal coordinate frame: the `ncomp` physical
/// components `w . e_comp`.
fn vector_from_cartesian_gv<'t>(
    coords: Coords,
    coord: &[Gv<'t>; 3],
    w: &Embedded<Gv<'t>, 3>,
    ncomp: usize,
) -> Vec<Gv<'t>> {
    (0..ncomp)
        .map(|comp| {
            let e = basis_vec_gv(coords, coord, comp);
            w[0] * e[0] + w[1] * e[1] + w[2] * e[2]
        })
        .collect()
}

/// expand grid-local physical (orthonormal-frame) components `v` back to a
/// cartesian vector `sum v[c] e_c`.
fn vector_to_cartesian_gv<'t>(
    coords: Coords,
    coord: &[Gv<'t>; 3],
    v: &[Gv<'t>],
) -> Embedded<Gv<'t>, 3> {
    let mut acc = [Gv::ZERO; 3];
    for (comp, &vc) in v.iter().enumerate() {
        let e = basis_vec_gv(coords, coord, comp);
        for ax in 0..3 {
            acc[ax] = acc[ax] + vc * e[ax];
        }
    }
    Embedded::from_array(acc)
}

// ---- gas state + per-cell scaffolding + per-body contribution -------------------------------

// a body's 3D cartesian `pos`/`vel`: place its ndim components at `cart_axes`, 0 elsewhere.
pub(crate) fn body_vec3<'t>(
    cx: TraceCx<'t>,
    b: usize,
    ndim: usize,
    cart_axes: &[usize],
    name: &str,
) -> [Gv<'t>; 3] {
    let mut v = [Gv::ZERO; 3];
    for g in 0..ndim {
        v[cart_axes[g]] = cx.scalar(&format!("body_{b}_{name}_{g}"));
    }
    v
}

// gas primitives from cons: (vel_physical[ncomp], cs, e_int).
fn gas_state<'t>(
    ncomp: usize,
    gamma: Gv<'t>,
    den: Gv<'t>,
    mom: &[Gv<'t>],
    nrg: Gv<'t>,
) -> (Vec<Gv<'t>>, Gv<'t>, Gv<'t>) {
    let inv_den = Gv::ONE / den;
    let vel: Vec<Gv> = (0..ncomp).map(|comp| mom[comp] * inv_den).collect();
    let ke = Gv::from_f64(0.5) * (0..ncomp).map(|comp| mom[comp] * vel[comp]).sum::<Gv>();
    let nrg_minus_ke = nrg - ke;
    let p = (gamma - Gv::ONE) * nrg_minus_ke;
    let cs = (gamma * p / den).sqrt();
    let e_int = nrg_minus_ke / den;
    (vel, cs, e_int)
}

/// the per-cell scaffolding both kernels open with: the cell's coordinate position `coord3` (3D,
/// gridded coords from the centroid via the axis-role map, ungridded at symmetry 0), the cell
/// cartesian position, the gas velocity in cartesian, min width, cs, e_int.
#[allow(clippy::too_many_arguments)]
fn cell_scaffold<'t>(
    cx: TraceCx<'t>,
    coords: Coords,
    ndim: usize,
    ncomp: usize,
    axes: &[usize],
    gamma: Gv<'t>,
    den: Gv<'t>,
    mom: &[Gv<'t>],
    nrg: Gv<'t>,
) -> (
    [Gv<'t>; 3],
    [Gv<'t>; 3],
    Embedded<Gv<'t>, 3>,
    Gv<'t>,
    Gv<'t>,
    Gv<'t>,
) {
    let geo = cell_geometry_gv(cx, coords, &vec![Spacing::Uniform; ndim], axes, ndim);
    // coord3 in natural coordinate order: gridded coords from the centroid, ungridded = 0.
    let mut coord3 = [Gv::ZERO; 3];
    for (g, &coord_idx) in axes.iter().enumerate() {
        if coord_idx < 3 {
            coord3[coord_idx] = geo.centroid[g];
        }
    }
    let cell_cart = to_cartesian_gv(coords, &coord3);
    let (vel_phys, cs, e_int) = gas_state(ncomp, gamma, den, mom, nrg);
    let vel_cart = vector_to_cartesian_gv(coords, &coord3, &vel_phys);

    let mut min_w = cx.scalar("dx_0");
    for ax in 1..ndim {
        min_w = min_w.min(cx.scalar(&format!("dx_{ax}")));
    }
    (coord3, cell_cart, vel_cart, min_w, cs, e_int)
}

#[allow(clippy::too_many_arguments)]
fn body_contribution<'t>(
    cx: TraceCx<'t>,
    b: usize,
    ndim: usize,
    cart_axes: &[usize],
    cell_cart: &[Gv<'t>; 3],
    vel_cart: &Embedded<Gv<'t>, 3>,
    den: Gv<'t>,
    cs: Gv<'t>,
    min_w: Gv<'t>,
    inv_dt: Gv<'t>,
) -> BodyContributionGv<'t> {
    let mass = cx.scalar(&format!("body_{b}_mass"));
    let soft = cx.scalar(&format!("body_{b}_soft"));
    let soft_kind = cx.scalar(&format!("body_{b}_softkind"));
    let bpos = body_vec3(cx, b, ndim, cart_axes, "pos");

    // r_vec = cell_cart - body_pos; r_mag = |r_vec| (for the drain mask).
    let rvec: [Gv; 3] = std::array::from_fn(|i| cell_cart[i] - bpos[i]);
    let r_mag = (sq(rvec[0]) + sq(rvec[1]) + sq(rvec[2])).sqrt();

    // the body's gravitational field, family selected by `softkind` — the carrier-generic form,
    // proven conservative (g = -grad phi) + bounded in the well-posedness suite (`ibm.rs`).
    let g = Embedded::from_array(crate::ibm::body_gravity(rvec, mass, soft, soft_kind));

    // the well-posed drain rate: chi * min(sink, cs/dx), the mollified mask chi =
    // 0.5(1 - tanh((r - r_mask)/w)) (w = one cell) times the sound-crossing-capped sink. `sink_rate`
    // (per body) is the user dial: 0 for a non-accreting body (drain_rate = 0, exact no-op), large ->
    // the full sound-crossing drain. carrier-generic form proven nonnegative -> f in (0,1] (`ibm.rs`).
    let r_mask = cx.scalar(&format!("body_{b}_racc"));
    let sink_rate = cx.scalar(&format!("body_{b}_sink"));
    // spatial gate at the mask's exact support (ibm::DRAIN_SUPPORT_WIDTHS): beyond it the
    // ungated rate is exactly zero (tanh saturation), so the lazy branch skips the
    // tanh + divisions on the far field — ~all cells for a sink of a few cell widths — for a
    // bit-identical result. the branch is spatially coherent, hence well predicted.
    let r_cut = r_mask + Gv::from_f64(crate::ibm::DRAIN_SUPPORT_WIDTHS) * min_w;
    let drain_rate = Gv::cond(
        r_mag.cmp_lt(r_cut),
        || crate::ibm::drain_rate(r_mag, r_mask, min_w, sink_rate, cs),
        || Gv::ZERO,
    );
    let _ = (inv_dt, vel_cart, den); // unused by the drain (kept for the shared signature)
    BodyContributionGv {
        g,
        drain_rate,
        rvec,
    }
}
