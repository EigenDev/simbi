// =============================================================================
// gas.rs
//
// build immersed gas updates from fluid and body states.
//
// usage:
//   cargo check -p symbi-discretize
// =============================================================================

use symbi_algebra::Numeric;
use symbi_carrier::Scalar;
use super::{
    CellGeometryGv, Coords, FieldRef, Gv, KernelProgram, KernelWrite, KernelWrites, Spacing,
    TraceCx, body_cart_axes, body_contribution, body_vec3, cell_geometry_gv, cell_scaffold,
    to_cartesian_gv, trace, trace_kernel, vector_from_cartesian_gv,
};

/// per-cell body-evolved adiabatic conserved state as a standalone forward kick: `(den, mom, nrg)`
/// -> the state after `dt *` the immersed-body source (gravity + accretion sink) over all
/// `n_bodies` slots, with the gravity half exact to second order in `dt` by construction.
///
/// the energy carries `0.5 rho |g|^2 dt^2` explicitly, which is what makes the isolated kick
/// preserve internal energy exactly: momentum gains `rho g dt`, so the kinetic energy it implies
/// gains `m.g dt + 0.5 rho |g|^2 dt^2`, and the energy is credited exactly that. this is the right
/// operator for a consumer that applies the whole kick to one state and takes the result as the
/// answer — the FOFC freeze parachute, which evolves the stage input and uses it as that cell's
/// entire update.
///
/// applied on top of a state some other operator has already advanced, this becomes sequential
/// composition: an exact flux update composed with an exact source update is first order in `dt`
/// however accurately either half is integrated, and the residue is one-signed in the internal
/// energy. a consumer that runs after the flux divergence wants [`body_applied_gv`].
///
/// a pure function of the cell state in registers, touching registers alone, so it composes into
/// any kernel that already holds the conserved state with no materialized buffer. declares
/// `dt` / `gamma` + the per-body scalars via `body_contribution`; unused body slots contribute zero.
pub(crate) fn body_evolved_gv<'t>(
    cx: TraceCx<'t>,
    den: Gv<'t>,
    mom: &[Gv<'t>],
    nrg: Gv<'t>,
    dt: Gv<'t>,
    gamma: Gv<'t>,
    n_bodies: usize,
    coords: Coords,
    ndim: usize,
    ncomp: usize,
    axes: &[usize],
) -> (Gv<'t>, Vec<Gv<'t>>, Gv<'t>, Gv<'t>) {
    let inv_dt = Gv::ONE / dt;
    let cart_axes = body_cart_axes(coords, ndim, axes);
    let (coord3, cell_cart, vel_cart, min_w, cs, _e_int) =
        cell_scaffold(cx, coords, ndim, ncomp, axes, gamma, den, mom, nrg);

    // gravity is an additive momentum + energy source; the drain is the total rate over all bodies,
    // applied as one uniform multiplicative factor (the exact-exponential
    // relaxation). the two operators split cleanly: gravity accelerates, then the mask drains.
    let mut d_mom: Vec<Gv> = vec![Gv::ZERO; ncomp];
    let mut total_rate = Gv::ZERO;
    for b in 0..n_bodies {
        let bc = body_contribution(
            cx, b, ndim, &cart_axes, &cell_cart, &vel_cart, den, cs, min_w, inv_dt,
        );
        let g_phys = vector_from_cartesian_gv(coords, &coord3, &bc.g, ncomp);
        for comp in 0..ncomp {
            d_mom[comp] = d_mom[comp] + den * g_phys[comp]; // gravity force
        }
        total_rate = total_rate + bc.drain_rate;
    }
    // average-momentum work across the finite kick preserves internal energy:
    // delta E = m.g dt + 0.5 rho |g|^2 dt^2.
    let mut gravity_work = Gv::ZERO;
    let mut force_sq = Gv::ZERO;
    for comp in 0..ncomp {
        gravity_work = gravity_work + mom[comp] * d_mom[comp] / den;
        force_sq = force_sq + d_mom[comp] * d_mom[comp];
    }

    // f = exp(-total_rate * dt) in (0, 1]: uniform scaling of den, mom, nrg (intensive state
    // invariant, positivity-preserving for any dt). f = 1 outside every mask -> exact no-op.
    // outside every mask total_rate is exactly zero and the ungated factor exactly
    // one — the lazy branch skips the exp without changing a bit.
    let f = Gv::cond(
        total_rate.cmp_gt(Gv::ZERO),
        || crate::ibm::drain_factor(total_rate, dt),
        || Gv::ONE,
    );
    let den_new = den * f;
    let mom_new: Vec<Gv> = (0..ncomp)
        .map(|comp| (mom[comp] + dt * d_mom[comp]) * f)
        .collect();
    let nrg_new = (nrg + dt * gravity_work + Gv::from_f64(0.5) * dt * dt * force_sq / den) * f;
    // `f` is returned so a dyed run can drain the conserved dye by the same factor. a sink removes
    // gas together with the dye dissolved in it, leaving the concentration of what remains
    // untouched: `D_chi = rho chi` scales exactly as `rho` does. recomputing the factor at the
    // call site would duplicate the per-cell mask and rate, so it is handed out instead.
    (den_new, mom_new, nrg_new, f)
}

/// the immersed-body operator for a consumer that runs after the flux divergence: the body
/// contribution is evaluated at `src` (the stage input) and applied to `dst` (the flux-advanced
/// conserved state).
///
/// splitting the evaluation point from the application point is what makes this composable. an
/// explicit scheme advances `cons = a0 u_n + ac (cons - dt div F + dt S)`, in which the flux and
/// the source are both evaluated at the stage input and summed into one convex update. applying a
/// complete source operator on top of an already-flux-advanced state is a different scheme —
/// sequential composition — and it is first order in `dt` no matter how accurately either half is
/// integrated. the residue lands in the internal energy `e = E - |m|^2/2rho` with a fixed sign,
/// so it accumulates, and it survives every Runge-Kutta order because each stage repeats the
/// same composition.
///
/// two consequences for the form below, both differences from [`body_evolved_gv`]:
///
/// - the gravity force, the gravity work and the drain rate all read `src`, so the source is the
///   one the stage's flux was evaluated against.
/// - the energy carries `m.g dt` alone. the `0.5 rho |g|^2 dt^2` second-order term belongs to a
///   standalone kick; here the stage weights reconstruct it, so adding it explicitly would
///   double-count it.
///
/// the accretion drain is unchanged: `f = exp(-rate dt)` still multiplies the whole conserved
/// vector, which is exact for the relaxation it solves and positivity-preserving for any `dt`
/// regardless of the state it acts on. gravity accelerates, then the mask drains.
#[allow(clippy::too_many_arguments)]
pub(crate) fn body_applied_gv<'t>(
    cx: TraceCx<'t>,
    dst_den: Gv<'t>,
    dst_mom: &[Gv<'t>],
    dst_nrg: Gv<'t>,
    src_den: Gv<'t>,
    src_mom: &[Gv<'t>],
    src_nrg: Gv<'t>,
    dt: Gv<'t>,
    gamma: Gv<'t>,
    n_bodies: usize,
    coords: Coords,
    ndim: usize,
    ncomp: usize,
    axes: &[usize],
    // the energy rate in place of the cell momentum's work `m . g`
    energy_rate: Option<Gv<'t>>,
) -> (Gv<'t>, Vec<Gv<'t>>, Gv<'t>, Gv<'t>) {
    let inv_dt = Gv::ONE / dt;
    let cart_axes = body_cart_axes(coords, ndim, axes);
    let (coord3, cell_cart, vel_cart, min_w, cs, _e_int) = cell_scaffold(
        cx, coords, ndim, ncomp, axes, gamma, src_den, src_mom, src_nrg,
    );

    let mut d_mom: Vec<Gv> = vec![Gv::ZERO; ncomp];
    let mut total_rate = Gv::ZERO;
    for b in 0..n_bodies {
        let bc = body_contribution(
            cx, b, ndim, &cart_axes, &cell_cart, &vel_cart, src_den, cs, min_w, inv_dt,
        );
        let g_phys = vector_from_cartesian_gv(coords, &coord3, &bc.g, ncomp);
        for comp in 0..ncomp {
            d_mom[comp] = d_mom[comp] + src_den * g_phys[comp];
        }
        total_rate = total_rate + bc.drain_rate;
    }

    // the work rate `rho (v . g)` at the state the force was evaluated at, so the momentum source
    // and the energy source describe the same acceleration acting on the same gas.
    let mut gravity_work = Gv::ZERO;
    for comp in 0..ncomp {
        gravity_work = gravity_work + src_mom[comp] * d_mom[comp] / src_den;
    }

    let f = Gv::cond(
        total_rate.cmp_gt(Gv::ZERO),
        || crate::ibm::drain_factor(total_rate, dt),
        || Gv::ONE,
    );
    let den_new = dst_den * f;
    let mom_new: Vec<Gv> = (0..ncomp)
        .map(|comp| (dst_mom[comp] + dt * d_mom[comp]) * f)
        .collect();
    let nrg_new = (dst_nrg + dt * energy_rate.unwrap_or(gravity_work)) * f;
    (den_new, mom_new, nrg_new, f)
}

/// the energy rate of slot 0's static potential from the stage's face mass fluxes,
/// `-(1/V) \sum_f s_f A_f F_rho,f (Phi_f - Phi_c)`, with `s_f = +1` on a cell's high faces and
/// `-1` on its low faces. with `d rho_c / dt = -(1/V) \sum_f s_f A_f F_rho,f` the sum gives
/// `d(E_c + rho_c Phi_c)/dt = -(1/V) \sum_f s_f A_f (F_E,f + Phi_f F_rho,f)`, a flux form whose
/// interior faces cancel because a face's center and potential are common to its two cells.
/// a constant added to `Phi` leaves the rate unchanged. Stone & Gardiner 2010 sections 3.2-3.3.
///
/// stencil: the cell's own two faces per axis in `mass_flux[d]`. fields: this stage's mass flux and
/// the geometry; the body contributes its potential. no synchronization beyond the flux pass
/// that precedes it, and no reduction.
fn static_potential_face_work_gv<'t>(
    cx: TraceCx<'t>,
    coords: Coords,
    ndim: usize,
    axes: &[usize],
) -> Gv<'t> {
    let spacing = vec![Spacing::Uniform; ndim];
    let geo = cell_geometry_gv(cx, coords, &spacing, axes, ndim);
    let (lo, hi, _) = crate::gv::geometry::gv_faces(cx, &spacing, ndim);
    let cart_axes = body_cart_axes(coords, ndim, axes);
    let (mass, soft, soft_kind) =
        (cx.scalar("body_0_mass"), cx.scalar("body_0_soft"), cx.scalar("body_0_softkind"));
    let bpos = body_vec3(cx, 0, ndim, &cart_axes, "pos");
    let mut centroid = [Gv::ZERO; 3];
    for (g, &coord_idx) in axes.iter().enumerate() {
        centroid[coord_idx] = geo.centroid[g];
    }
    let potential = |coord: &[Gv<'t>; 3]| {
        let cart = to_cartesian_gv(coords, coord);
        let rvec: [Gv; 3] = std::array::from_fn(|ii| cart[ii] - bpos[ii]);
        crate::ibm::body_potential(rvec, mass, soft, soft_kind)
    };
    let phi_c = potential(&centroid);
    let mut acc = Gv::ZERO;
    for d in 0..ndim {
        let key = format!("mass_flux_{d}");
        let path = format!("mass_flux[{d}]");
        let f_lo = cx.field_shifted(&key, &path, ndim as u8, d as u8, 0);
        let f_hi = cx.field_shifted(&key, &path, ndim as u8, d as u8, 1);
        let mut face = centroid;
        face[axes[d]] = lo[d];
        let phi_lo = potential(&face);
        face[axes[d]] = hi[d];
        let phi_hi = potential(&face);
        acc = acc + f_lo * geo.area_lo[d] * (phi_lo - phi_c) - f_hi * geo.area_hi[d] * (phi_hi - phi_c);
    }
    acc * geo.inv_volume
}

/// the body pass of a single static potential on an adiabatic axisymmetric plane: the momentum
/// source of [`body_source_gv`] with the energy rate of [`static_potential_face_work_gv`]. the body
/// scalars are slot 0's; the dispatch admits exactly one body.
pub fn body_source_face_work_gv(
    coords: Coords,
    ndim: usize,
    ncomp: usize,
    axes: &[usize],
) -> KernelProgram {
    trace_kernel(|cx| {
        let dt = cx.scalar("dt");
        let gamma = cx.scalar("gamma");
        let den = cx.field("den", FieldRef::cons_den());
        let mom: Vec<Gv> = (0..ncomp)
            .map(|comp| cx.field(&format!("mom_{comp}"), FieldRef::cons_mom(comp as u8)))
            .collect();
        let nrg = cx.field("nrg", FieldRef::cons_nrg());
        let us_den = cx.field("us_den", FieldRef::ustage_den());
        let us_mom: Vec<Gv> = (0..ncomp)
            .map(|comp| cx.field(&format!("us_mom_{comp}"), FieldRef::ustage_mom(comp as u8)))
            .collect();
        let us_nrg = cx.field("us_nrg", FieldRef::ustage_nrg());
        let rate = static_potential_face_work_gv(cx, coords, ndim, axes);
        let (den_new, mom_new, nrg_new, _drain) = body_applied_gv(
            cx, den, &mom, nrg, us_den, &us_mom, us_nrg, dt, gamma, 1, coords, ndim, ncomp, axes,
            Some(rate),
        );
        let mut writes = vec![KernelWrite::new("den_new", FieldRef::cons_den(), den_new.node())];
        for (comp, m) in mom_new.iter().enumerate() {
            writes.push(KernelWrite::new(
                format!("mom_{comp}_new"),
                FieldRef::cons_mom(comp as u8),
                m.node(),
            ));
        }
        writes.push(KernelWrite::new("nrg_new", FieldRef::cons_nrg(), nrg_new.node()));
        writes
    })
}

pub fn body_source_gv(
    n_bodies: usize,
    coords: Coords,
    ndim: usize,
    ncomp: usize,
    axes: &[usize],
    has_dye: bool,
) -> KernelProgram {
    trace_kernel(|cx| {
        let dt = cx.scalar("dt");
        let gamma = cx.scalar("gamma");
        let den = cx.field("den", FieldRef::cons_den());
        let mom: Vec<Gv> = (0..ncomp)
            .map(|comp| cx.field(&format!("mom_{comp}"), FieldRef::cons_mom(comp as u8)))
            .collect();
        let nrg = cx.field("nrg", FieldRef::cons_nrg());
        // this pass runs after the godunov stage has advanced `cons`, so the body contribution is
        // evaluated at the stage input — the state the stage's flux divergence was also evaluated at —
        // and applied to the advanced `cons`.
        let us_den = cx.field("us_den", FieldRef::ustage_den());
        let us_mom: Vec<Gv> = (0..ncomp)
            .map(|comp| cx.field(&format!("us_mom_{comp}"), FieldRef::ustage_mom(comp as u8)))
            .collect();
        let us_nrg = cx.field("us_nrg", FieldRef::ustage_nrg());
        let (den_new, mom_new, nrg_new, drain) = body_applied_gv(
            cx, den, &mom, nrg, us_den, &us_mom, us_nrg, dt, gamma, n_bodies, coords, ndim, ncomp,
            axes, None,
        );

        let mut writes = vec![KernelWrite::new(
            "den_new",
            FieldRef::cons_den(),
            den_new.node(),
        )];
        for (comp, m) in mom_new.iter().enumerate() {
            writes.push(KernelWrite::new(
                format!("mom_{comp}_new"),
                FieldRef::cons_mom(comp as u8),
                m.node(),
            ));
        }
        writes.push(KernelWrite::new(
            "nrg_new",
            FieldRef::cons_nrg(),
            nrg_new.node(),
        ));
        // the dye drains with the mass it is dissolved in, so the concentration the surviving gas
        // carries is unchanged. the drain alone touches the dye; gravity only accelerates the gas.
        if has_dye {
            let chi = cx.field("chi", FieldRef::cons_chi());
            writes.push(KernelWrite::new(
                "chi_new",
                FieldRef::cons_chi(),
                (chi * drain).node(),
            ));
        }
        writes
    })
}

/// backward feedback, gravity-reaction half (single body slot): per cell, the reaction
/// force the gas exerts on the body, `f_grav[ax] = -(den * g_cart[ax]) * dv`. genuinely
/// global support — every gas cell pulls on the body — so the runtime reduces it over
/// the full interior. reads `cons.den` alone, so the pass streams a single field.
/// slot-0 scalar names (`body_0_*`); the dispatch rebinds them per active body.
pub fn body_feedback_grav_gv(coords: Coords, ndim: usize, axes: &[usize]) -> KernelProgram {
    trace_kernel(|cx| {
        let cart_axes = body_cart_axes(coords, ndim, axes);
        let den = cx.field("den", FieldRef::cons_den());
        let geo: CellGeometryGv =
            cell_geometry_gv(cx, coords, &vec![Spacing::Uniform; ndim], axes, ndim);
        let mut coord3 = [Gv::ZERO; 3];
        for (g, &coord_idx) in axes.iter().enumerate() {
            if coord_idx < 3 {
                coord3[coord_idx] = geo.centroid[g];
            }
        }
        let cell_cart = to_cartesian_gv(coords, &coord3);
        let dv = Gv::ONE / geo.inv_volume;
        let mass = cx.scalar("body_0_mass");
        let soft = cx.scalar("body_0_soft");
        let soft_kind = cx.scalar("body_0_softkind");
        let bpos = body_vec3(cx, 0, ndim, &cart_axes, "pos");
        let rvec: [Gv; 3] = std::array::from_fn(|i| cell_cart[i] - bpos[i]);
        let g = crate::ibm::body_gravity(rvec, mass, soft, soft_kind);
        let mut writes = KernelWrites::new();
        for ax in 0..ndim {
            let fc = -(den * g[cart_axes[ax]]) * dv;
            writes.push(KernelWrite::new(
                format!("b0_f{ax}"),
                format!("fb_0_force_{ax}"),
                fc.node(),
            ));
        }
        writes
    })
}

/// backward feedback, drain half (single body slot): the sink-weighted quantities —
/// drag force (absorbed momentum / dt), torque, absorbed mass and energy. every output
/// is proportional to `frac = 1 - exp(-rate*dt)`, which is exactly zero outside the
/// mask support (tanh saturation, `ibm::DRAIN_SUPPORT_WIDTHS`), so the runtime
/// dispatches and reduces this kernel over the body's support bounding box only: an
/// omitted cell contributes an exact zero to every sum. slot-0 scalar names; the
/// dispatch rebinds them per active body.
pub fn body_feedback_drain_gv(
    coords: Coords,
    ndim: usize,
    ncomp: usize,
    axes: &[usize],
) -> KernelProgram {
    let (kernel, writes) = trace(|cx| {
        let dt = cx.scalar("dt");
        let gamma = cx.scalar("gamma");
        let inv_dt = Gv::ONE / dt;
        let cart_axes = body_cart_axes(coords, ndim, axes);
        let den = cx.field("den", FieldRef::cons_den());
        let mom: Vec<Gv> = (0..ncomp)
            .map(|comp| cx.field(&format!("mom_{comp}"), FieldRef::cons_mom(comp as u8)))
            .collect();
        let nrg = cx.field("nrg", FieldRef::cons_nrg());
        let (_coord3, cell_cart, vel_cart, min_w, cs, _e_int) =
            cell_scaffold(cx, coords, ndim, ncomp, axes, gamma, den, &mom, nrg);
        let geo: CellGeometryGv =
            cell_geometry_gv(cx, coords, &vec![Spacing::Uniform; ndim], axes, ndim);
        let dv = Gv::ONE / geo.inv_volume;
        let mom_cart: [Gv; 3] = std::array::from_fn(|i| den * vel_cart[i]);

        let bc = body_contribution(
            cx, 0, ndim, &cart_axes, &cell_cart, &vel_cart, den, cs, min_w, inv_dt,
        );
        // the saturation lemma at the drain seam: the cond-gated rate is exactly
        // zero outside |x - body_pos| > racc + DRAIN_SUPPORT_WIDTHS*min(dx) (the
        // gate radius is the tanh saturation radius), so every feedback write —
        // all multiples of the rate — derives this ball. cartesian only: the ball
        // lives in cartesian space, the one chart whose index box contains it.
        if matches!(coords, Coords::Cartesian) {
            use symbi_ir::ParamExpr;
            cx.tag_support_ball(
                &bc.drain_rate,
                (0..ndim)
                    .map(|ax| ParamExpr::param(&format!("body_0_pos_{}", cart_axes[ax])))
                    .collect(),
                ParamExpr::param("body_0_racc")
                    + ParamExpr::constant(crate::ibm::DRAIN_SUPPORT_WIDTHS)
                        * ParamExpr::min_of(
                            (0..ndim)
                                .map(|ax| ParamExpr::param(&format!("dx_{ax}")))
                                .collect(),
                        ),
            );
        }
        let frac = Gv::cond(
            bc.drain_rate.cmp_gt(Gv::ZERO),
            || Gv::ONE - (Gv::ZERO - bc.drain_rate * dt).exp(),
            || Gv::ZERO,
        );
        let mut fa = [Gv::ZERO; 3];
        for i in 0..3 {
            fa[i] = mom_cart[i] * frac * dv * inv_dt;
        }
        let mut writes = KernelWrites::new();
        for ax in 0..ndim {
            writes.push(KernelWrite::new(
                format!("b0_f{ax}"),
                format!("fb_0_force_{ax}"),
                fa[cart_axes[ax]].node(),
            ));
        }
        let cross = |a: usize, bb: usize| bc.rvec[a] * fa[bb] - bc.rvec[bb] * fa[a];
        for (t, tc) in [cross(1, 2), cross(2, 0), cross(0, 1)]
            .into_iter()
            .enumerate()
        {
            writes.push(KernelWrite::new(
                format!("b0_t{t}"),
                format!("fb_0_torque_{t}"),
                tc.node(),
            ));
        }
        writes.push(KernelWrite::new(
            "b0_m",
            "fb_0_mass",
            (den * frac * dv).node(),
        ));
        writes.push(KernelWrite::new(
            "b0_e",
            "fb_0_energy",
            (nrg * frac * dv).node(),
        ));
        writes
    });
    let kernel = kernel.with_derived_support(&writes);
    KernelProgram::new(kernel, writes)
}

/// backward feedback: per cell, per body, the cartesian force / 3D torque / absorbed mass / absorbed
/// energy each body receives -> the MAX_SOURCE_BODIES*(ndim+5) reduction-scratch writes (`fb_{b}_force_{ax}`
/// / `fb_{b}_torque_{t}` / `fb_{b}_mass` / `fb_{b}_energy`, the order the runtime sums). generic over
/// coord system.
pub fn body_feedback_gv(
    n_bodies: usize,
    coords: Coords,
    ndim: usize,
    ncomp: usize,
    axes: &[usize],
) -> KernelProgram {
    trace_kernel(|cx| {
        let dt = cx.scalar("dt");
        let gamma = cx.scalar("gamma");
        let inv_dt = Gv::ONE / dt;
        let cart_axes = body_cart_axes(coords, ndim, axes);
        let den = cx.field("den", FieldRef::cons_den());
        let mom: Vec<Gv> = (0..ncomp)
            .map(|comp| cx.field(&format!("mom_{comp}"), FieldRef::cons_mom(comp as u8)))
            .collect();
        let nrg = cx.field("nrg", FieldRef::cons_nrg());
        let (_coord3, cell_cart, vel_cart, min_w, cs, _e_int) =
            cell_scaffold(cx, coords, ndim, ncomp, axes, gamma, den, &mom, nrg);

        // cell volume dv = 1 / inv_volume (cell_geometry recomputed here — CSE collapses it).
        let geo: CellGeometryGv =
            cell_geometry_gv(cx, coords, &vec![Spacing::Uniform; ndim], axes, ndim);
        let dv = Gv::ONE / geo.inv_volume;
        let dv_dt = dv * dt;

        let _ = dv_dt;
        // the gas momentum in cartesian (den * v_cart): what the uniform drain removes proportionally.
        let mom_cart: [Gv; 3] = std::array::from_fn(|i| den * vel_cart[i]);

        let mut writes = KernelWrites::new();
        for b in 0..n_bodies {
            let bc = body_contribution(
                cx, b, ndim, &cart_axes, &cell_cart, &vel_cart, den, cs, min_w, inv_dt,
            );
            // the fraction of this cell drained by body b this step: frac = 1 - exp(-rate*dt). exact for
            // non-overlapping masks (each cell in at most one mask -> matches the forward's total-rate
            // factor); overlapping masks slightly over-attribute in this diagnostic reduction.
            let frac = Gv::cond(
                bc.drain_rate.cmp_gt(Gv::ZERO),
                || Gv::ONE - (Gv::ZERO - bc.drain_rate * dt).exp(),
                || Gv::ZERO,
            );
            // body force (cartesian, 3D) = gravity reaction (-den*g*dv) + accretion drag
            // (+ absorbed momentum / dt). the drag `fa` alone carries the torque (gravity is central).
            let mut force_cart = [Gv::ZERO; 3];
            let mut fa = [Gv::ZERO; 3];
            for i in 0..3 {
                fa[i] = mom_cart[i] * frac * dv * inv_dt; // absorbed momentum / dt = drag force
                force_cart[i] = -(den * bc.g[i]) * dv + fa[i];
            }
            // the body's ndim force components live at its cartesian axes.
            for ax in 0..ndim {
                let fc = force_cart[cart_axes[ax]];
                writes.push(KernelWrite::new(
                    format!("b{b}_f{ax}"),
                    format!("fb_{b}_force_{ax}"),
                    fc.node(),
                ));
            }
            // torque = r x F_drag (full 3D cross; 2D yields (0,0,tz) automatically).
            let cross = |a: usize, bb: usize| bc.rvec[a] * fa[bb] - bc.rvec[bb] * fa[a];
            for (t, tc) in [cross(1, 2), cross(2, 0), cross(0, 1)]
                .into_iter()
                .enumerate()
            {
                writes.push(KernelWrite::new(
                    format!("b{b}_t{t}"),
                    format!("fb_{b}_torque_{t}"),
                    tc.node(),
                ));
            }
            // absorbed mass = den * frac * dv (the emergent accretion, a functional of the flow).
            writes.push(KernelWrite::new(
                format!("b{b}_m"),
                format!("fb_{b}_mass"),
                (den * frac * dv).node(),
            ));
            // absorbed total (internal + kinetic) energy = nrg * frac * dv -- the accretion power,
            // closing the gas+body energy ledger. adiabatic only (the iso state carries den + mom).
            writes.push(KernelWrite::new(
                format!("b{b}_e"),
                format!("fb_{b}_energy"),
                (nrg * frac * dv).node(),
            ));
        }
        writes
    })
}

// =============================================================================
// isothermal variants (no energy equation)
//
// the immersed-body physics is EOS-independent — softened gravity + bondi-hoyle
// accretion are functions of (den, mom, cs) only, through the shared `body_contribution`.
// the single difference from the adiabatic kernels is the closure for `cs` and
// the reach of the update:
//   - adiabatic: cs / e_int are recovered from `cons.nrg` (`gas_state`), and the
//     source updates `cons.nrg` (gravity work + accreted internal+kinetic energy).
//   - isothermal: the state carries den + mom, and cs comes from `prim.pre` (= cs^2(x)*rho,
//     the substrate's iso pressure encoding, exactly what the iso flux reads), so
//     a locally-isothermal cs^2(x) flows through identically and the update stays in den + mom.
// future media (porous / deformable) extend `body_contribution`, so both the
// adiabatic and isothermal kernels inherit them with no further duplication.
// =============================================================================

// iso gas state from cons + the substrate pressure: (vel_physical[ncomp], cs).
// `pre = cs^2(x)*rho` so `cs = sqrt(pre/rho)`. the isothermal closure returns velocity and cs.
pub(super) fn gas_state_iso<'t>(
    ncomp: usize,
    den: Gv<'t>,
    mom: &[Gv<'t>],
    pre: Gv<'t>,
) -> (Vec<Gv<'t>>, Gv<'t>) {
    let inv_den = Gv::ONE / den;
    let vel: Vec<Gv> = (0..ncomp).map(|comp| mom[comp] * inv_den).collect();
    let cs = (pre * inv_den).sqrt();
    (vel, cs)
}
