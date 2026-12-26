// =============================================================================
// isothermal.rs
//
// trace isothermal body feedback.
//
// usage:
//   cargo check -p symbi-discretize
// =============================================================================

use symbi_algebra::Numeric;
use symbi_carrier::Scalar;
use super::{
    CellGeometryGv, Coords, Embedded, FieldRef, Gv, KernelProgram, KernelWrite, KernelWrites,
    Spacing, TraceCx, body_cart_axes, body_contribution, body_evolved_gv, cell_geometry_gv,
    gas_state_iso, to_cartesian_gv, trace_kernel, vector_from_cartesian_gv,
    vector_to_cartesian_gv,
};

/// the iso counterpart of `cell_scaffold`: identical geometry + velocity scaffold,
/// but cs comes from `prim.pre` and there is no e_int.
#[allow(clippy::too_many_arguments)]
fn cell_scaffold_iso<'t>(
    cx: TraceCx<'t>,
    coords: Coords,
    ndim: usize,
    ncomp: usize,
    axes: &[usize],
    den: Gv<'t>,
    mom: &[Gv<'t>],
    pre: Gv<'t>,
) -> (
    [Gv<'t>; 3],
    [Gv<'t>; 3],
    Embedded<Gv<'t>, 3>,
    Gv<'t>,
    Gv<'t>,
) {
    let geo = cell_geometry_gv(cx, coords, &vec![Spacing::Uniform; ndim], axes, ndim);
    let mut coord3 = [Gv::ZERO; 3];
    for (g, &coord_idx) in axes.iter().enumerate() {
        if coord_idx < 3 {
            coord3[coord_idx] = geo.centroid[g];
        }
    }
    let cell_cart = to_cartesian_gv(coords, &coord3);
    let (vel_phys, cs) = gas_state_iso(ncomp, den, mom, pre);
    let vel_cart = vector_to_cartesian_gv(coords, &coord3, &vel_phys);
    let mut min_w = cx.scalar("dx_0");
    for ax in 1..ndim {
        min_w = min_w.min(cx.scalar(&format!("dx_{ax}")));
    }
    (coord3, cell_cart, vel_cart, min_w, cs)
}

/// forward iso source: `cons += dt * (S_grav + S_accretion)` over den and mom.
/// reads cons (den/mom) + prim.pre; writes den/mom. gravity + accretion via
/// the shared `body_contribution`.
pub fn body_source_iso_gv(
    n_bodies: usize,
    coords: Coords,
    ndim: usize,
    ncomp: usize,
    axes: &[usize],
) -> KernelProgram {
    body_source_iso_program(n_bodies, coords, ndim, ncomp, axes, IsoPressure::PrimPre)
}

/// the forward iso source of a gas whose isothermal closure is the per-cell field `cs^2(x)`
/// (`iso.cs2`) and which stores no pressure: the stage-input pressure is `cs^2 rho`. otherwise
/// identical to [`body_source_iso_gv`].
pub fn body_source_iso_closure_gv(
    n_bodies: usize,
    coords: Coords,
    ndim: usize,
    ncomp: usize,
    axes: &[usize],
) -> KernelProgram {
    body_source_iso_program(n_bodies, coords, ndim, ncomp, axes, IsoPressure::Closure)
}

/// where an isothermal body kernel reads the pressure that sets its sound speed
#[derive(Clone, Copy, PartialEq)]
enum IsoPressure {
    /// the stored `prim.pre`
    PrimPre,
    /// `cs^2 rho` from the closure field and the stage-input density
    Closure,
}

fn body_source_iso_program(
    n_bodies: usize,
    coords: Coords,
    ndim: usize,
    ncomp: usize,
    axes: &[usize],
    pressure: IsoPressure,
) -> KernelProgram {
    trace_kernel(|cx| {
        let dt = cx.scalar("dt");
        let den = cx.field("den", FieldRef::cons_den());
        let mom: Vec<Gv> = (0..ncomp)
            .map(|comp| cx.field(&format!("mom_{comp}"), FieldRef::cons_mom(comp as u8)))
            .collect();
        let stored_pre = (pressure == IsoPressure::PrimPre).then(|| cx.field("pre", FieldRef::PrimPre));
        // evaluated at the stage input, applied to the godunov-advanced cons — see `body_applied_gv`.
        let us_den = cx.field("us_den", FieldRef::ustage_den());
        let us_mom: Vec<Gv> = (0..ncomp)
            .map(|comp| cx.field(&format!("us_mom_{comp}"), FieldRef::ustage_mom(comp as u8)))
            .collect();
        let pre = match stored_pre {
            Some(pre) => pre,
            None => cx.field("cs2", FieldRef::IsoCs2) * us_den,
        };
        let (den_new, mom_new) = body_applied_iso_gv(
            cx, den, &mom, us_den, &us_mom, pre, dt, n_bodies, coords, ndim, ncomp, axes,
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
        writes
    })
}

/// the isothermal immersed-body evolution as a pure per-cell function of its arguments alone: the
/// energy-free twin of `body_evolved_gv`. given the cell's conserved (den, mom) and its isothermal
/// pressure `pre` (which sets the sound speed), returns the state advanced by `dt` of softened
/// newtonian gravity + bondi-hoyle accretion from `n_bodies` point masses. shared by the standalone
/// iso body source and the FOFC freeze-select-with-body composition.
pub(crate) fn body_evolved_iso_gv<'t>(
    cx: TraceCx<'t>,
    den: Gv<'t>,
    mom: &[Gv<'t>],
    pre: Gv<'t>,
    dt: Gv<'t>,
    n_bodies: usize,
    coords: Coords,
    ndim: usize,
    ncomp: usize,
    axes: &[usize],
) -> (Gv<'t>, Vec<Gv<'t>>) {
    let inv_dt = Gv::ONE / dt;
    let cart_axes = body_cart_axes(coords, ndim, axes);
    let (coord3, cell_cart, vel_cart, min_w, cs) =
        cell_scaffold_iso(cx, coords, ndim, ncomp, axes, den, mom, pre);

    // gravity additive, then the uniform drain (den + mom; no energy equation). see the adiabatic
    // `body_evolved_gv` for the operator-split rationale.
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

    let f = Gv::cond(
        total_rate.cmp_gt(Gv::ZERO),
        || (Gv::ZERO - total_rate * dt).exp(),
        || Gv::ONE,
    );
    let den_new = den * f;
    let mom_new: Vec<Gv> = (0..ncomp)
        .map(|comp| (mom[comp] + dt * d_mom[comp]) * f)
        .collect();
    (den_new, mom_new)
}

/// host-testable trace of the standalone body kick `body_evolved_gv`, which reaches production
/// inlined into the FOFC freeze parachute, wholly inside that kernel's boundary. reads and
/// writes cons; the law it carries is that the kick leaves internal energy exactly fixed, because
/// the energy it credits is exactly the kinetic energy its own momentum update implies.
pub fn body_evolved_probe_gv(
    n_bodies: usize,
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
        let (den_new, mom_new, nrg_new, _drain) = body_evolved_gv(
            cx, den, &mom, nrg, dt, gamma, n_bodies, coords, ndim, ncomp, axes,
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
        writes
    })
}

/// the isothermal twin of [`body_applied_gv`](super::body_applied_gv): the body contribution is evaluated at `src` (the
/// stage input) and applied to `dst` (the flux-advanced conserved state). there is no energy
/// equation here, so the entropy the adiabatic form loses has nowhere to show up — but the
/// momentum source is subject to the same composition: a complete source operator applied on top
/// of an already-advanced state is a sequential composition, first order in `dt` at any
/// Runge-Kutta order. evaluating it alongside the flux keeps the isothermal and adiabatic bodies
/// the same discrete operator.
#[allow(clippy::too_many_arguments)]
pub(crate) fn body_applied_iso_gv<'t>(
    cx: TraceCx<'t>,
    dst_den: Gv<'t>,
    dst_mom: &[Gv<'t>],
    src_den: Gv<'t>,
    src_mom: &[Gv<'t>],
    src_pre: Gv<'t>,
    dt: Gv<'t>,
    n_bodies: usize,
    coords: Coords,
    ndim: usize,
    ncomp: usize,
    axes: &[usize],
) -> (Gv<'t>, Vec<Gv<'t>>) {
    let inv_dt = Gv::ONE / dt;
    let cart_axes = body_cart_axes(coords, ndim, axes);
    let (coord3, cell_cart, vel_cart, min_w, cs) =
        cell_scaffold_iso(cx, coords, ndim, ncomp, axes, src_den, src_mom, src_pre);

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

    let f = Gv::cond(
        total_rate.cmp_gt(Gv::ZERO),
        || (Gv::ZERO - total_rate * dt).exp(),
        || Gv::ONE,
    );
    let den_new = dst_den * f;
    let mom_new: Vec<Gv> = (0..ncomp)
        .map(|comp| (dst_mom[comp] + dt * d_mom[comp]) * f)
        .collect();
    (den_new, mom_new)
}

/// backward iso feedback: identical force/torque/mass writes as the adiabatic
/// kernel; cs comes from prim.pre. 2D+ only.
pub fn body_feedback_iso_gv(
    n_bodies: usize,
    coords: Coords,
    ndim: usize,
    ncomp: usize,
    axes: &[usize],
) -> KernelProgram {
    trace_kernel(|cx| {
        let dt = cx.scalar("dt");
        let inv_dt = Gv::ONE / dt;
        let cart_axes = body_cart_axes(coords, ndim, axes);
        let den = cx.field("den", FieldRef::cons_den());
        let mom: Vec<Gv> = (0..ncomp)
            .map(|comp| cx.field(&format!("mom_{comp}"), FieldRef::cons_mom(comp as u8)))
            .collect();
        let pre = cx.field("pre", FieldRef::PrimPre);
        let (_coord3, cell_cart, vel_cart, min_w, cs) =
            cell_scaffold_iso(cx, coords, ndim, ncomp, axes, den, &mom, pre);

        let geo: CellGeometryGv =
            cell_geometry_gv(cx, coords, &vec![Spacing::Uniform; ndim], axes, ndim);
        let dv = Gv::ONE / geo.inv_volume;
        let mom_cart: [Gv; 3] = std::array::from_fn(|i| den * vel_cart[i]);

        let mut writes = KernelWrites::new();
        for b in 0..n_bodies {
            let bc = body_contribution(
                cx, b, ndim, &cart_axes, &cell_cart, &vel_cart, den, cs, min_w, inv_dt,
            );
            let frac = Gv::cond(
                bc.drain_rate.cmp_gt(Gv::ZERO),
                || Gv::ONE - (Gv::ZERO - bc.drain_rate * dt).exp(),
                || Gv::ZERO,
            );
            let mut force_cart = [Gv::ZERO; 3];
            let mut fa = [Gv::ZERO; 3];
            for i in 0..3 {
                fa[i] = mom_cart[i] * frac * dv * inv_dt; // drag = absorbed momentum / dt
                force_cart[i] = -(den * bc.g[i]) * dv + fa[i];
            }
            for ax in 0..ndim {
                let fc = force_cart[cart_axes[ax]];
                writes.push(KernelWrite::new(
                    format!("b{b}_f{ax}"),
                    format!("fb_{b}_force_{ax}"),
                    fc.node(),
                ));
            }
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
            writes.push(KernelWrite::new(
                format!("b{b}_m"),
                format!("fb_{b}_mass"),
                (den * frac * dv).node(),
            ));
        }
        writes
    })
}
