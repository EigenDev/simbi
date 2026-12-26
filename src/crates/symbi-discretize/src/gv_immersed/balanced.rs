// =============================================================================
// balanced.rs
//
// trace well-balanced body forces at stencil locations.
//
// usage:
//   cargo check -p symbi-discretize
// =============================================================================

use symbi_algebra::Numeric;
use symbi_carrier::Scalar;
use super::{
    Coords, Embedded, FieldRef, Gv, KernelProgram, KernelWrite, Spacing, TraceCx,
    body_cart_axes, body_vec3, cell_geometry_gv, cell_scaffold, gas_state, sq, to_cartesian_gv,
    trace_kernel, vector_from_cartesian_gv,
};

/// the cartesian position of a point displaced `half_cells` half-cell widths from the current
/// cell's lower face along the sweep axis: `half_cells = 2k` lands on the lower face of cell
/// `i+k`, `2k+1` on that cell's centre.
///
/// natural-order coordinates: every axis at its own centroid, then the sweep axis replaced by the
/// displaced position. an even half-cell offset lands on a face of the runtime spacing map; an odd
/// one lands on the cell center between the two bracketing faces, through the same map-aware
/// center the host `stagger_coord(Center)` uses (geometric mean on a log axis, arithmetic midpoint
/// otherwise) — the position the initial condition seeds the hydrostatic column at, which is what
/// makes the anchor departures exactly zero. the transverse coordinates hold at the current cell's
/// own centre: the reconstruction is one-dimensional along `dir`, so only the sweep axis moves.
///
/// every consumer of a body's geometry along a sweep reads the same ladder, so the potential a
/// well-balanced reconstruction cancels and the mask indicator a dissipation floor keys on are
/// evaluated at one and the same point.
pub(crate) fn stencil_position_cartesian_gv<'t>(
    cx: TraceCx<'t>,
    coords: Coords,
    ndim: usize,
    dir: usize,
    axes: &[usize],
    spacing: &[Spacing],
    half_cells: i64,
) -> [Gv<'t>; 3] {
    let geo = cell_geometry_gv(cx, coords, spacing, axes, ndim);
    let mut coord3 = [Gv::ZERO; 3];
    for (g, &coord_idx) in axes.iter().enumerate() {
        if coord_idx < 3 {
            coord3[coord_idx] = geo.centroid[g];
        }
    }
    let sweep_coord = axes[dir];
    if sweep_coord < 3 {
        let lo =
            crate::gv::gv_axis_face_at(cx, sweep_coord, spacing[dir], half_cells.div_euclid(2));
        coord3[sweep_coord] = if half_cells.rem_euclid(2) == 0 {
            lo
        } else {
            let hi = crate::gv::gv_axis_face_at(
                cx,
                sweep_coord,
                spacing[dir],
                half_cells.div_euclid(2) + 1,
            );
            crate::gv::gv_axis_center_between(cx, sweep_coord, lo, hi)
        };
    }
    to_cartesian_gv(coords, &coord3)
}

/// the fraction of the local hydrodynamic operator that must use ordinary state variables rather
/// than hydrostatic departures. the same mollified spherical indicator and one-cell width used by
/// penalization define the jurisdiction, while porosity makes a sealed surface an exact zero and a
/// pure drain the full mask. the maximum gives overlapping surfaces one conservative jurisdiction.
pub(crate) fn surface_handover_weight_gv<'t>(
    cx: TraceCx<'t>,
    n_bodies: usize,
    coords: Coords,
    ndim: usize,
    dir: usize,
    axes: &[usize],
    spacing: &[Spacing],
    half_cells: i64,
) -> Gv<'t> {
    let point = stencil_position_cartesian_gv(cx, coords, ndim, dir, axes, spacing, half_cells);
    let cart_axes = body_cart_axes(coords, ndim, axes);
    let mut min_w = crate::gv::gv_axis_width(cx, 0, spacing[0]);
    for ax in 1..ndim {
        min_w = min_w.min(crate::gv::gv_axis_width(cx, ax, spacing[ax]));
    }
    let mut weight = Gv::ZERO;
    for bb in 0..n_bodies {
        let porosity = cx.scalar(&format!("body_{bb}_porosity"));
        let body_weight = Gv::cond(
            porosity.cmp_gt(Gv::ZERO),
            || {
                let center = body_vec3(cx, bb, ndim, &cart_axes, "pos");
                let rvec: [Gv; 3] = std::array::from_fn(|aa| point[aa] - center[aa]);
                let radius = (sq(rvec[0]) + sq(rvec[1]) + sq(rvec[2])).sqrt();
                let mask_radius = cx.scalar(&format!("body_{bb}_rmask"));
                let support = mask_radius + Gv::from_f64(crate::ibm::DRAIN_SUPPORT_WIDTHS) * min_w;
                let chi = Gv::cond(
                    radius.cmp_lt(support),
                    || symbi_ib::sdf::chi(radius - mask_radius, min_w),
                    || Gv::ZERO,
                );
                porosity * chi
            },
            || Gv::ZERO,
        );
        weight = weight.max(body_weight);
    }
    weight.min(Gv::ONE).max(Gv::ZERO)
}

/// the total gravitational potential at a point displaced `half_cells` half-cell widths from the
/// current cell's lower face along the sweep axis: `half_cells = 2k` lands on the lower face of
/// cell `i+k`, `2k+1` on that cell's centre.
///
/// built from the same `body_{b}_*` scalars and the same `body_potential` the immersed-body source
/// applies, which is the whole point of sourcing it from the source itself. a
/// well-balanced reconstruction is exact only when the face states it produces cancel the
/// discrete force the scheme exerts; a potential taken from an idealized profile agrees with that
/// force only to truncation order, and the leftover is precisely the residual the balancing exists
/// to remove. `body_potential` is the antiderivative of `body_gravity` under the same softening
/// selector, proven by autodiff (`ibm_wellposedness.rs`, theorem 1), so the pairing is exact for
/// every softening family a body can declare.
///
/// the transverse coordinates are the current cell's own centre: the reconstruction is
/// one-dimensional along `dir`, so only the sweep axis moves.
pub fn stencil_potential_gv<'t>(
    cx: TraceCx<'t>,
    n_bodies: usize,
    coords: Coords,
    ndim: usize,
    dir: usize,
    axes: &[usize],
    spacing: &[Spacing],
    half_cells: i64,
) -> Gv<'t> {
    let cart_axes = body_cart_axes(coords, ndim, axes);
    let cart = stencil_position_cartesian_gv(cx, coords, ndim, dir, axes, spacing, half_cells);
    (0..n_bodies)
        .map(|b| {
            let bpos = body_vec3(cx, b, ndim, &cart_axes, "pos");
            let rvec: [Gv; 3] = std::array::from_fn(|i| cart[i] - bpos[i]);
            crate::ibm::body_potential(
                rvec,
                cx.scalar(&format!("body_{b}_mass")),
                cx.scalar(&format!("body_{b}_soft")),
                cx.scalar(&format!("body_{b}_softkind")),
            )
        })
        .sum::<Gv>()
}

/// the well-balanced forward body source, gravity only, per chart. the momentum-d source is the
/// area-weighted difference of equilibrium pressures at the cell's own faces,
///
///   `S_m[d] = [ A_hi,d (p_eq(phi_hi) - p_eq(phi_c)) - A_lo,d (p_eq(phi_lo) - p_eq(phi_c)) ] / V,`
///   `S_E    = sum_d v[d] S_m[d],`
///
/// with `p_eq` the isentrope through the cell's own stage-input state, `phi` the total body
/// potential at the face and centroid positions (Kaeppeli & Mishra, J. Comput. Phys. 259:199,
/// 2014), and A/V the same `cell_geometry_gv` factors the godunov divergence and the geometric
/// pressure source use. on a discretely balanced column the three cancel by telescoping: the
/// balanced reconstruction's face states make the pressure flux divergence
/// `(A_hi p_eq(phi_hi) - A_lo p_eq(phi_lo))/V`, the geometric source contributes
/// `p_eq(phi_c)(A_hi - A_lo)/V`, and this source is exactly their difference. `p_eq(phi_c)`
/// is the cell's own stage-input pressure bit-exactly (the isentrope is anchored there), so
/// the reference term costs no transcendental. on a transverse axis the two face potentials
/// coincide and the source vanishes in the same float arithmetic. cartesian keeps its landed
/// `(p_eq(phi_hi) - p_eq(phi_lo))/dx` spelling — value-equal (A_hi = A_lo, V = A dx) but a
/// different traced graph, so the chart match preserves the baked cartesian kernels byte-for-
/// byte. off equilibrium the source differs from `rho g` at second order, so smooth dynamics
/// are unchanged at the scheme's order.
///
/// gravity alone, on purpose: every accreting surface in this codebase drains through the
/// penalization stack (`penalize_owns_accretion` = true), so the legacy in-source sink is
/// already inert on production configs; a balanced source preserves an equilibrium, and an
/// active sink is precisely what removes one. the dispatch refuses that pairing outright.
pub fn body_source_wb_gv(
    n_bodies: usize,
    coords: Coords,
    ndim: usize,
    ncomp: usize,
    axes: &[usize],
    reach: i64,
) -> KernelProgram {
    use symbi_hydro::hydrostatic::LocalEquilibrium;
    trace_kernel(|cx| {
        let dt = cx.scalar("dt");
        let gamma = cx.scalar("gamma");
        let mom: Vec<Gv> = (0..ncomp)
            .map(|comp| cx.field(&format!("mom_{comp}"), FieldRef::cons_mom(comp as u8)))
            .collect();
        let nrg = cx.field("nrg", FieldRef::cons_nrg());
        // evaluated at the stage input, exactly like the analytic body source: the stage's flux
        // divergence was reconstructed from this state, and the cancellation is a statement about
        // the pair.
        let us_den = cx.field("us_den", FieldRef::ustage_den());
        let us_mom: Vec<Gv> = (0..ncomp)
            .map(|comp| cx.field(&format!("us_mom_{comp}"), FieldRef::ustage_mom(comp as u8)))
            .collect();
        let us_nrg = cx.field("us_nrg", FieldRef::ustage_nrg());
        let (us_vel, _cs, e_int) = gas_state(ncomp, gamma, us_den, &us_mom, us_nrg);
        let p_us = (gamma - Gv::ONE) * us_den * e_int;

        // the bake-time spacing enum is vestigial in the traced face map: `gv_axis_face_at_index`
        // selects uniform/log/geometric at runtime through the per-axis `map_kind_{ax}` scalar,
        // so this one kernel serves every grading.
        let spacing = vec![Spacing::Uniform; ndim];
        let handover = surface_handover_weight_gv(cx, n_bodies, coords, ndim, 0, axes, &spacing, 1);

        // the ordinary gravity source evaluated at the same stage input. the drain handover blends
        // this with the equilibrium-pressure source cellwise, so the reconstruction and its source
        // leave the hydrostatic chart together where penalization evacuates the gas.
        let cart_axes = body_cart_axes(coords, ndim, axes);
        let (coord3, cell_cart, _, _, _, _) = cell_scaffold(
            cx, coords, ndim, ncomp, axes, gamma, us_den, &us_mom, us_nrg,
        );
        let mut plain_force = vec![Gv::ZERO; ncomp];
        for bb in 0..n_bodies {
            let center = body_vec3(cx, bb, ndim, &cart_axes, "pos");
            let rvec: [Gv; 3] = std::array::from_fn(|aa| cell_cart[aa] - center[aa]);
            let mass = cx.scalar(&format!("body_{bb}_mass"));
            let soft = cx.scalar(&format!("body_{bb}_soft"));
            let soft_kind = cx.scalar(&format!("body_{bb}_softkind"));
            let gravity_cart =
                Embedded::from_array(crate::ibm::body_gravity(rvec, mass, soft, soft_kind));
            let gravity = vector_from_cartesian_gv(coords, &coord3, &gravity_cart, ncomp);
            for comp in 0..ncomp {
                plain_force[comp] = plain_force[comp] + us_den * gravity[comp];
            }
        }
        // the curvilinear form needs the per-axis face areas and inverse volume; traced only on
        // the curvilinear arms so the cartesian graph — and the baked cartesian kernels — carry
        // not one extra node.
        let geo = (coords != Coords::Cartesian)
            .then(|| cell_geometry_gv(cx, coords, &spacing, axes, ndim));

        let mut mom_new: Vec<Gv> = mom.clone();
        let mut nrg_new = nrg;
        let footprint = 2 * reach;
        for ax in 0..ndim {
            // total body potential at this cell's two faces and centre along `ax`: half-cells
            // 0 (lower face), 1 (centre), 2 (upper face) on the face ladder.
            let phi_lo = stencil_potential_gv(cx, n_bodies, coords, ndim, ax, axes, &spacing, 0);
            let phi_c = stencil_potential_gv(cx, n_bodies, coords, ndim, ax, axes, &spacing, 1);
            let phi_hi = stencil_potential_gv(cx, n_bodies, coords, ndim, ax, axes, &spacing, 2);
            // the mechanical equilibrium through the cell's own stage-input state: the face
            // values are the cell's single density segment, `p +/- rho (phi_c - phi_face)`,
            // the same segments the balanced reconstruction evaluates for this cell along
            // this axis, weighted by the same footprint-endpoint validity — the potential
            // `reach` cells either side on the same face ladder, the reconstruction's own
            // `Recon::balance_reach` — so the
            // source follows the profile the flux divergence it telescopes against was
            // built from, for any entropy stratification, and the pair fades together
            // where the segment leaves its positive domain.
            let rise = symbi_hydro::hydrostatic::potential_rise(
                phi_c,
                stencil_potential_gv(
                    cx,
                    n_bodies,
                    coords,
                    ndim,
                    ax,
                    axes,
                    &spacing,
                    1 - footprint,
                ),
                stencil_potential_gv(
                    cx,
                    n_bodies,
                    coords,
                    ndim,
                    ax,
                    axes,
                    &spacing,
                    1 + footprint,
                ),
            );
            let eq = LocalEquilibrium::faded(us_den, p_us, phi_c, rise);
            let (_, p_lo) = eq.state_at(phi_lo);
            let (_, p_hi) = eq.state_at(phi_hi);
            let balanced_force = match &geo {
                // at equilibrium `rho g = dp_eq/dx`, so the source is the discrete equilibrium
                // pressure gradient -- upper face minus lower. the flipped difference doubles the
                // force the flux divergence carries where the correct sign cancels it, and a 400-step
                // stagnant column measured |v| = 8.1 under it against 2.9e-2 with the analytic
                // source: sign errors here announce themselves as detonations.
                // the width is the cell's own, through the runtime spacing map (`gv_axis_width`
                // reduces to the `dx_{ax}` scalar on an unmapped axis) -- a graded axis carries a
                // distinct width per cell, and the flux divergence this source telescopes against
                // differences its faces over that same per-cell width.
                None => (p_hi - p_lo) / crate::gv::gv_axis_width(cx, ax, spacing[ax]),
                // the area-weighted form: `p_eq(phi_c)` is `p_us` bit-exactly (the isentrope's
                // anchor point), so the reference term is the raw stage-input pressure. on a
                // radial column the transverse axes see equal face potentials, equal `p_eq`,
                // and a source of exactly zero.
                Some(geo) => {
                    (geo.area_hi[ax] * (p_hi - p_us) - geo.area_lo[ax] * (p_lo - p_us))
                        * geo.inv_volume
                }
            };
            let force = balanced_force + handover * (plain_force[ax] - balanced_force);
            mom_new[ax] = mom_new[ax] + dt * force;
            nrg_new = nrg_new + dt * us_vel[ax] * force;
        }

        let mut writes = Vec::with_capacity(ncomp + 1);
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
