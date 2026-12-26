// =============================================================================
// magnetic_projection.rs
//
// project the magnetic state for first-order correction.
//
// usage:
//   cargo check -p symbi-discretize
// =============================================================================

use symbi_algebra::Numeric;
use super::{
    Coords, Density, FieldRef, Gamma, GammaInv, Gv, IdealGas, KernelProgram, KernelWrite,
    KernelWrites, Matrix, Metric, Pressure, Prim, RmhdGr, Spacetime, Spacing, SpatialMetric,
    Tensor, gv_cell_midpoints, gv_ungridded_slot, trace_kernel, with_ks_metric,
};

/// the FOFC admissible-boundary projection for gr-mhd — the magnetized twin of
/// [`fofc_project_gr_gv`](super::fofc_project_gr_gv), and the provable replacement for the RMHD freeze parachute.
///
/// two facts make the hydro projection carry over unchanged:
/// - the RMHD c2p's own admissibility criterion is the B-free cone `E^2 > D^2 + gamma^{ij} S_i S_j`
///   (`relativistic_cone_residual`, the wu 2017 bound shared with the hydro recovery) — it is built
///   from the hydro slots alone, so `admissible_theta` is the same function;
/// - because that cone is B-free it is convex in `(D, S_i, tau)` at fixed `B`, so blending the
///   hydro slots alone is sound. that matters: `B` is constrained-transport-evolved and stays
///   fixed, which is what holds `div(B) = 0`. the projection leaves the staggered field alone by
///   construction.
///
/// GRMHD is undensitized (the valencia state with the covariant killing energy in the `nrg` slot),
/// so the stored slots are already the physical state and `sqrt(-g)` stays out of this kernel; the
/// eulerian energy is recovered as `E = (ehat + D + beta^i S_i)/alpha`, the same inversion the
/// GRMHD c2p performs.
///
/// this enforces the sufficient admissibility condition, which extends the B-free cone: a state is
/// admissible iff D > 0, q > 0 and psi > 0, where psi carries the magnetic terms and rejects states
/// whose magnetic energy exceeds the budget for a positive recoverable gas pressure. see
/// `symbi_hydro::admissible::rmhd_admissible_residuals`.
///
/// constrained transport owns the candidate magnetic field, so the anchor is rebuilt from the
/// stage-input primitive gas state with that same field. converting this hybrid primitive state to
/// conserved form produces a guaranteed-admissible anchor in the affine slice B = B_candidate
/// while the shared face field stays as constrained transport left it. the projection can therefore
/// always recover the gas state while preserving div(B) = 0.
/// the production GRMHD admissible-boundary projection. the anchor is the
/// eulerian rebuild — p2c from the stage-input gas primitives and the
/// candidate's cell field, admissible in the candidate magnetic slice by
/// construction. the kernel emits the projection ledger's diagnostic channels
/// (`xd_theta`, `xd_d_den`, `xd_d_nrg_seg`, `xd_d_nrg_raise`) as appended
/// outputs computed from the existing nodes; the candidate arithmetic and write
/// order are untouched, so the (D, S_i, tau) writes are byte-identical to the
/// projection with the diagnostics off, and the receipts are pure evidence.
pub fn fofc_project_gr_mhd_gv(
    coords: Coords,
    spacetime: Spacetime,
    spacing: &[Spacing],
    axes: &[usize],
) -> KernelProgram {
    fofc_project_gr_mhd_build(coords, spacetime, spacing, axes, true)
}

pub(super) fn fofc_project_gr_mhd_build(
    coords: Coords,
    spacetime: Spacetime,
    spacing: &[Spacing],
    axes: &[usize],
    diagnostics: bool,
) -> KernelProgram {
    trace_kernel(|cx| {
        let ndim = axes.len();
        let mid = gv_cell_midpoints(cx, spacing, ndim);
        let x = Tensor::<Gv, 3>::new(std::array::from_fn(|c| {
            match axes.iter().position(|&a| a == c) {
                Some(d) => mid[d],
                None => gv_ungridded_slot(coords, c),
            }
        }));
        let (gm_inv, gm, alpha, beta) = {
            fn adm<'t, M: Metric<Gv<'t>, 3>>(
                m: &M,
                x: Tensor<Gv<'t>, 3>,
            ) -> (
                Matrix<Gv<'t>, 3>,
                Matrix<Gv<'t>, 3>,
                Gv<'t>,
                Tensor<Gv<'t>, 3>,
            ) {
                (
                    m.spatial_metric_inv(x),
                    m.spatial_metric(x),
                    m.lapse(x),
                    m.shift(x),
                )
            }
            with_ks_metric!(cx, spacetime, coords, "the GRMHD FOFC projection", |m| adm(
                &m, x
            ))
        };
        let read = |k: &str| cx.field(k, k);
        let x_den = read("x_den");
        let x_nrg = read("x_nrg");
        // RMHD momentum is always a 3-vector (the physics is 3D; grid symmetry handles 1D/2D).
        let x_mom: Vec<Gv> = (0..3).map(|k| read(&format!("x_mom_{k}"))).collect();
        let s_c = Tensor::<Gv, 3>::new(std::array::from_fn(|k| x_mom[k]));
        let beta_dot = |s: &Tensor<_, 3>| (0..3).fold(Gv::ZERO, |a, k| a + beta[k] * s[k]);
        let inv_alpha = Gv::ONE / alpha;
        let e_c = (x_nrg + x_den + beta_dot(&s_c)) * inv_alpha;
        // the magnetic field is held fixed at the candidate's cell-centered value: it is
        // constrained-transport-evolved on the staggered faces and shared between neighbors, so blending
        // it per cell would desynchronize the shared face value and break div(B) = 0.
        let b = Tensor::<Gv, 3>::new(std::array::from_fn(|k| {
            cx.field(&format!("bcell_{k}"), &format!("mhd.bcell[{k}]"))
        }));
        // the eulerian-rebuilt anchor: the stage-input primitives still occupy the primitive
        // fields here — FOFC restored u_stage and ran c2p before constructing the first-order
        // flux, and the candidate c2p runs later — so combine that known-physical gas state with
        // the candidate B and convert it through the same GRMHD physics used by initialization.
        // this makes the anchor admissible in the candidate magnetic slice by construction, which
        // the projection ledger's near-zero anchor-energy raise records as production evidence.
        let (a_den, s_a, e_anchor) = {
            let anchor_gas = Prim::adiabatic(
                Density(cx.field("prim_rho", FieldRef::PrimRho)),
                Tensor::new(std::array::from_fn(|kk| {
                    cx.field(&format!("prim_vel_{kk}"), FieldRef::PrimVel(kk as u8))
                })),
                Pressure(cx.field("prim_pre", FieldRef::PrimPre)),
            );
            let anchor_regime = RmhdGr {
                metric: SpatialMetric::new(Gamma::new(gm), GammaInv::new(gm_inv)),
                alpha,
            };
            let anchor = anchor_regime.admissible_anchor(
                &IdealGas {
                    gamma: cx.scalar("gamma"),
                },
                anchor_gas,
                b,
            );
            let a_den = anchor.den();
            let s_a = *anchor.mom();
            let e_anchor = anchor.nrg() + a_den;
            (a_den, s_a, e_anchor)
        };
        // strict-interior floors use one shared local conserved-state scale. D, |S|, E, and |B|^2
        // carry one power of energy; psi carries three halves. including magnetic energy prevents a
        // magnetically dominated atmosphere from defining its numerical margin using gas energy alone.
        let state_scale =
            symbi_hydro::admissible::rmhd_state_scale(a_den, &s_a, e_anchor, &b, &gm_inv, &gm);
        let eps_d = Gv::from_f64(1e-12) * state_scale;
        let eps_q = Gv::from_f64(symbi_hydro::admissible::ADMISSIBLE_REL_FLOOR) * state_scale;
        let eps_psi = Gv::from_f64(symbi_hydro::admissible::ADMISSIBLE_REL_FLOOR)
            * state_scale
            * state_scale.sqrt();
        let e_a = symbi_hydro::admissible::rmhd_anchor_energy_with_margin(
            a_den,
            &s_a,
            e_anchor,
            &b,
            &gm_inv,
            &gm,
            state_scale,
            eps_q,
            eps_psi,
            20,
        );
        let a_nrg = alpha * e_a - a_den - beta_dot(&s_a);
        // 20 halvings resolve theta to ~1e-6. every iteration unrolls into the traced expression graph,
        // and a truncated bisection returns a smaller, more conservative blend that stays admissible,
        // so the count trades kernel size against how sharply the projection hugs the boundary.
        let theta = symbi_hydro::admissible::rmhd_admissible_theta(
            x_den, s_c, e_c, a_den, s_a, e_a, &b, &gm_inv, &gm, eps_d, eps_q, eps_psi, 20,
        );
        let proj = |xc, ua| ua + theta * (xc - ua);
        let mut writes = KernelWrites::new();
        writes.push(KernelWrite::new(
            "x_den",
            "x_den",
            proj(x_den, a_den).node(),
        ));
        for k in 0..3 {
            let key = format!("x_mom_{k}");
            writes.push(KernelWrite::new(
                key.clone(),
                key,
                proj(x_mom[k], s_a[k]).node(),
            ));
        }
        writes.push(KernelWrite::new(
            "x_nrg",
            "x_nrg",
            proj(x_nrg, a_nrg).node(),
        ));
        if diagnostics {
            // diagnostic channels, computed from the nodes above so the candidate
            // graph is untouched: the applied theta, and the injections as the
            // written-minus-candidate slot deltas of the very projection nodes
            // the writes carry — the receipts equal the applied intervention to
            // the last bit. the stored-energy delta splits into the
            // anchor-energy raise in its closed form,
            // `(1 - theta) alpha (e_a - e_anchor)`, and the segment blend as
            // the remainder, so the two parts sum to the total exactly and
            // neither can hide in the other.
            let one = Gv::ONE;
            let d_den = proj(x_den, a_den) - x_den;
            let d_nrg_total = proj(x_nrg, a_nrg) - x_nrg;
            let d_nrg_raise = (one - theta) * alpha * (e_a - e_anchor);
            let d_nrg_seg = d_nrg_total - d_nrg_raise;
            for (key, node) in [
                ("xd_theta", theta.node()),
                ("xd_d_den", d_den.node()),
                ("xd_d_nrg_seg", d_nrg_seg.node()),
                ("xd_d_nrg_raise", d_nrg_raise.node()),
            ] {
                writes.push(KernelWrite::new(key, key, node));
            }
        }
        writes
    })
}
