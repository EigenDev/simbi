// =============================================================================
// gas_projection.rs
//
// project the gas state for first-order correction.
//
// usage:
//   cargo check -p symbi-discretize
// =============================================================================

use symbi_algebra::Numeric;
use super::{
    Coords, Gv, KernelProgram, KernelWrite, KernelWrites, Matrix, Metric, Spacetime, Spacing,
    Tensor, gv_cell_midpoints, gv_ungridded_slot, trace_kernel, with_ks_metric,
};

/// the FOFC admissible-boundary projection for GR-hydro (adiabatic) — the provable replacement for the
/// freeze parachute. where the spliced first-order conserved `x_*` is inadmissible, blend it toward the
/// stage-input anchor `us_*` (admissible from stage entry) exactly onto the boundary of the
/// relativistic admissible set `G = { D > 0, E^2 > D^2 + gamma^{ij} S_i S_j }` (wu & tang 2015). G is
/// convex, so the segment from an admissible anchor to any candidate crosses partial-G at most once and
/// the projection always yields an admissible state — an already-admissible cell passes through
/// untouched (theta = 1), so every cell stays recoverable. reads + writes the densitized conserveds
/// `x_den`/`x_mom_k`/`x_nrg` in place, reads the anchor `us_*`; the metric at the cell midpoint supplies
/// gamma^{ij} (for |S|^2) and alpha/beta (to reconstruct the eulerian energy E = (ehat + D + beta^i
/// S_i)/alpha from the stored killing energy). densitization is a common positive factor that cancels
/// in the admissibility sign, so this works directly on the stored state. curved spacetime only.
pub fn fofc_project_gr_gv(
    coords: Coords,
    spacetime: Spacetime,
    spacing: &[Spacing],
    axes: &[usize],
    ncomp: usize,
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
        let (gm_inv, alpha, beta) = {
            fn adm<'t, M: Metric<Gv<'t>, 3>>(
                m: &M,
                x: Tensor<Gv<'t>, 3>,
            ) -> (Matrix<Gv<'t>, 3>, Gv<'t>, Tensor<Gv<'t>, 3>) {
                (m.spatial_metric_inv(x), m.lapse(x), m.shift(x))
            }
            with_ks_metric!(cx, spacetime, coords, "the FOFC projection", |m| adm(&m, x))
        };
        let read = |k: &str| cx.field(k, k);
        let x_den = read("x_den");
        let x_nrg = read("x_nrg");
        let us_den = read("us_den");
        let us_nrg = read("us_nrg");
        let x_mom: Vec<Gv> = (0..ncomp).map(|k| read(&format!("x_mom_{k}"))).collect();
        let us_mom: Vec<Gv> = (0..ncomp).map(|k| read(&format!("us_mom_{k}"))).collect();
        // pad the momentum to the metric's 3 slots (suppressed axes carry zero).
        let pad = |m: &[_]| {
            Tensor::<Gv, 3>::new(std::array::from_fn(
                |k| if k < ncomp { m[k] } else { Gv::ZERO },
            ))
        };
        let s_c = pad(&x_mom);
        let s_a = pad(&us_mom);
        // E = (ehat + D + beta^i S_i)/alpha; beta^i contravariant, S_i covariant.
        let beta_dot = |s: &Tensor<_, 3>| (0..3).fold(Gv::ZERO, |a, k| a + beta[k] * s[k]);
        let inv_alpha = Gv::ONE / alpha;
        let e_c = (x_nrg + x_den + beta_dot(&s_c)) * inv_alpha;
        let e_a = (us_nrg + us_den + beta_dot(&s_a)) * inv_alpha;
        // strict-interior floors share the anchor's local one-power energy scale. the density threshold
        // carries one power and the quadratic cone residual carries two.
        let state_scale = symbi_hydro::admissible::rhd_state_scale(us_den, &s_a, e_a, &gm_inv);
        let eps_d = Gv::from_f64(1e-12) * state_scale;
        let eps_f =
            Gv::from_f64(symbi_hydro::admissible::ADMISSIBLE_REL_FLOOR) * state_scale * state_scale;
        let theta = symbi_hydro::admissible::admissible_theta(
            x_den, s_c, e_c, us_den, s_a, e_a, &gm_inv, eps_d, eps_f,
        );
        let proj = |xc, ua| ua + theta * (xc - ua);
        let mut writes = KernelWrites::new();
        writes.push(KernelWrite::new(
            "x_den",
            "x_den",
            proj(x_den, us_den).node(),
        ));
        for k in 0..ncomp {
            let key = format!("x_mom_{k}");
            writes.push(KernelWrite::new(
                key.clone(),
                key,
                proj(x_mom[k], us_mom[k]).node(),
            ));
        }
        writes.push(KernelWrite::new(
            "x_nrg",
            "x_nrg",
            proj(x_nrg, us_nrg).node(),
        ));
        writes
    })
}
