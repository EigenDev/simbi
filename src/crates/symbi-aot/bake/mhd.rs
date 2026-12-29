// =============================================================================
// mhd.rs
//
// generate MHD recovery and characteristic speeds.
//
// usage:
//   cargo build -p symbi-aot
// =============================================================================

use super::{
    Coords, Geom, Spacetime, SweepAxis, emit_gv, fofc_emf_splice_gv,
    gen_rmhd_constraint_projection, gen_rmhd_fofc_project_gr, gen_rmhd_source_cfl_gr,
    imhd_wave_speeds_cell_gv, mhd_geom_slug, nmhd_wave_speed_map_gv, nmhd_wave_speeds_cell_gv,
    rmhd_ct_curl_2d_dir_gv, rmhd_edge_emf_gv, rmhd_resistive_emf_2d_gv,
    rmhd_resistive_emf_3d_dir_gv, rmhd_wave_speed_map_gv, rmhd_wave_speeds_cell_gv,
};

// the RMHD (relativistic MHD) cons->prim: the KKC false-position (a vector-state
// bracketed iterate over kkc_fmu44, with find_mu_plus + Illinois half-damp,
// `max_iters` baked). reads the 8-field conserved (D, S_k, tau, B_k) + gamma;
// writes (rho, v_k, p) — B passes through. the deep bracketed iterate lowers in
// linear time via the DAG-preserving lowering. pointwise, D-generic.
pub(super) fn gen_rmhd_c2p(out_dir: &str, ndim: u8, max_iters: usize) {
    let name = format!("rmhd_c2p_{ndim}d");
    // built from symbi-hydro's branch-free `rmhd_recover` at S=Gv — the single-source
    // physics (the KKC false-position; the 6-state bracket lowers to one multi-accumulator
    // IterateInline). RMHD vectors are always 3-component, so the gv builder is grid-ndim
    // -independent; `ndim` only selects the emit grid loop. max_iters bakes the fixed
    // false-position count.
    let program = symbi_discretize::gv::rmhd_c2p_gv(max_iters);
    emit_gv(out_dir, &name, ndim, &program);
}

// the RMHD face flux: reconstruction + the canonical HLLE with the relativistic-MHD
// U(prim)/F(U) (D, S_k, tau hydro components) + the quartic wave speeds
// (symbi_discretize::rmhd_hlle_flux). the B-field flux (induction/EMF) is
// constrained transport (handled separately). D-generic; sweep-0 1D here.
// the gv single-source rmhd face flux: theta-MC PLM (Gv stencil) composed with
// symbi-hydro's `riemann::hlle` at the `Rmhd` regime, traced at S=Gv — replacing the
// `rmhd_hlle_flux` Expr builder + `lower_rmhd_side`. 8 conserved fluxes (D, S_k, tau, B_k).
pub(super) fn emit_rmhd_flux_gv(out_dir: &str, name: &str, ndim: u8, dir: u8) {
    let program = symbi_discretize::gv::rmhd_flux_gv(ndim, dir, dir as usize);
    emit_gv(out_dir, name, ndim, &program);
}

pub(super) fn gen_rmhd_poynting(out_dir: &str, ndim: u8, dir: u8) {
    use symbi_discretize::gv::{
        rmhd_flux_poynting_gv, rmhd_hlld_flux_poynting_gv, rmhd_poynting_transfer_gv,
    };
    let axis = SweepAxis::new(dir as usize, ndim as usize);
    let suffix = format!("poynting_{ndim}d_{dir}");
    let hlle = rmhd_flux_poynting_gv(ndim, dir, dir as usize);
    let hlld = rmhd_hlld_flux_poynting_gv(ndim, dir, dir as usize);
    let transfer = rmhd_poynting_transfer_gv(ndim as usize, axis);
    emit_gv(out_dir, &format!("rmhd_face_flux_{suffix}"), ndim, &hlle);
    emit_gv(out_dir, &format!("rmhd_face_flux_hlld_{suffix}"), ndim, &hlld);
    emit_gv(out_dir, &format!("rmhd_poynting_transfer_{ndim}d_{dir}"), ndim, &transfer);
}

pub(super) fn gen_rmhd_face_flux(out_dir: &str, ndim: u8) {
    emit_rmhd_flux_gv(out_dir, &format!("rmhd_face_flux_{ndim}d"), ndim, 0);
}

pub(super) fn gen_rmhd_hllc_face_flux(out_dir: &str, ndim: u8, dir: u8) {
    // name carries `_{dir}` for every ndim (incl 1D) to match the base flux + the dispatch
    // `rmhd_face_flux_hllc_{D}d_{dir}` (substrate_rmhd.rs flux()).
    let name = format!("rmhd_face_flux_hllc_{ndim}d_{dir}");
    let program = symbi_discretize::gv::rmhd_hllc_flux_gv(ndim, dir, dir as usize);
    emit_gv(out_dir, &name, ndim, &program);
}

pub(super) fn gen_rmhd_hlld_face_flux(out_dir: &str, ndim: u8, dir: u8) {
    let name = format!("rmhd_face_flux_hlld_{ndim}d_{dir}");
    let program = symbi_discretize::gv::rmhd_hlld_flux_gv(ndim, dir, dir as usize);
    emit_gv(out_dir, &name, ndim, &program);
}

// the RMHD constrained-transport curl B-update (2D in-plane, dB/dt=-curl(E) from
// the out-of-plane edge EMF Ez). integer-offset load_at stencil; preserves
// div(B)=0 to machine precision. instantiated at ndim=2.
pub(super) fn gen_rmhd_ct_curl(out_dir: &str) {
    // per-component 2.5D in-plane curl (dir=0 -> bx, dir=1 -> by), each from the corner Ez.
    for dir in 0..2 {
        let program = rmhd_ct_curl_2d_dir_gv(SweepAxis::new(dir, 2));
        emit_gv(out_dir, &format!("rmhd_ct_curl_2d_{dir}"), 2, &program);
    }
    // the Cartesian Ohmic resistive edge EMF: adds eta * J_z to Ez before the curl consumes it.
    // eta = 0 -> an exact no-op, so ideal MHD is unchanged.
    let program = rmhd_resistive_emf_2d_gv();
    emit_gv(out_dir, "rmhd_resistive_emf_2d", 2, &program);
    // the immersed-body localized resistive edge EMF: adds eta * chi(x) * J_z, dissipating the field
    // threading a resistive body (chi = the body mask) while leaving the exterior flux untouched.
    let program = symbi_discretize::body_resistive_emf_2d_gv(Coords::Cartesian);
    emit_gv(out_dir, "body_resistive_emf_2d", 2, &program);
    // the 3D Cartesian resistive edge EMF, one kernel per edge direction (eta * J_dir added to the
    // dir-edge's EMF); the dispatch loops the three edges.
    for dir in 0..3 {
        let program = rmhd_resistive_emf_3d_dir_gv(SweepAxis::new(dir, 3));
        emit_gv(
            out_dir,
            &format!("rmhd_resistive_emf_3d_{dir}"),
            3,
            &program,
        );
    }
    // the 3D Cartesian immersed-body resistive edge EMF, one per edge direction: the bulk 3D kernel
    // gated by the body mask chi(x), so a resistive body dissipates the field threading it in 3D.
    for dir in 0..3 {
        let program = symbi_discretize::body_resistive_emf_3d_dir_gv(dir, Coords::Cartesian);
        emit_gv(
            out_dir,
            &format!("body_resistive_emf_3d_{dir}"),
            3,
            &program,
        );
    }
    // the 3D Cartesian immersed-body magnetic-slip operator, in two passes. the cell pass assembles
    // the per-cell quadrature vector F_q = A(B_q)(R J)_q into the slip-quadrature scratch; the three
    // edge passes scatter it to the oriented edge EMF with the weighted-adjoint R^*, so the tensor
    // slip transport rides the shared CT curl div-B-clean.
    // the 2.5D slip operator on the mixed face-plus-cell complex: the cell pass with the
    // (D_y B_z, -D_x B_z, G_z) current, the corner z-edge scatter, and the B_z flux update.
    let program = symbi_discretize::body_slip_quadrature_2d_gv(Coords::Cartesian, true);
    emit_gv(out_dir, "body_slip_quadrature_2d", 2, &program);
    let program = symbi_discretize::body_slip_quadrature_2d_gv(Coords::Cartesian, false);
    emit_gv(out_dir, "body_slip_quadrature_2d_iso", 2, &program);
    let program = symbi_discretize::body_slip_emf_2d_gv();
    emit_gv(out_dir, "body_slip_emf_2d", 2, &program);
    let program = symbi_discretize::body_slip_bz_2d_gv();
    emit_gv(out_dir, "body_slip_bz_2d", 2, &program);
    // the 2.5D implicit solve's cell passes: the entering gas energy (the pointwise 3D program on a
    // 2D grid), the mixed-current dissipation rate, and the commit's energy deposit.
    let program = symbi_discretize::slip_gas_energy_3d_gv();
    emit_gv(out_dir, "slip_gas_energy_2d", 2, &program);
    let program = symbi_discretize::slip_dissipation_2d_gv();
    emit_gv(out_dir, "slip_dissipation_2d", 2, &program);
    let program = symbi_discretize::slip_commit_energy_2d_gv();
    emit_gv(out_dir, "slip_commit_energy_2d", 2, &program);
    let program = symbi_discretize::body_slip_quadrature_3d_gv(Coords::Cartesian, true);
    emit_gv(out_dir, "body_slip_quadrature_3d", 3, &program);
    let program = symbi_discretize::body_slip_quadrature_3d_gv(Coords::Cartesian, false);
    emit_gv(out_dir, "body_slip_quadrature_3d_iso", 3, &program);
    // the implicit slip solve's cell passes: the entering gas energy of the predictor, the
    // dissipation rate contracting the gathered current with the dyad output, and the commit's
    // energy deposit through the face-to-cell defect bridge.
    let program = symbi_discretize::slip_gas_energy_3d_gv();
    emit_gv(out_dir, "slip_gas_energy_3d", 3, &program);
    let program = symbi_discretize::slip_dissipation_3d_gv();
    emit_gv(out_dir, "slip_dissipation_3d", 3, &program);
    let program = symbi_discretize::slip_commit_energy_3d_gv();
    emit_gv(out_dir, "slip_commit_energy_3d", 3, &program);
    for dir in 0..3 {
        let program = symbi_discretize::body_slip_emf_3d_dir_gv(dir, Coords::Cartesian);
        emit_gv(out_dir, &format!("body_slip_emf_3d_{dir}"), 3, &program);
    }
    // the second-order material drain the slip-coupled step runs: a local-Alfven midpoint rate, so
    // the density drain stays second-order accurate where the field stiffens the mask. the dyed twin
    // drains the dissolved passive scalar with the same factor.
    {
        let program = symbi_discretize::mhd_energy_shift_gv(3);
        emit_gv(out_dir, "mhd_energy_shift_1d", 1, &program);
        let program = symbi_discretize::mhd_alfven_stiffness_gv(3);
        emit_gv(out_dir, "mhd_alfven_stiffness_1d", 1, &program);
    }
    for ndim in [3u8, 2u8] {
        let program = symbi_discretize::penalize_drain_midpoint_gv(Coords::Cartesian, ndim as usize, 3, false);
        emit_gv(out_dir, &format!("penalize_drain_midpoint_{ndim}d"), ndim, &program);
        let program = symbi_discretize::penalize_drain_midpoint_gv(Coords::Cartesian, ndim as usize, 3, true);
        emit_gv(out_dir, &format!("penalize_drain_midpoint_dyed_{ndim}d"), ndim, &program);
        // the drain's magnetic-energy sandwich and the Alfven stiffness the rate lift reads.
        let program = symbi_discretize::mhd_energy_shift_gv(3);
        emit_gv(out_dir, &format!("mhd_energy_shift_{ndim}d"), ndim, &program);
        let program = symbi_discretize::mhd_alfven_stiffness_gv(3);
        emit_gv(out_dir, &format!("mhd_alfven_stiffness_{ndim}d"), ndim, &program);
        // the isothermal twins: the prescribed sound speed in the rate, no energy slot.
        let program = symbi_discretize::penalize_drain_midpoint_iso_gv(Coords::Cartesian, ndim as usize, 3, false);
        emit_gv(out_dir, &format!("penalize_drain_midpoint_iso_{ndim}d"), ndim, &program);
        let program = symbi_discretize::penalize_drain_midpoint_iso_gv(Coords::Cartesian, ndim as usize, 3, true);
        emit_gv(out_dir, &format!("penalize_drain_midpoint_iso_dyed_{ndim}d"), ndim, &program);
    }
}

// the RMHD face flux along a given sweep `dir` at 3D (per-dir kernel; the
// reconstruction axis is baked). writes the 8 conserved fluxes (D,S,tau,B).
pub(super) fn gen_rmhd_face_flux_3d(out_dir: &str, dir: u8) {
    emit_rmhd_flux_gv(out_dir, &format!("rmhd_face_flux_3d_{dir}"), 3, dir);
}

// the RMHD CT edge EMF along edge `dir` at 3D (per-dir kernel). writes one edge EMF.
// the corner edge-EMF: `name_k` is the out-of-plane vector component the edge carries (the
// dispatch key — 3D: name_k == dir; 2.5D cartesian: name_k=2 (E_z); cyl r-z: name_k=1 (E_phi)).
// `g1`/`g2` are the two grid offset axes the corner stencil walks, decoupled from name_k so the
// same component-agnostic kernel serves every geometry (cyl r-z routes components {0,2} onto grid
// axes {0,1}). the runtime binds vel_p1/bcell_p1/... to the in-plane components via ct_edges(axes).
pub(super) fn gen_rmhd_edge_emf(out_dir: &str, name_k: u8, ndim: u8, g1: usize, g2: usize) {
    if ndim == 2 && name_k == 2 {
        let program = symbi_discretize::gv::rmhd_continuous_edge_gv();
        emit_gv(out_dir, "rmhd_edge_emf_continuous_2d_2", ndim, &program);
    }
    let program = rmhd_edge_emf_gv(ndim as usize, g1, g2);
    emit_gv(
        out_dir,
        &format!("rmhd_edge_emf_{ndim}d_{name_k}"),
        ndim,
        &program,
    );
    // the FOFC edge-EMF splice for this edge (regime-agnostic: it only selects E_FO vs E_HO by the
    // corner cell flag, so one bake per (ndim, edge) serves every MHD regime). same `name_k`/g1/g2
    // as the edge EMF so the dispatch keys line up.
    let program = fofc_emf_splice_gv(ndim as usize, g1, g2);
    emit_gv(
        out_dir,
        &format!("fofc_emf_splice_{ndim}d_{name_k}"),
        ndim,
        &program,
    );
}

// the UCT edge-EMF family (Del Zanna 2007 / Mignone & Del Zanna 2021): every
// (regime, solver) variant shares the (ndim, g1, g2) corner-stencil builder shape and
// the `{stem}_{ndim}d_{name_k}` name, so one wrapper serves the whole table:
//   rmhd_edge_emf_uct       — the regime-generic HLL corner EMF.
//   nmhd_edge_emf_uct_hllc  — classical contact-aware diffusion, lambda* from the HLL average.
//   nmhd_edge_emf_uct_hlld  — classical five-wave fan, genuinely less diffusive.
//   imhd_edge_emf_uct_hlld  — isothermal M&DZ Appendix A fan (no contact mode).
//   rmhd_edge_emf_uct_hlld  — relativistic MUB09 wave-sum fan.
// geometry-agnostic like the contact edge EMF — only the curl carries the metric, so
// one bake per (ndim, edge) serves cartesian and spherical 2.5D.
pub(super) type EdgeEmfBuilder = fn(usize, usize, usize) -> symbi_ir::KernelProgram;

pub(super) fn gen_edge_emf_variant(
    out_dir: &str,
    stem: &str,
    builder: EdgeEmfBuilder,
    name_k: u8,
    ndim: u8,
    g1: usize,
    g2: usize,
) {
    let program = builder(ndim as usize, g1, g2);
    emit_gv(
        out_dir,
        &format!("{stem}_{ndim}d_{name_k}"),
        ndim,
        &program,
    );
}

// the RMHD CFL wave-speed map (3D): per-cell max over axes of the quartic
// max(|lambda_-|,|lambda_+|). host applies the CFL condition.
pub(super) fn gen_rmhd_wave_speed_map(out_dir: &str, ndim: u8, geom: Geom) {
    // curved spacetime: the state-dependent fast-magnetosonic bound through the banyuls-font
    // two-velocity transform, shifted to coordinate speeds — the GR counterpart of the flat
    // magnetosonic CFL bound (dt scales with the gas, not the coordinate light cone). the
    // name gains the spacetime slug like every GR kernel.
    if geom.spacetime != Spacetime::Minkowski {
        let name = format!(
            "rmhd_wave_speed_map{}{}_{ndim}d",
            mhd_geom_slug(&geom),
            geom.spacetime_suffix()
        );
        let program = symbi_discretize::gv::rmhd_magnetosonic_cfl_map_gr_gv(
            geom.spacetime,
            geom.coords,
            &geom.spacing,
            &geom.axes,
            ndim as usize,
        );
        emit_gv(out_dir, &name, ndim, &program);
        // the wu 2017 source-admissibility rate folds into the same scratch after this map.
        gen_rmhd_source_cfl_gr(out_dir, ndim, geom.clone());
        gen_rmhd_fofc_project_gr(out_dir, ndim, geom.clone());
        gen_rmhd_constraint_projection(out_dir, ndim, geom);
        return;
    }
    // flat: the radial spacing is a runtime `map_kind` scalar (a log-radial grid selects the
    // geometric-mean CFL-width map in-kernel); encoding it as a kernel-name axis would bake a separate kernel per map.
    let name = format!("rmhd_wave_speed_map{}_{ndim}d", mhd_geom_slug(&geom));
    let program = rmhd_wave_speed_map_gv(geom.coords, &geom.spacing, &geom.axes, ndim as usize);
    emit_gv(out_dir, &name, ndim, &program);
}

// the per-cell exact-quartic wave speeds: prim -> wave_speed_l[d]/wave_speed_r[d] along the
// component each grid axis carries (`axes`); `sfx` names a chart whose axes lift off the identity.
pub(super) fn gen_rmhd_wave_speeds_cell(out_dir: &str, ndim: u8, sfx: &str, axes: &[usize]) {
    let program = rmhd_wave_speeds_cell_gv(ndim as usize, axes);
    emit_gv(
        out_dir,
        &format!("rmhd_wave_speeds_cell{sfx}_{ndim}d"),
        ndim,
        &program,
    );
}

// classical (NMHD) per-cell wave speeds -> wave_speed_l/r, so UCT works for NMHD. geometry-free.
pub(super) fn gen_nmhd_wave_speeds_cell(out_dir: &str, ndim: u8, sfx: &str, axes: &[usize]) {
    let program = nmhd_wave_speeds_cell_gv(ndim as usize, axes);
    emit_gv(
        out_dir,
        &format!("nmhd_wave_speeds_cell{sfx}_{ndim}d"),
        ndim,
        &program,
    );
}

// isothermal (IMHD) per-cell wave speeds -> wave_speed_l/r, so UCT works for IMHD. geometry-free.
pub(super) fn gen_imhd_wave_speeds_cell(out_dir: &str, ndim: u8, sfx: &str, axes: &[usize]) {
    let program = imhd_wave_speeds_cell_gv(ndim as usize, axes);
    emit_gv(
        out_dir,
        &format!("imhd_wave_speeds_cell{sfx}_{ndim}d"),
        ndim,
        &program,
    );
}

// ---- newtonian MHD ---- the non-relativistic ideal-MHD regime. only three
// regime-specific kernels: the algebraic c2p (no iteration -> no current-sheet
// failure), the closed-form-magnetosonic HLLE face flux, and the CFL wave-speed
// map. all constrained-transport kernels (edge EMF, curl, bcell, efield, ghost)
// are shared with RMHD (B evolution is regime-agnostic Faraday) — the NMHD
// substrate reuses the rmhd_* CT kernels instead of re-emitting them here.

// the NMHD c2p: `nmhd_recover` (strip 1/2|B|^2, invert hydro) at S=Gv. branch-free
// algebraic math -> a single straight-line kernel (no IterateInline, unlike RMHD's
// false-position). writes (rho, v_k, p); B passes through (CT-evolved).
pub(super) fn gen_nmhd_c2p(out_dir: &str, ndim: u8) {
    let name = format!("nmhd_c2p_{ndim}d");
    let program = symbi_discretize::gv::nmhd_c2p_gv();
    emit_gv(out_dir, &name, ndim, &program);
}

// the NMHD face flux along sweep `dir` at 3D: theta-MC PLM (Gv stencil) composed with
// `riemann::hlle` at the `NewtonianMhd` regime — the Davis fan speeds are the inline
// closed-form magnetosonic (no per-cell materialization, unlike the RMHD quartic).
// writes the 8 conserved fluxes (D, S_k, nrg, B_k).
pub(super) fn gen_nmhd_face_flux_3d(out_dir: &str, dir: u8) {
    let program = symbi_discretize::gv::nmhd_flux_gv(3, dir, dir as usize);
    emit_gv(out_dir, &format!("nmhd_face_flux_3d_{dir}"), 3, &program);
}

// the NMHD HLLC / HLLD face fluxes (contact-resolving / full 5-wave) along sweep `dir`.
// the HLLD path is the robustness payoff: algebraic c2p + the closed-form 5-wave solver
// keep Orszag-Tang stable. inline wave speeds (no materialized ws_l/ws_r).
pub(super) fn gen_nmhd_hllc_face_flux(out_dir: &str, dir: u8) {
    let program = symbi_discretize::gv::nmhd_hllc_flux_gv(3, dir, dir as usize);
    emit_gv(
        out_dir,
        &format!("nmhd_face_flux_hllc_3d_{dir}"),
        3,
        &program,
    );
}

pub(super) fn gen_nmhd_hlld_face_flux(out_dir: &str, dir: u8) {
    let program = symbi_discretize::gv::nmhd_hlld_flux_gv(3, dir, dir as usize);
    emit_gv(
        out_dir,
        &format!("nmhd_face_flux_hlld_3d_{dir}"),
        3,
        &program,
    );
}

// the NMHD CFL wave-speed map (3D): per-cell max over axes of the exact closed-form
// magnetosonic max(|sl|,|sr|), folded with the geometry inverse-width. one per geometry.
pub(super) fn gen_nmhd_wave_speed_map(out_dir: &str, ndim: u8, geom: Geom) {
    // the MHD geometry slug (mirrors the runtime `mhd_geom_suffix`); the hydro DOF-lift
    // `geom.suffix()` would be wrong here because MHD B is always a 3-vector, so a 2D spherical MHD grid is named "_sph"
    // (the dispatch's request), not the hydro "_sph_swirl". the wave-speed map depends only on
    // the grid-axis geometry, so this is bit-identical to rmhd's map.
    let name = format!("nmhd_wave_speed_map{}_{ndim}d", mhd_geom_slug(&geom));
    let program = nmhd_wave_speed_map_gv(geom.coords, &geom.spacing, &geom.axes, ndim as usize);
    emit_gv(out_dir, &name, ndim, &program);
}

// ---- isothermal MHD kernels (Mignone 2007) -------------------------------------
// same shapes as the NMHD emits but over the no-energy state: c2p writes (rho, v_k)
// only, the face flux writes (D, S_k, B_k) only, and the closure scalar is `cs`.
pub(super) fn gen_imhd_c2p(out_dir: &str, ndim: u8) {
    let name = format!("imhd_c2p_{ndim}d");
    let program = symbi_discretize::gv::imhd_c2p_gv();
    emit_gv(out_dir, &name, ndim, &program);
}

// the isothermal recovery probes: the production recovery with one operand or acceptance condition
// on its status channel each
pub(super) fn gen_imhd_c2p_probes(out_dir: &str) {
    for channel in symbi_discretize::gv::IMHD_C2P_PROBE_CHANNELS {
        let program = symbi_discretize::gv::imhd_c2p_probe_gv(channel);
        emit_gv(out_dir, &format!("imhd_c2p_probe_{channel}_3d"), 3, &program);
    }
}

pub(super) fn gen_imhd_face_flux_3d(out_dir: &str, dir: u8) {
    let program = symbi_discretize::gv::imhd_flux_gv(3, dir, dir as usize);
    emit_gv(out_dir, &format!("imhd_face_flux_3d_{dir}"), 3, &program);
}

pub(super) fn gen_imhd_hlld_face_flux(out_dir: &str, dir: u8) {
    let program = symbi_discretize::gv::imhd_hlld_flux_gv(3, dir, dir as usize);
    emit_gv(
        out_dir,
        &format!("imhd_face_flux_hlld_3d_{dir}"),
        3,
        &program,
    );
}

pub(super) fn gen_imhd_wave_speed_map(out_dir: &str, ndim: u8, geom: Geom) {
    // the MHD geometry slug (mirrors the runtime `mhd_geom_suffix`); the hydro DOF-lift
    // `geom.suffix()` would be wrong here, so a 2D spherical MHD grid is named "_sph" (the dispatch's request), not the
    // hydro "_sph_swirl". bit-identical to rmhd's map for every chart.
    let name = format!("imhd_wave_speed_map{}_{ndim}d", mhd_geom_slug(&geom));
    let program = symbi_discretize::gv::imhd_wave_speed_map_gv(
        geom.coords,
        &geom.spacing,
        &geom.axes,
        ndim as usize,
    );
    emit_gv(out_dir, &name, ndim, &program);
}
