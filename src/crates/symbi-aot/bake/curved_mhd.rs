// =============================================================================
// curved_mhd.rs
//
// build the curved spacetime RMHD stage family.
//
// usage:
//   cargo build -p symbi-aot
// =============================================================================

use super::{
    GeoSource, Geom, Spacetime, emit_gv, fofc_exterior_flag_gv, gen_rmhd_bcell_godunov_euler,
    gen_rmhd_bcell_godunov_rk2, gen_rmhd_wave_speed_map, mhd_geom_slug,
};

// the GRMHD source-admissibility CFL (wu 2017 lambda_S): reads the flux light-cone rate already
// in the scratch and adds the source characteristic rate, folding the source-limited timestep into
// the same reduction. curved spacetime only; mag_from_bcell = false to match the fused godunov
// source (which reads prim.mag). name parallels the wave-speed map.
// the GRMHD admissible-boundary projection: the tier below the conservative source limiter. the
// limiter's reach stops at the boundary of G, since it only scales a source; a state already
// outside G with no source left to scale needs this stage instead — it maps such a cell onto
// partial-G along the segment to the admissible stage-input anchor. the blend touches only the
// hydro slots, so the constrained-transport staggered field is untouched and div(B) survives by
// construction. curved spacetime only.
pub(super) fn gen_rmhd_fofc_project_gr(out_dir: &str, ndim: u8, geom: Geom) {
    assert!(geom.spacetime != Spacetime::Minkowski);
    let name = symbi_discretize::kernel_slug::fofc_project_name(
        "rmhd",
        mhd_geom_slug(&geom),
        geom.spacetime.to_spacetime(),
        ndim as usize,
    );
    let program = symbi_discretize::gv::fofc_project_gr_mhd_gv(
        geom.coords,
        geom.spacetime,
        &geom.spacing,
        &geom.axes,
    );
    emit_gv(out_dir, &name, ndim, &program);
}

// the state-constraint projection: the whole declared family (admissibility + whatever floors and
// ceilings the run configures) enforced by one simultaneous projection onto `G \cap C`. each member's
// parameter is a runtime scalar, so a single baked kernel serves every configuration and a neutral
// value leaves a member declared and applicable yet inert. curved spacetime only.
pub(super) fn gen_rmhd_constraint_projection(out_dir: &str, ndim: u8, geom: Geom) {
    assert!(geom.spacetime != Spacetime::Minkowski);
    let name = format!(
        "rmhd_constraint_projection{}{}_{ndim}d",
        mhd_geom_slug(&geom),
        geom.spacetime_suffix()
    );
    let program = symbi_discretize::gv::constraint_projection_gv(
        geom.coords,
        geom.spacetime,
        &geom.spacing,
        &geom.axes,
    );
    emit_gv(out_dir, &name, ndim, &program);
}

pub(super) fn gen_rmhd_source_cfl_gr(out_dir: &str, ndim: u8, geom: Geom) {
    assert!(geom.spacetime != Spacetime::Minkowski);
    let name = format!(
        "rmhd_source_cfl{}{}_{ndim}d",
        mhd_geom_slug(&geom),
        geom.spacetime_suffix()
    );
    let program = symbi_discretize::gv::rmhd_source_cfl_gr_gv(
        geom.spacetime,
        geom.coords,
        &geom.spacing,
        &geom.axes,
        /* mag_from_bcell = */ false,
    );
    emit_gv(out_dir, &name, ndim, &program);
}

// the GRMHD gas godunov: ncomp = 3 (B is always a 3-vector) with the mhd-style geometry
// slug (the runtime's mhd_geom_suffix — always "_sph", not the hydro DOF-lift "_sph_swirl") and the
// spacetime tag like every GR kernel. GeoSource::Rmhd selects the ideal-MHD
// stress in the covariant contraction; unfused (the geo source reads prim.mag).
pub(super) fn gen_rmhd_godunov_gr(out_dir: &str, ndim: u8, geom: Geom) {
    assert!(geom.spacetime != Spacetime::Minkowski);
    let name = format!(
        "rmhd_godunov_stage{}{}_{ndim}d",
        mhd_geom_slug(&geom),
        geom.spacetime_suffix()
    );
    let program = symbi_discretize::gv::GodunovStage {
        coords: geom.coords,
        spacetime: geom.spacetime,
        spacing: &geom.spacing,
        axes: &geom.axes,
        ndim,
        ncomp: 3,
        has_energy: true,
        source: GeoSource::Rmhd,
        mag_from_bcell: false,
        n_bodies: 0,
        weighted_geo_source: false,
    }.trace(&symbi_source_compile::AdmittedSources::none());
    emit_gv(out_dir, &name, ndim, &program);

    // the fofc replay uses the same conservative flux stage while multiplying only the local
    // metric source by `scratch`. scratch = 0 forms the source-free low-order anchor; the
    // admissible source-ray fraction then replays the identical stage with scratch = theta.
    let weighted_name = format!(
        "rmhd_godunov_stage_pcp{}{}_{ndim}d",
        mhd_geom_slug(&geom),
        geom.spacetime_suffix()
    );
    let program = symbi_discretize::gv::GodunovStage {
        coords: geom.coords,
        spacetime: geom.spacetime,
        spacing: &geom.spacing,
        axes: &geom.axes,
        ndim,
        ncomp: 3,
        has_energy: true,
        source: GeoSource::Rmhd,
        mag_from_bcell: false,
        n_bodies: 0,
        weighted_geo_source: true,
    }.trace(&symbi_source_compile::AdmittedSources::none());
    emit_gv(out_dir, &weighted_name, ndim, &program);

    let theta_name = format!(
        "rmhd_fofc_source_theta{}{}_{ndim}d",
        mhd_geom_slug(&geom),
        geom.spacetime_suffix()
    );
    let program = symbi_discretize::gv::fofc_source_theta_gr_mhd_gv(
        geom.coords,
        geom.spacetime,
        &geom.spacing,
        &geom.axes,
    );
    emit_gv(out_dir, &theta_name, ndim, &program);

    let exterior_name = format!(
        "rmhd_fofc_exterior{}{}_{ndim}d",
        mhd_geom_slug(&geom),
        geom.spacetime_suffix()
    );
    let program =
        fofc_exterior_flag_gv(geom.coords, geom.spacetime, &geom.spacing, &geom.axes);
    emit_gv(out_dir, &exterior_name, ndim, &program);
}

// the GRMHD cons->prim: the metric-aware KKC recovery at the volume-weighted centroid.
// name mirrors the rhd GR c2p (`rmhd_c2p{_schw|_ks}_{ndim}d`).
pub(super) fn gen_rmhd_c2p_gr(out_dir: &str, ndim: u8, max_iters: usize, geom: Geom) {
    let name = format!(
        "rmhd_c2p{}{}_{ndim}d",
        mhd_geom_slug(&geom),
        geom.spacetime_suffix()
    );
    let program = symbi_discretize::gv::rmhd_c2p_gr_gv(
        geom.coords,
        geom.spacetime,
        &geom.spacing,
        &geom.axes,
        max_iters,
    );
    emit_gv(out_dir, &name, ndim, &program);
}

// the GRMHD face flux: RmhdGr valencia U/F. `hlld` selects the metric-generalized MUB09
// five-wave fan (Schwarzschild only — zero shift); false is the fast-magnetosonic-bound HLLE
// fan (+ the kerr-schild shifted fan with the induction transpose). solver slug after face_flux.
pub(super) fn gen_rmhd_face_flux_gr(out_dir: &str, ndim: u8, dir: u8, geom: Geom, hlld: bool) {
    gen_rmhd_face_flux_gr_mode(out_dir, ndim, dir, geom, hlld, false);
}

// the GRMHD face flux (`hlld` / HLLE / `rusanov`). rusanov = the light-cone Lax-Friedrichs fan, the
// FOFC first-order fallback (state-independent maximal speed -> admissibility-preserving).
pub(super) fn gen_rmhd_face_flux_gr_mode(
    out_dir: &str,
    ndim: u8,
    dir: u8,
    geom: Geom,
    hlld: bool,
    rusanov: bool,
) {
    let solver = if rusanov {
        "_rusanov"
    } else if hlld {
        "_hlld"
    } else {
        ""
    };
    let name = format!(
        "rmhd_face_flux{solver}{}{}_{ndim}d_{dir}",
        mhd_geom_slug(&geom),
        geom.spacetime_suffix()
    );
    let program = symbi_discretize::gv::rmhd_flux_gr_gv(
        dir,
        geom.spacetime,
        geom.coords,
        &geom.spacing,
        &geom.axes,
        hlld,
        rusanov,
    );
    emit_gv(out_dir, &name, ndim, &program);
}

// the GRMHD gas-kernel core for one curved-background chart: the covariant gas godunov
// (plus its pcp source-weighted replay, source-theta, and exterior-flag companions), the
// magnetosonic CFL map (plus the source-admissibility rate, the fofc projection, and the
// constraint projection on any curved spacetime), the metric-aware KKC c2p, the per-sweep
// flux trio (fast-magnetosonic HLLE fan, light-cone rusanov FOFC fallback, tetrad-frame
// MUB09 HLLD), and the out-of-plane cell-B flux predictor (euler + rk2). the CT family
// stays per-chart — which edge EMFs exist depends on the chart's staggered complex.
pub(super) fn gen_rmhd_gr_gas_family(out_dir: &str, ndim: u8, geom: &Geom) {
    gen_rmhd_godunov_gr(out_dir, ndim, geom.clone());
    gen_rmhd_wave_speed_map(out_dir, ndim, geom.clone());
    gen_rmhd_c2p_gr(
        out_dir,
        ndim,
        symbi_hydro::c2p_result::C2P_MAX_ITER,
        geom.clone(),
    );
    for dir in 0..ndim {
        gen_rmhd_face_flux_gr(out_dir, ndim, dir, geom.clone(), false);
        gen_rmhd_face_flux_gr_mode(out_dir, ndim, dir, geom.clone(), false, true);
        gen_rmhd_face_flux_gr(out_dir, ndim, dir, geom.clone(), true);
    }
    gen_rmhd_bcell_godunov_euler(out_dir, geom.clone(), ndim);
    gen_rmhd_bcell_godunov_rk2(out_dir, geom.clone(), ndim);
}
