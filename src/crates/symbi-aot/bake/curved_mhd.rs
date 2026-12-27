// =============================================================================
// curved_mhd.rs
//
// build the curved spacetime RMHD stage family.
//
// usage:
//   cargo build -p symbi-aot
// =============================================================================

use super::godunov::emit_gr_mhd;
use symbi_discretize::{GrMhdFan, rmhd_flux_gr_gv};
use super::{
    Geom, Spacetime, emit_gv, fofc_exterior_flag_gv, gen_rmhd_bcell_godunov, gen_rmhd_wave_speed_map, mhd_geom_slug,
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

// the replay scales the metric source alone. the limiter computes the
// local fraction from the anchor and the full stage.
fn gen_replay_weights(out_dir: &str, geom: &Geom) {
    let ndim = geom.axes.len() as u8;
    let theta_name = format!(
        "rmhd_fofc_source_theta{}{}_{ndim}d",
        mhd_geom_slug(geom),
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
        mhd_geom_slug(geom),
        geom.spacetime_suffix()
    );
    let program =
        fofc_exterior_flag_gv(geom.coords, geom.spacetime, &geom.spacing, &geom.axes);
    emit_gv(out_dir, &exterior_name, ndim, &program);
}

// the GRMHD cons->prim: the metric-aware KKC recovery at the volume-weighted centroid.
// name mirrors the rhd GR c2p (`rmhd_c2p{_schw|_ks}_{ndim}d`).
fn gen_rmhd_c2p_gr(out_dir: &str, ndim: u8, max_iters: usize, geom: &Geom) {
    let name = format!(
        "rmhd_c2p{}{}_{ndim}d",
        mhd_geom_slug(geom),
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

/// all fans feed both the ordinary stage and the weighted source replay.
/// the one-dimensional row also supplies wave speeds for the HLLE fan.
/// higher dimensions share that pass with UCT.
pub(super) fn gen_rmhd_gr_gas_family(out_dir: &str, geom: &Geom) {
    let ndim = geom.axes.len() as u8;
    let stage = emit_gr_mhd(out_dir, geom);
    gen_replay_weights(out_dir, geom);
    gen_rmhd_wave_speed_map(out_dir, ndim, geom.clone());
    if ndim == 1 {
        super::gen_rmhd_gr_wave_speeds_cell(out_dir, ndim, geom);
    }
    gen_rmhd_c2p_gr(out_dir, ndim, symbi_hydro::c2p_result::C2P_MAX_ITER, geom);
    let chart = mhd_geom_slug(geom);
    let st = geom.spacetime_suffix();
    for dir in 0..ndim {
        for fan in [GrMhdFan::Hlle, GrMhdFan::Rusanov, GrMhdFan::Hlld] {
            let solver = match fan {
                GrMhdFan::Hlle => "",
                GrMhdFan::Rusanov => "_rusanov",
                GrMhdFan::Hlld => "_hlld",
            };
            let name = format!("rmhd_face_flux{solver}{chart}{st}_{ndim}d_{dir}");
            let face = rmhd_flux_gr_gv(&stage.layout, dir, fan);
            stage.emit_face(out_dir, &name, dir, face);
        }
    }
    gen_rmhd_bcell_godunov(out_dir, geom);
}
