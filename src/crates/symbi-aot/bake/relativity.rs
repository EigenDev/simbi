// =============================================================================
// relativity.rs
//
// generate relativistic recovery and speed kernels.
//
// usage:
//   cargo build -p symbi-aot
// =============================================================================

use super::godunov::emit_gr_hydro;
use symbi_discretize::rhd_flux_gr_gv;
use super::{Coords, EosArm, Geom, Spacetime, emit_gv, rhd_wave_speed_map_gv};

// the RHD (special-relativistic) cons->prim: the first iterative c2p. the
// relativistic pressure is a root of a 1D equation found by a fixed-bound masked
// Newton (`operators::iterate`, `max_iters` baked at codegen); rho/vel/Lorentz
// follow algebraically. proves the substrate emits a compilable iterative kernel
// — the deep iterate lowers in linear time via the DAG-preserving lowering
// where `as_op` would have exploded. pointwise, D-generic.
pub(super) fn gen_rhd_c2p(out_dir: &str, ndim: u8, max_iters: usize, eos: EosArm) {
    let name = format!("rhd_c2p{}_{ndim}d", eos.suffix());
    // built from symbi-hydro's branch-free `rhd_recover` at S=Gv — the single-source
    // physics (the iterative relativistic c2p; the Newton lowers to one IterateInline).
    // rhd c2p is cartesian-only + ncomp==ndim (no cyl r-z swirl rhd), so this is the
    // only rhd c2p path. max_iters bakes the fixed Newton count.
    let program = gv_dim!(ndim, symbi_discretize::gv::rhd_c2p_gv, max_iters, eos);
    emit_gv(out_dir, &name, ndim, &program);
}

// the RHD face flux: reconstruction + the canonical HLLE with relativistic
// U(prim)/F(U)/wave speeds (symbi_discretize::rhd_hlle_flux). mass + momentum +
// energy (D, S_k, tau). same structure as the adiabatic flux; only the physics
// (Lorentz factor, relativistic enthalpy + sound speed + characteristic speeds)
// differs. dimension-generic; codegen instantiates the sweep-0 1D kernel here.
pub(super) fn gen_rhd_face_flux(out_dir: &str, ndim: u8, dir: u8, eos: EosArm) {
    let name = format!("rhd_face_flux{}_{ndim}d_{dir}", eos.suffix());
    // the gv single-source physics: PLM reconstruction (Gv stencil) composed with
    // symbi-hydro's `riemann::hlle` at the `Rhd` regime (relativistic U/F/wave speeds),
    // traced at S=Gv — replacing the `rhd_hlle_flux` Expr builder + `rhd_side`. rhd flux
    // is cartesian-only + ncomp == ndim (no cyl r-z rhd), so this is the only rhd flux
    // path. numerically equivalent within ULP.
    let program = gv_dim!(ndim, symbi_discretize::gv::rhd_flux_gv, dir, eos);
    emit_gv(out_dir, &name, ndim, &program);
}

// the RHD cons->prim on a curved spatial metric — the Valencia covariant recovery (`|S|^2 =
// gamma^{ij} S_i S_j`, contravariant `v^i = gamma^{ij} S_j/(...)`) with gamma(r) evaluated at the
// cell centroid. baked per (spacetime, spacing) on the GR path; 1D radial (angular GR not baked).
// name carries the spacetime slug (`rhd_c2p{_schw|_ks}_1d`) so the runtime select matches; the
// radial spacing is a runtime `map_kind` scalar; encoding it as a kernel-name axis would bake a separate kernel per map. depends on the radial grid
// (centroid), so it carries the same schwarzschild_mass + x_lo_0/dx_0 scalars the GR wavespeed/
// godunov use.
/// the chart/DOF tag for the GR c2p + face-flux kernel names, which historically encoded the
/// coordinate chart only through the spherical-swirl DOF lift. the spherical swirl (ncomp > naxes)
/// rides `geom.suffix()` (`_sph_swirl`); the cartesian GR chart rides an explicit `_cart` (distinct
/// from the implicit spherical default, which stays untagged so the validated spherical GR kernels
/// keep their names + dispatch); every other case is untagged. the runtime dispatch mirrors this.
fn gr_chart_dof_tag(geom: &Geom) -> &'static str {
    symbi_discretize::kernel_slug::gr_chart_dof_tag(
        geom.coords.to_geometry(),
        geom.spacetime.to_spacetime(),
        geom.ncomp as usize,
        geom.axes.len(),
    )
}

fn gen_rhd_c2p_gr(out_dir: &str, ndim: u8, max_iters: usize, geom: Geom) {
    // the chart/DOF tag: the spherical swirl (ncomp > naxes) rides geom.suffix(); the cartesian GR
    // chart rides an explicit `_cart` (distinct from the implicit spherical default, which stays
    // untagged so the validated spherical kernels keep their names); every other case is untagged.
    let lift = gr_chart_dof_tag(&geom);
    let name = format!("rhd_c2p{lift}{}_{ndim}d", geom.spacetime_suffix());
    // the const parameter is the momentum DOF (geom.ncomp); the grid dimension rides geom.axes.
    let program = gv_dim!(
        geom.ncomp,
        symbi_discretize::gv::rhd_c2p_gr_gv,
        geom.coords,
        geom.spacetime,
        &geom.spacing,
        &geom.axes,
        max_iters,
    );
    emit_gv(out_dir, &name, ndim, &program);
}

/// each sweep and its light-cone fallback supply the same densitized
/// currents to the update. the chart tag includes any momentum lift.
pub(super) fn gen_rhd_gr_family(out_dir: &str, geom: Geom) {
    let ndim = geom.axes.len() as u8;
    let stage = emit_gr_hydro(out_dir, &geom);
    gen_rhd_wave_speed_map(out_dir, ndim, geom.clone());
    gen_rhd_c2p_gr(out_dir, ndim, 20, geom.clone());
    let lift = gr_chart_dof_tag(&geom);
    let st = geom.spacetime_suffix();
    for dir in 0..ndim {
        for rusanov in [false, true] {
            let solver = if rusanov { "_rusanov" } else { "" };
            let name = format!("rhd_face_flux{solver}{lift}{st}_{ndim}d_{dir}");
            let face = rhd_flux_gr_gv(&stage.layout, dir, rusanov);
            stage.emit_face(out_dir, &name, dir, face);
        }
    }
}

// the GR-hydro source-admissibility CFL (wu 2017 lambda_S): reads the flux light-cone rate in the
// scratch and adds the geodesic source rate. curved spacetime, DOF == D only. name parallels the
// wave-speed map so the runtime cfl builds the matching string.
fn gen_rhd_source_cfl_gr(out_dir: &str, ndim: u8, geom: Geom) {
    assert!(geom.spacetime != Spacetime::Minkowski);
    let name = format!(
        "rhd_source_cfl{}{}_{ndim}d",
        geom.suffix(),
        geom.spacetime_suffix()
    );
    let program = symbi_discretize::gv::rhd_source_cfl_gr_gv(
        geom.spacetime,
        geom.coords,
        &geom.spacing,
        &geom.axes,
        geom.ncomp as usize,
    );
    emit_gv(out_dir, &name, ndim, &program);
}

// the FOFC admissible-boundary projection (the provable freeze replacement): blends an inadmissible
// spliced first-order cell toward the admissible stage-input anchor exactly onto partial-G. curved
// spacetime only; name parallels the source-CFL so the fofc dispatch builds the matching string.
fn gen_rhd_fofc_project_gr(out_dir: &str, ndim: u8, geom: Geom) {
    assert!(geom.spacetime != Spacetime::Minkowski);
    let name = symbi_discretize::kernel_slug::fofc_project_name(
        "rhd",
        geom.suffix(),
        geom.spacetime.to_spacetime(),
        ndim as usize,
    );
    let program = symbi_discretize::gv::fofc_project_gr_gv(
        geom.coords,
        geom.spacetime,
        &geom.spacing,
        &geom.axes,
        geom.ncomp as usize,
    );
    emit_gv(out_dir, &name, ndim, &program);
}

pub(super) fn gen_rhd_hllc_plus_face_flux(out_dir: &str, ndim: u8, dir: u8, eos: EosArm) {
    let name = format!("rhd_face_flux_hllc_plus{}_{ndim}d_{dir}", eos.suffix());
    let program = gv_dim!(ndim, symbi_discretize::gv::rhd_hllc_plus_flux_gv, dir, eos);
    emit_gv(out_dir, &name, ndim, &program);
}

pub(super) fn gen_rhd_hllc_face_flux(out_dir: &str, ndim: u8, dir: u8, eos: EosArm) {
    let name = format!("rhd_face_flux_hllc{}_{ndim}d_{dir}", eos.suffix());
    let program = gv_dim!(ndim, symbi_discretize::gv::rhd_hllc_flux_gv, dir, eos);
    emit_gv(out_dir, &name, ndim, &program);
}

// the RHD CFL wave-speed map: per-cell max(|lambda_-|, |lambda_+|), the
// relativistic 1D characteristic speeds. like the iso map but the relativistic
// closed form (no inv_dx baked); the host folds max + cfl_from_smax(s_max,cfl,dx).
pub(super) fn gen_rhd_wave_speed_map(out_dir: &str, ndim: u8, geom: Geom) {
    gen_rhd_wave_speed_map_eos(out_dir, ndim, geom, EosArm::IdealGamma)
}

pub(super) fn gen_rhd_wave_speed_map_eos(out_dir: &str, ndim: u8, geom: Geom, eos: EosArm) {
    assert!(
        eos == EosArm::IdealGamma || geom.spacetime == Spacetime::Minkowski,
        "the taub-mathews wave-speed map is baked for the flat chart only"
    );
    let name = format!(
        "rhd_wave_speed_map{}{}{}_{ndim}d",
        eos.suffix(),
        geom.suffix(),
        geom.spacetime_suffix()
    );
    // spinning kerr uses the coordinate light-cone map (state-independent; the theta-dependent
    // lapse + non-diagonal gamma^{rr} break the radial-only backgrounds' factored BF form).
    // the spherical swirl keeps its dedicated (r, theta) instance; the cartesian kerr chart
    // rides the generic light-cone map below (full-position metric, shift on every axis).
    let program = if geom.spacetime == Spacetime::KerrKS && geom.coords == Coords::Spherical {
        symbi_discretize::gv::kerr_wave_speed_map_gv(
            geom.coords,
            &geom.spacing,
            &geom.axes,
            ndim as usize,
        )
    } else if geom.coords != Coords::Spherical && geom.spacetime != Spacetime::Minkowski {
        // non-spherical GR (cartesian, cylindrical): the non-diagonal gamma + multi-axis shift break
        // the radial-only factored Banyuls-Font form; the state-independent coordinate light-cone map
        // is the generic CFL bound (the light speed brackets every fluid characteristic).
        symbi_discretize::gv::gr_light_cone_wave_speed_map_gv(
            geom.spacetime,
            geom.coords,
            &geom.spacing,
            &geom.axes,
            ndim as usize,
        )
    } else {
        rhd_wave_speed_map_gv(
            geom.coords,
            geom.spacetime,
            &geom.spacing,
            &geom.axes,
            ndim as usize,
            geom.ncomp as usize,
            eos,
        )
    };
    emit_gv(out_dir, &name, ndim, &program);
    // the wu 2017 source-admissibility rate folds into the same scratch after this map (every curved
    // background — DOF == D and the swirl DOF-lift, where GR-hydro FOFC is active).
    if geom.spacetime != Spacetime::Minkowski {
        gen_rhd_source_cfl_gr(out_dir, ndim, geom.clone());
        gen_rhd_fofc_project_gr(out_dir, ndim, geom);
    }
}
