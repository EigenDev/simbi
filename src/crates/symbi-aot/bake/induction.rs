// =============================================================================
// induction.rs
//
// generate cell field updates and edge electric fields.
//
// usage:
//   cargo build -p symbi-aot
// =============================================================================

use super::{
    Coords, Geom, SweepAxis, emit_gv, mhd_geom_slug, rmhd_average_efield_gv,
    rmhd_bcell_from_bface_gv, rmhd_bcell_godunov_euler_gv, rmhd_bcell_godunov_rk2_gv,
    rmhd_ct_curl_2d_sph_gv, rmhd_ct_curl_3d_dir_gv, rmhd_ct_curl_cyl_rphi_gv,
    rmhd_ct_curl_cyl_rz_gv, rmhd_ghost_fill_gv, rmhd_resistive_emf_cyl_rz_gv,
    rmhd_resistive_emf_ortho_gv, rmhd_save_efield_gv,
};

// the RMHD cell-B flux predictor (Euler + RK2): flux-evolve the out-of-plane (non-CT) cell B
// components by the induction-flux divergence, in-place on their bc_{c} slots. the in-plane
// components live on faces and are re-derived by bcell_from_bface, so the predictor leaves them
// alone.
pub(super) fn gen_rmhd_bcell_godunov_euler(out_dir: &str, geom: Geom, ndim: u8) {
    // a fully-gridded chart (3D) carries all three B components on staggered faces, so there is no
    // out-of-plane cell-centered component and the predictor is empty — skip it (godunov_stage elides
    // the dispatch at D == DOF).
    if (0..3).all(|c| geom.axes.contains(&c)) {
        return;
    }
    // the face positions in the divergence measure depend on the spacing map + the spacetime
    // (covariant measure), so those slugs ride the name (empty for uniform/flat — the existing
    // names are unchanged).
    let geo_slug = mhd_geom_slug(&geom); // MHD slug '_sph' for both flat and GR (swirl stays DOF=3 via the macro)
    let name = format!(
        "rmhd_bcell_godunov_euler{}{}_{ndim}d",
        geo_slug,
        geom.spacetime_suffix()
    );
    // ncomp = 3 (B is always a 3-vector); flux-divergence over ndim spatial directions.
    let program = rmhd_bcell_godunov_euler_gv(
        geom.coords,
        geom.spacetime,
        &geom.spacing,
        ndim as usize,
        3,
        &geom.axes,
    );
    emit_gv(out_dir, &name, ndim, &program);
}

pub(super) fn gen_rmhd_bcell_godunov_rk2(out_dir: &str, geom: Geom, ndim: u8) {
    // no out-of-plane component on a fully-gridded chart -> empty predictor; skip (see the euler gen).
    if (0..3).all(|c| geom.axes.contains(&c)) {
        return;
    }
    let geo_slug = mhd_geom_slug(&geom); // MHD slug '_sph' for both flat and GR (swirl stays DOF=3 via the macro)
    let name = format!(
        "rmhd_bcell_godunov_rk2{}{}_{ndim}d",
        geo_slug,
        geom.spacetime_suffix()
    );
    let program = rmhd_bcell_godunov_rk2_gv(
        geom.coords,
        geom.spacetime,
        &geom.spacing,
        ndim as usize,
        3,
        &geom.axes,
    );
    emit_gv(out_dir, &name, ndim, &program);
}

// the RMHD 3D constrained-transport curl B-update along one face axis `dir`
// (per-dir kernel; the reference rmhd_bface_update monomorphized per sweep).
// dB_dir/dt = -curl(E)_dir from the two transverse edge EMFs. in-place on b.
// per-dir because each efield[k] is allocated extended only on its two
// transverse axes, so a combined kernel on the union domain would read oob.
pub(super) fn gen_rmhd_ct_curl_3d_dir(out_dir: &str, dir: u8, geom: Geom) {
    let name = format!("rmhd_ct_curl_3d_{dir}{}", geom.suffix());
    // in-place on b (pointwise read; only the transverse E are stenciled). cartesian uses the
    // uniform id scalars; curvilinear (_sph) the gv orthogonal-curl scale-factor weights.
    let program = rmhd_ct_curl_3d_dir_gv(geom.coords, &geom.spacing, dir as usize);
    emit_gv(out_dir, &name, 3, &program);
}

// the 2.5D cylindrical r-z (axisymmetric) CT curl B-update along in-plane face axis `dir`
// (0 -> B_r, 1 -> B_z), from the single out-of-plane corner EMF E_phi. dir=1 carries the
// (1/r) d_r(r E_phi) metric; dir=0 is flat. name matches the geom_suffix dispatch "_cyl_rz".
pub(super) fn gen_rmhd_ct_curl_cyl_rz(out_dir: &str, dir: u8, geom: &Geom) {
    let program = rmhd_ct_curl_cyl_rz_gv(SweepAxis::new(dir as usize, 2), &geom.spacing);
    // the radial spacing is a runtime `map_kind` scalar; a log-radial grid
    // selects the geometric-mean curl (true face radii) in-kernel, matching the runtime ct_curl.
    emit_gv(
        out_dir,
        &format!("rmhd_ct_curl_2d_{dir}_cyl_rz"),
        2,
        &program,
    );
}

// the 2.5D cylindrical r-z Ohmic resistive edge EMF: adds eta * J_phi to the corner E_phi, where
// J_phi is the mimetic adjoint of the cyl-rz induction curl. single edge (no dir). the radial
// spacing is a runtime map_kind scalar, matching the curl.
pub(super) fn gen_rmhd_resistive_emf_cyl_rz(out_dir: &str, geom: &Geom) {
    let program = rmhd_resistive_emf_cyl_rz_gv(&geom.spacing);
    emit_gv(out_dir, "rmhd_resistive_emf_cyl_rz", 2, &program);
}

// the 2.5D covariant orthogonal-chart Ohmic resistive edge EMF: the dec codifferential (the mimetic
// adjoint of the induction curl) written through the chart's Lamé scale factors, so one builder serves
// every orthogonal chart. `coords` selects the in-plane metric: Cylindrical -> (1, r) for the r-phi
// disk, Spherical -> (1, r) for the r-theta wedge. named by the target chart suffix ("_cyl_rphi" /
// "_sph") so the dispatch's mhd_geom_suffix resolves it.
pub(super) fn gen_rmhd_resistive_emf_ortho(out_dir: &str, coords: Coords, suffix: &str, geom: &Geom) {
    let program = rmhd_resistive_emf_ortho_gv(coords, &geom.spacing);
    emit_gv(
        out_dir,
        &format!("rmhd_resistive_emf{suffix}"),
        2,
        &program,
    );
}

// the 2.5D spherical (r-theta plane) CT curl B-update along in-plane face axis `dir` (0 -> B_r,
// 1 -> B_theta), from the single out-of-plane corner EMF E_phi. dir=0 carries the spherical
// (1/(r sin th)) d_th(sin th .) area metric; dir=1 the (1/r) d_r(r .) metric. name matches the
// geom_suffix dispatch "_sph".
pub(super) fn gen_rmhd_ct_curl_2d_sph(out_dir: &str, dir: u8, geom: &Geom) {
    let program = rmhd_ct_curl_2d_sph_gv(SweepAxis::new(dir as usize, 2), &geom.spacing);
    // the radial spacing is a runtime `map_kind` scalar; a log-radial grid
    // selects the geometric-mean curl (true face radii) in-kernel, matching the runtime ct_curl.
    emit_gv(
        out_dir,
        &format!("rmhd_ct_curl_2d_{dir}_sph"),
        2,
        &program,
    );
}

// the curved-spacetime 2.5D (r, theta) CT trio: the densitized corner EMF (contact assembly
// with per-gather-point alpha sqrt(gamma) + the shift), the densitized-space curl (per-face
// constant w = sqrt(gamma) x coordinate length), and the face->cell interpolation with the
// metric-contracted energy patch. one gen per (spacing, spacetime) instance.
// the GR face->cell interpolation alone (every GR MHD row needs it — the corrector runs at
// any dimension; the edge/curl kernels exist only where CT edges do).
// the full-3D curved-spacetime CT set: the densitized contact corner EMF per edge axis
// (rmhd_edge_emf{st}_3d_{k}, name_k == dir on the identity chart) + the densitized face-B
// curl per face axis (rmhd_ct_curl_3d_{dir}{st}) + the face->cell interpolation. the UCT
// edge families are unbaked at 3D GR (an unbaked name fails loud at dispatch).
pub(super) fn gen_rmhd_ct_gr_3d(out_dir: &str, geom: &Geom) {
    let gs = mhd_geom_slug(geom);
    let st = geom.spacetime_suffix();
    for dir in 0..3usize {
        let program = symbi_discretize::gv::rmhd_edge_emf_gr_3d_gv(
            dir,
            geom.spacetime,
            geom.coords,
            &geom.spacing,
        );
        emit_gv(
            out_dir,
            &format!("rmhd_edge_emf{gs}{st}_3d_{dir}"),
            3,
            &program,
        );
        let program = symbi_discretize::gv::rmhd_ct_curl_3d_gr_dir_gv(
            dir,
            geom.spacetime,
            geom.coords,
            &geom.spacing,
        );
        emit_gv(
            out_dir,
            &format!("rmhd_ct_curl_3d_{dir}{gs}{st}"),
            3,
            &program,
        );
    }
    gen_rmhd_bcell_from_bface_gr(out_dir, 3, geom);
}

pub(super) fn gen_rmhd_bcell_from_bface_gr(out_dir: &str, ndim: u8, geom: &Geom) {
    let name = format!(
        "rmhd_bcell_from_bface{}{}_{ndim}d",
        mhd_geom_slug(geom),
        geom.spacetime_suffix()
    );
    let program = symbi_discretize::gv::rmhd_bcell_from_bface_gr_gv(
        geom.spacetime,
        geom.coords,
        &geom.spacing,
        &geom.axes,
    );
    emit_gv(out_dir, &name, ndim, &program);
}

// the GR-UCT machinery: the per-cell shifted exact-quartic wave speeds (materialized for the edge
// coefficients) + the densitized UCT-HLL corner EMF. one gen per (spacing, spacetime).
// the gr-uct-hlld wave-sum edge EMF (schwarzschild only — zero shift). the per-cell shifted
// wave speeds are shared with the hll-uct bake (rmhd_wave_speeds_cell); this adds only the EMF.
// the out-of-plane physical component of the poloidal CT: the third axis not in the 2D grid
// plane (axes a subset of {0,1,2}). spherical (r,theta)/cartesian (x,y)/disk (R,phi) -> the
// azimuthal-or-vertical slot 2; cylindrical (R,z) -> the toroidal phi slot 1. matches the
// dispatch's `edge.name_k` (the corner EMF's physical component index).
fn gr_ct_out_of_plane(geom: &Geom) -> usize {
    3 - geom.axes[0] - geom.axes[1]
}

pub(super) fn gen_rmhd_gr_uct_hlld(out_dir: &str, geom: &Geom) {
    let gs = mhd_geom_slug(geom);
    let st = geom.spacetime_suffix();
    let ok = gr_ct_out_of_plane(geom);
    let program = symbi_discretize::gv::rmhd_edge_emf_uct_hlld_gr_gv(
        geom.spacetime,
        geom.coords,
        &geom.spacing,
        &geom.axes,
    );
    emit_gv(
        out_dir,
        &format!("rmhd_edge_emf_uct_hlld{gs}{st}_2d_{ok}"),
        2,
        &program,
    );
}

// the per-cell shifted exact-quartic wave speeds on a curved chart -> wave_speed_l/r[d]. two consumers:
// the GR HLL face flux (its davis fan reads the two cells sharing each face) and the GR-UCT edge
// EMF (its corner coefficients). every GR RMHD family that bakes an HLL face flux must bake this,
// or that flux reads the fields' zero initialization and runs with no dissipation.
pub(super) fn gen_rmhd_gr_wave_speeds_cell(out_dir: &str, ndim: u8, geom: &Geom) {
    let gs = mhd_geom_slug(geom);
    let st = geom.spacetime_suffix();
    let program = symbi_discretize::gv::rmhd_wave_speeds_cell_gr_gv(
        geom.spacetime,
        geom.coords,
        &geom.spacing,
        &geom.axes,
    );
    emit_gv(
        out_dir,
        &format!("rmhd_wave_speeds_cell{gs}{st}_{ndim}d"),
        ndim,
        &program,
    );
}

pub(super) fn gen_rmhd_gr_uct(out_dir: &str, geom: &Geom) {
    let gs = mhd_geom_slug(geom);
    let st = geom.spacetime_suffix();
    let ok = gr_ct_out_of_plane(geom);
    gen_rmhd_gr_wave_speeds_cell(out_dir, 2, geom);
    let program = symbi_discretize::gv::rmhd_edge_emf_uct_gr_gv(
        geom.spacetime,
        geom.coords,
        &geom.spacing,
        &geom.axes,
    );
    emit_gv(
        out_dir,
        &format!("rmhd_edge_emf_uct{gs}{st}_2d_{ok}"),
        2,
        &program,
    );
}

/// the full-3D GR UCT family: the per-cell materialized wave speeds + the three edge
/// orientations of the densitized master-form corner EMF (HLL) and the wave-sum HLLD
/// EMF (the sharp Alfven-resolving one). cartesian charts only.
pub(super) fn gen_rmhd_gr_uct_3d(out_dir: &str, geom: &Geom) {
    let gs = mhd_geom_slug(geom);
    let st = geom.spacetime_suffix();
    gen_rmhd_gr_wave_speeds_cell(out_dir, 3, geom);
    for dir in 0..3usize {
        let program = symbi_discretize::gv::rmhd_edge_emf_uct_gr_3d_gv(
            dir,
            geom.spacetime,
            geom.coords,
            &geom.spacing,
        );
        emit_gv(
            out_dir,
            &format!("rmhd_edge_emf_uct{gs}{st}_3d_{dir}"),
            3,
            &program,
        );
        let program = symbi_discretize::gv::rmhd_edge_emf_uct_hlld_gr_3d_gv(
            SweepAxis::new(dir, 3),
            geom.spacetime,
            geom.coords,
            &geom.spacing,
        );
        emit_gv(
            out_dir,
            &format!("rmhd_edge_emf_uct_hlld{gs}{st}_3d_{dir}"),
            3,
            &program,
        );
    }
}

pub(super) fn gen_rmhd_ct_gr(out_dir: &str, geom: &Geom) {
    let gs = mhd_geom_slug(geom);
    let st = geom.spacetime_suffix();
    let ok = gr_ct_out_of_plane(geom);
    let program = symbi_discretize::gv::rmhd_edge_emf_gr_gv(
        geom.spacetime,
        geom.coords,
        &geom.spacing,
        &geom.axes,
    );
    emit_gv(
        out_dir,
        &format!("rmhd_edge_emf{gs}{st}_2d_{ok}"),
        2,
        &program,
    );
    for dir in 0..2usize {
        let program = symbi_discretize::gv::rmhd_ct_curl_2d_sph_gr_gv(
            dir,
            geom.spacetime,
            geom.coords,
            &geom.spacing,
            &geom.axes,
        );
        emit_gv(
            out_dir,
            &format!("rmhd_ct_curl_2d_{dir}{gs}{st}"),
            2,
            &program,
        );
    }
    gen_rmhd_bcell_from_bface_gr(out_dir, 2, geom);
}

// the 2.5D cylindrical r-phi disk CT curl B-update along in-plane face axis `dir` (0 -> B_r,
// 1 -> B_phi), from the single out-of-plane corner EMF E_z. dir=0 carries the (1/r) d_phi metric
// (mirror of r-z's dir=1); dir=1 is flat. name matches the geom_suffix dispatch "_cyl_rphi".
pub(super) fn gen_rmhd_ct_curl_cyl_rphi(out_dir: &str, dir: u8, geom: &Geom) {
    let program = rmhd_ct_curl_cyl_rphi_gv(SweepAxis::new(dir as usize, 2), &geom.spacing);
    // the radial spacing is a runtime `map_kind` scalar; a log-radial grid
    // selects the geometric-mean curl (true face radii) in-kernel, matching the runtime ct_curl.
    emit_gv(
        out_dir,
        &format!("rmhd_ct_curl_2d_{dir}_cyl_rphi"),
        2,
        &program,
    );
}

// the RMHD lattice-map ghost fill (3D): pulls back prim rho/vel/pre + mhd.bcell at the per-axis
// source coord, with vel_sign flips on vel + B. in-place. the gv multi-axis pullback stencil.
pub(super) fn gen_rmhd_ghost_fill(out_dir: &str) {
    let program = rmhd_ghost_fill_gv(3, 3);
    emit_gv(out_dir, "rmhd_ghost_fill_3d", 3, &program);
}

pub(super) fn gen_imhd_ghost_fill(out_dir: &str) {
    let program = symbi_discretize::gv::imhd_ghost_fill_gv(3, 3);
    emit_gv(out_dir, "imhd_ghost_fill_3d", 3, &program);
}

// the RMHD CT face->cell B interpolation + magnetic-energy correction.
// ndim = number of in-plane (face-staggered) B components = grid dim D; the kernel name
// reflects the grid dim. out-of-plane components (2.5D Bz) pass through uninterpolated here.
pub(super) fn gen_rmhd_bcell_from_bface(out_dir: &str, ndim: u8) {
    let program = rmhd_bcell_from_bface_gv(ndim as usize);
    emit_gv(
        out_dir,
        &format!("rmhd_bcell_from_bface_{ndim}d"),
        ndim,
        &program,
    );
}

// isothermal face->cell B: interpolation only, skipping the 1/2|B|^2 energy correction.
pub(super) fn gen_imhd_bcell_from_bface(out_dir: &str, ndim: u8) {
    let program = symbi_discretize::gv::imhd_bcell_from_bface_gv(ndim as usize);
    emit_gv(
        out_dir,
        &format!("imhd_bcell_from_bface_{ndim}d"),
        ndim,
        &program,
    );
}

// the RMHD RK2 edge-EMF save (e_n = e, pointwise copy; out-of-place) and time-average
// (e = 0.5*(e + e_n), in-place on e). single-field 3D gv kernels; the KernelSet calls each
// once per edge axis (save also reused for the bcell^n snapshot — a generic 2-buffer copy).
// pointwise copies, but the emitted kernel's index ABI is per-ndim — the device save/avg
// (efield RK2 + the bcell^n snapshot copy) must launch the `_{ndim}d` instance matching the
// field's dimensionality, else a 3d kernel on a 2d field reads a garbage 3rd stride (oob).
pub(super) fn gen_rmhd_save_efield(out_dir: &str, ndim: u8) {
    let program = rmhd_save_efield_gv();
    emit_gv(
        out_dir,
        &format!("rmhd_save_efield_{ndim}d"),
        ndim,
        &program,
    );
}

pub(super) fn gen_rmhd_average_efield(out_dir: &str, ndim: u8) {
    let program = rmhd_average_efield_gv();
    emit_gv(
        out_dir,
        &format!("rmhd_average_efield_{ndim}d"),
        ndim,
        &program,
    );
}
