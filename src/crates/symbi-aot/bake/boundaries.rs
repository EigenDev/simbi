// =============================================================================
// boundaries.rs
//
// build ghost fills and geometry probes.
//
// usage:
//   cargo build -p symbi-aot
// =============================================================================

use super::{
    Coords, GeoSource, Geom, MAX_SOURCE_BODIES, Spacetime, Spacing, coords_suffix, emit_gv,
    geometric_momentum_source_probe_gv, geometry_probe_gv, godunov_mass_gv,
    inertial_momentum_probe_gv, iso_ghost_fill_gv, iso_wave_speed_map_gv, neumann_ghost_fill_gv,
    robin_ghost_fill_gv, wb_ghost_fill_gv,
};

// the lattice-map pullback ghost fill: read prim at the per-axis
// integer source coord (periodic/reflect/outflow on a runtime map_type), write at
// the cell, with vel_sign per momentum component. in-place (write path == input
// path). dimension-generic; codegen instantiates the 1D kernel here.
// the balance-aware ghost fill: velocity mirrors, (rho, p) extend along the local isentrope
// to the ghost's potential. per chart, like every balance-carrying kernel: the potential is
// evaluated at chart positions through the cartesian embedding.
pub(super) fn gen_wb_ghost_fill(out_dir: &str, ndim: u8, coords: Coords) {
    let g = Geom::identity(coords, ndim);
    let name = format!("wb_ghost_fill{}_{ndim}d", coords_suffix(coords));
    let program = wb_ghost_fill_gv(
        ndim as usize,
        g.ncomp as usize,
        &g.axes,
        MAX_SOURCE_BODIES,
        coords,
    );
    emit_gv(out_dir, &name, ndim, &program);
}

pub(super) fn gen_iso_ghost_fill(out_dir: &str, ndim: u8, geom: Geom) {
    let name = format!("iso_ghost_fill{}_{ndim}d", geom.suffix());
    let program = iso_ghost_fill_gv(ndim as usize, geom.ncomp as usize, &geom.axes);
    emit_gv(out_dir, &name, ndim, &program);
}

// the neumann / robin gradient-boundary ghost fills: the prescribed-gradient / mixed-condition
// members of the ghost-fill family. reuse the outflow edge source coord, then apply the per-variable
// `symbi_hydro::boundary_term` lift with the outward edge->ghost centroid distance computed in-kernel
// (hence the spacing-aware face positions). baked with `has_energy = true` (the rho/vel/pre 3-field
// fill, matching `iso_ghost_fill`), shared across the hydro regimes; the gradient-boundary pass binds
// the per-variable coefficients as string-keyed spec scalars.
pub(super) fn gen_neumann_ghost_fill(out_dir: &str, ndim: u8, geom: Geom) {
    let name = format!("neumann_ghost_fill{}_{ndim}d", geom.suffix());
    let program =
        neumann_ghost_fill_gv(ndim as usize, geom.ncomp as usize, true, &geom.spacing);
    emit_gv(out_dir, &name, ndim, &program);
}

pub(super) fn gen_robin_ghost_fill(out_dir: &str, ndim: u8, geom: Geom) {
    let name = format!("robin_ghost_fill{}_{ndim}d", geom.suffix());
    let program = robin_ghost_fill_gv(ndim as usize, geom.ncomp as usize, true, &geom.spacing);
    emit_gv(out_dir, &name, ndim, &program);
}

// the spinning-kerr ghost fill: the swirl prim pullback with the azimuthal ghost copied
// through the angular-momentum variable w = v^phi + (gamma_{r phi}/gamma_{phi phi}) v^r, so
// frame-dragging (w = 0) states stay on the dragging manifold at the ghost's own (r, theta).
// evaluates the metric at both the ghost and source centroids, so it carries the spacing
// suffix (face positions) + the mass/spin scalars; baked only for the kerr spacetime.
pub(super) fn gen_rhd_kerr_ghost_fill(out_dir: &str, geom: Geom) {
    assert!(
        geom.spacetime == Spacetime::KerrKS && geom.ncomp == 3,
        "the kerr ghost fill is swirl-only"
    );
    let name = format!(
        "rhd_ghost_fill{}{}_2d",
        geom.suffix(),
        geom.spacetime_suffix()
    );
    let program = symbi_discretize::gv::rhd_kerr_ghost_fill_gv(&geom.spacing);
    emit_gv(out_dir, &name, 2, &program);
}

// the spinning-kerr RMHD ghost fill: the velocity w = v^phi + q v^r copy plus the cell-B, whose
// out-of-plane B^phi rides the same dragging manifold via w_B = B^phi + q B^r. no geom-suffix (the
// MHD ghost dispatch keys on the spacetime tag only). kerr-only.
pub(super) fn gen_rmhd_kerr_ghost_fill(out_dir: &str, geom: &Geom) {
    assert!(
        geom.spacetime == Spacetime::KerrKS,
        "the rmhd kerr ghost fill is kerr-only"
    );
    let name = format!("rmhd_ghost_fill{}_2d", geom.spacetime_suffix());
    let program = symbi_discretize::gv::rmhd_kerr_ghost_fill_gv(&geom.spacing);
    emit_gv(out_dir, &name, 2, &program);
}

// curvilinear: the spherical mass-law godunov — `rho_new = rho - dt*div(F)` with the
// analytic area-weighted divergence `(1/V)(F_hi*A_hi - F_lo*A_lo)` from the gv `cell_geometry_gv`.
// a host test extracts div = -rho_new (rho=0, dt=1) and bit-diffs it against the analytic
// spherical-shell formula.
pub(super) fn gen_godunov_mass_sph_1d(out_dir: &str) {
    let g = Geom::sph(1);
    let program = godunov_mass_gv(g.coords, &g.spacing, &g.axes, 1);
    emit_gv(out_dir, "godunov_mass_sph_1d", 1, &program);
}

// curvilinear: the centrifugal/coriolis inertial momentum source on a 2D spherical
// grid (single theta cell -> isolates the radial centrifugal). regime-agnostic via the
// conserved momentum: a host test sets cons.mom (= rho v Newtonian, or rho h W^2 v for
// RHD) + v_r, v_theta and checks s_0 = mom_theta*v_theta/r_c (centrifugal), s_1 =
// -mom_r*v_theta/r_c (coriolis), r_c the volume-weighted radial centroid.
pub(super) fn gen_inertial_momentum_probe_sph_2d(out_dir: &str) {
    let program = inertial_momentum_probe_gv(Coords::Spherical, &[Spacing::Uniform; 2], 2);
    emit_gv(out_dir, "inertial_momentum_sph_2d", 2, &program);
}

// curvilinear: the iso CFL wave-speed map on a log-spaced spherical radial grid.
// the per-cell physical inverse width 1/(h_r*dr_i) tracks the growing log zones
// (h_r=1, dr_i grows), so a host test (v=0) checks lambda[i] = cs/dr_i per cell — not
// the single uniform inv_dx. proves the metric-correct per-cell CFL length.
pub(super) fn gen_iso_wave_speed_map_sph_log_1d(out_dir: &str) {
    let geom = Geom::sph(1).with_spacing(vec![Spacing::Log]);
    let program = iso_wave_speed_map_gv(geom.coords, &geom.spacing, &geom.axes, 1, 1);
    emit_gv(out_dir, "iso_wave_speed_map_sph_log_1d", 1, &program);
}

// P3b (curvilinear, RMHD): the full relativistic-MHD geometric momentum source on a 3D
// spherical grid via the RMHD adapter onto the regime-generic builder — total-pressure
// source + gas inertial (wgam2 v^2) + magnetic tension (-bmu^2). a host test checks the
// radial source s_0 against the analytic ptot*3(r_h^2-r_l^2)/(r_h^3-r_l^3) +
// [wgam2(vt^2+vp^2) - (bmu_t^2+bmu_p^2)]/r_c (theta symmetric about pi/2 -> cot=0).
pub(super) fn gen_rmhd_geometric_source(out_dir: &str, geom: Geom) {
    // the gv full source via gv_geometric_source(Rmhd): total-pressure + gas inertial (wgam2 v^2)
    // + magnetic tension (-bmu^2), the same coord-generic path the rmhd curvilinear godunov uses.
    // emitted per curvilinear geometry (spherical + cylindrical) for the host cross-check; the
    // production source is fused into the rmhd godunov_stage; this standalone probe exists only for the host cross-check.
    let program = geometric_momentum_source_probe_gv(
        geom.coords,
        &geom.spacing,
        &geom.axes,
        3,
        3,
        GeoSource::Rmhd,
    );
    assert!(
        program
            .kernel()
            .field_inputs()
            .iter()
            .any(|(_, rt)| rt.name() == "prim.mag[0]"),
        "RMHD source must read the magnetic field (the four-vector tension)"
    );
    let name = format!("rmhd_geometric_source{}_3d", geom.suffix());
    emit_gv(out_dir, &name, 3, &program);
}

// the geometry-algebra probe (curvilinear): write the per-cell inverse
// volume + dir-0 face areas + dir-0 volume-weighted centroid, computed from the index via the
// gv metric (`cell_geometry_gv`). a host test bit-diffs these against the analytic formulas
// (incl. log spacing) — so the gv geometry foundation is validated against analytic before the
// curvilinear godunov + geometric source build on it.
pub(super) fn gen_geometry_probe(out_dir: &str, ndim: u8, coords: Coords, spacing: &[Spacing], name: &str) {
    let program = geometry_probe_gv(coords, spacing, ndim as usize);
    emit_gv(out_dir, name, ndim, &program);
}
