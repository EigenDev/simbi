// =============================================================================
// gas.rs
//
// build gas fluxes and updates from reconstruction and EOS choices.
//
// usage:
//   cargo build -p symbi-aot
// =============================================================================

use super::{
    Coords, EosArm, FaceMotion, GeoSource, Geom, MAX_SOURCE_BODIES, Recon, Spacetime,
    coords_suffix, emit_gv, fofc_copy_gv, fofc_select_gv, fofc_splice_gv,
    gen_rhd_wave_speed_map, gen_rhd_wave_speed_map_eos, iso_wave_speed_map_gv, mhd_geom_slug,
    snapshot_gv, state_finite_probe_gv,
};

// the curvilinear geometric momentum source the godunov binds, by regime prefix: RMHD's
// magnetic-tension-aware source via prim+bcell, else the hydro pressure+inertial source
// via cons.mom (no-op for Cartesian).
fn geo_source(prefix: &str) -> GeoSource {
    match prefix {
        "rmhd" => GeoSource::Rmhd,
        "nmhd" => GeoSource::NewtonianMhd,
        "imhd" => GeoSource::IsothermalMhd,
        "adiabatic_azimuthal_source_control" => GeoSource::HydroAzimuthalSourceControl,
        _ => GeoSource::Hydro {
            inertial: matches!(prefix, "iso" | "adiabatic" | "rhd"),
        },
    }
}

// the single godunov emit chokepoint for both fused / unfused variants. one
// `{prefix}_godunov_stage{geom_suffix}_{D}d` kernel takes the SSP Shu-Osher convex
// coefficients `(a0, ac)` as runtime scalars, keeping the integrator stage a runtime
// parameter rather than a codegen axis, so the same kernel serves forward-Euler,
// SSP-RK2, and SSP-RK3 (the driver feeds the per-stage coefficients). `fused = None`
// emits the plain kernel; `fused = Some((slug, admitted))` adds the `_with_{slug}` infix
// and splices the admitted sources into the forward-Euler operator. one helper covers the
// cross-product — (fused x regime x ndim x geometry) is data, with zero copy-paste.
pub(super) fn gen_godunov_stage(
    out_dir: &str,
    ndim: u8,
    prefix: &str,
    has_energy: bool,
    geom: Geom,
    fused: Option<(&str, &symbi_source_compile::AdmittedSources)>,
) {
    let suffix_with = fused
        .map(|(slug, _)| format!("_with_{slug}"))
        .unwrap_or_default();
    // MHD (rmhd/nmhd/imhd) on a flat background uses the mhd geometry slug ("_sph" for spherical),
    // matching the runtime mhd_geom_suffix; the GR-hydro swirl (rhd) keeps geom.suffix()
    // ("_sph_swirl"), and GR MHD goes through gen_rmhd_godunov_gr (hardcoded "_sph").
    let geo_slug =
        if matches!(prefix, "rmhd" | "nmhd" | "imhd") && geom.spacetime == Spacetime::Minkowski {
            mhd_geom_slug(&geom)
        } else {
            geom.suffix()
        };
    let name = format!(
        "{prefix}_godunov_stage{suffix_with}{}{}_{ndim}d",
        geo_slug,
        geom.spacetime_suffix()
    );
    let no_sources = symbi_source_compile::AdmittedSources::none();
    let sources: &symbi_source_compile::AdmittedSources = match fused {
        Some((_, s)) => s,
        None => &no_sources,
    };
    let program = symbi_discretize::gv::GodunovStage {
        coords: geom.coords,
        spacetime: geom.spacetime,
        spacing: &geom.spacing,
        axes: &geom.axes,
        ndim,
        ncomp: geom.ncomp as usize,
        has_energy,
        source: geo_source(prefix),
        mag_from_bcell: false,
        n_bodies: 0,
        weighted_geo_source: false,
    }.trace(sources);
    emit_gv(out_dir, &name, ndim, &program);
}

// the immersed-body source fused into the godunov stage. the shared body
// operator applies the finite gravity kick and exact-exponential drain directly
// to the combined stage state, matching the standalone device pass.
pub(super) fn gen_godunov_with_body_source(
    out_dir: &str,
    ndim: u8,
    prefix: &str,
    has_energy: bool,
    geom: Geom,
) {
    let name = format!(
        "{prefix}_godunov_stage_with_body_source{}_{ndim}d",
        geom.suffix()
    );
    let program = symbi_discretize::gv::GodunovStage {
        coords: geom.coords,
        spacetime: symbi_discretize::Spacetime::Minkowski,
        spacing: &geom.spacing,
        axes: &geom.axes,
        ndim,
        ncomp: geom.ncomp as usize,
        has_energy,
        source: geo_source(prefix),
        mag_from_bcell: false,
        n_bodies: MAX_SOURCE_BODIES,
        weighted_geo_source: false,
    }.trace(&symbi_source_compile::AdmittedSources::none());
    emit_gv(out_dir, &name, ndim, &program);
}

// the standalone additive source kernel `{prefix}_source_with_{slug}{geom}_{D}d`: `cons += dt*S`
// for the spec family, as a separate per-stage pass (the general source executor). same splice as
// the fused godunov, minus the flux/combine — so plain godunov + this pass is an exact
// decomposition of the fused stage. the driver passes dt = ac*dt.
pub(super) fn gen_source_apply(
    out_dir: &str,
    ndim: u8,
    prefix: &str,
    has_energy: bool,
    geom: Geom,
    slug: &str,
    sources: &symbi_source_compile::AdmittedSources,
) {
    let name = format!("{prefix}_source_with_{slug}{}_{ndim}d", geom.suffix());
    let program = symbi_discretize::gv::source_apply_gv(
        geom.coords,
        &geom.spacing,
        &geom.axes,
        ndim,
        geom.ncomp as usize,
        has_energy,
        sources,
    );
    emit_gv(out_dir, &name, ndim, &program);
}

// the isothermal face flux — reconstruction composed with the one
// canonical HLLE (symbi_discretize::iso_hlle_flux). dimension-generic: it loops
// the momentum components internally; codegen instantiates one kernel per (ndim,
// sweep dir) — the reconstruction axis `dir` is baked into the kernel instance.
pub(super) fn gen_iso_face_flux(out_dir: &str, ndim: u8, dir: u8) {
    let name = format!("iso_face_flux_{ndim}d_{dir}");
    // the gv single-source physics: PLM reconstruction (Gv stencil) composed with
    // symbi-hydro's `riemann::hlle` at the `IsoNewtonian` regime — the pure iso (constant
    // cs, p=cs^2*rho recomputed from rho, prim.pre skipped, no energy flux),
    // replacing the `iso_hlle_flux` Expr builder. cartesian-only + ncomp == ndim.
    let program = gv_dim!(ndim, symbi_discretize::gv::iso_flux_gv, dir);
    emit_gv(out_dir, &name, ndim, &program);
}

// the adiabatic face flux: hlle_flux with the energy component (mass + momentum +
// energy). same EOS-generic body as the iso flux, plus E = p/(gamma-1)+0.5*rho|v|^2
// and F_E = (E+p)*vn.
pub(super) fn gen_adiabatic_face_flux(out_dir: &str, ndim: u8, dir: u8, geom: Geom, recon: Recon, motion: FaceMotion) {
    let name = symbi_discretize::kernel_slug::FaceFluxName {
        prefix: "adiabatic",
        recon: recon.suffix(),
        geom: geom.suffix(),
        motion: motion.suffix(),
        ndim: ndim as usize,
        dir: dir as usize,
        ..Default::default()
    }
    .build();
    // the cartesian adiabatic face flux is the gv single-source physics: PLM reconstruction
    // (a Gv stencil via field_shifted) composed with symbi-hydro's `riemann::hlle` at S=Gv
    // (adiabatic_flux_gv) — replacing the hand-written hlle_flux Expr builder + its
    // per-component U/F. ncomp == ndim == D, sweep coordinate == grid axis `dir`. cyl r-z
    // (ncomp != ndim, non-identity axes) stays on the Expr builder below until the gv flux
    // generalizes over ncomp + the axes mapping (the c2p pattern). numerically equiv (ULP).
    let program = if geom.ncomp == ndim {
        assert!(geom.coords == Coords::Cartesian, "the DOF == D adiabatic face flux is baked on the cartesian chart");
        gv_dim!(ndim, symbi_discretize::gv::adiabatic_flux_gv, dir, recon, motion)
    } else {
        assert!(motion == FaceMotion::Moving, "the stationary flux twin is baked for DOF == D");
        assert!(geom.ncomp == 3 && ndim == 2, "the lifted adiabatic flux is baked on 2-axis grids");
        assert!(recon == Recon::Plm, "ppm face flux is baked for DOF == D");
        symbi_discretize::gv::adiabatic_flux_lifted_gv(dir, &geom.axes)
    };
    emit_gv(out_dir, &name, ndim, &program);
}

// isothermal cons->prim (prim.rho = cons.den; prim.vel = cons.mom/cons.den).
// pointwise, dimension-generic.
pub(super) fn gen_iso_c2p(out_dir: &str, ndim: u8) {
    let name = format!("iso_c2p_{ndim}d");
    // built from symbi-hydro's `IsoNewtonian::to_primitive` + the `Isothermal::pressure`
    // closure at S=Gv — the single-source physics. iso c2p is geometry-independent and
    // ncomp == ndim (the cyl r-z swirl has no iso c2p), so this is the only iso c2p path:
    // no geom branch, no retained builder.
    let program = gv_dim!(ndim, symbi_discretize::gv::iso_c2p_gv);
    emit_gv(out_dir, &name, ndim, &program);
}

// the isothermal eos law p = cs2 * rho from the primitive density: re-derives the
// substrate pressure after ghost fills, where coarse-fine ghosts carry prolonged
// prim rho but no conserved state for c2p to read. pointwise, dimension-generic.
pub(super) fn gen_iso_pre(out_dir: &str, ndim: u8) {
    let name = format!("iso_pre_{ndim}d");
    let program = symbi_discretize::gv::iso_pre_gv();
    emit_gv(out_dir, &name, ndim, &program);
}

// isothermal CFL wave-speed map (per-cell lambda); the host reduces by max. for
// curvilinear coords it folds per-cell physical widths (cell_inv_phys_widths) instead of
// a uniform inv_dx; the iso map is shared by the adiabatic/Newton CFL too.
pub(super) fn gen_iso_wave_speed_map(out_dir: &str, ndim: u8, geom: Geom) {
    let name = format!("iso_wave_speed_map{}_{ndim}d", geom.suffix());
    let program = iso_wave_speed_map_gv(geom.coords, &geom.spacing, &geom.axes, ndim as usize, geom.ncomp as usize);
    emit_gv(out_dir, &name, ndim, &program);
}

// finish the iso KernelSet: snapshot (cons -> u_n copy) and the RK2 update.

// snapshot: u_n = cons (a pure pointwise copy), dimension-generic. with
// has_energy it also copies cons.nrg.
pub(super) fn gen_snapshot(out_dir: &str, ndim: u8, prefix: &str, has_energy: bool, geom: Geom) {
    let name = format!("{prefix}_snapshot{}_{ndim}d", geom.suffix());
    // snapshot is a pure copy — geometry-independent, gv for every coord system.
    let program = snapshot_gv(geom.ncomp as usize, has_energy);
    emit_gv(out_dir, &name, ndim, &program);
}

// the first-order flux-correction copies + select (pointwise, geometry-independent): the substage
// snapshot (cons+prim), the stage-input restore (cons only), and the physical(HO) ? HO : FO select.
// ncomp = 3 for MHD (the 3-vector momentum). one triple per (regime prefix, has_energy, ndim).
pub(super) fn gen_fofc(out_dir: &str, ndim: u8, prefix: &str, ncomp: usize, has_energy: bool) {
    gen_fofc_tagged(out_dir, ndim, prefix, "", ncomp, has_energy);
}

// the ghost-band fail-loud probe: density-only, so regime/energy/DOF-independent — one per dimension.
// the finiteness backstop that survives FOFC recovery of a poisoned boundary.
pub(super) fn gen_state_finite(out_dir: &str, ndim: u8) {
    let program = state_finite_probe_gv();
    emit_gv(out_dir, &format!("state_finite_{ndim}d"), ndim, &program);
}

// the post-c2p primitive-validity status, emitted per (prefix, chart-suffix) alongside the c2p it
// annotates: `c2p` dispatches it unconditionally, including on the DOF-lift charts where the regime
// runs no first-order flux correction, so its binding stays independent of the fofc family's chart coverage.
// the fofc copy/select/probe triple + probe for one (prefix, ncomp). `dof_sfx` distinguishes the
// spherical-swirl (DOF > D) instance (ncomp = DOF) from the DOF == D one (both share the `_{ndim}d`
// grid tag) — "" for DOF == D and for the always-3-vector MHD, matching the runtime name build.
pub(super) fn gen_fofc_tagged(
    out_dir: &str,
    ndim: u8,
    prefix: &str,
    dof_sfx: &str,
    ncomp: usize,
    has_energy: bool,
) {
    let program = fofc_copy_gv(ncomp, has_energy);
    emit_gv(
        out_dir,
        &format!("{prefix}_fofc_restore{dof_sfx}_{ndim}d"),
        ndim,
        &program,
    );
    let program = fofc_select_gv(ncomp, has_energy);
    emit_gv(
        out_dir,
        &format!("{prefix}_fofc_select{dof_sfx}_{ndim}d"),
        ndim,
        &program,
    );
    // the face-based flux splice, one kernel per sweep axis: choose FO on faces adjacent to a flagged
    // cell, else HO, so the single re-godunov telescopes conservatively across every fallback boundary.
    for dir in 0..ndim as usize {
        let program = fofc_splice_gv(ndim as usize, dir, ncomp, has_energy);
        emit_gv(
            out_dir,
            &format!("{prefix}_fofc_splice{dof_sfx}_{ndim}d_{dir}"),
            ndim,
            &program,
        );
    }
}

// the geometry-dependent hydro kernels for all three EOS regimes (iso / adiabatic /
// rhd) at one (ndim, Geom): the one godunov-stage kernel (area-weighted divergence +
// the regime-shared `GeoSource::Hydro` geometric source — pressure hoop + inertial
// centrifugal/coriolis, all falling out of the Geom) + the CFL wave-speed maps (iso
// shared by iso+adiabatic; rhd its own). these are the only curvilinear-specific
// kernels for a DOF == NDIM coordinate system — the c2p / flux / snapshot / ghost are
// pointwise / geometry-independent at ncomp == NDIM, so the runtime reuses the
// cartesian instances. one helper drives every (spherical, cylindrical-natural) cell.
pub(super) fn gen_curvilinear_hydro(out_dir: &str, ndim: u8, geom: Geom) {
    gen_godunov_stage(out_dir, ndim, "adiabatic", true, geom.clone(), None);
    gen_godunov_stage(out_dir, ndim, "iso", false, geom.clone(), None);
    gen_iso_wave_speed_map(out_dir, ndim, geom.clone());
    gen_godunov_stage(out_dir, ndim, "rhd", true, geom.clone(), None);
    gen_rhd_wave_speed_map(out_dir, ndim, geom.clone());
    // the taub-mathews twin: the wave-speed map is the only chart-suffixed rhd
    // kernel the tm closure touches (c2p and flux are pointwise / chart-free at
    // ncomp == ndim), so one extra bake per curvilinear cell serves the
    // decelerating spherical blast the synge gas exists for.
    gen_rhd_wave_speed_map_eos(out_dir, ndim, geom, EosArm::TaubMathews);
}

// the adiabatic (ideal-gas) cons->prim: p = (gamma-1)*(nrg - 0.5*rho*|v|^2),
// closed form. pointwise, dimension-generic. one more EOS closure under the same
// flux/cfl as the isothermal one (#2 of the iso/adiabatic split).
pub(super) fn gen_adiabatic_c2p(out_dir: &str, ndim: u8, geom: Geom) {
    let name = format!("adiabatic_c2p{}_{ndim}d", geom.suffix());
    // built from symbi-hydro's `Cons::to_primitive` at S=Gv — the single-source physics.
    // c2p is pointwise + geometry-independent: only the velocity-component
    // count `ncomp` varies (cartesian/spherical: ncomp == ndim; cyl r-z: ncomp = 3, the
    // v_phi swirl carried on a 2D grid — its KE folds all 3 components). so the const-
    // generic `<NCOMP>` instance drives every geometry; `ndim` only selects the emit grid
    // loop, exactly like rmhd_c2p_gv.
    // CPU+GPU validated (substrate_adiabatic_sod/hydro_gpu cartesian; cylindrical_* cyl r-z).
    let program = gv_dim!(geom.ncomp, symbi_discretize::gv::adiabatic_c2p_gv);
    emit_gv(out_dir, &name, ndim, &program);
}

// ---- HLLC variants ---- the contact-resolving 3-wave Riemann solver. iso is
// HLLE-only by physics (no contact wave). cartesian, one per (ndim, dir).
pub(super) fn gen_adiabatic_hllc_face_flux(out_dir: &str, ndim: u8, dir: u8, recon: Recon, motion: FaceMotion) {
    let name = symbi_discretize::kernel_slug::FaceFluxName {
        prefix: "adiabatic",
        solver: "_hllc",
        recon: recon.suffix(),
        motion: motion.suffix(),
        ndim: ndim as usize,
        dir: dir as usize,
        ..Default::default()
    }
    .build();
    let program = gv_dim!(
        ndim,
        symbi_discretize::gv::adiabatic_hllc_flux_gv,
        dir,
        recon,
        motion
    );
    emit_gv(out_dir, &name, ndim, &program);
}

// the well-balanced adiabatic arms. balance is its own axis: it rides the name beside the
// reconstruction, not folded into the solver, so any solver may be balanced. only these arms
// evaluate the body potential at cartesian positions, so only these are baked per chart --
// every plain flux stays chart-agnostic and keeps the name it has always had.
pub(super) fn gen_adiabatic_wb_face_flux(
    out_dir: &str,
    ndim: u8,
    dir: u8,
    recon: Recon,
    coords: Coords,
    solver_sfx: &str,
) {
    let g = Geom::identity(coords, ndim);
    let name = symbi_discretize::kernel_slug::FaceFluxName {
        prefix: "adiabatic",
        solver: solver_sfx,
        recon: recon.suffix(),
        balance: symbi_discretize::coords::Balance::Hydrostatic.suffix(),
        chart: coords_suffix(coords),
        ndim: ndim as usize,
        dir: dir as usize,
        ..Default::default()
    }
    .build();
    let program = match solver_sfx {
        "_hllc" => gv_dim!(
            ndim,
            symbi_discretize::gv::adiabatic_hllc_wb_flux_gv,
            dir,
            recon,
            coords,
            &g.axes,
        ),
        "_hllc_plus" => gv_dim!(
            ndim,
            symbi_discretize::gv::adiabatic_hllc_plus_flux_gv,
            dir,
            recon,
            symbi_discretize::coords::Balance::Hydrostatic,
            coords,
            &g.axes,
        ),
        "" => gv_dim!(
            ndim,
            symbi_discretize::gv::adiabatic_hlle_wb_flux_gv,
            dir,
            recon,
            coords,
            &g.axes,
        ),
        _ => panic!("gen_adiabatic_wb_face_flux: unsupported solver {solver_sfx}"),
    };
    emit_gv(out_dir, &name, ndim, &program);
}

pub(super) fn gen_adiabatic_hllc_plus_face_flux(out_dir: &str, ndim: u8, dir: u8, recon: Recon) {
    let name = format!(
        "adiabatic_face_flux_hllc_plus{}_{ndim}d_{dir}",
        recon.suffix()
    );
    let program = gv_dim!(
        ndim,
        symbi_discretize::gv::adiabatic_hllc_plus_flux_gv,
        dir,
        recon,
        symbi_discretize::coords::Balance::Plain,
        Coords::Cartesian,
        &[0usize, 1, 2][..ndim as usize],
    );
    emit_gv(out_dir, &name, ndim, &program);
}
