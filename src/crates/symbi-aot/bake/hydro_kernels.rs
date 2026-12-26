// =============================================================================
// hydro_kernels.rs
//
// register gas dynamics kernels by regime.
//
// usage:
//   cargo build -p symbi-aot
// =============================================================================

use super::{
    Coords, EosArm, FUSED_FAMILIES, FaceMotion, Geom, MAX_SOURCE_BODIES, REGIMES, Recon,
    body_feedback_gv, body_feedback_iso_gv, body_source_face_work_gv, body_source_gv,
    body_source_iso_gv, emit_gv, fofc_select_with_body_gv, gen_adiabatic_c2p,
    gen_adiabatic_face_flux, gen_adiabatic_hllc_face_flux, gen_adiabatic_hllc_plus_face_flux,
    gen_adiabatic_wb_face_flux, gen_body_feedback, gen_body_feedback_iso, gen_body_source,
    gen_body_source_iso, gen_body_source_iso_closure, gen_body_source_wb, gen_curvilinear_hydro,
    gen_fofc_body_select, gen_fofc_tagged, gen_godunov_stage, gen_godunov_with_body_source,
    gen_iso_c2p, gen_iso_face_flux, gen_iso_ghost_fill, gen_iso_pre, gen_iso_wave_speed_map,
    gen_neumann_ghost_fill, gen_rhd_c2p, gen_rhd_face_flux, gen_rhd_hllc_face_flux,
    gen_rhd_hllc_plus_face_flux, gen_rhd_wave_speed_map, gen_rhd_wave_speed_map_eos,
    gen_rmhd_hllc_face_flux, gen_rmhd_hlld_face_flux, gen_robin_ghost_fill, gen_snapshot,
    gen_source_apply, gen_wb_ghost_fill,
};

pub(super) fn emit(out_dir: &str) {
    // the three hydro regimes are fully D-generic: one builder each, instantiated
    // at every dimension 1..=3 (and per sweep dir for the flux — the reconstruction
    // axis is baked per kernel instance). the D-generic SubstrateKernelSet<.., const D>
    // picks the instance by name (`kernel_by_name`). the godunov / snapshot / rk2
    // builders are EOS-generic — `has_energy` adds the energy conservation law
    // (iso = false; adiabatic + rhd = true).
    for ndim in 1u8..=3 {
        // isothermal Euler (no energy law; the EOS closure p = cs^2*rho is in c2p).
        gen_iso_c2p(out_dir, ndim);
        gen_iso_pre(out_dir, ndim);
        gen_iso_wave_speed_map(out_dir, ndim, Geom::cart(ndim));
        gen_iso_ghost_fill(out_dir, ndim, Geom::cart(ndim));
        gen_neumann_ghost_fill(out_dir, ndim, Geom::cart(ndim));
        gen_robin_ghost_fill(out_dir, ndim, Geom::cart(ndim));
        gen_godunov_stage(out_dir, ndim, "iso", false, Geom::cart(ndim), None);
        gen_snapshot(out_dir, ndim, "iso", false, Geom::cart(ndim));
        // adiabatic (ideal-gas Euler): the same EOS-generic update + the energy law
        // and the closed-form c2p closure (shares iso's wave-speed map + ghost fill).
        gen_adiabatic_c2p(out_dir, ndim, Geom::cart(ndim));
        gen_godunov_stage(out_dir, ndim, "adiabatic", true, Geom::cart(ndim), None);
        gen_snapshot(out_dir, ndim, "adiabatic", true, Geom::cart(ndim));
        // RHD (special-relativistic Euler): the iterative c2p (20-step masked
        // Newton) + the relativistic flux/wave-speed map; the
        // godunov/snapshot are the same EOS-generic builders (D/S_k/tau).
        gen_rhd_c2p(out_dir, ndim, 20, EosArm::IdealGamma);
        gen_rhd_c2p(out_dir, ndim, 20, EosArm::TaubMathews);
        gen_rhd_wave_speed_map(out_dir, ndim, Geom::cart(ndim));
        gen_rhd_wave_speed_map_eos(out_dir, ndim, Geom::cart(ndim), EosArm::TaubMathews);
        gen_godunov_stage(out_dir, ndim, "rhd", true, Geom::cart(ndim), None);
        gen_snapshot(out_dir, ndim, "rhd", true, Geom::cart(ndim));
        // one face flux per sweep dir (the reconstruction axis is baked).
        for dir in 0..ndim {
            gen_iso_face_flux(out_dir, ndim, dir);
            // the ppm twin of every cartesian adiabatic face flux: same riemann solver,
            // wider (-3..+2) load stencil, `_ppm`-tagged kernel name. each has a stationary
            // twin (`_stationary`, vface = 0, no axis map or mesh rates) the dispatch selects
            // when the face-velocity scalars bind to zero.
            for motion in [FaceMotion::Moving, FaceMotion::Stationary] {
                gen_adiabatic_face_flux(out_dir, ndim, dir, Geom::cart(ndim), Recon::Plm, motion);
                gen_adiabatic_face_flux(out_dir, ndim, dir, Geom::cart(ndim), Recon::Ppm, motion);
            }
            gen_rhd_face_flux(out_dir, ndim, dir, EosArm::IdealGamma);
            gen_rhd_face_flux(out_dir, ndim, dir, EosArm::TaubMathews);
            // HLLC variants — contact-resolving 3-wave solver, available on every
            // regime that has a contact wave. iso is HLLE-only by physics. cartesian
            // only (curvilinear HLLC is unbaked).
            for motion in [FaceMotion::Moving, FaceMotion::Stationary] {
                gen_adiabatic_hllc_face_flux(out_dir, ndim, dir, Recon::Plm, motion);
                gen_adiabatic_hllc_face_flux(out_dir, ndim, dir, Recon::Ppm, motion);
            }
            for cc in [Coords::Cartesian, Coords::Cylindrical, Coords::Spherical] {
                for rc in [Recon::Plm, Recon::Ppm] {
                    gen_adiabatic_wb_face_flux(out_dir, ndim, dir, rc, cc, "_hllc_plus");
                }
                // the first-order FOFC redo runs HLLE at theta = 0 on the plm kernel.
                gen_adiabatic_wb_face_flux(out_dir, ndim, dir, Recon::Plm, cc, "");
                // classical HLLC + balance, for the solver a/b: the sweep flips the solver
                // with the balance held fixed, so the comparison is one-variable.
                gen_adiabatic_wb_face_flux(out_dir, ndim, dir, Recon::Plm, cc, "_hllc");
                gen_adiabatic_wb_face_flux(out_dir, ndim, dir, Recon::Ppm, cc, "_hllc");
            }
            gen_adiabatic_hllc_plus_face_flux(out_dir, ndim, dir, Recon::Plm);
            gen_adiabatic_hllc_plus_face_flux(out_dir, ndim, dir, Recon::Ppm);
            gen_rhd_hllc_face_flux(out_dir, ndim, dir, EosArm::IdealGamma);
            gen_rhd_hllc_face_flux(out_dir, ndim, dir, EosArm::TaubMathews);
            gen_rhd_hllc_plus_face_flux(out_dir, ndim, dir, EosArm::IdealGamma);
            gen_rhd_hllc_plus_face_flux(out_dir, ndim, dir, EosArm::TaubMathews);
        }
    }
    // RMHD HLLC + HLLD — 1D + 3D variants matching the HLLE RMHD layout
    // (2D RMHD is unbaked). HLLD is fully carrier-generic (see hlld.rs).
    gen_rmhd_hllc_face_flux(out_dir, 1, 0);
    gen_rmhd_hlld_face_flux(out_dir, 1, 0);
    for dir in 0..3u8 {
        gen_rmhd_hllc_face_flux(out_dir, 3, dir);
        gen_rmhd_hlld_face_flux(out_dir, 3, dir);
    }
    // the dry AOT-bake matrix.
    //
    // every fused godunov kernel symbi-aot emits is one point in the cube:
    //
    //   {regime}  x  {fused family}  x  {ndim}  x  {integrator kind}  x  {geometry}
    //
    // declaring it as data + a nested loop replaces the copy-paste fan-out.
    // adding RHD / RMHD = one row in `REGIMES`; adding accretion = one row
    // in `FAMILIES`; adding spherical = wrap a `for geom in GEOMS` loop.
    // curvilinear fused kernels are unbaked. this
    // is the load-bearing shape: every new fused-kernel variant is a data
    // addition, and the emit block stays fixed. one godunov-stage kernel per cell
    // serves every SSP scheme — the integrator stage is a runtime coefficient,
    // not a codegen axis.
    for ndim in 1u8..=3 {
        for regime in REGIMES {
            for family in FUSED_FAMILIES {
                let specs = family.source_specs(ndim as usize, regime.has_energy);
                let refs: Vec<&symbi_source_compile::source_spec::SourceSpec> =
                    specs.iter().collect();
                // the family's specs pass the contribution door at this dimension on this
                // regime before either kernel folds them: a spec off its signature fails
                // the bake.
                let admitted = symbi_source_compile::AdmittedSources::admit_specs(
                    &refs,
                    regime.spec,
                    ndim as usize,
                )
                .unwrap_or_else(|e| {
                    panic!(
                        "{} {}d {}: fused family fails admission: {e:?}",
                        regime.prefix,
                        ndim,
                        family.slug()
                    )
                });
                // the fused variant — source folded into the godunov stage (one launch).
                gen_godunov_stage(
                    out_dir,
                    ndim,
                    regime.prefix,
                    regime.has_energy,
                    Geom::cart(ndim),
                    Some((family.slug(), &admitted)),
                );
                // the standalone additive variant — `cons += dt*S` as a separate per-stage pass.
                // the general source executor: plain godunov + this pass reproduces the fused
                // stage exactly.
                gen_source_apply(
                    out_dir,
                    ndim,
                    regime.prefix,
                    regime.has_energy,
                    Geom::cart(ndim),
                    family.slug(),
                    &admitted,
                );
            }
            // the immersed-body source, fused (Cartesian; cyl/sph below).
            gen_godunov_with_body_source(
                out_dir,
                ndim,
                regime.prefix,
                regime.has_energy,
                Geom::cart(ndim),
            );
        }
    }
    // the cylindrical r-z axisymmetric adiabatic family: a 2-axis
    // (r, z) grid carrying a 3-component velocity — v_phi is the swirl on the folded
    // phi symmetry coordinate. ncomp=3, axes=[0,2], Cylindrical. the same EOS-generic
    // builders as the cartesian set, only the Geom differs (the inertial centrifugal
    // source + area-weighted divergence + phi-momentum advection fall out of it). the
    // `_cyl_rz` suffix (ncomp>naxes) matches the runtime geom_suffix; full kernel family
    // because DOF=3 != ndim=2 (the c2p/flux/snapshot/ghost each need their own DOF=3 instance).
    let cyl = Geom::cyl_rz();
    // the swirl chart runs no first-order flux correction (the fofc kernels are baked at
    // ncomp = ndim), but c2p still annotates its recovery, so the status kernel is needed here.
    gen_iso_wave_speed_map(out_dir, 2, cyl.clone());
    gen_iso_ghost_fill(out_dir, 2, cyl.clone());
    gen_neumann_ghost_fill(out_dir, 2, cyl.clone());
    gen_robin_ghost_fill(out_dir, 2, cyl.clone());
    gen_iso_wave_speed_map(out_dir, 2, Geom::sph_swirl());
    // the cartesian plane's wave speeds read the two in-plane velocities, as its DOF == D map does
    gen_iso_ghost_fill(out_dir, 2, Geom::cart_lift());
    // the newtonian closures with three velocity components on a 2-axis grid: the same builders on
    // each layout, the adiabatic and the isothermal family sharing their geometry and ghost fills
    for geom in [Geom::cart_lift(), cyl.clone(), Geom::sph_swirl()] {
        // the first-order flux correction of the adiabatic gas with the three momenta: the
        // stage-input restore, the freeze select and the face splice of every conserved component
        gen_fofc_tagged(out_dir, 2, "adiabatic", geom.suffix(), 3, true);
        gen_adiabatic_c2p(out_dir, 2, geom.clone());
        let program = symbi_discretize::gv::iso_c2p_gv::<3>();
        emit_gv(out_dir, &format!("iso_c2p{}_2d", geom.suffix()), 2, &program);
        for (prefix, has_energy) in [("adiabatic", true), ("iso", false)] {
            gen_godunov_stage(out_dir, 2, prefix, has_energy, geom.clone(), None);
            gen_snapshot(out_dir, 2, prefix, has_energy, geom.clone());
        }
        for dir in 0..2 {
            gen_adiabatic_face_flux(out_dir, 2, dir, geom.clone(), Recon::Plm, FaceMotion::Moving);
            let name = symbi_discretize::kernel_slug::FaceFluxName {
                prefix: "iso",
                geom: geom.suffix(),
                ndim: 2,
                dir: dir as usize,
                ..Default::default()
            }
            .build();
            emit_gv(out_dir, &name, 2, &symbi_discretize::gv::iso_flux_lifted_gv(dir, &geom.axes));
        }
    }
    // the azimuthal shear on the axisymmetric planes: the update per closure, the timestep rate
    // and the boundary ledger's two channels
    for geom in [cyl.clone(), Geom::sph_swirl()] {
        use symbi_discretize::{AzimuthalChannel, viscous_azimuthal_gv};
        let sfx = geom.suffix();
        for (name, channel) in [
            ("adiabatic", AzimuthalChannel::Update { energy: true }),
            ("iso", AzimuthalChannel::Update { energy: false }),
            ("rate", AzimuthalChannel::Rate),
            ("boundary_torque", AzimuthalChannel::BoundaryTorque),
            ("boundary_work", AzimuthalChannel::BoundaryWork),
        ] {
            emit_gv(out_dir, &format!("viscous_azimuthal_{name}{sfx}_2d"), 2, &viscous_azimuthal_gv(geom.coords, channel));
        }
    }
    // the azimuthal source-form control against the torque form, on the two axisymmetric planes
    for geom in [cyl.clone(), Geom::sph_swirl()] {
        gen_godunov_stage(out_dir, 2, "adiabatic_azimuthal_source_control", true, geom, None);
    }
    // a central point mass's gravity on the axisymmetric planes: the cartesian acceleration
    // projected onto the three physical momenta, with its reaction reduced for the body ledger
    for geom in [cyl.clone(), Geom::sph_swirl()] {
        let (coords, ncomp) = (geom.coords, geom.ncomp as usize);
        let sfx = geom.suffix();
        let source = body_source_gv(MAX_SOURCE_BODIES, coords, 2, ncomp, &geom.axes, false);
        emit_gv(out_dir, &format!("body_source{sfx}_2d"), 2, &source);
        let face_work = body_source_face_work_gv(coords, 2, ncomp, &geom.axes);
        emit_gv(out_dir, &format!("body_source_face_work{sfx}_2d"), 2, &face_work);
        // the outward-only wall on each face of the plane: the normal momentum is the slot of the
        // coordinate the axis grids
        for axis in 0..2usize {
            for (high, side) in [(false, "low"), (true, "high")] {
                let program = symbi_discretize::outward_wall_gv(2, ncomp, axis, high, geom.axes[axis]);
                emit_gv(out_dir, &format!("outward_wall_{axis}_{side}{sfx}_2d"), 2, &program);
            }
        }
        // the conservation ledger's integrands, one kernel per channel
        for channel in symbi_discretize::LedgerChannel::all() {
            emit_gv(out_dir, &format!("{}{sfx}_2d", channel.stem()), 2, &symbi_discretize::ledger_gv(coords, &geom.axes, channel));
        }
        // the same integrands in batches, several channels per launch
        for batch in symbi_discretize::LedgerBatch::all() {
            emit_gv(out_dir, &format!("{}{sfx}_2d", batch.stem()), 2, &symbi_discretize::ledger_batch_gv(coords, &geom.axes, batch));
        }
        let feedback = body_feedback_gv(MAX_SOURCE_BODIES, coords, 2, ncomp, &geom.axes);
        emit_gv(out_dir, &format!("body_feedback{sfx}_2d"), 2, &feedback);
        // the correction's freeze parachute evolved by the point mass, on the three momenta
        let parachute = fofc_select_with_body_gv(ncomp, MAX_SOURCE_BODIES, coords, 2, &geom.axes, true);
        emit_gv(out_dir, &format!("adiabatic_fofc_select_with_body{sfx}_2d"), 2, &parachute);
        let source = body_source_iso_gv(MAX_SOURCE_BODIES, coords, 2, ncomp, &geom.axes);
        emit_gv(out_dir, &format!("body_source_iso{sfx}_2d"), 2, &source);
        let feedback = body_feedback_iso_gv(MAX_SOURCE_BODIES, coords, 2, ncomp, &geom.axes);
        emit_gv(out_dir, &format!("body_feedback_iso{sfx}_2d"), 2, &feedback);
    }
    // the cylindrical natural (DOF == NDIM) hydro family for all three regimes (iso /
    // adiabatic / rhd), at 1D (radial), 2D (r-phi disk plane), and 3D (r,phi,z) — the
    // same gen_curvilinear_hydro helper that drives the spherical cells. only the
    // geometry-dependent godunov + wave-speed are "_cyl" (area-weighted divergence +
    // centrifugal/coriolis/hoop source); the c2p/flux/snapshot/ghost reuse the cartesian
    // ncomp == NDIM instances (DOF==D -> "" suffix). r-phi (2D) is the disk-evolve hydro
    // the immersed bodies ride. the r-z axisymmetric swirl (DOF=3,
    // above) is the separate DOF-lifted family (newton only).
    gen_curvilinear_hydro(out_dir, 1, Geom::cyl_1d());
    gen_curvilinear_hydro(out_dir, 2, Geom::cyl_rphi());
    // the (r, z) plane of a gas storing (v_r, v_z): the godunov stage and the wave-speed map of
    // each closure under the axial geometry
    gen_curvilinear_hydro(out_dir, 2, Geom::cyl_rz_compact());
    gen_curvilinear_hydro(out_dir, 3, Geom::cyl_3d());
    // immersed-body forward source (gravity + accretion): the cons->cons
    // kernel, emitted per grid dimension (regime-agnostic) + the curvilinear variants (generic
    // physical-basis gravity). cylindrical 2D = the r-phi disk plane (natural
    // axes). 3D / spherical body emission follow once the generic transforms are wired (the
    // builder already handles them).
    for ndim in 1u8..=3 {
        gen_body_source(out_dir, ndim, Coords::Cartesian);
        // the balance-carrying pair rides the chart axis exactly as the balanced flux does.
        for cc in [Coords::Cartesian, Coords::Cylindrical, Coords::Spherical] {
            gen_body_source_wb(out_dir, ndim, cc);
            gen_wb_ghost_fill(out_dir, ndim, cc);
        }
    }
    // the 1D radial curvilinear plain body source: the analytic rho*g arm of a 1D
    // spherical / cylindrical gravitating column (the balanced pair above already spans
    // 1D; without this the plain comparison arm has no kernel).
    gen_body_source(out_dir, 1, Coords::Cylindrical);
    gen_body_source(out_dir, 1, Coords::Spherical);
    // curvilinear body source (one generic builder per geometry): cyl r-phi disk plane (2D) +
    // r-phi-z (3D); spherical meridional (2D) + full (3D). the r-z axisymmetric body shares the
    // cyl 2D name with r-phi, so distinguishing them needs a runtime axis-role that
    // sits beyond what the kernel name can carry, so it stays unbaked.
    gen_body_source(out_dir, 2, Coords::Cylindrical);
    gen_body_source(out_dir, 3, Coords::Cylindrical);
    gen_body_source(out_dir, 2, Coords::Spherical);
    gen_body_source(out_dir, 3, Coords::Spherical);
    // the FOFC freeze-select-with-body twin, per body-bearing regime (adiabatic + isothermal for
    // thin-disk sims) x coord — so a frozen cell near a body keeps its gravity/accretion (composed
    // inline, no extra buffer). isothermal drops the energy field and uses cs in place of gamma.
    for (prefix, has_energy) in [("adiabatic", true), ("iso", false)] {
        for ndim in 1u8..=3 {
            gen_fofc_body_select(out_dir, ndim, Coords::Cartesian, prefix, has_energy);
        }
        gen_fofc_body_select(out_dir, 1, Coords::Cylindrical, prefix, has_energy);
        gen_fofc_body_select(out_dir, 1, Coords::Spherical, prefix, has_energy);
        gen_fofc_body_select(out_dir, 2, Coords::Cylindrical, prefix, has_energy);
        gen_fofc_body_select(out_dir, 3, Coords::Cylindrical, prefix, has_energy);
        gen_fofc_body_select(out_dir, 2, Coords::Spherical, prefix, has_energy);
        gen_fofc_body_select(out_dir, 3, Coords::Spherical, prefix, has_energy);
    }
    // backward feedback (force[ndim] + 3D torque + mass), per geometry, ndim >= 2.
    for &cc in &[Coords::Cartesian, Coords::Cylindrical, Coords::Spherical] {
        gen_body_feedback(out_dir, 2, cc);
        gen_body_feedback(out_dir, 3, cc);
    }
    // isothermal body source/feedback (no energy slot; cs from prim.pre): same grid
    // x geometry matrix, so an iso run with bodies has gravity + accretion + feedback.
    for ndim in 1u8..=3 {
        gen_body_source_iso(out_dir, ndim, Coords::Cartesian);
        gen_body_source_iso_closure(out_dir, ndim);
    }
    gen_body_source_iso(out_dir, 2, Coords::Cylindrical);
    gen_body_source_iso(out_dir, 3, Coords::Cylindrical);
    gen_body_source_iso(out_dir, 2, Coords::Spherical);
    gen_body_source_iso(out_dir, 3, Coords::Spherical);
    for &cc in &[Coords::Cartesian, Coords::Cylindrical, Coords::Spherical] {
        gen_body_feedback_iso(out_dir, 2, cc);
        gen_body_feedback_iso(out_dir, 3, cc);
    }
}
