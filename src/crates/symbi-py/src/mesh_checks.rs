// =============================================================================
// mesh_checks.rs
//
// validate the geometry, mesh motion, and passive scalar request.
//
// usage:
//   use crate::mesh_checks::validate_axis_boundaries;
// =============================================================================

use crate::config::Config;
use crate::run::layout::boundaries_nd;
use symbi::prelude::BoundaryType;

/// the (dims, chart, spacetime) combinations with a baked GR-hydro kernel: the single source of
/// truth for the dispatch guard and the launch scope
pub(super) fn baked_gr_hydro(dims: usize, coords: &str, spacetime: &str) -> bool {
    matches!(
        (dims, coords, spacetime),
        (3, "cartesian", "schwarzschild_ks")
            | (3, "cartesian", "kerr_ks")
            | (1, "spherical", "schwarzschild_ks")
            | (2, "spherical", "kerr_ks")
            | (2, "spherical", "schwarzschild_ks")
            | (2, "cylindrical", "schwarzschild_ks")
            | (3, "cylindrical", "schwarzschild_ks")
            | (3, "cylindrical", "kerr_ks")
    )
}

/// the baked GR-MHD combinations: the arms of `mhd_dispatch`, which the launched rmhd workers build
/// alike
pub(super) fn baked_gr_mhd(dims: usize, coords: &str, spacetime: &str) -> bool {
    matches!(
        (dims, coords, spacetime),
        (1, "spherical", "schwarzschild_ks")
            | (2, "spherical", "kerr_ks")
            | (3, "cartesian", "schwarzschild_ks")
            | (3, "cartesian", "kerr_ks")
            | (2, "cylindrical", "schwarzschild_ks")
    )
}

/// the curved spacetimes the launched refined workers build: the relativistic gas and the
/// relativistic magnetized gas on the three-dimensional kerr-schild box, its root excised or not
pub(super) fn launched_refined_gr(cfg: &Config) -> bool {
    matches!(cfg.regime.as_str(), "rhd" | "rmhd")
        && cfg.dims == 3
        && cfg.coord_system == "cartesian"
        && matches!(cfg.spacetime.as_str(), "schwarzschild_ks" | "kerr_ks")
}

/// the baked GR-hydro combinations the launched gas workers build: the kerr-schild box in three
/// dimensions, the radial line, the spherical meridional plane and the cylindrical charts, the arms
/// of `charted!` in `run_worker_process`
pub(super) fn launched_gr_hydro(dims: usize, coords: &str, spacetime: &str) -> bool {
    baked_gr_hydro(dims, coords, spacetime)
        && matches!(
            (dims, coords),
            (3, "cartesian") | (1 | 2, "spherical") | (2 | 3, "cylindrical")
        )
}

/// a magnetized gas on a spherical grid whose first radial shell touches r = 0. the origin face
/// has zero area, and the constrained-transport update divides the EMF loop of a radial face by
/// that area.
pub(super) fn validate_spherical_origin(cfg: &Config) -> Result<(), String> {
    let magnetized = matches!(cfg.regime.as_str(), "nmhd" | "imhd" | "rmhd");
    if magnetized && cfg.coord_system == "spherical" && cfg.dims >= 2 && cfg.x_lo[0].abs() <= 1.0e-9
    {
        return Err(format!(
            "the {} regime on a spherical grid from r = 0: the field of the first radial shell holds an error that stays level under refinement when the field at the origin changes in time; start the radial grid at a positive inner radius",
            cfg.regime
        ));
    }
    Ok(())
}

/// an `axis` face is admitted only on the polar or cylindrical axis of a 2D (2.5D) chart; the
/// placement rule lives beside `BoundaryType`.
pub(super) fn validate_axis_boundaries(cfg: &Config) -> Result<(), String> {
    if !cfg.boundaries.contains(&BoundaryType::Axis) {
        return Ok(());
    }
    let coords = match cfg.coord_system.as_str() {
        "cartesian" => symbi_geometry::Geometry::Cartesian,
        "spherical" => symbi_geometry::Geometry::Spherical,
        "cylindrical" => symbi_geometry::Geometry::Cylindrical,
        other => return Err(format!("unknown coordinate system '{other}'")),
    };
    let x_hi: [f64; 3] =
        std::array::from_fn(|ax| cfg.x_lo[ax] + cfg.dx[ax] * cfg.n_cells[ax] as f64);
    // the mirror and the half-turn are index maps, so the mirrored axis and, on a gridded
    // azimuth, the rotated axis must be uniformly spaced for an index shift to be the angle.
    let spacing = [
        cfg.x1_spacing.as_str(),
        cfg.x2_spacing.as_str(),
        cfg.x3_spacing.as_str(),
    ];
    let bnd3 = boundaries_nd::<3>(&cfg.boundaries);
    let mut uniform_axes: Vec<usize> = (0..cfg.dims)
        .filter(|&ax| bnd3.lo(ax) == BoundaryType::Axis || bnd3.hi(ax) == BoundaryType::Axis)
        .collect();
    // the spherical origin: the fill reads the cell mirrored about the equator, an index map on
    // the polar axis, with the signs of orthonormal components on one device's whole grid
    if cfg.coord_system == "spherical" && cfg.dims >= 2 && bnd3.lo(0) == BoundaryType::Axis {
        uniform_axes.push(1);
        if cfg.spacetime != "minkowski" {
            return Err(format!(
                "an axis face at the spherical origin continues orthonormal components on a flat background; the '{}' spacetime stores coordinate components there. use reflecting",
                cfg.spacetime
            ));
        }
        if cfg.n_gpus > 1 {
            return Err("an axis face at the spherical origin reads the antipodal cell of one device's whole grid; a decomposed run does not yet carry it. use one device".to_string());
        }
        if cfg.refinement_enabled {
            return Err("an axis face at the spherical origin is not yet carried by mesh refinement; disable refinement or use reflecting".to_string());
        }
        if cfg.n_tracers > 0 {
            return Err(
                "tracers do not yet cross the spherical origin; set n_tracers=0 or use reflecting"
                    .to_string(),
            );
        }
    }
    if cfg.dims == 3 && !uniform_axes.is_empty() {
        uniform_axes.push(if cfg.coord_system == "spherical" {
            2
        } else {
            1
        });
        if cfg.n_tracers > 0 {
            return Err("tracers do not yet cross a polar axis on a gridded azimuth; set n_tracers=0 or use reflecting".to_string());
        }
    }
    for ax in uniform_axes {
        if spacing[ax] != "linear" {
            return Err(format!(
                "an axis face needs linear spacing on axis {ax} (the mirrored axis and the rotated azimuth); got '{}'",
                spacing[ax]
            ));
        }
    }
    let violation = match cfg.dims {
        1 => symbi_sim::state::axis_boundary_violation::<1>(
            coords,
            cfg.cyl_plane,
            &[cfg.x_lo[0]],
            &[x_hi[0]],
            &[cfg.n_cells[0]],
            &boundaries_nd::<1>(&cfg.boundaries),
        ),
        2 => symbi_sim::state::axis_boundary_violation::<2>(
            coords,
            cfg.cyl_plane,
            &[cfg.x_lo[0], cfg.x_lo[1]],
            &[x_hi[0], x_hi[1]],
            &[cfg.n_cells[0], cfg.n_cells[1]],
            &boundaries_nd::<2>(&cfg.boundaries),
        ),
        _ => symbi_sim::state::axis_boundary_violation::<3>(
            coords,
            cfg.cyl_plane,
            &cfg.x_lo,
            &x_hi,
            &cfg.n_cells,
            &bnd3,
        ),
    };
    violation.map_or(Ok(()), Err)
}

/// the mesh motion a run admits: hydro on an unrefined grid
pub(super) fn validate_mesh_motion(cfg: &Config) -> Result<(), String> {
    // the scale-factor callables and a traced expression law move the mesh alike
    if cfg.mesh_motion || cfg.motion_json.is_some() {
        if cfg.refinement_enabled {
            return Err("mesh motion is single-grid only (not wired with refinement)".to_string());
        }
        if cfg.regime.contains("mhd") {
            return Err(
                "mesh motion is not wired for MHD (comoving-field convention pending)".to_string(),
            );
        }
    }
    Ok(())
}

/// the passive scalar a run admits: newtonian or isothermal gas on a cartesian chart, and a
/// driven face prescribing the injected fluid's dye. every driver checks it before seeding.
pub(super) fn validate_passive_scalar(cfg: &Config) -> Result<(), String> {
    if !cfg.dyed() {
        return Ok(());
    }
    // the conserved dye is a slot on the conserved state, orthogonal to the energy slot:
    // `D_chi = rho chi` involves no energy, so newtonian and isothermal carry one alike. the
    // relativistic and MHD regimes have no dye transport wired.
    if !matches!(cfg.regime.as_str(), "newtonian" | "isothermal") {
        return Err(format!(
            "passive_scalar is wired for the newtonian and isothermal regimes; got '{}'",
            cfg.regime
        ));
    }
    if cfg.coord_system != "cartesian" {
        return Err(format!(
            "passive_scalar requires a cartesian chart; got '{}'",
            cfg.coord_system
        ));
    }
    // every grid feature carries the dye now. gpus > 1 seeds it per tile and the halo exchange
    // moves prim.chi across cuts; refinement allocates fine-level slots, prolongs the
    // concentration onto coarse-fine ghosts, restricts it back, and refluxes the materialized
    // interface dye flux alongside mass; immersed bodies drain it by the same factor as the
    // density; and a homologously expanding mesh dilutes `D_chi` exactly as it dilutes `rho`,
    // leaving the concentration invariant.
    // gradient (neumann / robin) faces carry the dye at zero normal derivative, the scalar
    // reading of the per-variable prescription the registry holds for the prim state.
    //
    // a driven face has to say more than that. it prescribes the state of fluid entering the
    // domain, and the dye of that fluid is independent of everything inside, so no local rule
    // recovers it. a prescription that stops at the prim state leaves the dye ghost band on
    // that face written by nobody, which reads downstream as clean inflow rather than as a
    // missing boundary condition. require the extra output instead.
    for (id, json) in cfg.driven_exprs.iter().enumerate() {
        let bcfg = symbi_source_compile::SourceConfig::from_json(json)
            .map_err(|e| format!("driven boundary {id}: expression parse: {e}"))?;
        let spec = if cfg.regime == "isothermal" {
            &symbi_hydro::regime_spec::ISO_NEWTONIAN_SPEC
        } else {
            &symbi_hydro::regime_spec::NEWTONIAN_SPEC
        };
        let want = symbi_source_compile::expr_bridge::boundary_prim_arity(spec, bcfg.dim) + 1;
        if bcfg.outputs.len() != want {
            return Err(format!(
                "driven boundary {id} prescribes {} outputs, but a run carrying a passive \
                 scalar needs {want}: the full prim state plus a trailing dye concentration \
                 for the injected fluid",
                bcfg.outputs.len(),
            ));
        }
    }
    Ok(())
}
