// =============================================================================
// launch_checks.rs
//
// check patch boundaries, band crossings, and unsupported launch combinations.
//
// usage:
//   use crate::launch_checks::validate_launch_scope;
// =============================================================================

use crate::config::{BodyParams, Config, FieldPrecision};
use crate::run::layout::{
    axis_maps, patch_on_periodic_face, refinement_regions_nd, tile_partition,
};
use symbi::prelude::{BoundaryType, Timestepping};
use symbi_sim::state::CtMethod;

use super::device_scope::{authorize_launch, grid_name, ungated_launch_combination};
use super::mesh_checks::{baked_gr_mhd, launched_gr_hydro, launched_refined_gr};
use super::precision::{
    device_worker_precision_refusal, field_precision_of, single_precision_refusal,
    worker_precision_refusal,
};

/// whether the operator has opted into the combinations the launched path builds without a
/// distributed gate
fn launch_experimental_opt_in() -> bool {
    std::env::var("SIMBI_LAUNCH_EXPERIMENTAL").is_ok_and(|v| v == "1")
}

/// the balanced reconstruction on several tiles, host or launched: the balanced face pair and
/// body source read the cells beside each face, which the halo exchange fills, and are gated on
/// the cartesian grids, the spherical line and (r, theta) shell and the cylindrical line; under
/// refinement, on the 2D and 3D cartesian grids, the balanced coarse-fine transfer and the seam
/// band rewrite start their chains from cells of the whole patch: the tiles carry a band's chains
/// across one cut inside it
pub(super) fn validate_tiled_balance(cfg: &Config) -> Result<(), String> {
    if !cfg.wb_reconstruction {
        return Ok(());
    }
    let charted = match cfg.coord_system.as_str() {
        "cartesian" => matches!(cfg.dims, 1..=3),
        "spherical" => matches!(cfg.dims, 1 | 2),
        "cylindrical" => cfg.dims == 1,
        _ => false,
    };
    if !charted || (cfg.refinement_enabled && (cfg.coord_system != "cartesian" || cfg.dims == 1)) {
        return Err(format!(
            "wb_reconstruction on the {} with several tiles is outside the gated tiled runs (the \
             cartesian grids, the spherical line and (r, theta) shell and the cylindrical line, \
             refined on the 2D and 3D cartesian grids alone); run on one device or unset it",
            grid_name(cfg)
        ));
    }
    if cfg.refinement_enabled {
        let crossings = match cfg.dims {
            2 => cuts_in_balanced_bands::<2>(cfg)?,
            _ => cuts_in_balanced_bands::<3>(cfg)?,
        };
        // the tiles carry a band's chains across every cut inside it, hop by hop from the seam, and
        // from a root cut on the patch face, where the tile across the cut refluxes and recovers the
        // uncovered cell the chains start from before the band; the band at a nested patch face on
        // a cut of its parent level starts across a refined level's cut, which the gated runs keep
        // off the face
        if let Some(c) = crossings.iter().find(|c| c.on_face && c.level > 0) {
            let (level, ax, cut, face, band) = (c.level, c.axis, c.cut, c.face, c.band);
            let at = if level == 0 {
                format!("the patch face at {face}")
            } else {
                format!(
                    "the level-{} patch face at level-{level} cell {face}",
                    level + 1
                )
            };
            return Err(format!(
                "wb_reconstruction with mesh refinement on several tiles: the cut at root cell {cut} on \
                 axis {ax} crosses the {band}-cell balanced restriction band inside {at}, which rewrites \
                 its covered cells from the uncovered cell beyond the face; keep every cut at least \
                 {band} cells of that level inside the face or beyond it"
            ));
        }
    }
    Ok(())
}

/// the seams whose balanced band a cut runs inside, as `(parent level, axis, high)` in the order
/// the restriction rewrites them: by level, then axis, the low side first. every launched worker
/// opens the band point of each at every restriction into its level
pub(super) fn launched_band_seams<const D: usize>(
    cfg: &Config,
) -> Result<Vec<symbi_sim::phase_table::BandHops>, String> {
    if !cfg.wb_reconstruction || !cfg.refinement_enabled {
        return Ok(Vec::new());
    }
    let mut seams: Vec<symbi_sim::phase_table::BandHops> = Vec::new();
    for c in cuts_in_balanced_bands::<D>(cfg)?.iter() {
        let (level, axis) = (c.level as u8, c.axis as u8);
        let i = match seams
            .iter()
            .position(|s| (s.level, s.axis, s.high) == (level, axis, c.high))
        {
            Some(i) => i,
            None => {
                seams.push(symbi_sim::phase_table::BandHops {
                    level,
                    axis,
                    high: c.high,
                    distances: Vec::new(),
                    start_across_cut: false,
                });
                seams.len() - 1
            }
        };
        // a cut on the patch face carries the band's start; a cut inside the band, a hop
        if c.on_face {
            seams[i].start_across_cut = true;
        } else {
            let at = c.cut << c.level;
            seams[i]
                .distances
                .push(if c.high { c.face - at } else { at - c.face } as isize);
        }
    }
    for s in seams.iter_mut() {
        s.distances.sort_unstable();
        s.distances.dedup();
    }
    seams.sort_by_key(|s| (s.level, s.axis, s.high));
    Ok(seams)
}

/// a cut of the tile partition inside or on the face of a seam band of a refined patch
struct BandCrossing {
    /// the parent level of the band, the axis of the cut, the root cut, the patch face in parent
    /// cells and the band's width
    level: usize,
    axis: usize,
    cut: usize,
    face: usize,
    band: usize,
    /// the cut lies on the patch face itself
    on_face: bool,
    /// the band lies inside the patch's high face along the axis
    high: bool,
}

/// every cut of the tile partition that falls in a seam band of a refined patch: the balanced
/// restriction rewrites the parent cells within `band` cells of each seam from the uncovered
/// parent cell beyond it. `band` is the reconstruction reach plus two parent cells, capped by the
/// unrolled chain; a seam lies wherever the patch face is inside the domain. region `ii` refines
/// level `ii`, whose cells are the root cells split by 2^ii, so a root cut at `c` falls on
/// level-`ii` cell `c * 2^ii`
fn cuts_in_balanced_bands<const D: usize>(cfg: &Config) -> Result<Vec<BandCrossing>, String> {
    let reach = match cfg.reconstruction_name.as_str() {
        "pcm" => 1,
        "ppm" => 3,
        _ => 2,
    };
    let band = (reach + 2).min(symbi::WB_CF_CHAIN_MAX as usize);
    let n: [usize; D] = std::array::from_fn(|ax| cfg.n_cells[ax]);
    let partition = tile_partition(n, cfg)?;
    let counts = partition.counts();
    let regions = refinement_regions_nd::<D>(&cfg.refinement_regions)?;
    let mut crossings = Vec::new();
    for (level, region) in regions.iter().enumerate() {
        let scale = 1usize << level;
        let cell =
            |x: f64, ax: usize| ((x - cfg.x_lo[ax]) / cfg.dx[ax] * scale as f64).round() as usize;
        for ax in 0..D {
            let (lo, hi) = (cell(region.x_lo[ax], ax), cell(region.x_hi[ax], ax));
            for k in 1..counts[ax] {
                let mut tc = [0usize; D];
                tc[ax] = k;
                let cut = partition.tile_extents(tc)[ax].0;
                let at = cut * scale;
                if lo > 0 && (lo..lo + band).contains(&at) {
                    crossings.push(BandCrossing {
                        level,
                        axis: ax,
                        cut,
                        face: lo,
                        band,
                        on_face: at == lo,
                        high: false,
                    });
                }
                if hi < n[ax] * scale && (hi.saturating_sub(band) + 1..=hi).contains(&at) {
                    crossings.push(BandCrossing {
                        level,
                        axis: ax,
                        cut,
                        face: hi,
                        band,
                        on_face: at == hi,
                        high: true,
                    });
                }
            }
        }
    }
    Ok(crossings)
}

/// the launch authorization of a combination: a gated one (`ungated` is `None`) runs; an ungated
/// one is refused by name unless the operator opted in, and then runs as experimental, the
/// property returned for the announcement
/// whether immersed bodies over `nested` refined regions on magnetized tiles lie in the gated
/// scope: one gravitating draining sink with no magnetic coupling of its own on a 2.5D cartesian
/// newtonian MHD run with PLM, RK2, HLLE and the contact EMF, linear spacing, outflow walls and
/// three levels, carrying no resistive, viscous, excised, driven, balanced or user-source term
pub(super) fn gated_nested_magnetized_bodies(cfg: &Config, ndim: usize, nested: usize) -> bool {
    const ACCRETION: u64 = 2;
    const RIGID: u64 = 1 << 4;
    let sink = |body: &BodyParams| {
        body.capability & ACCRETION != 0
            && body.capability & RIGID == 0
            && body.porosity.is_none()
            && body.torque_free_xi.is_none()
            && body.shape_json.is_none()
            && body.magnetic_resistivity.is_none()
            && body.magnetic_slip.is_none()
    };
    ndim == 2
        && nested == 2
        && cfg.regime == "nmhd"
        && cfg.coord_system == "cartesian"
        && cfg.reconstruction_name == "plm"
        && matches!(cfg.timestepping, Timestepping::Rk2)
        && cfg.solver_name == "hlle"
        && matches!(cfg.ct_method, CtMethod::Contact)
        && [&cfg.x1_spacing, &cfg.x2_spacing]
            .iter()
            .all(|spacing| spacing.as_str() == "linear")
        && cfg.boundaries.iter().all(|bc| *bc == BoundaryType::Outflow)
        && cfg.resistivity == 0.0
        && cfg.viscosity == 0.0
        && cfg.alpha == 0.0
        && cfg.excision_radius == 0.0
        && !cfg.wb_reconstruction
        && !cfg.mesh_motion
        && cfg.driven_exprs.is_empty()
        && cfg.gradient_bcs.is_empty()
        && cfg.source_jsons.is_empty()
        && cfg.binary.is_none()
        && cfg.bonded_assembly.is_none()
        && cfg.n_tracers == 0
        && cfg.bodies.len() == 1
        && sink(&cfg.bodies[0])
}

/// whether the run spaces any axis non-uniformly
pub(super) fn axis_maps_any(cfg: &Config) -> bool {
    match cfg.dims {
        1 => axis_maps::<1>(cfg).is_some(),
        2 => axis_maps::<2>(cfg).is_some(),
        _ => axis_maps::<3>(cfg).is_some(),
    }
}

/// the launch scope of a configuration, announcing a combination that runs as experimental under
/// the operator's opt-in
pub(super) fn validate_launch_scope(cfg: &Config, workers: usize) -> Result<(), String> {
    if let Some(property) = launch_scope(cfg, workers)? {
        eprintln!("SIMBI launch: experimental combination without a distributed gate: {property}");
    }
    Ok(())
}

/// the launch scope of a configuration: a refusal by name, or the property of a combination
/// admitted as experimental under the operator's opt-in. reads the configuration alone, so it
/// holds before and after the initial state is seeded. both callers apply `validate_run` to the
/// same configuration first, and that owns the mesh-motion, tracer and dye scope of every driver
pub(super) fn launch_scope(cfg: &Config, workers: usize) -> Result<Option<String>, String> {
    if cfg.coupled_rk3 && workers < 2 {
        return Err("coupled_rk3 launch requires at least two workers".into());
    }
    let refused = |what: &str| Err(format!("{what} is outside the distributed first release"));
    // single-precision workers hold the grids the single-precision run holds, on a flat spacetime
    // or around a schwarzschild hole
    if field_precision_of(cfg)? == FieldPrecision::Single {
        if let Some(refusal) = device_worker_precision_refusal(cfg!(feature = "gpu") && !cfg.coupled_rk3) {
            return Err(refusal.to_string());
        }
        if let Some(refusal) = single_precision_refusal(cfg) {
            return Err(refusal);
        }
        if let Some(refusal) = worker_precision_refusal(&cfg.spacetime) {
            return Err(refusal);
        }
    }
    if !matches!(
        cfg.regime.as_str(),
        "newtonian" | "rhd" | "isothermal" | "nmhd" | "imhd" | "rmhd"
    ) {
        return refused(&format!("the {} regime", cfg.regime));
    }
    // the magnetized substrate installs the limiter (plm, or pcm at a zero slope), the solver and
    // the edge EMF and has no door for a flattening or an equation of state; a request for one is
    // refused here so a comparison never appears to exercise a setting the run ignores
    if matches!(cfg.regime.as_str(), "nmhd" | "rmhd") {
        if cfg.ppm_flatten_full > 0.0 || cfg.ppm_flatten_onset > 0.0 {
            return refused(&format!("ppm flattening with the {} regime", cfg.regime));
        }
        if cfg.eos_name != "ideal" {
            return refused(&format!(
                "the {} equation of state with the {} regime",
                cfg.eos_name, cfg.regime
            ));
        }
        if cfg.wb_reconstruction {
            return refused(&format!(
                "well-balanced reconstruction with the {} regime",
                cfg.regime
            ));
        }
    }
    if !matches!(cfg.dims, 1..=3) {
        return refused(&format!("a {}-dimensional grid", cfg.dims));
    }
    // a curved spacetime carries the relativistic gas and the relativistic magnetized gas on the
    // kerr-schild charts, with or without excision, on a static mesh, refined on the
    // three-dimensional kerr-schild box; the relativistic gas carries immersed bodies on that box
    // when it is excised
    if cfg.spacetime != "minkowski" {
        // the single grid runs the baked GR-hydro and GR-MHD combinations, the launched workers the
        // ones the worker chart arms build
        let built = match cfg.regime.as_str() {
            "rhd" => launched_gr_hydro(cfg.dims, &cfg.coord_system, &cfg.spacetime),
            "rmhd" => baked_gr_mhd(cfg.dims, &cfg.coord_system, &cfg.spacetime),
            _ => {
                return refused(&format!(
                    "the {} spacetime with the {} regime",
                    cfg.spacetime, cfg.regime
                ));
            }
        };
        if !built {
            return refused(&format!(
                "the {} spacetime on the {}-dimensional {} chart",
                cfg.spacetime, cfg.dims, cfg.coord_system
            ));
        }
        if cfg.refinement_enabled && !launched_refined_gr(cfg) {
            return refused(&format!(
                "the {} spacetime with mesh refinement",
                cfg.spacetime
            ));
        }
        // the launched relativistic gas books the horizon ledger on the excised three-dimensional
        // kerr-schild box, the root merging every worker's shell partials; immersed bodies on a
        // relativistic regime are refused for every driver by `validate_run`
        let ledger_box = cfg.regime == "rhd"
            && cfg.dims == 3
            && cfg.coord_system == "cartesian"
            && matches!(cfg.spacetime.as_str(), "schwarzschild_ks" | "kerr_ks")
            && cfg.excision_radius > 0.0;
        if cfg.bonded_assembly.is_some() {
            return refused(&format!(
                "a bonded assembly on the {} spacetime",
                cfg.spacetime
            ));
        }
        if cfg.horizon_ledger && !ledger_box {
            return refused(&format!(
                "a horizon ledger with the {} regime on the {} spacetime off the excised three-dimensional kerr-schild box",
                cfg.regime, cfg.spacetime
            ));
        }
    }

    if cfg.refinement_enabled {
        validate_refined_launch_scope(cfg)?;
    }
    // a combination the launched tiles build as the single path does but that no distributed
    // gate has validated: refused by name, or run as experimental under an explicit opt-in.
    // successful construction is no evidence of validated support
    validate_tiled_balance(cfg)?;
    authorize_launch(
        ungated_launch_combination(cfg, workers),
        launch_experimental_opt_in(),
    )
}

/// the refined launch's gated scope: newtonian, relativistic or isothermal hydro or MHD on a 2D
/// (2.5D for MHD) or 3D uniform cartesian grid, hydro with nested refined levels up to the depth
/// the phase table's wire byte holds and MHD with one, every level of ratio two; open or periodic
/// boundaries with the patch clear of a periodic face; pcm, plm or
/// ppm with its flattening, a constant viscosity, a resistivity, user sources and gradient walls
/// where the outer scope admits them for the regime. every other refined combination is named and
/// refused.
fn validate_refined_launch_scope(cfg: &Config) -> Result<(), String> {
    let refused = |what: &str| {
        Err(format!(
            "{what} with mesh refinement is outside the distributed first release"
        ))
    };
    if !matches!(
        cfg.regime.as_str(),
        "newtonian" | "rhd" | "isothermal" | "nmhd" | "imhd" | "rmhd"
    ) {
        return refused(&format!("the {} regime", cfg.regime));
    }
    if !matches!(cfg.dims, 1..=3) {
        return refused(&format!("a {}-dimensional grid", cfg.dims));
    }
    if cfg.coord_system != "cartesian" {
        return refused(&format!("the {} chart", cfg.coord_system));
    }
    let mapped = axis_maps_any(cfg);
    if mapped {
        return refused("a non-uniform spacing");
    }
    let depth = 1 + cfg.refinement_regions.len();
    if cfg.refinement_regions.is_empty() {
        return refused("no refined region");
    }
    // the phase table of every level's subcycle fits the wire byte up to an implementation depth;
    // a deeper run is refused here, before any session is built, never truncated
    let stages = cfg.timestepping.stages().len() as u8;
    let band_seams = match cfg.dims {
        2 => launched_band_seams::<2>(cfg)?,
        3 => launched_band_seams::<3>(cfg)?,
        _ => Vec::new(),
    };
    if let Err(e) =
        symbi_sim::phase_table::PhaseTable::nested_banded(stages, 2, depth as u8, &band_seams)
    {
        return refused(&format!("{depth} levels, the root included ({e}),"));
    }
    // the root and seed plans carry the wrap of a periodic axis cut into tiles; the fine level and
    // its registers exchange inside the domain, so on a cut periodic axis the patch keeps clear of
    // the faces. an uncut periodic axis wraps within each tile, and the fine level of a patch
    // spanning it wraps with it; the root's parent face stencil and the nested levels' read the
    // periodic image along an axis their parent level spans
    let magnetized = matches!(cfg.regime.as_str(), "nmhd" | "imhd" | "rmhd");
    let nested = cfg.refinement_regions.len();
    if magnetized
        && nested > 1
        && !cfg.bodies.is_empty()
        && !gated_nested_magnetized_bodies(cfg, cfg.dims, nested)
    {
        return Err(format!(
            "immersed bodies with {} nested refinement levels on magnetized launched workers are \
             gated for one draining sink on a 2.5D cartesian newtonian MHD run alone (PLM, RK2, \
             HLLE, contact EMF, linear spacing, outflow walls, three levels, no resistive, viscous, \
             excised, driven or user-source term); run on one device or keep one refinement region",
            nested + 1
        ));
    }
    let seam = match cfg.dims {
        1 => patch_on_periodic_face::<1>(cfg)?,
        2 => patch_on_periodic_face::<2>(cfg)?,
        _ => patch_on_periodic_face::<3>(cfg)?,
    };
    if let Some(ax) = seam {
        return refused(&format!(
            "a refined patch on the periodic face of axis {ax}"
        ));
    }
    // a magnetized nested level reads its parent's faces through stencils compiled on the parent's
    // partition, which wraps along a periodic axis the parent level spans, cut into tiles or whole; a
    // nested patch on one periodic face of a cut axis is refused by the shared tiled admission
    if cfg.excision_radius > 0.0 && !launched_refined_gr(cfg) {
        return refused("excision");
    }
    Ok(())
}
