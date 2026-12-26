// =============================================================================
// run_checks.rs
//
// check that the requested operators and execution plan can run together.
//
// usage:
//   use crate::run_checks::validate_run;
// =============================================================================

use super::bodies;
use super::mesh_checks::{
    validate_axis_boundaries, validate_mesh_motion, validate_passive_scalar,
    validate_spherical_origin,
};
use super::validation::alpha_key_verdict;
use crate::bodies::admission;
use crate::config::{BodyParams, Config};
use crate::run::layout::{refinement_regions_nd, tile_partition, whole_grid, wrap_capability};
use symbi::prelude::{BoundaryType, Solver};

/// the semantic admission every driver applies before it builds anything: a configured setting
/// either reaches the kernels the run dispatches or is refused here by name. the single grid, the
/// host tiles and the launched workers all call it, so a capability decision lives in one place
pub(super) fn validate_run(cfg: &Config) -> Result<(), String> {
    admission::validate_porous_body_overlaps(&cfg.bodies)?;
    // the relativistic regimes carry no immersed-body operator: their kernel sets have no body
    // source, feedback or penalization fit for relativistic conserved variables, so a declared
    // body would either leave the gas untouched (rhd) or meet the newtonian penalization (rmhd).
    // the horizon ledger is the one body these regimes book, asked for by `horizon_ledger`
    if matches!(cfg.regime.as_str(), "rhd" | "rmhd")
        && (!cfg.bodies.is_empty() || cfg.binary.is_some())
    {
        return Err(format!(
            "immersed bodies on the {} regime are outside the supported physics: no relativistic \
             body operator exists, so a body would not act on the gas as declared; remove them, or set \
             horizon_ledger = True on an excised kerr-schild box for the horizon's mass and energy accounting",
            cfg.regime
        ));
    }
    // body gravity acts on the newtonian magnetized gases on a cartesian chart; a gravitating body
    // or binary on a curvilinear magnetized chart is refused, since its kernel set would leave the
    // gas unforced
    // an accreting body is a black hole and a body that neither accretes nor walls the gas is a bare
    // point mass; both pull with their mass, while a rigid wall's mass is its inertia
    const ACCRETION: u64 = 2;
    const RIGID: u64 = 1 << 4;
    let pulls = |b: &BodyParams| {
        b.mass != 0.0 && (b.capability & ACCRETION != 0 || b.capability & RIGID == 0)
    };
    let gravitating = cfg.bodies.iter().any(pulls) || cfg.binary.is_some();
    let magnetized_gravity = cfg.coord_system == "cartesian";
    if matches!(cfg.regime.as_str(), "nmhd" | "imhd") && gravitating && !magnetized_gravity {
        return Err(format!(
            "a gravitating immersed body on the {} regime with the {} chart is outside the supported \
             physics: body gravity acts on magnetized gas on a cartesian chart, so the declared mass \
             would exert no force on the gas",
            cfg.regime, cfg.coord_system
        ));
    }
    // the magnetized kernel sets reduce no gas force onto a body, so a two-way coupled body would
    // move as if the gas were absent
    if matches!(cfg.regime.as_str(), "nmhd" | "imhd")
        && cfg.bodies.iter().any(|b| b.two_way_coupling)
    {
        return Err(format!(
            "a two-way coupled immersed body on the {} regime is outside the supported physics: the \
             magnetized gas exerts no reaction force on a body, so it would move as if the gas were absent",
            cfg.regime
        ));
    }
    // the horizon ledger books the flux through the diagnostic shell of an excised cartesian
    // kerr-schild box
    if cfg.horizon_ledger && !bodies::builds_horizon_body(cfg) {
        return Err(
            "horizon_ledger books the flux through the horizon's diagnostic shell on an excised \
             cartesian kerr-schild box (a curved spacetime, a cartesian chart and excision_radius > 0)"
                .to_string(),
        );
    }
    // a user source acts on a magnetized run's hydro slots on the single grid; the refined
    // magnetized march carries none, on any driver
    if matches!(cfg.regime.as_str(), "nmhd" | "imhd" | "rmhd")
        && cfg.refinement_enabled
        && !cfg.source_jsons.is_empty()
    {
        return Err("user source expressions are not yet supported with mesh refinement on a magnetized regime".to_string());
    }
    // a declared periodic face wraps the grid on one device and across tiles and workers alike
    wrap_capability(
        cfg.boundaries.contains(&BoundaryType::Periodic),
        cfg.wb_reconstruction,
        !cfg.bodies.is_empty(),
    )?;
    validate_axis_boundaries(cfg)?;
    validate_spherical_origin(cfg)?;
    admission::validate_magnetic_slip_bodies(
        &cfg.bodies,
        &cfg.regime,
        cfg.dims,
        &cfg.coord_system,
        cfg.locally_isothermal,
    )?;
    admission::validate_magnetized_drain_bodies(
        &cfg.bodies,
        &cfg.regime,
        cfg.dims,
        &cfg.coord_system,
    )?;
    admission::check_horizon_shell_clearance(cfg)?;
    // static mesh refinement is wired for hydro (incl. globally-isothermal). the two cases
    // refused below need fine-level prolongation the transfer set does not carry:
    if cfg.refinement_enabled
        && cfg.regime.contains("mhd")
        && !((cfg.dims == 3 || cfg.dims == 2) && cfg.coord_system == "cartesian")
    {
        return Err(
            "mhd refinement requires a 3d or 2.5d cartesian grid (the CT \
                    reflux assumes 1/dx curl coefficients)"
                .to_string(),
        );
    }
    validate_mesh_motion(cfg)?;
    // immersed bodies + refinement: the finest-owns-bodies AMR sync (`hier.with_bodies` — full
    // bodies on the finest level, gravity-only proxy on coarser) is wired for every hydro regime
    // and, for the staggered field, for adiabatic Newtonian MHD and isothermal MHD on a 3D or 2.5D
    // cartesian grid with draining bodies (transparent, resistive, or magnetic-slip coupling). the finest level
    // owns the drain, the slip, and the receipts; the coarser levels carry gravity-only
    // proxies; the coupled root step is a transaction over every level. a rigid or shaped body
    // on a refined staggered grid is refused.
    if !cfg.bodies.is_empty() && cfg.refinement_enabled && cfg.regime.contains("mhd") {
        admission::validate_refined_mhd_bodies(
            &cfg.bodies,
            &cfg.regime,
            cfg.dims,
            &cfg.coord_system,
            cfg.locally_isothermal,
        )?;
    }
    // a curved spacetime is a relativistic construct: only the relativistic regimes compose
    // with it (the non-relativistic kernel rows are never baked with a spacetime slug).
    if cfg.spacetime != "minkowski" && !matches!(cfg.regime.as_str(), "rhd" | "rmhd") {
        return Err(format!(
            "spacetime '{}' requires a relativistic regime (rhd or rmhd); got '{}'",
            cfg.spacetime, cfg.regime
        ));
    }
    // the relativistic gas flux on a curved spacetime is baked for HLLE alone (with its rusanov
    // first-order fallback): a request for another solver is refused here, before any driver
    // builds a kernel set
    if cfg.spacetime != "minkowski" && cfg.regime == "rhd" {
        if let Some(refusal) = cfg.solver.curved_gas_refusal(&cfg.spacetime) {
            return Err(refusal);
        }
    }
    // the magnetized flux on a curved spacetime is baked for HLLE and HLLD (with the rusanov
    // first-order fallback): a request for a contact-resolving solver is refused here, where the
    // curved flux name carries no tag for it and would resolve to the HLLE kernel
    if cfg.spacetime != "minkowski" && cfg.regime == "rmhd" {
        if let Some(refusal) = cfg.solver.curved_magnetized_refusal(&cfg.spacetime) {
            return Err(refusal);
        }
    }
    // bonded fragments ride the uni-grid cartesian newtonian/isothermal paths:
    // the per-fragment support-box dispatch plus the host bonded subcycle.
    // every other combination has no fragment step yet and must fail loud —
    // a silently frozen cluster would read as a valid static wall array.
    if let Some(asm) = &cfg.bonded_assembly {
        let n = asm.positions.len();
        if !matches!(cfg.regime.as_str(), "newtonian" | "isothermal") {
            return Err(format!(
                "bonded_assembly ({n} fragments) is wired for newtonian/isothermal hydro; \
                 got regime '{}'",
                cfg.regime
            ));
        }
        if cfg.coord_system != "cartesian" {
            return Err(format!(
                "bonded_assembly ({n} fragments) requires a cartesian chart (per-fragment \
                 support boxes); got '{}'",
                cfg.coord_system
            ));
        }
        if cfg.refinement_enabled {
            return Err(format!(
                "bonded_assembly ({n} fragments) does not support refinement yet (no \
                 fragment step on the hierarchy)"
            ));
        }
        // gpus > 1 is wired: the decomposed body step sums each fragment's per-tile fluid load and
        // runs the bonded dem subcycle on the total, replicated across tiles
        // so the assembly evolves identically. refinement with fragments stays refused above.
        if cfg.dims < 2 {
            return Err(format!(
                "bonded_assembly ({n} fragments) needs a 2d or 3d grid (bond torques are \
                 degenerate in 1d)"
            ));
        }
        if cfg.mesh_motion {
            return Err(format!(
                "bonded_assembly ({n} fragments) is not wired with mesh motion"
            ));
        }
    }
    // the passive scalar: the chi kernels are baked cartesian, and every unwired combination
    // fails loud, since a silently undyed or wrongly dyed run reads as valid science
    validate_passive_scalar(cfg)?;
    // mass-transport tracers consume the accepted finite-volume density flux.
    // curvilinear decomposition and mesh motion still require explicit
    // material-volume geometry in the decomposed driver.
    // non-ideal transport. the baked matrix is narrower than the config surface, so an
    // unsupported chart would otherwise surface mid-run as an unbaked-kernel panic rather than a
    // config-time refusal — a worse failure than the loud startup rejection every other capability
    // gets. the accepted sets below mirror `gen_viscous` / `gen_resistive` in symbi-aot/build.rs.
    // scoped to the regimes whose kernel sets actually dispatch a viscous operator. the
    // relativistic regimes carry none, so a viscosity or `viscosity_alpha` configured on one is
    // refused by name; a bare `alpha` there is a problem's own quantity (a wave amplitude, say)
    // and is left alone.
    let viscous_regime = matches!(
        cfg.regime.as_str(),
        "newtonian" | "isothermal" | "nmhd" | "imhd"
    );
    if !viscous_regime && (cfg.viscosity != 0.0 || cfg.alpha != 0.0) {
        return Err(format!(
            "viscous transport is not built for the {} regime: the configured viscosity = {} and \
             viscosity_alpha = {} would have no effect; set both to 0",
            cfg.regime, cfg.viscosity, cfg.alpha
        ));
    }
    alpha_key_verdict(&cfg.regime, cfg.bare_alpha_key, cfg.alpha)?;
    // the alpha law reads the local sound speed from the pressure, which isothermal MHD carries
    // no field for; isothermal hydro reads the constant cs
    if cfg.regime == "imhd" && cfg.alpha != 0.0 {
        return Err(format!(
            "alpha-disk viscosity on the imhd regime: the configured viscosity_alpha = {} reads the              local sound speed from a pressure isothermal MHD does not carry; use a constant              viscosity",
            cfg.alpha
        ));
    }
    if viscous_regime && (cfg.viscosity > 0.0 || cfg.alpha > 0.0) {
        // the shear operator is a face-centered stencil over at least two grid axes; there is no
        // 1d instance (a single-axis shear has no transverse gradient to diffuse).
        if cfg.dims < 2 {
            return Err(format!(
                "viscosity needs a 2d or 3d grid (the shear stencil has no transverse axis in 1d); \
                 got dims = {}",
                cfg.dims
            ));
        }
        if !matches!(
            cfg.coord_system.as_str(),
            "cartesian" | "cylindrical" | "axis_cylindrical" | "planar_cylindrical" | "spherical"
        ) {
            return Err(format!(
                "viscosity is baked for the cartesian, cylindrical, and spherical charts; got \
                 coord_system = '{}'",
                cfg.coord_system
            ));
        }
        // the alpha law reads Omega_K from the central body's mass, so a body must exist to
        // define it. `alpha` without one silently divides by a mass that was never set.
        if cfg.alpha > 0.0 && cfg.bodies.is_empty() {
            return Err(
                "alpha-disk viscosity reads the keplerian frequency from immersed body 0; the \
                 config declares no bodies"
                    .to_string(),
            );
        }
    }
    if cfg.resistivity > 0.0 {
        if !cfg.regime.contains("mhd") {
            return Err(format!(
                "resistivity is an MHD operator (the eta*J edge EMF); got regime '{}'",
                cfg.regime
            ));
        }
        if cfg.dims < 2 {
            return Err(format!(
                "resistivity needs a 2d or 3d grid (the edge EMF curl has no transverse axis in \
                 1d); got dims = {}",
                cfg.dims
            ));
        }
        if !matches!(
            cfg.coord_system.as_str(),
            "cartesian" | "cylindrical" | "axis_cylindrical" | "planar_cylindrical" | "spherical"
        ) {
            return Err(format!(
                "resistivity is baked for the cartesian, cylindrical, and spherical charts; got \
                 coord_system = '{}'",
                cfg.coord_system
            ));
        }
    }
    if cfg.n_tracers > 0 {
        if !matches!(cfg.tracer_scheme.as_str(), "discrete" | "ito2" | "ito3") {
            return Err(format!(
                "tracer_scheme must be one of discrete, ito2, or ito3; got '{}'",
                cfg.tracer_scheme
            ));
        }
        if !matches!(
            cfg.regime.as_str(),
            "newtonian" | "rhd" | "isothermal" | "nmhd" | "rmhd" | "imhd"
        ) {
            return Err(format!(
                "n_tracers = {} is wired for hydro and mhd; got '{}'",
                cfg.n_tracers, cfg.regime
            ));
        }
        if cfg.coord_system != "cartesian" || cfg.spacetime != "minkowski" {
            return Err(format!(
                "n_tracers = {} requires a flat cartesian chart until curvilinear decomposed \
                 transport geometry is wired; got ({}, {})",
                cfg.n_tracers, cfg.coord_system, cfg.spacetime
            ));
        }
        if !cfg.cohort_ic.is_empty() && cfg.refinement_enabled {
            return Err(
                "tracer_cohort seeding on a refined hierarchy requires a composite-level \
                 cohort field and is not wired yet"
                    .to_string(),
            );
        }
    }
    if !cfg.cohort_ic.is_empty() && cfg.n_tracers == 0 {
        return Err("tracer_cohort requires n_tracers > 0".to_string());
    }
    // ppm evolution reconstruction: baked for the flat cartesian newtonian ideal-gas family
    if cfg.reconstruction_name == "ppm" {
        if cfg.regime != "newtonian" {
            return Err(format!(
                "ppm reconstruction is wired for the newtonian (adiabatic ideal-gas) \
                 regime only; got '{}'",
                cfg.regime
            ));
        }
        if cfg.coord_system != "cartesian" || cfg.spacetime != "minkowski" {
            return Err(format!(
                "ppm reconstruction requires a flat cartesian chart; got ({}, {})",
                cfg.coord_system, cfg.spacetime
            ));
        }
    }
    // the synge (taub-mathews) eos: baked for the flat rhd family only
    if cfg.eos_name == "synge" {
        if cfg.regime != "rhd" {
            return Err(format!(
                "eos = 'synge' (taub-mathews) is a relativistic closure and is wired \
                 for the rhd regime only; got '{}'",
                cfg.regime
            ));
        }
        if cfg.spacetime != "minkowski" {
            return Err(format!(
                "eos = 'synge' requires a flat (minkowski) spacetime; got '{}'",
                cfg.spacetime
            ));
        }
    }
    // the stationary target declares the gas alone; a passive scalar has no target concentration
    // for its interface flux to difference against
    if cfg.equilibrium_json.is_some() && cfg.dyed() {
        return Err(
            "the passive scalar carries no declared target concentration, so its interface flux \
             has nothing to difference against; drop the passive scalar or the stationary target"
                .to_string(),
        );
    }
    // a neumann or robin wall maps to a skipped ghost fill on the magnetized substrates, which
    // register no gradient pass: the prescribed gradient would never be applied
    if cfg.regime.contains("mhd") && !cfg.gradient_bcs.is_empty() {
        return Err(format!(
            "a neumann or robin wall with the {} regime: the magnetized substrates fill no \
             gradient ghost; use outflow, reflect, periodic or a driven face",
            cfg.regime
        ));
    }
    // the balanced reconstruction is installed on the newtonian substrate alone
    if cfg.wb_reconstruction && cfg.regime != "newtonian" {
        return Err(format!(
            "wb_reconstruction with the {} regime: the balanced reconstruction is built for the \
             newtonian regime only; unset it",
            cfg.regime
        ));
    }
    // the isothermal hydro substrate evaluates the hlle flux
    if cfg.regime == "isothermal" && cfg.solver != Solver::Hlle {
        return Err(format!(
            "solver = '{}' with the isothermal regime: isothermal hydro evaluates the hlle flux; \
             set solver = hlle",
            format!("{:?}", cfg.solver).to_lowercase()
        ));
    }
    Ok(())
}

/// the admission of every tiled march, in-process host tiles and launched workers alike: the
/// operators the single grid applies that no tiled driver carries yet are refused by name
pub(super) fn validate_tiled_march(cfg: &Config) -> Result<(), String> {
    // the gas and isothermal tiles, flat and refined, read a stationary target's residual off the
    // tiled pipeline and lay a declared perturbation over it; the magnetized tiles carry none
    if cfg.equilibrium_json.is_some()
        && !matches!(cfg.regime.as_str(), "newtonian" | "rhd" | "isothermal")
    {
        return Err(format!(
            "an equilibrium prescription with several tiles awaits its tiled residual on the {} \
             regime; run it on one device",
            cfg.regime
        ));
    }
    // the tiles wrap a periodic axis cut into them on the root and on every level spanning that
    // axis whole, its staggered faces included; a nested patch reaching one face of it is refused
    if cfg.refinement_enabled && cfg.refinement_regions.len() > 1 {
        let reached = match cfg.dims {
            1 => nested_patch_on_cut_periodic_face::<1>(cfg)?,
            2 => nested_patch_on_cut_periodic_face::<2>(cfg)?,
            _ => nested_patch_on_cut_periodic_face::<3>(cfg)?,
        };
        if let Some(ax) = reached {
            return Err(format!(
                "a nested refined patch reaching the periodic face of axis {ax}, which is cut into tiles, \
                 short of a patch spanning the whole axis, is outside the tiled runs; span the axis, \
                 keep the nested regions clear of its faces or run on one device"
            ));
        }
    }
    Ok(())
}

/// the first periodic axis cut into tiles whose face a nested region reaches without spanning the
/// whole axis: a nested level spanning it wraps across the tiles at the seam, a level reaching one
/// face alone would wrap onto its own opposite side
fn nested_patch_on_cut_periodic_face<const D: usize>(
    cfg: &Config,
) -> Result<Option<usize>, String> {
    let whole = whole_grid::<D>(cfg);
    let regions = refinement_regions_nd::<D>(&cfg.refinement_regions)?;
    let cell = |x: f64, ax: usize| ((x - cfg.x_lo[ax]) / cfg.dx[ax]).round() as isize;
    let n: [usize; D] = std::array::from_fn(|ax| cfg.n_cells[ax]);
    let counts = tile_partition(n, cfg)?.counts();
    for region in regions.iter().skip(1) {
        for ax in (0..D).filter(|&ax| counts[ax] > 1 && whole.periodic(ax)) {
            let (lo, hi) = (
                cell(region.x_lo[ax], ax) <= 0,
                cell(region.x_hi[ax], ax) >= n[ax] as isize,
            );
            if (lo || hi) && !(lo && hi) {
                return Ok(Some(ax));
            }
        }
    }
    Ok(None)
}

pub(super) fn validate_gpu_request(n_gpus: usize) -> Result<(), String> {
    if n_gpus <= 1 {
        return Ok(());
    }
    #[cfg(not(feature = "gpu"))]
    {
        // the same switch that folds logical devices onto too few physical ones runs the
        // decomposed path as host tiles here: the whole build + scatter + exchange + gather +
        // checkpoint path on one cpu, so a decomposed run can be diffed against the single grid
        // without a device. no parallelism.
        if std::env::var("SYMBI_GPU_OVERSUBSCRIBE").is_ok() {
            eprintln!(
                "warning: gpus={n_gpus} on a cpu build; running {n_gpus} host tiles \
                 (SYMBI_GPU_OVERSUBSCRIBE) -- correctness check only, no speedup."
            );
            return Ok(());
        }
        Err(format!(
            "gpus={n_gpus} requested, but this is a cpu build. multi-gpu needs a gpu build: \
             `./dev.py install --gpu` (nvidia) or `--hip` (amd)."
        ))
    }
    #[cfg(feature = "gpu")]
    {
        let avail = symbi::symbi_xpu::device_count().unwrap_or(0) as usize;
        if n_gpus > avail {
            // oversubscribe escape hatch: fold N logical devices onto the
            // available physical ones (distinct contexts via the modulo map in cuda.rs/hip.rs).
            // no real parallelism, but it lets the whole decomposed path (build + scatter +
            // evolve + gather + checkpoint) be validated on a single card -- run the same problem
            // at gpus=1 and gpus=2 and diff the checkpoints. opt-in so a genuine "too few gpus"
            // misconfiguration on a cluster still errors loudly.
            if std::env::var("SYMBI_GPU_OVERSUBSCRIBE").is_err() {
                return Err(format!(
                    "gpus={n_gpus} requested, but only {avail} gpu(s) are visible. select/limit \
                     with CUDA_VISIBLE_DEVICES or ROCR_VISIBLE_DEVICES, lower gpus, or set \
                     SYMBI_GPU_OVERSUBSCRIBE=1 to fold the logical devices onto the {avail} \
                     physical one(s) for a correctness test."
                ));
            }
            eprintln!(
                "warning: gpus={n_gpus} > {avail} visible; oversubscribing onto {avail} physical \
                 device(s) (SYMBI_GPU_OVERSUBSCRIBE) -- correctness check only, no speedup."
            );
        }
        // the decomposed run loop supports hydro; per-regime support is
        // enforced in `dispatch_and_run` so non-hydro regimes error and never silently fall
        // back to one device.
        Ok(())
    }
}
