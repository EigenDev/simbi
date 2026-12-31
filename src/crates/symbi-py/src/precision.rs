// =============================================================================
// precision.rs
//
// resolve field precision and check the requested driver and device.
//
// usage:
//   let precision = resolve_precision(requested, checkpoint)?;
// =============================================================================

use super::bodies;
use crate::config::{Config, FieldPrecision};

/// the precision this run holds its fields in: the configuration's request; where it leaves the
/// precision unsaid, the precision of the checkpoint it resumes, and double precision on a fresh
/// run. a checkpoint's precision is the element type its field datasets are stored in, and a
/// request for another is refused here, before the run builds or writes anything: a resume
/// converts no field.
pub(super) fn resolve_precision(
    requested: Option<FieldPrecision>,
    checkpoint: Option<&str>,
) -> Result<FieldPrecision, String> {
    let held = match checkpoint {
        Some(path) => {
            let stored = symbi_sim::checkpoint::checkpoint_field_precision(path)
                .map_err(|e| format!("checkpoint '{path}': {e}"))?;
            Some((path, FieldPrecision::parse(stored.name())?))
        }
        None => None,
    };
    match (requested, held) {
        (Some(asked), Some((path, held))) if asked != held => Err(format!(
            "field_precision = {} against the checkpoint '{path}', whose fields are stored as {} (level_0/conserved/den): \
             a resume continues in the checkpoint's precision and converts no field. leave field_precision unset to resume in {}",
            asked.name(),
            held.name(),
            held.name()
        )),
        (Some(asked), _) => Ok(asked),
        (None, Some((_, held))) => Ok(held),
        (None, None) => Ok(FieldPrecision::Double),
    }
}

fn precision_error(what: &str) -> String {
    format!(
        "field_precision = f32 with {what}: single-precision fields run on a host grid of a magnetized ideal gas (including refined Cartesian planes and boxes) or of the flat plane of a newtonian, special-relativistic or isothermal gas or of the flat line or box or the spherical (r, theta) shell of a newtonian gas or of the cylindrical (r, z) plane of a newtonian, special-relativistic or isothermal gas, whole, cut into in-process tiles or held by launched workers, the flat newtonian plane with a passive scalar among them; this combination runs in f64"
    )
}

pub(super) fn validate_dye_precision(cfg: &Config) -> Result<(), String> {
    // the dye rides the flat cartesian plane of the newtonian gas
    let dyed_plane = cfg.regime == "newtonian"
        && cfg.dims == 2
        && cfg.coord_system == "cartesian"
        && cfg.spacetime == "minkowski";
    if cfg.field_precision == FieldPrecision::Single && cfg.dyed() && !dyed_plane {
        return Err(precision_error(&format!(
            "a passive scalar on the {} chart in {} dimensions with the {} regime",
            cfg.coord_system, cfg.dims, cfg.regime
        )));
    }
    Ok(())
}

/// report the first constraint on a single-precision march. flat Cartesian
/// ideal MHD supports refined host grids on one or more tiles and workers.
/// other regimes and devices have their own chart and field requirements.
pub(super) fn single_precision_refusal(cfg: &Config) -> Option<String> {
    let named = |what: &str| Some(precision_error(what));
    if cfg!(feature = "gpu") {
        let opted = std::env::var(SINGLE_PRECISION_DEVICE_SWITCH).is_ok_and(|v| v == "1");
        // each launched predictor process sees one device for all of its tiles.
        let devices = if cfg.coupled_rk3 { 1 } else { cfg.n_gpus };
        if let Some(refusal) =
            device_precision_refusal(&cfg.regime, cfg.dims, &cfg.spacetime, devices, opted)
        {
            return Some(refusal);
        }
        // a census reads single-precision fields widened to f64 on host memory
        if !cfg.census_jsons.is_empty() {
            return named("a registered reduction on a device build");
        }
    }
    match cfg.regime.as_str() {
        "rmhd" | "nmhd" => {}
        // the gas the march carries beside the magnetized states: the flat plane of a newtonian,
        // of a special-relativistic or of an isothermal gas
        "newtonian" | "rhd" if cfg.dims == 2 && cfg.spacetime == "minkowski" => {}
        // the newtonian gas on the flat line and in the flat box
        "newtonian" if matches!(cfg.dims, 1 | 3) && cfg.spacetime == "minkowski" => {}
        // the flat plane of an isothermal gas, under one sound speed or under the sound speed
        // its rows state cell by cell
        "isothermal" if cfg.dims == 2 && cfg.spacetime == "minkowski" => {}
        gas @ ("newtonian" | "rhd" | "isothermal") => {
            return named(&format!(
                "the {gas} regime on the {} spacetime in {} dimensions",
                cfg.spacetime, cfg.dims
            ));
        }
        other => return named(&format!("the {other} regime")),
    }
    // beside the cartesian grids: the spherical (r, theta) shell of the newtonian gas, and the
    // axisymmetric cylindrical (r, z) plane of the newtonian, the special-relativistic and the
    // isothermal gas under one sound speed
    let curved_plane = matches!(cfg.regime.as_str(), "newtonian" | "rhd" | "isothermal")
        && cfg.dims == 2
        && cfg.spacetime == "minkowski";
    let shell = curved_plane && cfg.regime == "newtonian" && cfg.coord_system == "spherical";
    let rz_plane = curved_plane
        && cfg.coord_system == "cylindrical"
        && cfg.cyl_plane == symbi_sim::state::CylPlane::Rz;
    if cfg.coord_system == "cylindrical" && curved_plane && !rz_plane {
        return named(&format!(
            "the cylindrical (r, phi) plane with the {} regime",
            cfg.regime
        ));
    }
    if rz_plane && cfg.locally_isothermal {
        return named("a locally isothermal closure on the cylindrical (r, z) plane");
    }
    if cfg.coord_system != "cartesian" && !shell && !rz_plane {
        return named(&format!(
            "the {} chart in {} dimensions with the {} regime",
            cfg.coord_system, cfg.dims, cfg.regime
        ));
    }
    let flat = cfg.spacetime == "minkowski";
    let curved_box = cfg.regime == "rmhd"
        && cfg.dims == 3
        && matches!(cfg.spacetime.as_str(), "schwarzschild_ks" | "kerr_ks");
    if !flat && !curved_box {
        return named(&format!(
            "the {} spacetime in {} dimensions",
            cfg.spacetime, cfg.dims
        ));
    }
    if cfg.refinement_enabled
        && ((cfg!(feature = "gpu") && !cfg.coupled_rk3)
            || !flat
            || !matches!(cfg.dims, 2 | 3)
            || !matches!(cfg.regime.as_str(), "nmhd" | "rmhd")
            || !cfg.census_jsons.is_empty())
    {
        return named(
            "mesh refinement outside two- or three-dimensional Cartesian ideal MHD on the host without a census",
        );
    }
    if cfg.eos_name != "ideal" {
        return named(&format!("the {} equation of state", cfg.eos_name));
    }
    if bodies::carries_bodies(cfg) || cfg.bonded_assembly.is_some() {
        return named("immersed bodies");
    }
    if cfg.n_tracers > 0 || !cfg.cohort_ic.is_empty() {
        return named("tracers");
    }
    if cfg.mesh_motion || cfg.motion_json.is_some() {
        return named("a moving mesh");
    }
    if cfg.viscosity != 0.0 || cfg.alpha != 0.0 || cfg.resistivity != 0.0 {
        return named("viscosity or resistivity");
    }
    if cfg.excision_radius > 0.0 {
        return named("a horizon excision");
    }
    if !cfg.source_jsons.is_empty() || !cfg.driven_exprs.is_empty() || !cfg.gradient_bcs.is_empty()
    {
        return named("a user source or a driven boundary");
    }
    if cfg.equilibrium_json.is_some() || cfg.perturbation_json.is_some() {
        return named("a declared equilibrium or a seeded perturbation");
    }
    if cfg.wb_reconstruction || cfg.azimuthal_shear.is_some() {
        return named("well-balanced reconstruction or an azimuthal shear");
    }
    None
}

/// why launched workers run a single-precision request the one-host run admits in f64, or
/// `None` on the spacetimes whose single-precision workers are held to the one-grid run by two
/// processes: flat space, and the schwarzschild hole on the three-dimensional kerr-schild box,
/// the one curved chart `single_precision_refusal` admits beside the spinning hole's
pub(super) fn worker_precision_refusal(spacetime: &str) -> Option<String> {
    if matches!(spacetime, "minkowski" | "schwarzschild_ks") {
        return None;
    }
    Some(format!(
        "field_precision = f32 on launched workers on the {spacetime} spacetime: single-precision workers hold a flat cartesian grid or the schwarzschild kerr-schild box; this combination runs in f64, or in f32 on one host"
    ))
}

/// the switch that admits single-precision fields on a device build, within `device_precision_refusal`
const SINGLE_PRECISION_DEVICE_SWITCH: &str = "SIMBI_F32_DEVICE";

/// why a device build runs a single-precision request in f64, or `None` where it holds the
/// fields in f32 on the device: the flat two-dimensional relativistic magnetized gas on one grid
/// and one device, asked for by the switch. the single-precision kernels of every other
/// combination, and single-precision device tiles and device workers, have no device execution
/// on record
fn device_precision_refusal(
    regime: &str,
    dims: usize,
    spacetime: &str,
    devices: usize,
    opted: bool,
) -> Option<String> {
    let scope = "the flat two-dimensional rmhd grid on one device";
    if !opted {
        return Some(format!(
            "field_precision = f32 with a device build: single-precision fields on a device are opt-in for {scope} ({SINGLE_PRECISION_DEVICE_SWITCH}=1) and run in f64 otherwise"
        ));
    }
    let outside = if regime != "rmhd" {
        Some(format!("the {regime} regime"))
    } else if dims != 2 {
        Some(format!("a {dims}-dimensional grid"))
    } else if spacetime != "minkowski" {
        Some(format!("the {spacetime} spacetime"))
    } else if devices != 1 {
        Some(format!("{devices} tiles or devices"))
    } else {
        None
    };
    outside.map(|what| format!("field_precision = f32 with a device build and {what}: {SINGLE_PRECISION_DEVICE_SWITCH}=1 admits {scope}; this combination runs in f64"))
}

/// why single-precision tiles refuse a primitive row of `width` columns, read from the
/// configuration and the width alone. a gas tile holds the density, one velocity component an
/// axis and the pressure; an isothermal plane holds (rho, v1, v2), closed by the cell's pressure,
/// the source of its sound speed, under a locally isothermal closure. a magnetized row takes
/// the checks every precision shares
pub(super) fn single_precision_row_refusal(cfg: &Config, width: usize) -> Option<String> {
    match cfg.regime.as_str() {
        "newtonian" | "rhd" if width != cfg.dims + 2 => Some(format!(
            "field_precision = f32 with a gas row of {width} primitive columns on a grid of {} dimensions: single-precision gas fields hold the density, one velocity component an axis and the pressure, {} columns; this combination runs in f64",
            cfg.dims,
            cfg.dims + 2
        )),
        "isothermal" => {
            let want = if cfg.locally_isothermal { 4 } else { 3 };
            (width != want).then(|| format!(
                "field_precision = f32 with an isothermal plane of {width} primitive columns: single-precision isothermal fields hold the columns (rho, v1, v2) of two momentum components, and the local pressure after them under a locally isothermal closure, {want} here; this combination runs in f64"
            ))
        }
        _ => None,
    }
}

/// the refusal of the field precision the configuration decides: a single-precision request
/// on a combination `single_precision_refusal` leaves to double precision. the precision is
/// the configured one, or on a resumed run that leaves it unset the element type of the
/// checkpoint's fields, read from the file's header. the run and the validation entry both
/// apply this ahead of the single-precision march
pub(super) fn validate_precision(cfg: &Config) -> Result<(), String> {
    if cfg.field_precision == FieldPrecision::Single {
        if let Some(refusal) = single_precision_refusal(cfg) {
            return Err(refusal);
        }
    }
    Ok(())
}

/// why a device build refuses single-precision launched workers. a worker's own tiles exchange
/// by the local copy and its strips cross to other workers through the fabric, each in the
/// field's element on every build; the staged and the peer device copies compile for either
/// width. the refusal stands on the execution record: single-precision workers have run on
/// host builds
pub(super) fn device_worker_precision_refusal(device_build: bool) -> Option<&'static str> {
    device_build.then_some(
        "field_precision = f32 on launched workers of a device build: single-precision workers have run on host builds alone, their device execution is untried; this combination runs in f64 on a device build and in f32 on a host build",
    )
}

#[cfg(test)]
mod device_precision_tests {
    use super::device_precision_refusal;

    #[test]
    fn the_switch_admits_one_flat_plane_of_rmhd_on_one_device_and_nothing_else() {
        assert!(device_precision_refusal("rmhd", 2, "minkowski", 1, true).is_none());
        // without the switch the admitted combination itself is refused, naming the switch
        let unasked = device_precision_refusal("rmhd", 2, "minkowski", 1, false)
            .expect("an unasked device run");
        assert!(
            unasked.contains("SIMBI_F32_DEVICE=1") && unasked.contains("opt-in"),
            "{unasked}"
        );
        for (regime, dims, spacetime, devices, named) in [
            ("nmhd", 2, "minkowski", 1, "the nmhd regime"),
            ("rmhd", 3, "minkowski", 1, "a 3-dimensional grid"),
            ("rmhd", 1, "minkowski", 1, "a 1-dimensional grid"),
            ("rmhd", 2, "kerr_ks", 1, "the kerr_ks spacetime"),
            ("rmhd", 2, "minkowski", 2, "2 tiles or devices"),
        ] {
            let refusal = device_precision_refusal(regime, dims, spacetime, devices, true)
                .unwrap_or_else(|| panic!("{regime} {dims}D {spacetime} on {devices} admitted"));
            assert!(
                refusal.contains(named) && refusal.contains("runs in f64"),
                "{refusal}"
            );
        }
    }
}

#[cfg(test)]
mod worker_precision_tests {
    use super::{device_worker_precision_refusal, worker_precision_refusal};

    #[test]
    fn a_device_build_refuses_single_precision_workers_on_their_execution_record() {
        assert!(device_worker_precision_refusal(false).is_none());
        let refusal = device_worker_precision_refusal(true)
            .expect("single-precision workers of a device build");
        assert!(
            refusal.starts_with("field_precision = f32 on launched workers of a device build"),
            "{refusal}"
        );
        assert!(
            refusal.contains("their device execution is untried")
                && refusal.contains("runs in f64 on a device build and in f32 on a host build"),
            "{refusal}"
        );
        // the transports move either element: the refusal names the execution record alone
        assert!(!refusal.contains("transport"), "{refusal}");
    }

    #[test]
    fn single_precision_workers_hold_flat_space_and_the_schwarzschild_box() {
        assert!(worker_precision_refusal("minkowski").is_none());
        assert!(worker_precision_refusal("schwarzschild_ks").is_none());
        let spinning = worker_precision_refusal("kerr_ks")
            .expect("the spinning hole on single-precision workers");
        assert!(
            spinning.contains("the kerr_ks spacetime") && spinning.contains("runs in f64"),
            "{spinning}"
        );
    }
}
