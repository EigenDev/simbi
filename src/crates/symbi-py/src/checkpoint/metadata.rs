// =============================================================================
// metadata.rs
//
// run configuration and conservation receipts stored with checkpoint fields.
//
// usage:
//  let meta = checkpoint_metadata(cfg, index);
// =============================================================================

use symbi::prelude::BoundaryType;
use symbi_io::Metadata;
use symbi_sim::state::CtMethod;

use crate::config::Config;
use crate::parse::timestepping_from_str;
use crate::{BUILD_GIT_DIRTY, BUILD_GIT_SHA, build_source_id};

/// author the metadata the frozen v2.0 reader requires beyond what
/// `write_checkpoint` derives from SimState (it already writes gamma, cfl, time,
/// dt, iteration, dimensions, halo_radius, regime, coord_system, timestepping,
/// is_mhd, is_relativistic). these are the spatial-scheme + run-control fields,
/// authored from the python config dict (the single source of truth).
pub(crate) fn checkpoint_metadata(cfg: &Config, checkpoint_index: u64) -> Metadata {
    let boundary_conditions = cfg
        .boundaries
        .iter()
        .map(|boundary| match boundary {
            BoundaryType::Periodic => "periodic",
            BoundaryType::Outflow => "outflow",
            BoundaryType::Reflect => "reflecting",
            BoundaryType::Axis => "axis",
            BoundaryType::CoarseFine => "coarse_fine",
            BoundaryType::Driven(_) => "dynamic",
            BoundaryType::Neumann(_) => "neumann",
            BoundaryType::Robin(_) => "robin",
        })
        .collect::<Vec<_>>()
        .join(",");
    with_conservation_ledger(Metadata::new()
        .with("build_git_sha", BUILD_GIT_SHA)
        .with("build_git_dirty", BUILD_GIT_DIRTY)
        .with("build_source_id", build_source_id())
        .with("config_source", cfg.config_source.as_str())
        .with("config_sha256", cfg.config_sha256.as_str())
        .with("solver", cfg.solver_name.as_str())
        .with("reconstruction", cfg.reconstruction_name.as_str())
        .with("eos", cfg.eos_name.as_str())
        .with("ppm_flatten_onset", cfg.ppm_flatten_onset)
        .with("ppm_flatten_full", cfg.ppm_flatten_full)
        .with("plm_theta", cfg.plm_theta)
        .with("viscosity", cfg.viscosity)
        .with("tend", cfg.t_final)
        .with("dlogt", cfg.dlogt)
        .with("checkpoint_index", checkpoint_index)
        .with("checkpoint_interval", cfg.checkpoint_interval)
        .with("x1_spacing", cfg.x1_spacing.as_str())
        .with("x1_spacing_ratio", cfg.x1_spacing_ratio)
        .with("x2_spacing", cfg.x2_spacing.as_str())
        .with("x2_spacing_ratio", cfg.x2_spacing_ratio)
        .with("x3_spacing", cfg.x3_spacing.as_str())
        .with("x3_spacing_ratio", cfg.x3_spacing_ratio)
        .with("boundary_conditions", boundary_conditions)
        // the reconstruction-balance discriminator. `solver = hllc_lm` changed meaning when
        // the clamped variant was retired (2026-08-15): a checkpoint recording the solver
        // name without this attribute is clamp-era by construction, and the python restart
        // guard refuses to continue it under the new numerics. every new file must record
        // it, else the guard would refuse its own series on first resume.
        .with("wb_reconstruction", cfg.wb_reconstruction)
        .with("initial_time", cfg.start_time)
        .with("time_unit", cfg.time_unit)
        .with("time_unit_label", cfg.time_unit_label.as_str())
        // the stationary target the scheme is well-balanced against, verbatim. it is not a field,
        // so nothing else in the file records it, and a run resumed against a different target
        // integrates different equations while looking identical from the outside. an empty string
        // records the ordinary case of no declared target.
        .with(
            "equilibrium_target",
            cfg.equilibrium_json.as_deref().unwrap_or(""),
        )
        // the edge EMF of a magnetized run: a scheme choice with no field of its own, so a run
        // resumed under the other scheme would continue the file's faces under a different
        // induction update. an empty string records a run without a staggered field.
        .with("poynting_energy_flux", cfg.poynting_energy_flux)
        .with("ct_method", ct_method_name(cfg))
        // the walls that pass outflow and refuse inflow, one flag per face of the first two axes
        // (axis 0 low and high, then axis 1), so a reader names the boundary method the file evolved
        .with("outward_only_walls", outward_walls_text(cfg)))
    .with_excision_scales(cfg)
}

/// the scales of the excision floors in a checkpoint's metadata
trait ExcisionScales {
    fn with_excision_scales(self, cfg: &Config) -> Self;
}

impl ExcisionScales for Metadata {
    /// an excised run records the two scales its kernels hold: the floors follow the initial
    /// state, which no field of the file carries, and a resumed run continues under them
    fn with_excision_scales(self, cfg: &Config) -> Self {
        if cfg.excision_radius > 0.0 {
            let (rho, pre) = cfg.agreed_excision_scales.get().copied().unwrap_or((cfg.excision_rho_scale, cfg.excision_pre_scale));
            self.with(EXCISION_SCALE_KEYS[0], rho).with(EXCISION_SCALE_KEYS[1], pre)
        } else {
            self
        }
    }
}

const EXCISION_SCALE_KEYS: [&str; 2] = ["excision_rho_scale", "excision_pre_scale"];

/// the scales of the excision floors the metadata of checkpoint `path` carries: the pair a
/// resumed run continues under, or `None` for a file written before the scales were recorded,
/// whose run reduces them from its initial rows. a file that carries one of the two, or a
/// value that is not a positive finite number, is refused
fn excision_scales_in(path: &str, metadata: &[(String, symbi_io::Attr)]) -> Result<Option<(f64, f64)>, String> {
    let held = |key: &str| metadata.iter().find(|(name, _)| name == key).map(|(_, value)| value);
    let scale = |key: &str, value: &symbi_io::Attr| match value {
        symbi_io::Attr::F64(scale) if scale.is_finite() && *scale > 0.0 => Ok(*scale),
        other => Err(format!("checkpoint '{path}' records {key} = {other:?}; a scale of the excision floors is a positive finite number")),
    };
    match (held(EXCISION_SCALE_KEYS[0]), held(EXCISION_SCALE_KEYS[1])) {
        (None, None) => Ok(None),
        (Some(rho), Some(pre)) => Ok(Some((scale(EXCISION_SCALE_KEYS[0], rho)?, scale(EXCISION_SCALE_KEYS[1], pre)?))),
        (rho, _) => {
            let (present, absent) = if rho.is_some() { (0, 1) } else { (1, 0) };
            Err(format!(
                "checkpoint '{path}' records {} without {}; the excision floors continue under both scales of the run that wrote it",
                EXCISION_SCALE_KEYS[present], EXCISION_SCALE_KEYS[absent]
            ))
        }
    }
}

/// the scales of the excision floors an excised run resumes under, read from its checkpoint
/// before any state is applied; `None` on a fresh run, a run without an excision, and a
/// checkpoint written before the scales were recorded
pub(crate) fn resumed_excision_scales(cfg: &Config) -> Result<Option<(f64, f64)>, String> {
    match cfg.restart_path.as_deref().filter(|_| cfg.excision_radius > 0.0) {
        Some(path) => {
            let metadata = symbi_io::read_attrs(std::path::Path::new(path), "metadata").map_err(|e| format!("checkpoint '{path}': {e}"))?;
            excision_scales_in(path, &metadata)
        }
        None => Ok(None),
    }
}

/// one count per whole-grid cell, stored as `i,j,k,n`.
fn correction_counts(text: &str) -> Result<Vec<([isize; 3], u64)>, String> {
    let mut counts = Vec::new();
    for entry in text.split_whitespace() {
        let mut fields = entry.split(',');
        let invalid = || format!("expected i,j,k,n, got {entry:?}");
        let mut index = || fields.next().and_then(|v| v.parse::<isize>().ok()).ok_or_else(invalid);
        let cell = [index()?, index()?, index()?];
        let count = fields.next().and_then(|v| v.parse::<u64>().ok()).ok_or_else(invalid)?;
        if fields.next().is_some() {
            return Err(invalid());
        }
        counts.push((cell, count));
    }
    counts.sort_unstable_by_key(|&(cell, _)| cell);
    if let Some(duplicate) = counts.windows(2).find(|pair| pair[0].0 == pair[1].0) {
        return Err(format!("duplicate cell {:?}", duplicate[0].0));
    }
    Ok(counts)
}

/// decode a complete checkpoint before publishing the receipt seed to the march thread.
pub(crate) fn seed_conservation_ledger(cfg: &Config) -> Result<(), String> {
    use symbi_sim::conservation_ledger::{self as ledger, Coverage};
    ledger::request(cfg.receipts);
    let Some(path) = cfg.restart_path.as_deref().filter(|_| cfg.receipts) else {
        return Ok(());
    };
    let invalid = |key: &str, reason: String| format!("restart from '{path}': {key}: {reason}");
    let read = |group: &str| symbi_io::read_attrs(std::path::Path::new(path), group)
        .map_err(|err| invalid(group, err.to_string()));
    let attrs = read("metadata")?;
    let text = |key: &str| match attrs.iter().find(|(name, _)| name == key) {
        Some((_, symbi_io::Attr::Str(text))) => Ok(Some(text.as_str())),
        Some((_, other)) => Err(invalid(key, format!("expected text, got {}", other.type_name()))),
        None => Ok(None),
    };
    let totals = text("conservation_ledger")?.map(|words| {
        let values = words.split_whitespace().map(|word| {
            u64::from_str_radix(word, 16).map(f64::from_bits)
                .map_err(|_| format!("invalid hexadecimal word {word:?}"))
        }).collect::<Result<Vec<_>, _>>()?;
        ledger::try_from_values(&values)
    }).transpose().map_err(|err| invalid("conservation_ledger", err))?;
    let iteration = read("level_0")?.into_iter()
        .find(|(name, _)| name == "iteration")
        .and_then(|(_, value)| match value {
            symbi_io::Attr::U64(n) => Some(n),
            symbi_io::Attr::I64(n) => n.try_into().ok(),
            _ => None,
        })
        .ok_or_else(|| invalid("level_0.iteration", "expected a nonnegative integer".into()))?;
    let recorded = text("conservation_receipts_from")?.map(Coverage::parse)
        .transpose().map_err(|err| invalid("conservation_receipts_from", err))?;
    let stages_per_step = text("timestepping")?.map(|name| {
        timestepping_from_str(name).map(|ts| ts.stages().len() as u64)
            .map_err(|_| invalid("timestepping", format!("unknown scheme {name:?}")))
    }).transpose()?;
    let counts = correction_counts(text("conservation_corrections")?.unwrap_or_default())
        .map_err(|err| invalid("conservation_corrections", err))?;
    let verified = text("conservation_receipts_verified")? == Some(ledger::COVERAGE_VERIFIED);
    let coverage = Coverage::of_restart(totals.as_ref().map(|l| l.stages), recorded, verified, iteration, stages_per_step);
    if coverage == Coverage::Unknown && recorded != Some(Coverage::Unknown) {
        eprintln!(
            "warning: the conservation receipts in '{path}' hold {} stages at root iteration {iteration}, which {} establishes as the stages of no set of its steps; \
             the totals continue, marked as covering unknown steps",
            totals.as_ref().map_or(0, |l| l.stages),
            match recorded {
                Some(recorded) => format!("the unverified record {:?}", recorded.text()),
                None => "the absence of a record".to_string(),
            },
        );
    }
    ledger::set_coverage(coverage);
    if let Some(totals) = totals {
        ledger::set_restart_seed(totals);
    }
    ledger::set_corrections_seed(counts);
    Ok(())
}

/// the conservation receipts beside a checkpoint: the accepted totals, bit-exact, for a restart
/// to continue, and the window minima since the previous checkpoint, readable
fn with_conservation_ledger(meta: Metadata) -> Metadata {
    // every checkpoint says what its run decided: a run that books none gives its reason
    assert!(symbi_sim::conservation_ledger::decided(), "a checkpoint is written after its run decided whether it books conservation receipts");
    // the run's choice, which a restart takes up where its command line states none
    let meta = meta.with("conservation_receipts_requested", if symbi_sim::conservation_ledger::requested() { "on" } else { "off" }.to_string());
    if let Some(reason) = symbi_sim::conservation_ledger::absent() {
        return meta.with("conservation_receipts", format!("absent: {reason}"));
    }
    // the final checkpoint follows the march, after the scope has closed on this run thread; a
    // checkpoint written before the scope opens carries the totals the run starts from
    let accepted = symbi_sim::conservation_ledger::carried().expect("a run that books receipts carries totals");
    // the attempted totals are a partial diagnostic: beside the accepted stages they hold the wall
    // parts the tiles that finished a rejected stage booked, so their stage count follows the
    // partition and counts no retries
    let (attempted, _) = symbi_sim::conservation_ledger::ledger_report();
    let hex = |l| symbi_sim::conservation_ledger::to_values(l).iter().map(|v: &f64| format!("{:016x}", v.to_bits())).collect::<Vec<_>>().join(" ");
    let words = hex(&accepted);
    // the attempted totals of this process, rejected attempts included; a restart starts them anew
    let attempted_words = hex(&attempted);
    let (density, specific) = symbi_sim::conservation_ledger::take_window();
    let window: Vec<String> = [density, specific].iter().map(|e| format!("{:e} {} {}", e.value, e.cell[0], e.cell[1])).collect();
    // the accepted correction count per cell, `i,j,k,n` by whole-grid index
    let corrections: Vec<String> =
        symbi_sim::conservation_ledger::corrections_report().iter().map(|(c, n)| format!("{},{},{},{n}", c[0], c[1], c[2])).collect();
    meta.with("conservation_ledger", words)
        .with("conservation_attempted", attempted_words)
        .with("conservation_window", window.join(" "))
        .with("conservation_corrections", corrections.join(" "))
        // the steps the totals cover: the root iteration they start from, zero where they cover
        // the run from its start, or that the file they continue establishes none
        .with("conservation_receipts_from", symbi_sim::conservation_ledger::coverage().text())
        // the record above follows the stage-count rule: a later restart hands it on as written
        .with("conservation_receipts_verified", symbi_sim::conservation_ledger::COVERAGE_VERIFIED)
}

/// the metadata of a checkpoint, with a crash file's mark: `Some(true)` where a halted step
/// restored the state to its entry, which a restart resumes; `Some(false)` where the failure left
/// a state no accepted step produced, or one no timestep advances, so the file serves inspection
/// alone; `None` for an ordinary checkpoint
pub(crate) fn failure_checkpoint_metadata(cfg: &Config, checkpoint_index: u64, crash_mark: Option<bool>) -> Metadata {
    let meta = checkpoint_metadata(cfg, checkpoint_index);
    match crash_mark {
        Some(restartable) => meta.with("restartable", restartable),
        None => meta,
    }
}

/// the outward-only wall flags as `"0,1,0,0"`: axis 0 low and high, then axis 1 low and high
fn outward_walls_text(cfg: &Config) -> String {
    let w = cfg.outward_only_walls;
    [w[0][0], w[0][1], w[1][0], w[1][1]].map(|on| if on { "1" } else { "0" }).join(",")
}

/// the recorded edge-EMF name of a magnetized run, empty for a run without a staggered field
fn ct_method_name(cfg: &Config) -> &'static str {
    if !cfg.regime.contains("mhd") {
        return "";
    }
    match cfg.ct_method {
        CtMethod::Contact => "contact",
        CtMethod::Uct => "uct",
    }
}

#[cfg(test)]
mod tests {
    // a checkpoint's recorded pair is taken whole: both scales, each a positive finite number
    #[test]
    fn recorded_scales_are_taken_as_a_valid_pair_or_refused() {
        use symbi_io::Attr;
        let file = |entries: &[(&str, Attr)]| -> Vec<(String, Attr)> { entries.iter().map(|(key, value)| (key.to_string(), value.clone())).collect() };
        let read = |entries: &[(&str, Attr)]| super::excision_scales_in("run.chkpt.h5", &file(entries));
        assert_eq!(read(&[("solver", Attr::Str("hlle".into()))]), Ok(None));
        assert_eq!(read(&[("excision_rho_scale", Attr::F64(1.5e-5)), ("excision_pre_scale", Attr::F64(4.0e-8))]), Ok(Some((1.5e-5, 4.0e-8))));
        let lone = read(&[("excision_pre_scale", Attr::F64(4.0e-8))]).unwrap_err();
        assert!(lone.contains("records excision_pre_scale without excision_rho_scale"), "{lone}");
        let lone = read(&[("excision_rho_scale", Attr::F64(1.5e-5))]).unwrap_err();
        assert!(lone.contains("records excision_rho_scale without excision_pre_scale"), "{lone}");
        for bad in [Attr::F64(0.0), Attr::F64(-1.0), Attr::F64(f64::NAN), Attr::F64(f64::INFINITY), Attr::Str("1.0".into())] {
            let refused = read(&[("excision_rho_scale", Attr::F64(1.5e-5)), ("excision_pre_scale", bad.clone())]).unwrap_err();
            assert!(refused.contains("excision_pre_scale") && refused.contains("positive finite"), "{bad:?}: {refused}");
        }
    }
}
