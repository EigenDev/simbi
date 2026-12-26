// =============================================================================
// sources.rs
//
// assemble user source expressions and sum their contributions.
//
// usage:
//   cargo check -p symbi-source-compile
// =============================================================================

use super::{
    AdmittedSources, CELL_VOLUME_REJECTION, Read, ReadFamily, SourceProgram, SourceTarget,
    TypedReadSet, UserVocabulary, admit_user_contribution, lower_dag_to_program, strip_and_mask,
};

/// lower one user source without a state law. every kind but `sponge` is
/// law-free; a sponge lowered through this door is refused, since relaxing toward
/// a reference state means knowing which conserved state the regime stores.
pub fn build_user_source(
    cfg: &symbi_expr::SourceConfig,
    spec: &symbi_hydro::regime_spec::RegimeSpec,
) -> Result<AdmittedSources, String> {
    build_user_source_with_law(cfg, spec, None)
}

/// lower one user source against `law`, the conserved state the regime builds from
/// primitives. `sponge` relaxes toward that state and so requires it; the other
/// kinds ignore it. every contribution passes the checked door before it is returned.
pub fn build_user_source_with_law(
    cfg: &symbi_expr::SourceConfig,
    spec: &symbi_hydro::regime_spec::RegimeSpec,
    law: Option<&symbi_hydro::state_law::StateLaw>,
) -> Result<AdmittedSources, String> {
    lower_user_source(cfg, spec, law, 0)
}

/// the state reads a kind's conservation-law lift introduces around the user's field, fixed
/// by the kind ahead of any graph. `force` and `relax` multiply the field by the density and
/// dot it with the velocity for the work term; `rotating_frame` adds the coriolis and
/// centrifugal accelerations from the velocity and the position; `sponge` relaxes the full
/// conserved state, built from the primitives the regime carries through the state law,
/// which on a curved background samples the metric at the cell position. `cooling`,
/// `inject` and `raw` write the user's field as it is.
fn lift_reads(kind: &str, has_energy: bool) -> &'static [ReadFamily] {
    match kind {
        "force" | "relax" => &[ReadFamily::Rho, ReadFamily::Vel],
        "rotating_frame" => &[ReadFamily::Rho, ReadFamily::Vel, ReadFamily::X],
        "sponge" if has_energy => &[
            ReadFamily::Rho,
            ReadFamily::Vel,
            ReadFamily::Pre,
            ReadFamily::X,
        ],
        "sponge" => &[ReadFamily::Rho, ReadFamily::Vel, ReadFamily::X],
        _ => &[],
    }
}

/// the declaration a configured source carries, typed from the wire ahead of any graph: the
/// reads its frontend context granted, parsed into the typed read vocabulary, together with
/// the reads the kind's conservation lift introduces at the grid's axes, and the parameter
/// indices it granted, each inside its value list, lowering to `p{first_parameter + idx}`.
/// `first_parameter` is 0 for a source on its own and the running offset inside a
/// collection, whose sources share one global parameter numbering. a config without a
/// declaration is refused: the declaration is what the built program is held to.
pub fn configured_vocabulary(
    cfg: &symbi_expr::SourceConfig,
    spec: &symbi_hydro::regime_spec::RegimeSpec,
    first_parameter: usize,
) -> Result<UserVocabulary, String> {
    let declared = cfg.vocabulary.as_ref().ok_or_else(|| {
        format!(
            "'{}' source carries no vocabulary declaration; `serialize_source` records the \
             reads and parameters the expression context granted",
            cfg.kind
        )
    })?;
    let granted = declared.reads.iter().map(|name| match Read::parse(name) {
        Some(read) => Ok(read),
        None if name == "dv" => Err(CELL_VOLUME_REJECTION.to_string()),
        None => Err(format!(
            "declared read '{name}' is outside the source vocabulary \
             (rho | pre | vel_k | x_k | t)"
        )),
    });
    let lifted = lift_reads(&cfg.kind, spec.has_energy)
        .iter()
        .flat_map(|family| family.reads(cfg.dim))
        .map(Ok);
    let reads = granted
        .chain(lifted)
        .collect::<Result<TypedReadSet, String>>()?;
    for &idx in &declared.params {
        if idx >= cfg.params.len() {
            return Err(format!(
                "declared parameter {idx} has no value: the source supplies {} parameter value(s)",
                cfg.params.len()
            ));
        }
    }
    Ok(UserVocabulary::Granted {
        reads,
        first: first_parameter,
        parameters: declared.params.clone(),
    })
}

/// lower one configured source and hold each lowered contribution to the declaration the
/// config carries. the vocabulary is typed first, from the declaration alone; the lowering
/// then produces the contributions; the door compares the two, and holds the declaration
/// itself inside the regime's capabilities. the lowered programs are returned as they came
/// out of the lifts.
fn lower_user_source(
    cfg: &symbi_expr::SourceConfig,
    spec: &symbi_hydro::regime_spec::RegimeSpec,
    law: Option<&symbi_hydro::state_law::StateLaw>,
    first_parameter: usize,
) -> Result<AdmittedSources, String> {
    let vocabulary = configured_vocabulary(cfg, spec, first_parameter)?;
    let lowered = lower_user_field(cfg, spec, law)?;
    for (target, built) in &lowered {
        let slot = SourceTarget::slot_name(target)
            .ok_or_else(|| format!("target '{target}' is outside the conserved vocabulary"))?;
        admit_user_contribution(slot, built, &vocabulary, spec, cfg.dim)
            .map_err(|e| format!("'{}' contribution to '{slot}': {e:?}", cfg.kind))?;
    }
    Ok(AdmittedSources::new(lowered))
}

/// turn a serialized `SourceConfig` (python -> json -> `SourceConfig::from_json`)
/// into the axiomatic `SourceProgram`(s), wrapping the user's free field in the conservation law
/// per `kind`. returns `(target_field, SourceProgram)` pairs ready to splice into the godunov source
/// dispatch — `"force"` yields momentum (+ energy, if the regime has it), `"cooling"` yields a
/// lone energy sink, `"inject"` writes the full conserved vector [den, mom, (nrg)] additively from
/// one config (mass+momentum+energy deposition), `"raw"` writes the outputs straight to a single
/// `target` (the escape hatch). the framework authors the conservative components for
/// force/cooling, so the coupling holds by construction.
///
/// validation is regime-driven via `spec` (the static `RegimeSpec`), so an ill-posed config fails
/// at build time, ahead of attach and well ahead of any evolve step:
/// - `force`/`cooling`/`relax` carry newtonian conservation laws; they are rejected for a
///   relativistic regime (whose conserved momentum is `rho h W^2 v`, a different law). a
///   relativistic regime uses `raw`, supplying conserved components directly.
/// - `cooling` (and `force`/`relax`'s energy overlay) require `has_energy`; cooling on an
///   energy-free (isothermal) regime is rejected loudly at bridge time.
/// - `raw` targets must be a substrate conserved slot (`den | mom | nrg`), and `nrg` requires
///   `has_energy`.
/// - arity: `force` declares one acceleration per dim (`outputs.len() == dim`); `cooling` a single
///   rate; `relax` `[kappa, v_ref_0 .. v_ref_{dim-1}]` (`1 + dim`); `inject` `[den, mom_0 ..
///   mom_{dim-1}, nrg]` (`2 + dim` on energy regimes, `1 + dim` on iso). (the `dim == sim DOF`
///   cross-check is the const-generic apply path's, where DOF is known.)
///
/// the **`region`** axis: if `cfg.region` names a mask node `chi(x)`, the
/// contribution is multiplied by it. the conservation lifts are linear in the field, so masking the
/// field (for `relax`: the rate `kappa` alone) equals masking the conserved contribution — the
/// splice is unchanged, and CPU + GPU fall out of the existing path.
fn lower_user_field(
    cfg: &symbi_expr::SourceConfig,
    spec: &symbi_hydro::regime_spec::RegimeSpec,
    law: Option<&symbi_hydro::state_law::StateLaw>,
) -> Result<Vec<(String, SourceProgram)>, String> {
    // a law and a spec describe the same regime from two directions, and a source that
    // relaxes toward a conserved state built under one while the evolution stores the
    // other would be wrong in a way no output reveals. the disagreement is a
    // construction error at the call site, so it is caught here rather than carried.
    if let Some(law) = law {
        if law.relativistic != spec.is_relativistic {
            return Err(format!(
                "state law describes a {} gas while regime '{}' is {}; the source would \
                 relax toward a conserved state the evolution does not store",
                if law.relativistic {
                    "relativistic"
                } else {
                    "newtonian"
                },
                spec.name,
                if spec.is_relativistic {
                    "relativistic"
                } else {
                    "newtonian"
                },
            ));
        }
    }
    let nodes = symbi_expr::nodes_from_descs(&cfg.nodes).map_err(|e| format!("dag load: {e}"))?;
    // lower the field once. if a region mask is declared, lower it as an extra output in the same
    // graph (so chi shares the field's leaves), then peel it off as the mask factor.
    let mut lower_outputs = cfg.outputs.clone();
    if let Some(r) = cfg.region {
        lower_outputs.push(r);
    }
    // constant-power strength reduction (symbi_expr::strength): `x ** (-2.0)` in a
    // user config becomes a multiply/divide chain, replacing a per-cell libm pow.
    let (nodes, lower_outputs) = symbi_expr::strength_reduce(&nodes, &lower_outputs);
    // lower once, with the region chi (when declared) as a trailing extra
    // output sharing the field's leaves; each kind arm below strips it back
    // off and multiplies its maskable output range by chi.
    let field =
        lower_dag_to_program(&nodes, &lower_outputs).map_err(|e| format!("bridge: {e:?}"))?;
    let has_region = cfg.region.is_some();
    let n_out = cfg.outputs.len();

    // the cell-volume leaf is a reduction weight: a source is a density (per unit volume)
    // added to a conserved density, so multiplying it by the cell measure would make the
    // deposited amount depend on the grid. rejecting it here turns what the per-cell source
    // param resolver (which binds no `dv`) would raise mid-evolve into a build-time error.
    if field.params().iter().any(|p| p == "dv") {
        return Err(CELL_VOLUME_REJECTION.to_string());
    }

    let reject_relativistic = |law: &str| -> Result<(), String> {
        if spec.is_relativistic {
            return Err(format!(
                "'{law}' bakes a newtonian conservation law, invalid for the relativistic regime \
                 '{}'; use kind='raw' and supply conserved components",
                spec.name,
            ));
        }
        Ok(())
    };

    match cfg.kind.as_str() {
        "force" => {
            reject_relativistic("force")?;
            if n_out != cfg.dim {
                return Err(format!(
                    "'force' needs one acceleration component per dim: outputs.len() = {n_out}, dim = {}",
                    cfg.dim,
                ));
            }
            let field = strip_and_mask(&field, has_region, 0..cfg.dim); // mask the whole acceleration vector
            let mut out = vec![(
                "mom".to_string(),
                crate::source_spec::user_force_momentum_source(&field, cfg.dim),
            )];
            if spec.has_energy {
                out.push((
                    "nrg".to_string(),
                    crate::source_spec::user_force_energy_source(&field, cfg.dim),
                ));
            }
            Ok(out)
        }
        "rotating_frame" => {
            reject_relativistic("rotating_frame")?;
            if !matches!(cfg.dim, 2 | 3) {
                return Err(format!(
                    "'rotating_frame' requires a 2D or 3D cartesian state; dim = {}",
                    cfg.dim,
                ));
            }
            if n_out != 3 {
                return Err(format!(
                    "'rotating_frame' needs [omega, origin_x, origin_y]: outputs.len() = {n_out}, expected 3",
                ));
            }
            if has_region {
                return Err(
                    "'rotating_frame' does not accept a region mask; make omega zero outside the region"
                        .to_string(),
                );
            }
            let mut out = vec![(
                "mom".to_string(),
                crate::source_spec::user_rotating_frame_momentum_source(&field, cfg.dim),
            )];
            if spec.has_energy {
                out.push((
                    "nrg".to_string(),
                    crate::source_spec::user_rotating_frame_energy_source(&field, cfg.dim),
                ));
            }
            Ok(out)
        }
        "cooling" => {
            reject_relativistic("cooling")?;
            if !spec.has_energy {
                return Err(format!(
                    "'cooling' requires an energy equation; regime '{}' has none (isothermal)",
                    spec.name,
                ));
            }
            if n_out != 1 {
                return Err(format!(
                    "'cooling' is a single rate: outputs.len() = {n_out}, expected 1"
                ));
            }
            let field = strip_and_mask(&field, has_region, 0..1);
            Ok(vec![(
                "nrg".to_string(),
                crate::source_spec::user_cooling_source(&field, cfg.dim),
            )])
        }
        "relax" => {
            // velocity relaxation (sponge / buffer zone): S_mom = kappa*rho*(v_ref - v), kappa >= 0.
            reject_relativistic("relax")?;
            if n_out != 1 + cfg.dim {
                return Err(format!(
                    "'relax' needs [kappa, v_ref_0..v_ref_{}]: outputs.len() = {n_out}, expected {}",
                    cfg.dim.saturating_sub(1),
                    1 + cfg.dim,
                ));
            }
            // region masks the rate kappa (output 0) alone — masking v_ref would corrupt the target.
            let field = strip_and_mask(&field, has_region, 0..1);
            let mut out = vec![(
                "mom".to_string(),
                crate::source_spec::velocity_relaxation_momentum_source(&field, cfg.dim),
            )];
            if spec.has_energy {
                out.push((
                    "nrg".to_string(),
                    crate::source_spec::velocity_relaxation_energy_source(&field, cfg.dim),
                ));
            }
            Ok(out)
        }
        "sponge" => {
            // the buffer zone relaxes the whole conserved state toward a reference, and
            // which state that is belongs to the regime: `rho v` on a newtonian gas,
            // `rho h W^2 v` on a relativistic one, `sqrt(gamma) rho h W^2 v` on a curved
            // background. the reference is therefore supplied as primitives and converted
            // by the regime itself, which is why this kind needs a state law and why it is
            // no longer restricted to newtonian regimes.
            let law = law.ok_or_else(|| {
                "'sponge' relaxes toward a conserved reference state and needs the state \
                 law that builds it; lower it through `build_user_source_with_law`"
                    .to_string()
            })?;
            let want = if spec.has_energy {
                3 + cfg.dim
            } else {
                2 + cfg.dim
            };
            if n_out != want {
                return Err(format!(
                    "'sponge' needs [kappa, rho_ref, vel_ref_0..vel_ref_{}{}]: outputs.len() = {n_out}, expected {want}",
                    cfg.dim.saturating_sub(1),
                    if spec.has_energy { ", pre_ref" } else { "" },
                ));
            }
            // region masks the rate kappa (output 0) alone, which factors into every
            // channel; masking the reference state would corrupt the target the flow
            // relaxes toward rather than the region it relaxes in.
            let field = strip_and_mask(&field, has_region, 0..1);
            crate::source_spec::user_sponge_sources(&field, cfg.dim, law, spec.has_energy)
        }
        "inject" => {
            // additive deposition of the full conserved vector in one config: outputs =
            // [S_den, S_mom_0..S_mom_{D-1}, (S_nrg on energy regimes)], each written straight to
            // its conserved slot (identity, like `raw`, spanning every slot at once). this is the
            // mass+momentum+energy injection (a jet/wind depositing all three) that single-slot
            // `raw` reaches one slot at a time. relativistic-safe: the user supplies conserved
            // components directly, so the kind skips `reject_relativistic` — the components are
            // the regime's conserved rates (D=rho*W, S=rho*h*W^2*v, tau in rhd).
            let want = if spec.has_energy {
                2 + cfg.dim
            } else {
                1 + cfg.dim
            };
            if n_out != want {
                return Err(format!(
                    "'inject' needs [den, mom_0..mom_{}{}]: outputs.len() = {n_out}, expected {want}",
                    cfg.dim.saturating_sub(1),
                    if spec.has_energy { ", nrg" } else { "" },
                ));
            }
            let field = strip_and_mask(&field, has_region, 0..n_out); // region masks every conserved channel
            let mut out = vec![
                (
                    "den".to_string(),
                    crate::source_spec::user_inject_slot_source(&field, 0..1),
                ),
                (
                    "mom".to_string(),
                    crate::source_spec::user_inject_slot_source(&field, 1..1 + cfg.dim),
                ),
            ];
            if spec.has_energy {
                out.push((
                    "nrg".to_string(),
                    crate::source_spec::user_inject_slot_source(&field, 1 + cfg.dim..2 + cfg.dim),
                ));
            }
            Ok(out)
        }
        "raw" => {
            let target = cfg
                .target
                .clone()
                .ok_or_else(|| "raw source requires a `target` field".to_string())?;
            if !matches!(target.as_str(), "den" | "mom" | "nrg") {
                return Err(format!(
                    "raw target '{target}' is not a conserved slot (expected den | mom | nrg)"
                ));
            }
            if target == "nrg" && !spec.has_energy {
                return Err(format!(
                    "raw target 'nrg' requires an energy equation; regime '{}' has none",
                    spec.name,
                ));
            }
            let field = strip_and_mask(&field, has_region, 0..n_out); // mask every conserved component the user wrote
            Ok(vec![(target, field)])
        }
        other => Err(format!(
            "unknown source kind '{other}' (expected force | rotating_frame | cooling | relax | sponge | inject | raw)"
        )),
    }
}

/// lower an ordered collection of user sources into one runtime source set.
/// parameter indices are made global before lowering, and contributions that
/// target the same conserved field are summed component by component.
/// lower an ordered collection without a state law; see `build_user_source`.
pub fn build_user_sources(
    configs: &[symbi_expr::SourceConfig],
    spec: &symbi_hydro::regime_spec::RegimeSpec,
) -> Result<(AdmittedSources, Vec<f64>), String> {
    build_user_sources_with_law(configs, spec, None)
}

/// lower an ordered collection against `law`; see `build_user_source_with_law`. each
/// source's contributions pass the door under its own declaration (its numbered scalars
/// start at the collection's running offset) before same-target contributions are summed.
pub fn build_user_sources_with_law(
    configs: &[symbi_expr::SourceConfig],
    spec: &symbi_hydro::regime_spec::RegimeSpec,
    law: Option<&symbi_hydro::state_law::StateLaw>,
) -> Result<(AdmittedSources, Vec<f64>), String> {
    let mut params = Vec::new();
    let mut lowered = Vec::new();

    for config in configs {
        let first_parameter = params.len();
        let mut config = config.clone();
        for node in &mut config.nodes {
            if let Some(index) = &mut node.param_idx {
                *index += first_parameter;
            }
        }
        params.extend_from_slice(&config.params);
        lowered.extend(lower_user_source(&config, spec, law, first_parameter)?.into_pairs());
    }

    let mut composed: Vec<(String, SourceProgram)> = Vec::new();
    for (target, built) in lowered {
        if let Some((_, existing)) = composed.iter_mut().find(|(name, _)| name == &target) {
            *existing = sum_source_programs(existing, &built, &target)?;
        } else {
            composed.push((target, built));
        }
    }
    Ok((AdmittedSources::new(composed), params))
}

fn sum_source_programs(
    left: &SourceProgram,
    right: &SourceProgram,
    target: &str,
) -> Result<SourceProgram, String> {
    if left.outputs().len() != right.outputs().len() {
        return Err(format!(
            "source target '{target}' has incompatible component counts: {} and {}",
            left.outputs().len(),
            right.outputs().len()
        ));
    }
    // splice both programs into one trace with params bound to same-named
    // scalar leaves (a shared param lands on one leaf), then sum
    // component-wise.
    Ok(SourceProgram::trace(|cx| {
        let l = cx.splice_source_as_scalars(left);
        let r = cx.splice_source_as_scalars(right);
        l.into_iter().zip(r).map(|(a, b)| a + b).collect()
    }))
}
