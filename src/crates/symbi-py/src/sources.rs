// =============================================================================
// sources.rs
//
// lower source and census payloads against the configured state law.
// each payload carries its origin for error reporting at validation and setup.
//
// usage:
//  let spec = regime_spec_for(&cfg.regime)?;
// =============================================================================

use symbi::prelude::{
    AdiabaticSubstrateKernelSet, IsoSubstrateKernelSet, MemorySpace, RhdSubstrateKernelSet,
};
use symbi_hydro::regime::Regime;

use crate::config::{Config, SourcePayload};

/// lower every registered census at setup. a unique name gives each
/// census its own checkpoint group.
pub(super) fn lower_configured_censuses(
    census_jsons: &[SourcePayload],
) -> Result<Vec<symbi_sim::census::CensusEvaluator>, String> {
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    census_jsons
        .iter()
        .map(|census| {
            let config = symbi_source_compile::CensusConfig::from_json(&census.json)
                .map_err(|error| format!("{} parse: {error}", census.origin))?;
            if !seen.insert(config.name.clone()) {
                return Err(format!(
                    "{} reuses the census name '{}'; each names its own output group",
                    census.origin, config.name
                ));
            }
            symbi_sim::census::CensusEvaluator::new(&config)
                .map_err(|error| format!("{} lower: {error}", census.origin))
        })
        .collect()
}

/// attach an admitted source and its parameters to the selected substrate.
pub(super) trait AttachRuntimeSource: Sized {
    fn attach_runtime_source(
        self,
        built: symbi_source_compile::AdmittedSources,
        params: Vec<f64>,
    ) -> Result<Self, String>;
}

impl<Mem: MemorySpace, Sc: symbi_hydro::Scalar + symbi_algebra::OrderedNumeric, const D: usize>
    AttachRuntimeSource for AdiabaticSubstrateKernelSet<Mem, Sc, D>
{
    fn attach_runtime_source(
        self,
        built: symbi_source_compile::AdmittedSources,
        params: Vec<f64>,
    ) -> Result<Self, String> {
        // fused by default: the user source (and any immersed body) rides inside the godunov stage on
        // host + f64; other carriers / device transparently fall back to the two-pass (bit-identical).
        Ok(self.with_fused_runtime_source(built, params))
    }
}

impl<Mem: MemorySpace, Sc: symbi_hydro::Scalar + symbi_algebra::OrderedNumeric, const D: usize>
    AttachRuntimeSource for RhdSubstrateKernelSet<Mem, Sc, D>
{
    fn attach_runtime_source(
        self,
        built: symbi_source_compile::AdmittedSources,
        params: Vec<f64>,
    ) -> Result<Self, String> {
        // fused by default on a flat host+f64 run; GR / device / non-f64 fall back to the two-pass.
        Ok(self.with_fused_runtime_source(built, params))
    }
}

impl<Mem: MemorySpace, Sc: symbi_hydro::Scalar + symbi_algebra::OrderedNumeric, const D: usize>
    AttachRuntimeSource for IsoSubstrateKernelSet<Mem, Sc, D>
{
    fn attach_runtime_source(
        self,
        built: symbi_source_compile::AdmittedSources,
        params: Vec<f64>,
    ) -> Result<Self, String> {
        // fused by default on host + f64 (iso has no energy, so the body stays its own pass — the
        // Cartesian body has its own baked fused kernel); device / non-f64 fall back to the two-pass.
        Ok(self.with_fused_runtime_source(built, params))
    }
}

// the unified MHD kernel set is generic over the regime R, so this one impl covers
// the nmhd / imhd / rmhd aliases. sources target the hydro slots (den/mom/nrg); the
// per-regime kind validity (rmhd -> raw only) is enforced upstream by build_user_source.
impl<R, Mem, Sc, const D: usize> AttachRuntimeSource
    for symbi::regimes::substrate_mhd::MhdSubstrateKernelSet<R, Mem, Sc, D>
where
    R: Regime<Sc, D>,
    Mem: MemorySpace,
    Sc: symbi_hydro::Scalar + symbi_algebra::OrderedNumeric,
{
    fn attach_runtime_source(
        self,
        built: symbi_source_compile::AdmittedSources,
        params: Vec<f64>,
    ) -> Result<Self, String> {
        Ok(self.with_runtime_source(built, params))
    }
}

/// enable pointwise-source fusion on a source-free substrate — a run with immersed bodies but no user
/// source, where `attach_runtime_source` (which sets the fusion flag) goes uncalled. real only for the
/// adiabatic set (its energy-regime body folds into godunov); a no-op elsewhere (iso folds its body via
/// its own baked kernel; rhd/mhd have no host fused source path). the fused path self-gates on host+f64.
pub(super) trait EnableSourceFusion: Sized {
    fn enable_source_fusion(self) -> Self;
}

impl<Mem: MemorySpace, Sc: symbi_hydro::Scalar + symbi_algebra::OrderedNumeric, const D: usize>
    EnableSourceFusion for AdiabaticSubstrateKernelSet<Mem, Sc, D>
{
    fn enable_source_fusion(self) -> Self {
        self.with_source_fusion()
    }
}

impl<Mem: MemorySpace, Sc: symbi_hydro::Scalar + symbi_algebra::OrderedNumeric, const D: usize>
    EnableSourceFusion for RhdSubstrateKernelSet<Mem, Sc, D>
{
    fn enable_source_fusion(self) -> Self {
        self
    }
}

impl<Mem: MemorySpace, Sc: symbi_hydro::Scalar + symbi_algebra::OrderedNumeric, const D: usize>
    EnableSourceFusion for IsoSubstrateKernelSet<Mem, Sc, D>
{
    fn enable_source_fusion(self) -> Self {
        self
    }
}

impl<R, Mem, Sc, const D: usize> EnableSourceFusion
    for symbi::regimes::substrate_mhd::MhdSubstrateKernelSet<R, Mem, Sc, D>
where
    R: Regime<Sc, D>,
    Mem: MemorySpace,
    Sc: symbi_hydro::Scalar + symbi_algebra::OrderedNumeric,
{
    fn enable_source_fusion(self) -> Self {
        self
    }
}

/// select the conserved state for relaxation sources. the background metric
/// determines the densitization of the target state.
pub(super) fn state_law_of(cfg: &Config, spec: &symbi_hydro::RegimeSpec) -> symbi_hydro::state_law::StateLaw {
    use symbi_hydro::state_law::{Background, StateLaw};
    let background = match cfg.spacetime.as_str() {
        "schwarzschild_ks" => Background::SchwarzschildKsCartesian {
            mass: cfg.schwarzschild_mass,
        },
        // a spinning hole drags the frame azimuthally, so its shift is not the
        // non-rotating one and the conserved state built against the wrong shift is
        // wrong in the momentum slots. the spin rides the background rather than
        // being dropped.
        "kerr_ks" => Background::KerrKsCartesian {
            mass: cfg.schwarzschild_mass,
            spin: cfg.kerr_spin,
        },
        _ => Background::Minkowski,
    };
    if spec.is_relativistic {
        StateLaw::relativistic(cfg.gamma, background)
    } else {
        StateLaw::newtonian(cfg.gamma)
    }
}

pub(super) fn attach_configured_sources<T>(
    substrate: T,
    source_jsons: &[SourcePayload],
    spec: &symbi_hydro::RegimeSpec,
    law: &symbi_hydro::state_law::StateLaw,
) -> Result<T, String>
where
    T: AttachRuntimeSource + EnableSourceFusion,
{
    if source_jsons.is_empty() {
        return Ok(substrate.enable_source_fusion());
    }
    let (built, params) = lower_configured_sources(source_jsons, spec, Some(law))?;
    substrate.attach_runtime_source(built, params)
}

/// resolve the regime before dispatch so validation can check each source
/// against the conservation laws of the requested gas.
pub(super) fn regime_spec_for(regime: &str) -> Result<&'static symbi_hydro::RegimeSpec, String> {
    match regime {
        "newtonian" => Ok(&symbi_hydro::NEWTONIAN_SPEC),
        "isothermal" => Ok(&symbi_hydro::ISO_NEWTONIAN_SPEC),
        "rhd" => Ok(&symbi_hydro::RHD_SPEC),
        "rmhd" => Ok(&symbi_hydro::RMHD_SPEC),
        "nmhd" => Ok(&symbi_hydro::NEWTONIAN_MHD_SPEC),
        "imhd" => Ok(&symbi_hydro::ISO_MHD_SPEC),
        other => Err(format!("unknown regime '{other}'")),
    }
}

pub(super) fn lower_configured_sources(
    source_jsons: &[SourcePayload],
    spec: &symbi_hydro::RegimeSpec,
    law: Option<&symbi_hydro::state_law::StateLaw>,
) -> Result<(symbi_source_compile::AdmittedSources, Vec<f64>), String> {
    let mut terms = Vec::with_capacity(source_jsons.len());
    let mut dimension = None;
    for source in source_jsons {
        let config = symbi_source_compile::SourceConfig::from_json(&source.json)
            .map_err(|error| format!("{} parse: {error}", source.origin))?;
        if config.dim != *dimension.get_or_insert(config.dim) {
            return Err(format!("{} has a different source dimension", source.origin));
        }
        let built = symbi_source_compile::expr_bridge::build_user_source_with_law(&config, spec, law)
            .map_err(|error| format!("{} lower: {error}", source.origin))?;
        terms.push((built, config.params));
    }
    symbi_source_compile::AdmittedSources::compose_numbered(
        terms.iter().map(|(built, values)| (built, values.as_slice())),
    )
    .map_err(|error| format!("source expression lower: {error}"))
}

#[cfg(test)]
mod source_collection_tests {
    use super::{SourcePayload, lower_configured_censuses, lower_configured_sources};

    #[test]
    fn lower_error_names_collection_index() {
        let sources = [SourcePayload {
            origin: "source_expressions[3]".to_string(),
            json: r#"{
                "kind":"force", "dim":1, "outputs":[3], "params":[],
                "vocabulary":{"reads":[],"params":[]},
                "nodes":[{"op":"CONSTANT","value":1.0},
                         {"op":"CONSTANT","value":2.0},
                         {"op":"GT","left":0,"right":1},
                         {"op":"ADD","left":2,"right":0}]
            }"#
            .to_string(),
        }];
        let error = match lower_configured_sources(&sources, &symbi_hydro::NEWTONIAN_SPEC, None) {
            Err(error) => error,
            Ok(_) => panic!("unsupported source operation was accepted"),
        };
        assert!(error.contains("source_expressions[3] lower:"), "{error}");
    }

    #[test]
    fn parse_error_names_collection_index() {
        let sources = [SourcePayload {
            origin: "source_expressions[2]".to_string(),
            json: "{".to_string(),
        }];
        let error = match lower_configured_sources(&sources, &symbi_hydro::NEWTONIAN_SPEC, None) {
            Err(error) => error,
            Ok(_) => panic!("malformed source json was accepted"),
        };
        assert!(error.contains("source_expressions[2] parse:"), "{error}");
    }

    #[test]
    fn a_source_granted_rho_alone_that_reads_vel_is_refused_at_the_binding() {
        // the wire a python graph emits when its context granted `density()` alone while the
        // dag carries a velocity leaf: the config door refuses the contribution with the
        // observed read named, and the collection index points at the source.
        let sources = [SourcePayload {
            origin: "source_expressions[0]".to_string(),
            json: r#"{
                "kind":"raw", "dim":2, "target":"den", "outputs":[2], "params":[],
                "vocabulary":{"reads":["rho"],"params":[]},
                "nodes":[{"op":"VARIABLE_RHO"}, {"op":"VARIABLE_VEL1"},
                         {"op":"MULTIPLY","left":0,"right":1}]
            }"#
            .to_string(),
        }];
        let error = match lower_configured_sources(&sources, &symbi_hydro::NEWTONIAN_SPEC, None) {
            Err(error) => error,
            Ok(_) => panic!("a read outside the granted vocabulary was accepted"),
        };
        assert!(error.contains("source_expressions[0] lower:"), "{error}");
        assert!(error.contains("UndeclaredRead"), "{error}");
        assert!(error.contains("Vel(Axis(0))"), "{error}");
    }

    fn census_payload(origin: &str, name: &str) -> SourcePayload {
        SourcePayload {
            origin: origin.to_string(),
            json: format!(
                r#"{{ "name":"{name}", "axes":[], "values":[2], "value_names":["mass"],
                      "op":"add", "params":[],
                      "nodes":[{{"op":"VARIABLE_RHO"}}, {{"op":"VARIABLE_DV"}},
                               {{"op":"MULTIPLY","left":0,"right":1}}] }}"#
            ),
        }
    }

    #[test]
    fn a_well_formed_census_lowers_at_setup() {
        let censuses = [census_payload("census_expressions[0]", "conservation")];
        let evaluated = lower_configured_censuses(&censuses).expect("census lowers");
        assert_eq!(evaluated.len(), 1);
        assert_eq!(evaluated[0].spec().name(), "conservation");
        // no bin axes is a global reduction over the grid: one bucket.
        assert_eq!(evaluated[0].spec().n_segments(), 1);
    }

    #[test]
    fn census_lower_error_names_the_registration_index() {
        // an unlowerable expression (arithmetic on a comparison's mask) must be reported against
        // the registration that carries it, not as an anonymous failure at the first sample.
        let censuses = [SourcePayload {
            origin: "census_expressions[3]".to_string(),
            json: r#"{ "name":"bad", "axes":[], "values":[3], "value_names":["v"],
                       "op":"add", "params":[],
                       "nodes":[{"op":"CONSTANT","value":1.0},
                                {"op":"CONSTANT","value":2.0},
                                {"op":"GT","left":0,"right":1},
                                {"op":"ADD","left":2,"right":0}] }"#
                .to_string(),
        }];
        let error = lower_configured_censuses(&censuses).expect_err("unsupported op was accepted");
        assert!(error.contains("census_expressions[3] lower:"), "{error}");
    }

    #[test]
    fn census_parse_error_names_the_registration_index() {
        let censuses = [SourcePayload {
            origin: "census_expressions[2]".to_string(),
            json: "{".to_string(),
        }];
        let error = lower_configured_censuses(&censuses).expect_err("malformed json was accepted");
        assert!(error.contains("census_expressions[2] parse:"), "{error}");
    }

    #[test]
    fn a_duplicate_census_name_is_refused_at_setup() {
        // the name is the checkpoint group, so a collision would have the second
        // registration silently overwrite the first.
        let censuses = [
            census_payload("census_expressions[0]", "shells"),
            census_payload("census_expressions[1]", "shells"),
        ];
        let error = lower_configured_censuses(&censuses).expect_err("duplicate name was accepted");
        assert!(error.contains("reuses the census name 'shells'"), "{error}");
    }

    #[test]
    fn a_census_binning_is_validated_at_setup() {
        // non-increasing edges make a bin no cell can land in. the registration must
        // fail here, not produce a census that quietly bins nothing.
        let censuses = [SourcePayload {
            origin: "census_expressions[0]".to_string(),
            json: r#"{ "name":"shells",
                       "axes":[{"name":"r","expr":0,"edges":[2.0,1.0]}],
                       "values":[0], "value_names":["v"], "op":"add", "params":[],
                       "nodes":[{"op":"VARIABLE_RHO"}] }"#
                .to_string(),
        }];
        let error = lower_configured_censuses(&censuses).expect_err("bad edges accepted");
        assert!(error.contains("strictly increase"), "{error}");
    }
}
