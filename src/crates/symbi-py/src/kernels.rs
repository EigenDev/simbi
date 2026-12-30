// =============================================================================
// kernels.rs
//
// construct a level's kernel set from the parsed run configuration.
// use the same EOS for initial conditions and evolution on each driver.
//
// usage:
//  let kernels = gas_kernels(substrate, &settings, LevelRole::Root)?;
// =============================================================================

use symbi::prelude::{
    AdiabaticSubstrateKernelSet, DefaultMemory, EosSelect, IdealGas, IsoSubstrateKernelSet,
    MemorySpace, RhdSubstrateKernelSet, Solver, TaubMathews,
};
use symbi::regimes::substrate_kernels::GradientBc;
use symbi::regimes::substrate_mhd::MhdSubstrateKernelSet;
use symbi_hydro::regime::Regime;
use symbi_sim::state::CtMethod;
use symbi_sim::substrate_seam::{KernelSet, WithExcision, WithResistivity, WithViscosity};

use crate::config::{Config, SourcePayload};
use crate::sources::{AttachRuntimeSource, EnableSourceFusion, attach_configured_sources, state_law_of};

/// the numerics a kernel set carries, read once from the run's configuration for one regime: the
/// slope limiter and reconstruction, the eos and solver, the non-ideal coefficients, the excision,
/// the CT method, and the user sources, driven boundaries and gradient walls in their id order
pub(super) struct KernelSettings<'c> {
    spec: &'static symbi_hydro::regime_spec::RegimeSpec,
    theta: f64,
    recon: symbi::Recon,
    flatten: (f64, f64),
    well_balanced: bool,
    eos: symbi::EosArm,
    solver: Solver,
    ct_method: CtMethod,
    poynting_energy_flux: bool,
    azimuthal_shear: Option<symbi_hydro::viscous::AzimuthalShear>,
    outward_walls: [[bool; 2]; 3],
    viscosity: f64,
    alpha: f64,
    resistivity: f64,
    excision: [f64; 3],
    sources: &'c [SourcePayload],
    law: symbi_hydro::state_law::StateLaw,
    driven: &'c [String],
    gradient_walls: &'c [GradientBc],
}

impl<'c> KernelSettings<'c> {
    pub(super) fn of(cfg: &'c Config, spec: &'static symbi_hydro::regime_spec::RegimeSpec) -> Self {
        Self {
            spec,
            theta: build_theta(cfg),
            recon: build_recon(cfg),
            flatten: (cfg.ppm_flatten_onset, cfg.ppm_flatten_full),
            well_balanced: cfg.wb_reconstruction,
            eos: build_eos(cfg),
            solver: cfg.solver,
            ct_method: cfg.ct_method,
            poynting_energy_flux: cfg.poynting_energy_flux,
            azimuthal_shear: cfg.azimuthal_shear,
            outward_walls: cfg.outward_only_walls,
            viscosity: cfg.viscosity,
            alpha: cfg.alpha,
            resistivity: cfg.resistivity,
            excision: [cfg.excision_radius, cfg.excision_rho_scale, cfg.excision_pre_scale],
            sources: &cfg.source_jsons,
            law: state_law_of(cfg, spec),
            driven: &cfg.driven_exprs,
            gradient_walls: &cfg.gradient_bcs,
        }
    }
}

/// the level a kernel set serves in its hierarchy. the root carries the horizon excision; a fine
/// level inside it carries none, since the excised core lives on the root.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum LevelRole {
    Root,
    Fine,
}

/// shared configuration of the newtonian and relativistic gas kernels.
/// admission restricts newtonian-only settings to their defaults on relativistic gas.
pub(super) trait GasDoors: Sized + WithViscosity + WithResistivity + WithExcision + AttachRuntimeSource + EnableSourceFusion {
    fn slope_theta(self, theta: f64) -> Self;
    fn reconstruct(self, recon: symbi::Recon) -> Self;
    fn flatten(self, onset: f64, full: f64) -> Self;
    fn well_balance(self, on: bool) -> Self;
    fn eos(self, eos: symbi::EosArm) -> Self;
    fn solve_with(self, solver: Solver) -> Result<Self, symbi_sim::state::ConfigError>;
    fn driven(self, built: symbi_source_compile::expr_bridge::BoundaryPrescription, params: Vec<f64>) -> Self;
    fn gradient_wall(self, wall: GradientBc) -> Self;
    fn outward_walls(self, walls: [[bool; 2]; 3]) -> Self;
}

macro_rules! gas_doors {
    ($set:ident) => {
        impl<Mem: MemorySpace, Sc: symbi_hydro::Scalar + symbi_algebra::OrderedNumeric, const D: usize> GasDoors
            for $set<Mem, Sc, D>
        {
            fn slope_theta(self, theta: f64) -> Self {
                $set::theta(self, theta)
            }
            fn reconstruct(self, recon: symbi::Recon) -> Self {
                $set::reconstruction(self, recon)
            }
            fn flatten(self, onset: f64, full: f64) -> Self {
                $set::ppm_flatten(self, onset, full)
            }
            fn well_balance(self, on: bool) -> Self {
                $set::well_balanced_reconstruction(self, on)
            }
            fn eos(self, eos: symbi::EosArm) -> Self {
                $set::with_eos(self, eos)
            }
            fn solve_with(self, solver: Solver) -> Result<Self, symbi_sim::state::ConfigError> {
                $set::with_solver(self, solver)
            }
            fn driven(self, built: symbi_source_compile::expr_bridge::BoundaryPrescription, params: Vec<f64>) -> Self {
                $set::with_driven_boundary(self, built, params).0
            }
            fn gradient_wall(self, wall: GradientBc) -> Self {
                $set::with_gradient_boundary(self, wall).0
            }
            fn outward_walls(self, walls: [[bool; 2]; 3]) -> Self {
                $set::with_outward_walls(self, walls)
            }
        }
    };
}
gas_doors!(AdiabaticSubstrateKernelSet);
gas_doors!(RhdSubstrateKernelSet);

/// the kernel set of one level of a gas run: the limiter, reconstruction and flattening, the
/// balance-aware reconstruction, the eos and solver, viscosity and alpha, the excision on the root,
/// then the user sources, the driven boundaries and the gradient walls in their id order.
pub(super) fn gas_kernels<K: GasDoors>(sub: K, settings: &KernelSettings, role: LevelRole) -> Result<K, String> {
    let ks = sub
        .slope_theta(settings.theta)
        .reconstruct(settings.recon)
        .flatten(settings.flatten.0, settings.flatten.1)
        .well_balance(settings.well_balanced)
        .eos(settings.eos)
        .solve_with(settings.solver)
        .map_err(|e| format!("substrate/solver: {e:?}"))?
        .with_viscosity(settings.viscosity)
        .with_alpha(settings.alpha)
        .with_azimuthal_shear(settings.azimuthal_shear)
        .with_resistivity(settings.resistivity)
        .outward_walls(settings.outward_walls);
    let ks = excised(ks, settings, role);
    let ks = attach_configured_sources(ks, settings.sources, settings.spec, &settings.law)?;
    let ks = attach_driven_boundaries(ks, settings.driven, settings.spec, |ks, built, params| ks.driven(built, params))?;
    Ok(attach_gradient_walls(ks, settings.gradient_walls, |ks, wall| ks.gradient_wall(wall)))
}

/// the kernel set of one level of an isothermal hydro run: the limiter, viscosity and alpha, then
/// the user sources, the driven boundaries and the gradient walls in their id order. the local
/// sound-speed closure is seeded from the tile's own cells, outside the construction.
pub(super) fn iso_kernels<const D: usize>(
    sub: IsoSubstrateKernelSet<DefaultMemory, f64, D>,
    settings: &KernelSettings,
) -> Result<IsoSubstrateKernelSet<DefaultMemory, f64, D>, String> {
    let ks = sub.theta(settings.theta).with_viscosity(settings.viscosity).with_alpha(settings.alpha).with_azimuthal_shear(settings.azimuthal_shear);
    let ks = attach_configured_sources(ks, settings.sources, settings.spec, &settings.law)?;
    let ks = attach_driven_boundaries(ks, settings.driven, settings.spec, |ks, built, params| {
        ks.with_driven_boundary(built, params).0
    })?;
    Ok(attach_gradient_walls(ks, settings.gradient_walls, |ks, wall| ks.with_gradient_boundary(wall).0))
}

/// bind the selected energy method and its face storage together on a
/// whole grid or a tile. hierarchy construction also binds each child.
pub(super) fn mhd_root<R: Regime<f64, D>, const D: usize>(
    sub: MhdSubstrateKernelSet<R, DefaultMemory, f64, D>,
    store: &mut symbi_sim::state::FieldStore<D, 3, DefaultMemory, f64>,
    settings: &KernelSettings,
) -> Result<MhdSubstrateKernelSet<R, DefaultMemory, f64, D>, String> {
    let kernels = mhd_kernels(sub, settings, LevelRole::Root)?;
    kernels.bind_grid(store).map_err(|err| err.to_string())?;
    Ok(kernels)
}

/// the single-precision grid and worker routes share the same solver and storage.
pub(crate) fn single_mhd<R: Regime<f32, D>, const D: usize>(
    sub: MhdSubstrateKernelSet<R, DefaultMemory, f32, D>,
    store: &mut symbi_sim::state::FieldStore<D, 3, DefaultMemory, f32>,
    cfg: &Config,
) -> Result<MhdSubstrateKernelSet<R, DefaultMemory, f32, D>, String> {
    let kernels = single_mhd_level(sub, cfg)?;
    kernels.bind_grid(store).map_err(|err| err.to_string())?;
    Ok(kernels)
}

/// each AMR level binds its own grid after the hierarchy places it.
pub(crate) fn single_mhd_level<R: Regime<f32, D>, const D: usize>(
    sub: MhdSubstrateKernelSet<R, DefaultMemory, f32, D>,
    cfg: &Config,
) -> Result<MhdSubstrateKernelSet<R, DefaultMemory, f32, D>, String> {
    let kernels = sub
        .theta(build_theta(cfg))
        .with_solver(cfg.solver)
        .map_err(|e| format!("substrate/solver: {e:?}"))?
        .ct_method(cfg.ct_method);
    let kernels = if cfg.poynting_energy_flux {
        kernels.with_poynting_energy_flux()?
    } else {
        kernels
    };
    Ok(kernels)
}

/// the kernel set of one level of a magnetized run (newtonian, relativistic or isothermal MHD): the
/// limiter, the solver and the CT method, viscosity and alpha, resistivity, the excision on the
/// root, then the user sources and the driven boundaries in their id order.
pub(super) fn mhd_kernels<R: Regime<f64, D>, const D: usize>(
    sub: MhdSubstrateKernelSet<R, DefaultMemory, f64, D>,
    settings: &KernelSettings,
    role: LevelRole,
) -> Result<MhdSubstrateKernelSet<R, DefaultMemory, f64, D>, String> {
    let ks = sub
        .theta(settings.theta)
        .with_solver(settings.solver)
        .map_err(|e| format!("substrate/solver: {e:?}"))?
        .ct_method(settings.ct_method)
        .with_viscosity(settings.viscosity)
        .with_alpha(settings.alpha)
        .with_resistivity(settings.resistivity);
    let ks = if settings.poynting_energy_flux {
        ks.with_poynting_energy_flux()?
    } else {
        ks
    };
    let ks = excised(ks, settings, role);
    let ks = attach_configured_sources(ks, settings.sources, settings.spec, &settings.law)?;
    attach_driven_boundaries(ks, settings.driven, settings.spec, |ks, built, params| ks.with_driven_boundary(built, params).0)
}

/// the horizon excision on a root kernel set; a fine level keeps the set as it is
fn excised<K: WithExcision>(ks: K, settings: &KernelSettings, role: LevelRole) -> K {
    match role {
        LevelRole::Root => ks.with_excision(settings.excision[0], settings.excision[1], settings.excision[2]),
        LevelRole::Fine => ks,
    }
}

/// the driven (dynamic) boundary prescriptions in registry order, `Driven(id)` naming the id-th:
/// each lowered against the run's regime and handed to `register` with its parameters
fn attach_driven_boundaries<K>(
    mut ks: K,
    driven: &[String],
    spec: &symbi_hydro::regime_spec::RegimeSpec,
    register: impl Fn(K, symbi_source_compile::expr_bridge::BoundaryPrescription, Vec<f64>) -> K,
) -> Result<K, String> {
    for json in driven {
        let bcfg = symbi_source_compile::SourceConfig::from_json(json)
            .map_err(|e| format!("boundary expression parse: {e}"))?;
        let built = symbi_source_compile::expr_bridge::build_boundary_dag(&bcfg, spec)
            .map_err(|e| format!("boundary expression lower: {e}"))?;
        ks = register(ks, built, bcfg.params.clone());
    }
    Ok(ks)
}

/// register the configured neumann / robin walls on a kernel set in registry order, so the
/// `Neumann(id)` / `Robin(id)` faces name the same coefficients on every level, tile and worker. a
/// level or tile away from every wall carries no such face and the table stays unread.
fn attach_gradient_walls<K>(
    mut sub: K,
    walls: &[GradientBc],
    register: impl Fn(K, GradientBc) -> K,
) -> K {
    for wall in walls {
        sub = register(sub, wall.clone());
    }
    sub
}

/// the effective slope-limiter theta passed to the substrate. PLM uses the
/// config `plm_theta` (default 1.5, theta-MC limiter); PCM — i.e., first-order /
/// `order=1` — maps to theta = 0, which collapses minmod3 to a zero slope, so
/// the reconstruction degenerates to piecewise-constant. the substrate has no
/// separate PCM kernel; this is how first-order space is selected.
pub(super) fn build_theta(cfg: &Config) -> f64 {
    if cfg.reconstruction_name == "pcm" {
        0.0
    } else {
        cfg.plm_theta
    }
}

/// the evolution reconstruction selector for the kernel set. pcm rides the plm kernel
/// at theta = 0 (see `build_theta`); ppm is its own baked kernel family.
fn build_recon(cfg: &Config) -> symbi::Recon {
    if cfg.reconstruction_name == "ppm" {
        symbi::Recon::Ppm
    } else {
        symbi::Recon::Plm
    }
}

/// allocated ghost width: the ppm face pair loads -3..+2 along the sweep, one cell
/// beyond the plm default of 2.
pub(super) fn ghost_width(cfg: &Config) -> usize {
    if cfg.reconstruction_name == "ppm" {
        3
    } else {
        2
    }
}

/// the eos closure arm for the kernel set. "synge" is the taub-mathews
/// relativistic perfect gas (h = 2.5 theta + sqrt(2.25 theta^2 + 1),
/// parameter-free — the gamma scalar stays bound but inert); anything else is
/// the gamma-law closure.
fn build_eos(cfg: &Config) -> symbi::EosArm {
    if cfg.eos_name == "synge" {
        symbi::EosArm::TaubMathews
    } else {
        symbi::EosArm::IdealGamma
    }
}

/// select the host EOS that converts the initial state to conserved fields.
/// this must agree with `build_eos` for recovery, fluxes and wave speeds.
pub(super) fn host_eos(cfg: &Config) -> EosSelect<f64> {
    host_eos_in::<f64>(cfg)
}

/// the configured closure in the run's field precision: the adiabatic index enters the fields'
/// scalar here
pub(super) fn host_eos_in<Sc: symbi_hydro::Scalar>(cfg: &Config) -> EosSelect<Sc> {
    if cfg.eos_name == "synge" {
        EosSelect::Tm(TaubMathews)
    } else {
        EosSelect::Ideal(IdealGas { gamma: Sc::from_f64(cfg.gamma) })
    }
}

#[cfg(test)]
mod kernel_construction_tests {
    use super::*;
    use symbi::prelude::{
        Boundaries, BoundaryType, Cartesian, Density, Newtonian, NewtonianMhd, Pressure, Prim,
        SimDefault, SimSubstrate, Tensor,
    };
    use symbi::sim::refinement::Hierarchy;

    const GAMMA: f64 = 1.4;

    // a force pushing +x, a fixed inflow state on the driven face, and a zero-gradient wall: one
    // entry in each registry, so the ids each construction assigns are observable
    fn force() -> Vec<SourcePayload> {
        vec![SourcePayload {
            origin: "test force".into(),
            json: r#"{"kind": "force", "dim": 2, "outputs": [0, 1], "params": [0.5],
                      "vocabulary": {"reads": [], "params": [0]},
                      "nodes": [{"op": "PARAMETER", "param_idx": 0}, {"op": "CONSTANT", "value": 0.0}]}"#
                .into(),
        }]
    }
    fn inflow() -> Vec<String> {
        vec![r#"{"kind": "dirichlet", "dim": 2, "outputs": [0, 1, 2, 3], "params": [],
                 "nodes": [{"op": "CONSTANT", "value": 1.3}, {"op": "CONSTANT", "value": 0.2},
                           {"op": "CONSTANT", "value": 0.0}, {"op": "CONSTANT", "value": 1.1}]}"#
            .into()]
    }
    fn walls() -> Vec<GradientBc> {
        vec![GradientBc::Neumann(vec![0.0; 4])]
    }

    // every door away from its constructor default: theta 1.0, plm, no flattening, plain
    // reconstruction, hlle, contact CT, zero viscosity, alpha, resistivity and excision
    fn settings<'c>(
        spec: &'static symbi_hydro::regime_spec::RegimeSpec,
        sources: &'c [SourcePayload],
        driven: &'c [String],
        gradient_walls: &'c [GradientBc],
    ) -> KernelSettings<'c> {
        KernelSettings {
            spec,
            theta: 1.5,
            recon: symbi::Recon::Ppm,
            flatten: (0.3, 0.8),
            well_balanced: true,
            eos: symbi::EosArm::IdealGamma,
            solver: Solver::Hllc,
            ct_method: CtMethod::Uct,
            poynting_energy_flux: false,
            azimuthal_shear: None,
            outward_walls: [[false; 2]; 3],
            viscosity: 2.0e-3,
            alpha: 1.0e-2,
            resistivity: 3.0e-3,
            excision: [0.25, 2.0, 3.0],
            sources,
            law: symbi_hydro::state_law::StateLaw::newtonian(GAMMA),
            driven,
            gradient_walls,
        }
    }

    type GasSim = SimDefault<Newtonian, 2, Cartesian, EosSelect<f64>>;

    // a 2:1 box with a driven inflow on x_lo, a neumann wall on x_hi and periodic y, seeded with a
    // smooth density and pressure bump so every door acts on a nonuniform state
    fn gas_sim() -> GasSim {
        GasSim::build(Newtonian, EosSelect::Ideal(IdealGas { gamma: GAMMA }), Cartesian)
            .cells([32, 16])
            .ghosts(3)
            .bounds([0.0, 0.0], [2.0, 1.0])
            .boundaries(Boundaries([
                [BoundaryType::Driven(0), BoundaryType::Neumann(0)],
                [BoundaryType::Periodic, BoundaryType::Periodic],
            ]))
            .allocate()
            .expect("gas sim")
            .set_initial(|x| {
                let b = 0.2 * (-((x[0] - 1.0).powi(2) + (x[1] - 0.5).powi(2)) / 0.02).exp();
                Prim::adiabatic(Density(1.0 + b), Tensor::new([0.1, 0.0]), Pressure(1.0 + b))
            })
            .build()
    }

    #[test]
    fn the_gas_set_carries_every_configured_door() {
        let (sources, driven, walls) = (force(), inflow(), walls());
        let s = settings(&symbi_hydro::regime_spec::NEWTONIAN_SPEC, &sources, &driven, &walls);
        let ks = gas_kernels(gas_sim().substrate(), &s, LevelRole::Root).expect("gas kernels");
        assert_eq!(ks.theta, 1.5);
        assert_eq!(ks.recon, symbi::Recon::Ppm);
        assert_eq!(ks.flatten, (0.3, 0.8));
        assert_ne!(ks.balance, gas_sim().substrate().balance, "the balance-aware reconstruction is on");
        assert_eq!(ks.solver, Solver::Hllc);
        assert_eq!((ks.viscosity, ks.alpha), (2.0e-3, 1.0e-2));
        assert!(ks.runtime_source.is_some(), "the configured source is attached");
        assert_eq!(ks.boundary_dags.len(), 1, "the driven face has its prescription");
        assert_eq!(ks.gradient_bcs, walls);
    }

    // the shared construction runs the scheme its doors name: a short run matches a set whose doors
    // are set one at a time, bit for bit, and differs from the default doors
    #[test]
    fn the_gas_set_runs_the_scheme_its_settings_name() {
        let (sources, driven, walls) = (force(), inflow(), walls());
        let mut s = settings(&symbi_hydro::regime_spec::NEWTONIAN_SPEC, &sources, &driven, &walls);
        // balance-aware reconstruction acts through a body potential, which this box has none of
        s.well_balanced = false;
        let run = |ks: AdiabaticSubstrateKernelSet<DefaultMemory, f64, 2>| -> Vec<u64> {
            let mut h = Hierarchy::single(gas_sim(), ks);
            h.evolve(0.05).expect("evolve");
            let st = &h.levels[0].state;
            st.geom.interior.iter().map(|c| st.fields.cons.den.view().at(c).to_bits()).collect()
        };
        let registries = |ks: AdiabaticSubstrateKernelSet<DefaultMemory, f64, 2>| {
            let ks = attach_configured_sources(ks, &sources, &symbi_hydro::regime_spec::NEWTONIAN_SPEC, &s.law).expect("source");
            let bcfg = symbi_source_compile::SourceConfig::from_json(&driven[0]).expect("inflow parse");
            let built = symbi_source_compile::expr_bridge::build_boundary_dag(&bcfg, &symbi_hydro::regime_spec::NEWTONIAN_SPEC).expect("inflow lower");
            ks.with_driven_boundary(built, bcfg.params.clone()).0.with_gradient_boundary(walls[0].clone()).0
        };
        let shared = run(gas_kernels(gas_sim().substrate(), &s, LevelRole::Root).expect("gas kernels"));
        let by_door = run(registries(
            gas_sim()
                .substrate()
                .theta(1.5)
                .reconstruction(symbi::Recon::Ppm)
                .ppm_flatten(0.3, 0.8)
                .with_solver(Solver::Hllc)
                .expect("hllc")
                .with_viscosity(2.0e-3)
                .with_alpha(1.0e-2),
        ));
        let defaults = run(registries(gas_sim().substrate()));
        assert_ne!(by_door, defaults, "premise: the configured doors must change the run");
        assert_eq!(shared, by_door, "the shared construction runs a scheme other than its settings name");
    }

    #[test]
    fn the_isothermal_set_carries_every_configured_door() {
        let (sources, driven) = (force(), inflow());
        let walls = vec![GradientBc::Robin(vec![[1.0, 0.0, 1.0]; 3])];
        let mut s = settings(&symbi_hydro::regime_spec::ISO_NEWTONIAN_SPEC, &sources, &driven[..0], &walls);
        s.law = symbi_hydro::state_law::StateLaw::newtonian(1.0);
        let domain = gas_sim().geom.allocated.clone();
        let ks = iso_kernels::<2>(IsoSubstrateKernelSet::new(1.0, 0.4, &domain), &s).expect("iso kernels");
        assert_eq!(ks.theta, 1.5);
        assert_eq!((ks.viscosity, ks.alpha), (2.0e-3, 1.0e-2));
        assert!(ks.runtime_source.is_some(), "the configured source is attached");
        assert_eq!(ks.gradient_bcs, walls);
    }

    // the root carries the excision, a fine level none; every other door is the same on both
    #[test]
    fn the_magnetized_set_carries_every_configured_door_and_excises_on_the_root() {
        let mut s = settings(&symbi_hydro::regime_spec::NEWTONIAN_MHD_SPEC, &[], &[], &[]);
        s.solver = Solver::Hlld;
        let domain = gas_sim().geom.allocated.clone();
        let fresh = || {
            symbi::regimes::substrate_mhd::MhdSubstrateKernelSet::<NewtonianMhd, DefaultMemory, f64, 2>::new(GAMMA, 0.4, 1.0, &domain)
        };
        let root = mhd_kernels(fresh(), &s, LevelRole::Root).expect("root kernels");
        let fine = mhd_kernels(fresh(), &s, LevelRole::Fine).expect("fine kernels");
        for ks in [&root, &fine] {
            assert_eq!(ks.theta, 1.5);
            assert_eq!(ks.solver, Solver::Hlld);
            assert_eq!(ks.ct_method, CtMethod::Uct);
            assert_eq!((ks.viscosity, ks.alpha, ks.resistivity), (2.0e-3, 1.0e-2, 3.0e-3));
        }
        assert_eq!(root.excision_radius, 0.25);
        assert_eq!(fine.excision_radius, 0.0);
    }
}
