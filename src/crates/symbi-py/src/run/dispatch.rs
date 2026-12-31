// =============================================================================
// dispatch.rs
//
// select the in-process builder from the validated regime and field precision.
//
// usage:
//  dispatch_and_run(cfg, prims, bfields)
// =============================================================================

pub(super) mod coupled;
mod gas;
mod isothermal;
mod magnetic;
mod refined;
mod single;

use symbi::prelude::{
    Cartesian, Cylindrical, DefaultMemory, DefaultSpace, EosSelect, Isothermal, IsothermalMhd,
    MhdPrim, Newtonian, NewtonianMhd, Prim, Rhd, Rmhd, SimDefault, SimDefaultGeneric, SimSubstrate,
    Spherical,
};
use symbi::sim::refinement::Hierarchy;
use symbi::sim::refinement::transfer::prolong_field;
use symbi::symbi_grid::Field;
use symbi_algebra::Tensor;
use symbi_geometry::{
    KerrKS, KerrKSCartesian, KerrKSCylindrical, SchwarzschildKS, SchwarzschildKSCartesian,
    SchwarzschildKSCylindrical, SchwarzschildKSCylindricalRz,
};
use symbi_hydro::energy::IsoModel;
use symbi_hydro::isothermal::IsoNewtonian;
use symbi_hydro::mhd_state::MhdPrimG;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::regime::Regime;
use symbi_hydro::state::PrimG;
use symbi_seed::global_lin;
use symbi_seed::magnetic::{cell_field, cell_magnetic, face_avg_cell_b, tile_face_buffer};
use symbi_seed::rows::{OwnedRows, tile_magnetic};

use single::single_precision_run;
use super::seed_run_state;
use super::assembly;
use super::layout;
use super::local::run_loop;
use super::refined::run_refined_decomposed_loop;
use super::tiled::{run_decomposed_loop, tiled_equilibrium_probe};

use crate::{
    attach_configured_censuses, baked_gr_hydro, baked_gr_mhd, bodies, check_whole_grid_dye,
    field_precision_of, gated_nested_magnetized_bodies, magnetic_components, primitive_row_dof,
    seed_tile_dye, tracers, validate_declared_target, validate_precision, validate_primitive_rows,
    validate_run, validate_tiled_balance, validate_tiled_march,
};
use crate::config::{Config, FieldPrecision};
use crate::kernels;

pub(crate) fn dispatch_and_run(
    cfg: &Config,
    prims: &[Vec<f64>],
    bfields: &[Vec<f64>],
) -> Result<symbi_sim::run_diagnostics::RunDiagnostics, String> {
    validate_run(cfg)?;
    validate_declared_target(cfg, validate_primitive_rows(cfg, prims)?)?;
    if cfg.n_gpus > 1 {
        validate_tiled_march(cfg)?;
        validate_tiled_balance(cfg)?;
    }
    validate_precision(cfg)?;
    // the run boundary: the compiled scalar variant is selected here, once
    let precision = field_precision_of(cfg)?;
    if cfg.coupled_rk3 {
        return coupled::run(cfg, prims, bfields, precision);
    }
    if precision == FieldPrecision::Single {
        return single_precision_run(cfg, prims, bfields);
    }
    match cfg.regime.as_str() {
        "newtonian" => gas::hydro_dispatch!(cfg, prims, Newtonian, Newtonian),
        "rhd" => gas::hydro_dispatch!(cfg, prims, Rhd, Rhd),
        "isothermal" => isothermal::iso_dispatch!(cfg, prims),
        "rmhd" => magnetic::mhd_dispatch!(cfg, prims, bfields, Rmhd, Rmhd),
        "nmhd" => magnetic::mhd_dispatch!(cfg, prims, bfields, NewtonianMhd, NewtonianMhd),
        "imhd" => magnetic::imhd_dispatch!(cfg, prims, bfields),
        other => Err(format!("regime '{other}' not wired yet")),
    }
}
