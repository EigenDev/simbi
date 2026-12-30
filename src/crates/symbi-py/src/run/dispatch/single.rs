// =============================================================================
// single.rs
//
// select the single-precision grid builder for a validated configuration.
//
// usage:
//  single_precision_run(cfg, prims, bufs)
// =============================================================================

use symbi::prelude::{
    Cartesian, Cylindrical, DefaultMemory, EosSelect, Isothermal, MhdPrim, Newtonian, NewtonianMhd,
    Prim, Rhd, Rmhd, SimSubstrate, Spherical,
};
use symbi_algebra::Tensor;
use symbi_geometry::{KerrKSCartesian, SchwarzschildKSCartesian};
use symbi_hydro::energy::IsoModel;
use symbi_hydro::isothermal::IsoNewtonian;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::regime::Regime;
use symbi_hydro::state::PrimG;
use symbi_seed::global_lin;
use symbi_seed::magnetic::{cell_field, face_avg_cell_b};
use symbi_seed::rows::{OwnedRows, tile_magnetic};

use crate::{
    magnetic_components, seed_tile_dye, single_precision_row_refusal,
};
use crate::config::Config;
use crate::kernels;
use crate::run::assembly;
use crate::run::grid::run_grid_loop;
use crate::run::layout;

/// one single-precision magnetized run: every tile's state from the builder every magnetized
/// run uses, each with the kernel set of its regime under the configured limiter, solver and CT
/// method, and the grid march over the tiles with the run's checkpoints. one device is one tile
macro_rules! single_precision_mhd {
    ($cfg:expr, $prims:expr, $bufs:expr, $regime:expr, $regime_ty:ty, $d:literal, $geom:expr, $geom_ty:ty) => {{
        let cfg: &Config = $cfg;
        let whole = layout::whole_grid::<$d>(cfg);
        let partition = layout::tile_partition(whole.cells, cfg)?;
        let counts = partition.counts();
        let build = |flat: usize| -> Result<_, String> {
            let place = whole.place(&partition, symbi::sim::decomp::unflatten(flat, counts));
            let state = assembly::magnetized_state!(cfg, $prims, $bufs, $regime, $regime_ty, $d, $geom, $geom_ty, f32, &whole, &place);
            Ok((state, place))
        };
        if cfg.refinement_enabled {
            use crate::run::refined::{contributing_tile, prime_magnetic_tiles, run_refined_decomposed_loop};
            let regions = layout::refinement_regions_nd::<$d>(&cfg.refinement_regions)?;
            let prolong = layout::prolong_order_for(&cfg.reconstruction_name);
            let ring = whole.topology(counts);
            let wraps = std::array::from_fn(|ax| ring.is_periodic(ax));
            let mut hierarchy = Vec::with_capacity(partition.n_tiles());
            for flat in 0..partition.n_tiles() {
                let (mut state, place) = build(flat)?;
                crate::run::seed_run_state(&mut state, cfg)?;
                let root = kernels::single_mhd_level(state.substrate(), cfg)?;
                let clipped = layout::clip_regions_to_tile(&regions, &whole, &place);
                let tile = contributing_tile(
                    state, root, clipped, prolong,
                    |fine| kernels::single_mhd_level(fine.substrate(), cfg).expect("solver admitted on the root"),
                    whole.cells, place.offset, wraps,
                ).map_err(|err| format!("tile {flat} refinement build: {err:?}"))?;
                hierarchy.push(tile);
            }
            prime_magnetic_tiles(&mut hierarchy, counts)?;
            let grid = layout::decomposed_grid::<$d>(cfg, hierarchy[0].levels[0].state.geom.ng);
            return run_refined_decomposed_loop(cfg, hierarchy, layout::tile_offsets(&partition), grid, counts);
        }
        let mut tiles = Vec::with_capacity(partition.n_tiles());
        for flat in 0..partition.n_tiles() {
            let (mut sim, _) = build(flat)?;
            let kernels = kernels::single_mhd(sim.substrate(), &mut sim.store, cfg)?;
            tiles.push((sim, kernels));
        }
        let ng = tiles[0].0.geom.ng;
        let schedule = symbi::sim::decomp::Schedule::derive(counts, ng, &layout::chart_topology(cfg, &whole, counts));
        run_grid_loop(tiles, layout::tile_offsets(&partition), layout::decomposed_grid::<$d>(cfg, ng), &schedule, cfg)
    }};
}

/// a run whose fields are single precision, on the charts `single_precision_refusal` admits;
/// `validate_precision` has refused every other
pub(super) fn single_precision_run(cfg: &Config, prims: &[Vec<f64>], bufs: &[Vec<f64>]) -> Result<symbi_sim::run_diagnostics::RunDiagnostics, String> {
    let (mass, spin) = (cfg.schwarzschild_mass as f32, cfg.kerr_spin as f32);
    macro_rules! of_regime {
        ($regime:expr, $regime_ty:ty) => {
            match (cfg.dims, cfg.spacetime.as_str()) {
                (1, "minkowski") => single_precision_mhd!(cfg, prims, bufs, $regime, $regime_ty, 1, Cartesian, Cartesian),
                (2, "minkowski") => single_precision_mhd!(cfg, prims, bufs, $regime, $regime_ty, 2, Cartesian, Cartesian),
                (3, "minkowski") => single_precision_mhd!(cfg, prims, bufs, $regime, $regime_ty, 3, Cartesian, Cartesian),
                (dims, spacetime) => Err(format!("field_precision = f32 on the {spacetime} spacetime in {dims} dimensions with the {} regime runs in f64", cfg.regime)),
            }
        };
    }
    macro_rules! gas_plane {
        ($regime:ident, $d:literal) => {
            gas_plane!(@tiles $d, |whole, place| assembly::gas_tile!(cfg, prims, $regime, $d, f32, whole, place, None, 0))
        };
        ($regime:ident, $d:literal, $geom:expr, $geom_ty:ty) => {
            gas_plane!(@tiles $d, |whole, place| assembly::gas_tile!(cfg, prims, $regime, $d, f32, $geom, $geom_ty, whole, place, None, 0))
        };
        (@tiles $d:literal, |$whole:ident, $place:ident| $tile:expr) => {{
            let whole = layout::whole_grid::<$d>(cfg);
            let partition = layout::tile_partition(whole.cells, cfg)?;
            let counts = partition.counts();
            let mut tiles = Vec::with_capacity(partition.n_tiles());
            for flat in 0..partition.n_tiles() {
                let place = whole.place(&partition, symbi::sim::decomp::unflatten(flat, counts));
                let ($whole, $place) = (&whole, &place);
                tiles.push($tile);
            }
            let ng = tiles[0].0.geom.ng;
            let schedule = symbi::sim::decomp::Schedule::derive(counts, ng, &layout::chart_topology(cfg, &whole, counts));
            run_grid_loop(tiles, layout::tile_offsets(&partition), layout::decomposed_grid::<$d>(cfg, ng), &schedule, cfg)
        }};
    }
    match (cfg.regime.as_str(), cfg.spacetime.as_str()) {
        ("rmhd", "schwarzschild_ks") => single_precision_mhd!(cfg, prims, bufs, Rmhd, Rmhd, 3, SchwarzschildKSCartesian { mass }, SchwarzschildKSCartesian<f32>),
        ("rmhd", "kerr_ks") => single_precision_mhd!(cfg, prims, bufs, Rmhd, Rmhd, 3, KerrKSCartesian { mass, spin }, KerrKSCartesian<f32>),
        ("rmhd", _) => of_regime!(Rmhd, Rmhd),
        ("nmhd", _) => of_regime!(NewtonianMhd, NewtonianMhd),
        // the flat plane of a gas, newtonian or special-relativistic: two momentum components
        // and no staggered field on the march the magnetized states take
        // the newtonian gas on the flat line and in the flat box, one momentum component an axis
        ("newtonian", "minkowski") if cfg.dims == 1 => gas_plane!(Newtonian, 1),
        // the newtonian gas on the spherical (r, theta) shell, its two momentum components the
        // radial and the polar one
        ("newtonian", "minkowski") if cfg.dims == 2 && cfg.coord_system == "spherical" => gas_plane!(Newtonian, 2, Spherical, Spherical),
        // the newtonian gas on the axisymmetric cylindrical (r, z) plane, its two momentum
        // components the radial and the axial one
        ("newtonian", "minkowski") if cfg.dims == 2 && cfg.coord_system == "cylindrical" => gas_plane!(Newtonian, 2, Cylindrical, Cylindrical),
        ("newtonian", "minkowski") if cfg.dims == 2 => gas_plane!(Newtonian, 2),
        ("newtonian", "minkowski") if cfg.dims == 3 => gas_plane!(Newtonian, 3),
        // the special-relativistic gas on the axisymmetric cylindrical (r, z) plane
        ("rhd", "minkowski") if cfg.dims == 2 && cfg.coord_system == "cylindrical" => gas_plane!(Rhd, 2, Cylindrical, Cylindrical),
        ("rhd", "minkowski") if cfg.dims == 2 => gas_plane!(Rhd, 2),
        // the isothermal gas on the axisymmetric cylindrical (r, z) plane
        ("isothermal", "minkowski") if cfg.dims == 2 && cfg.coord_system == "cylindrical" => {
            gas_plane!(@tiles 2, |whole, place| assembly::isothermal_plane_tile!(cfg, prims, f32, Cylindrical, Cylindrical, whole, place, None, 0))
        }
        // the flat plane of an isothermal gas, its pressure derived by the kernels
        ("isothermal", "minkowski") if cfg.dims == 2 => gas_plane!(@tiles 2, |whole, place| assembly::isothermal_plane_tile!(cfg, prims, f32, whole, place, None, 0)),
        (other, _) => Err(format!("field_precision = f32 with the {other} regime runs in f64")),
    }
}
