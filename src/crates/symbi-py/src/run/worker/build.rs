// =============================================================================
// build.rs
//
// build the tiles assigned to one worker and start the matching session.
//
// usage:
//  run_worker_process
// =============================================================================

use symbi::prelude::{
    Cartesian, CylPlane, Cylindrical, DefaultMemory, EosSelect, Isothermal, IsothermalMhd, MhdPrim,
    Newtonian, NewtonianMhd, Prim, Rhd, Rmhd, SimDefaultGeneric, SimSubstrate, Spherical,
};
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
use symbi_sim::placement::WholeGrid;

use super::grid_session::grid_worker_session;
use super::refined::run_refined_worker_process;
use super::session::worker_session;

use crate::{
    AgreedSeed, LaunchFault, WorkerLaunch, agreed_floors, bodies, check_whole_grid_dye,
    field_precision_of, magnetic_components, primitive_row_dof, seed_tile_dye,
    single_precision_row_refusal, tracers, validate_declared_target, validate_launch_scope,
    validate_primitive_rows, validate_run, validate_tiled_march,
};
use crate::config::{Config, FieldPrecision};
use crate::kernels;
use crate::run::{pin_run_clock, seed_run_state};
use crate::run::assembly;
use crate::run::layout;

/// evolve this worker's tiles through the fabric: the per-tile build of the decomposed path
/// restricted to the tiles this worker holds, the rendezvous under the session credential,
/// the worker loop with the coordinator-written checkpoints at the linear cadence, and the
/// final checkpoint before the session ends. worker 0 reports through the decomposed table.
/// `bufs` holds the staggered face-field generators' output for a magnetized regime, one
/// buffer per component, and is empty for hydro.
pub(crate) fn run_worker_process(
    cfg: &Config,
    prims: &[Vec<f64>],
    owned: Option<&OwnedRows>,
    agreed: Option<&AgreedSeed>,
    bufs: &[Vec<f64>],
    launch: &WorkerLaunch,
    drained: std::time::Duration,
) -> Result<(), String> {
    use symbi::sim::decomp::unflatten;
    use symbi_fabric::WorkerId;
    // a launched run books no receipts until its march decides otherwise: the flat march opens
    // the scope where every worker's tiles keep exact wall sums, and the workers merge them
    symbi_sim::conservation_ledger::declare_absent("a launched run outside the flat tiles that keep exact wall sums; these receipts are booked on one unrefined grid and on its flat tiles");
    use symbi_sim::atlas::{Placement, TileId};

    validate_run(cfg)?;
    // rows held tile by tile are one width: one of them stands as the whole-grid rows for
    // every reader of a row's shape, and the tiles read their own rows
    let probe: Vec<Vec<f64>> = owned.map(|held| vec![held.any_row()]).unwrap_or_default();
    let prims: &[Vec<f64>] = if owned.is_some() { &probe } else { prims };
    validate_declared_target(cfg, validate_primitive_rows(cfg, prims)?)?;
    validate_tiled_march(cfg)?;
    validate_launch_scope(cfg, launch.workers)?;
    let fault = LaunchFault::from_env(launch.worker)?;
    if cfg.refinement_enabled {
        return run_refined_worker_process(cfg, prims, bufs, launch, fault, drained);
    }
    if cfg.population_restored {
        tracers::report_tracer_seed(launch, "checkpoint", 0, 0, 0, 0, 0);
    }
    // the tiles are built and evolved at the grid's dimension; every helper below is
    // dimension-generic, so one body serves the plane and the volume
    macro_rules! worker_of_dims {
        ($d:tt) => {{
    let n: [usize; $d] = std::array::from_fn(|ax| cfg.n_cells[ax]);
    let total: usize = n.iter().product();
    if owned.is_none() && prims.len() != total {
        return Err(format!("prim_gen yielded {} cells, expected {total}", prims.len()));
    }
    check_whole_grid_dye(&cfg.chi_ic, total)?;
    let build_clock = std::time::Instant::now();
    let partition = layout::tile_partition(n, cfg)?;
    let counts = partition.counts();
    if launch.owner.len() != partition.n_tiles() {
        return Err(format!(
            "the owner map names {} tiles; the partition has {}",
            launch.owner.len(),
            partition.n_tiles()
        ));
    }
    let owner: Vec<WorkerId> = launch.owner.iter().map(|&w| WorkerId(w as u32)).collect();
    let placement = Placement::new(launch.workers as u32, owner)?;
    let me = WorkerId(launch.worker as u32);
    // every tile is placed on the whole grid by the index of its first cell, so each cell sits
    // bitwise where the whole grid puts it
    let whole = layout::whole_grid::<$d>(cfg);
    let topology = layout::chart_topology(cfg, &whole, counts);
    let seam = layout::polar_seam::<$d>(&cfg.coord_system, &whole.boundaries, &topology, partition.counts(), |az, i| partition.tile_range(az, i).1);
    let mine: Vec<usize> = (0..partition.n_tiles())
        .filter(|&f| placement.owner_of(TileId(f as u32)) == me)
        .collect();
    if mine.is_empty() {
        return Err(format!("worker {} holds no tile", launch.worker));
    }
    let offsets = layout::tile_offsets(&partition);
    // the gas regimes share one tile build: a conserved vector of density, momentum and energy
    // over the same primitive rows, with every numerics door of the single path
    // the tail every regime shares: the restart from a partitioned checkpoint, the clock, and
    // the fabric session over the built tiles
    macro_rules! session_over {
        ($regime_ty:ty, $dof:literal, $tiles:ident) => {{
            session_over!($regime_ty, $dof, $tiles, None, None)
        }};
        ($regime_ty:ty, $dof:literal, $tiles:ident, $seed:expr, $perturb:expr) => {{
            session_over!($regime_ty, $dof, $tiles, $seed, $perturb, None)
        }};
        ($regime_ty:ty, $dof:literal, $tiles:ident, $seed:expr, $perturb:expr, $agreed:expr) => {{
            let ng = $tiles[0].0.geom.ng;
            let grid = layout::decomposed_grid::<$d>(cfg, ng);
            for ((sim, _), &flat) in $tiles.iter_mut().zip(&mine) {
                pin_run_clock(sim, cfg);
                // the whole grid's interior in the tile's `index + offset` frame
                sim.geom.whole_span = Some(grid.interior_span(&sim.geom, offsets[flat]));
            }
            let built = build_clock.elapsed();
            worker_session::<$regime_ty, _, _, _, $d, $dof>(
                cfg, launch, fault, drained, built, &partition, placement, &topology, me, &mine, &offsets, $tiles, $seed, $perturb, $agreed,
            )
        }};
    }
    // the tracers of this worker's tiles, by whole-grid tile number: the whole grid's
    // apportionment of the density rows the worker holds, from which each tile constructs
    // the tracers of its own cells. `$density` gives the conserved density of the row at a
    // container address; the stated density is the conserved one by default
    macro_rules! own_tracers {
        ($tiles:ident) => {
            own_tracers!($tiles, |address: usize| prims[address][0])
        };
        ($tiles:ident, $density:expr) => {{
            let density = $density;
            let per_tile = tracers::seed_held_tiles(
                &whole,
                cfg.n_tracers,
                &cfg.cohort_ic,
                partition.n_tiles(),
                &mut $tiles.iter().zip(&mine).map(|((sim, _), &flat)| (flat, &**sim, offsets[flat].map(|cell| cell as usize))),
                &density,
            )?;
            let kept: usize = per_tile.iter().map(|set| set.len()).sum();
            tracers::report_tracer_seed(launch, "held-rows", 0, total, cfg.cohort_ic.len(), kept, kept);
            per_tile
        }};
    }
    macro_rules! gas_tiles {
        ($geom:expr, $geom_ty:ty, $regime:expr, $regime_ty:ty) => {
            gas_tiles!($geom, $geom_ty, $regime, $regime_ty, $d)
        };
        // `$dof` momentum components on the `$d`-dimensional grid: one more on a swirl run, whose
        // azimuthal momentum rides a two-dimensional kerr-schild grid
        ($geom:expr, $geom_ty:ty, $regime:expr, $regime_ty:ty, $dof:tt) => {{
            type Sim = SimDefaultGeneric<$regime_ty, $d, $dof, $geom_ty, EosSelect<f64>>;
            let mut tiles = Vec::with_capacity(mine.len());
            for &flat in &mine {
                let tc = unflatten(flat, counts);
                // the tile's place on the whole grid, its pole faces on a polar seam made cuts
                let mut tile = whole.place(&partition, tc);
                tile.boundaries = layout::seam_faces_as_cuts(tile.boundaries.clone(), seam.as_ref());
                let tile_lo = tile.offset;
                let sim = Sim::build($regime, kernels::host_eos(cfg), $geom)
                    .placed(&whole, &tile)                    .ghosts(kernels::ghost_width(cfg))
                    .cfl(cfg.cfl)
                    .timestepping(cfg.timestepping)
                    .cyl_plane(cfg.cyl_plane)
                    .allocate()
                    .map_err(|e| format!("tile {flat} allocate: {e:?}"))?
                    .set_initial_indexed(|idx, _x| {
                        // the cell's row: from the rows of this tile's own cells, or from the
                        // whole grid's rows at the cell's global index
                        let row: &[f64] = match owned {
                            Some(held) => held.row::<$d>(flat, &idx),
                            None => &prims[global_lin::<$d>(&tile_lo, &idx, &n)],
                        };
                        Prim::adiabatic(Density(row[0]), Tensor::new(std::array::from_fn(|k| row[1 + k])), Pressure(row[1 + $dof]))
                    })
                    .build();
                // the dye on this tile, indexed from the global dye by the tile's global cells;
                // the halo exchange moves prim.chi across the cuts
                let sim = assembly::with_tile_dye!(sim, cfg, tile_lo, n, flat);
                // gravity / accretion sinks plus bonded fragments and shaped walls, every tile
                // holding the whole set at their global positions
                let sim = if !bodies::carries_bodies(cfg) && cfg.bonded_assembly.is_none() {
                    sim
                } else {
                    assembly::attach_bodies_and_fragments!(sim, cfg, $d)
                };
                // the clock and the mesh motion, every tile carrying the same a(t)
                let mut sim = sim;
                seed_run_state(&mut sim, cfg)?;
                // the declared perturbation at the tile's own cell centers, the single grid's; with a
                // declared stationary target the session lays it over the target, after the probe
                let has_energy = sim.fields.cons.has_energy();
                if cfg.equilibrium_json.is_none() {
                    assembly::lay_perturbation!(sim, cfg, $d, $dof, has_energy);
                }
                // the numerics, sources, driven boundaries and gradient walls the single grid
                // installs, each tile evaluating them at the whole grid's coordinates of its cells
                let settings = kernels::KernelSettings::of(cfg, <$regime_ty as Regime<f64, $d>>::SPEC);
                let sub = kernels::gas_kernels(sim.substrate(), &settings, kernels::LevelRole::Root).map_err(|e| format!("tile {flat}: {e}"))?;
                tiles.push((sim, sub));
            }
            // the tracer population is the single grid's: the whole grid's densities apportion
            // it, and each worker holds the share of its own tiles
            if cfg.seeds_tracers() {
                // the conserved density of each row through the conversion that seeds a cell's
                // conserved state: the stated density of a newtonian gas, and of a relativistic
                // gas the stated density times the lorentz factor of the row's velocity
                let eos = kernels::host_eos(cfg);
                let mut per_tile = own_tracers!(tiles, |address: usize| {
                    let row = &prims[address];
                    let prim = Prim::adiabatic(Density(row[0]), Tensor::new(std::array::from_fn(|k| row[1 + k])), Pressure(row[1 + $dof]));
                    <$regime_ty as Regime<f64, $dof>>::to_conserved(&$regime, &eos, &prim).den()
                });
                let order = tracers::configured_ito_order(cfg)?;
                for ((sim, _), &flat) in tiles.iter_mut().zip(&mine) {
                    tracers::attach_tracer_set(sim, std::mem::take(&mut per_tile[flat]), order)?;
                }
            }
            // the declared stationary target, seeded on each tile at its cell centres (t = 0) for the
            // probe the session runs before the restart restores the state
            let has_energy = tiles[0].0.fields.cons.has_energy();
            let expression = assembly::declared_equilibrium!(cfg, $d, has_energy);
            let seed = expression.as_ref().map(|expression| {
                move |sim: &Sim| {
                    sim.seed_cells(|x| {
                        let at = |aa: usize| x.get(aa).copied().unwrap_or(0.0);
                        symbi_hydro::state::PrimFromSlots::from_slots(&expression.eval(at(0), at(1), at(2), 0.0))
                    })
                }
            });
            let perturb = |sim: &mut Sim| -> Result<(), String> {
                assembly::lay_perturbation!(sim, cfg, $d, $dof, has_energy);
                Ok(())
            };
            // the write of a tile from the rows evaluated once the session has agreed on the
            // scales of the excision floors: the statement of the build, over the same cells
            let write = |sim: &Sim, flat: usize, held: &OwnedRows| {
                for idx in sim.geom.interior.iter() {
                    let row = held.row::<$d>(flat, &idx);
                    sim.seed_cell(idx, &Prim::adiabatic(Density(row[0]), Tensor::new(std::array::from_fn(|k| row[1 + k])), Pressure(row[1 + $dof])));
                }
            };
            let floors = agreed_floors(&tiles, cfg.excision_radius);
            session_over!(
                $regime_ty,
                $dof,
                tiles,
                seed.as_ref().map(|f| f as &dyn Fn(&Sim)),
                expression.as_ref().map(|_| &perturb as &dyn Fn(&mut Sim) -> Result<(), String>),
                agreed.map(|seed| (seed, &write as &dyn Fn(&Sim, usize, &OwnedRows), &floors as &dyn Fn(_, f64, f64) -> _))
            )
        }};
    }
    // the tiles of a magnetized adiabatic gas this worker holds and the session over them. the
    // regime is `$regime`; `$density` gives the conserved density of the whole grid's row at a
    // container address, the weight that apportions the tracer population
    macro_rules! magnetized_gas_tiles {
        ($geom:expr, $geom_ty:ty, $regime:expr, $regime_ty:ty, $density:expr) => {{
            type Sim = SimDefaultGeneric<$regime_ty, $d, 3, $geom_ty, EosSelect<f64>>;
            if owned.is_none() && bufs.len() < 3 {
                return Err(format!("mhd needs 3 staggered b-field generators, got {}", bufs.len()));
            }
            let mut tiles = Vec::with_capacity(mine.len());
            for &flat in &mine {
                let tc = unflatten(flat, counts);
                // the tile's place on the whole grid, its pole faces on a polar seam made cuts
                let mut tile = whole.place(&partition, tc);
                tile.boundaries = layout::seam_faces_as_cuts(tile.boundaries.clone(), seam.as_ref());
                let (tile_lo, m) = (tile.offset, tile.cells);
                // the tile's own magnetic points: a face it shares with a neighbor carries one
                // global index, so both tiles hold one value
                let magnetic = tile_magnetic::<$d>(owned, bufs, flat, n, m, tile_lo);
                let sim = Sim::build($regime, kernels::host_eos(cfg), $geom)
                    .placed(&whole, &tile)
                    .cfl(cfg.cfl)
                    .timestepping(cfg.timestepping)
                    .cyl_plane(cfg.cyl_plane)
                    .allocate()
                    .map_err(|e| format!("tile {flat} allocate: {e:?}"))?
                    .set_initial_indexed(|idx, _x| {
                        // the cell's row: from the rows of this tile's own cells, or from the
                        // whole grid's rows at the cell's global index
                        let row: &[f64] = match owned {
                            Some(held) => held.row::<$d>(flat, &idx),
                            None => &prims[global_lin::<$d>(&tile_lo, &idx, &n)],
                        };
                        MhdPrim::new(
                            Prim::adiabatic(Density(row[0]), Tensor::new([row[1], row[2], row[3]]), Pressure(row[4])),
                            Tensor::new(cell_magnetic::<$d>(magnetic_components::<$d>(cfg), &magnetic, &[0; $d], idx, m)),
                        )
                    })
                    .seed_faces_indexed(&magnetic[0..$d])
                    .build();
                // the immersed bodies and their shaped walls, every tile holding the whole set
                let sim = if !bodies::carries_bodies(cfg) { sim } else { assembly::attach_bodies_and_shapes!(sim, cfg, $d) };
                // the numerics, sources, driven boundaries and gradient walls the single grid
                // installs, each tile evaluating them at the whole grid's coordinates of its cells
                let settings = kernels::KernelSettings::of(cfg, <$regime_ty as Regime<f64, $d>>::SPEC);
                let sub = kernels::mhd_kernels(sim.substrate(), &settings, kernels::LevelRole::Root).map_err(|e| format!("tile {flat}: {e}"))?;
                tiles.push((sim, sub));
            }
            // the tracer population is the single grid's: the conserved densities of the whole
            // grid's rows apportion it, and each tile constructs its own share
            if cfg.seeds_tracers() {
                let mut per_tile = own_tracers!(tiles, $density);
                let order = tracers::configured_ito_order(cfg)?;
                for ((sim, _), &flat) in tiles.iter_mut().zip(&mine) {
                    tracers::attach_tracer_set(sim, std::mem::take(&mut per_tile[flat]), order)?;
                }
            }
            // the write of a tile from the rows and points evaluated under agreed values: the
            // statements of the build above, over the same cells and faces
            let write = |sim: &Sim, flat: usize, held: &OwnedRows| {
                let m: [usize; $d] = std::array::from_fn(|ax| (sim.geom.interior.spaces[ax].hi - sim.geom.interior.spaces[ax].lo) as usize);
                let magnetic = tile_magnetic::<$d>(Some(held), &[], flat, n, m, [0; $d]);
                for idx in sim.geom.interior.iter() {
                    let row = held.row::<$d>(flat, &idx);
                    sim.seed_cell(
                        idx,
                        &MhdPrim::new(
                            Prim::adiabatic(Density(row[0]), Tensor::new([row[1], row[2], row[3]]), Pressure(row[4])),
                            Tensor::new(cell_magnetic::<$d>(magnetic_components::<$d>(cfg), &magnetic, &[0; $d], idx, m)),
                        ),
                    );
                }
                for axis in 0..$d {
                    sim.seed_face_indexed(axis, &magnetic[axis]);
                }
            };
            let floors = agreed_floors(&tiles, cfg.excision_radius);
            session_over!($regime_ty, 3, tiles, None, None, agreed.map(|seed| (seed, &write as &dyn Fn(&Sim, usize, &OwnedRows), &floors as &dyn Fn(_, f64, f64) -> _)))
        }};
    }
    // newtonian mhd conserves the density its rows state
    macro_rules! nmhd_tiles {
        ($geom:expr, $geom_ty:ty) => {
            magnetized_gas_tiles!($geom, $geom_ty, NewtonianMhd, NewtonianMhd, |address: usize| prims[address][0])
        };
    }
    // relativistic mhd conserves the stated density times the lorentz factor of the row's
    // velocity whatever the field: the density of the regime's own conversion of the row, taken
    // at zero field
    macro_rules! rmhd_tiles {
        ($geom:expr, $geom_ty:ty) => {
            magnetized_gas_tiles!($geom, $geom_ty, Rmhd, Rmhd, {
                let eos = kernels::host_eos(cfg);
                move |address: usize| tracers::zero_field_density!(Rmhd, Rmhd, &eos, &prims[address])
            })
        };
    }
    macro_rules! iso_tiles {
        ($geom:expr, $geom_ty:ty) => {
            iso_tiles!($geom, $geom_ty, $d)
        };
        // `$dof` momentum components on the `$d`-dimensional grid
        ($geom:expr, $geom_ty:ty, $dof:tt) => {{
            type Sim = SimDefaultGeneric<IsoNewtonian, $d, $dof, $geom_ty, Isothermal<f64>>;
            let mut tiles = Vec::with_capacity(mine.len());
            for &flat in &mine {
                let tc = unflatten(flat, counts);
                // the tile's place on the whole grid, its pole faces on a polar seam made cuts
                let mut tile = whole.place(&partition, tc);
                tile.boundaries = layout::seam_faces_as_cuts(tile.boundaries.clone(), seam.as_ref());
                let tile_lo = tile.offset;
                let sim = Sim::build(IsoNewtonian, Isothermal { cs: cfg.cs }, $geom)
                    .placed(&whole, &tile)
                    .cfl(cfg.cfl)
                    .timestepping(cfg.timestepping)
                    .cyl_plane(cfg.cyl_plane)
                    .allocate()
                    .map_err(|e| format!("tile {flat} allocate: {e:?}"))?
                    .set_initial_indexed(|idx, _x| {
                        // the cell's row: from the rows of this tile's own cells, or from the
                        // whole grid's rows at the cell's global index
                        let row: &[f64] = match owned {
                            Some(held) => held.row::<$d>(flat, &idx),
                            None => &prims[global_lin::<$d>(&tile_lo, &idx, &n)],
                        };
                        PrimG::<f64, $dof, IsoModel>::isothermal(Density(row[0]), Tensor::new(std::array::from_fn(|k| row[1 + k])))
                    })
                    .build();
                // the dye on this tile, indexed from the global dye by the tile's global cells;
                // the halo exchange moves prim.chi across the cuts
                let sim = assembly::with_tile_dye!(sim, cfg, tile_lo, n, flat);
                // gravity / accretion sinks plus bonded fragments and shaped walls, every tile
                // holding the whole set at their global positions
                let sim = if !bodies::carries_bodies(cfg) && cfg.bonded_assembly.is_none() {
                    sim
                } else {
                    assembly::attach_bodies_and_fragments!(sim, cfg, $d)
                };
                // the clock and the mesh motion, every tile carrying the same a(t)
                let mut sim = sim;
                seed_run_state(&mut sim, cfg)?;
                // the declared perturbation at the tile's own cell centers, the single grid's; with a
                // declared stationary target the session lays it over the target, after the probe
                if cfg.equilibrium_json.is_none() {
                    assembly::lay_perturbation!(sim, cfg, $d, $dof, false);
                }
                // the numerics, sources, driven boundaries and gradient walls the single grid
                // installs, each tile evaluating them at the whole grid's coordinates of its cells
                let settings = kernels::KernelSettings::of(cfg, <IsoNewtonian as Regime<f64, $d>>::SPEC);
                let sub = kernels::iso_kernels(sim.substrate(), &settings).map_err(|e| format!("tile {flat}: {e}"))?;
                assembly::seed_local_cs2!(sim, sub, cfg, prims, owned, flat, tile_lo, n, &whole, $d);
                tiles.push((sim, sub));
            }
            // the tracer population is the single grid's: the whole grid's densities, which this
            // regime conserves as stated, apportion it, and each tile constructs its own share
            if cfg.seeds_tracers() {
                let mut per_tile = own_tracers!(tiles);
                let order = tracers::configured_ito_order(cfg)?;
                for ((sim, _), &flat) in tiles.iter_mut().zip(&mine) {
                    tracers::attach_tracer_set(sim, std::mem::take(&mut per_tile[flat]), order)?;
                }
            }
            // the declared stationary target, seeded on each tile at its cell centres (t = 0) for the
            // probe the session runs before the restart restores the state
            let has_energy = tiles[0].0.fields.cons.has_energy();
            let expression = assembly::declared_equilibrium!(cfg, $d, has_energy);
            let seed = expression.as_ref().map(|expression| {
                move |sim: &Sim| {
                    sim.seed_cells(|x| {
                        let at = |aa: usize| x.get(aa).copied().unwrap_or(0.0);
                        symbi_hydro::state::PrimFromSlots::from_slots(&expression.eval(at(0), at(1), at(2), 0.0))
                    })
                }
            });
            let perturb = |sim: &mut Sim| -> Result<(), String> {
                assembly::lay_perturbation!(sim, cfg, $d, $dof, false);
                Ok(())
            };
            session_over!(IsoNewtonian, $dof, tiles, seed.as_ref().map(|f| f as &dyn Fn(&Sim)), expression.as_ref().map(|_| &perturb as &dyn Fn(&mut Sim) -> Result<(), String>))
        }};
    }
    macro_rules! imhd_tiles {
        ($geom:expr, $geom_ty:ty) => {{
            type Sim = SimDefaultGeneric<IsothermalMhd, $d, 3, $geom_ty, Isothermal<f64>>;
            if bufs.len() < 3 {
                return Err(format!("imhd needs 3 staggered b-field generators, got {}", bufs.len()));
            }
            let mut tiles = Vec::with_capacity(mine.len());
            for &flat in &mine {
                let tc = unflatten(flat, counts);
                // the tile's place on the whole grid, its pole faces on a polar seam made cuts
                let mut tile = whole.place(&partition, tc);
                tile.boundaries = layout::seam_faces_as_cuts(tile.boundaries.clone(), seam.as_ref());
                let (tile_lo, m) = (tile.offset, tile.cells);
                let tile_faces: Vec<Vec<f64>> =
                    (0..$d).map(|d| tile_face_buffer::<$d, f64>(&bufs[d], n, m, tile_lo, d)).collect();
                let sim = Sim::build(IsothermalMhd, Isothermal { cs: cfg.cs }, $geom)
                    .placed(&whole, &tile)
                    .cfl(cfg.cfl)
                    .timestepping(cfg.timestepping)
                    .cyl_plane(cfg.cyl_plane)
                    .allocate()
                    .map_err(|e| format!("tile {flat} allocate: {e:?}"))?
                    .set_initial_indexed(|idx, _x| {
                        let row = &prims[global_lin::<$d>(&tile_lo, &idx, &n)];
                        let mag = cell_magnetic::<$d>(magnetic_components::<$d>(cfg), bufs, &tile_lo, idx, n);
                        MhdPrimG::<f64, 3, IsoModel>::new(
                            PrimG::isothermal(Density(row[0]), Tensor::new([row[1], row[2], row[3]])),
                            Tensor::new(mag),
                        )
                    })
                    .seed_faces_indexed(&tile_faces)
                    .build();
                // the immersed bodies and their shaped walls, every tile holding the whole set
                let sim = if !bodies::carries_bodies(cfg) { sim } else { assembly::attach_bodies_and_shapes!(sim, cfg, $d) };
                // the numerics, sources, driven boundaries and gradient walls the single grid
                // installs, each tile evaluating them at the whole grid's coordinates of its cells
                let settings = kernels::KernelSettings::of(cfg, <IsothermalMhd as Regime<f64, $d>>::SPEC);
                let sub = kernels::mhd_kernels(sim.substrate(), &settings, kernels::LevelRole::Root).map_err(|e| format!("tile {flat}: {e}"))?;
                assembly::seed_mhd_local_cs2!(sim, cfg, prims, tile_lo, n, &whole, $d);
                tiles.push((sim, sub));
            }
            // the tracer population is the single grid's: the whole grid's densities, which this
            // regime conserves as stated, apportion it, and each tile constructs its own share
            if cfg.seeds_tracers() {
                let mut per_tile = own_tracers!(tiles);
                let order = tracers::configured_ito_order(cfg)?;
                for ((sim, _), &flat) in tiles.iter_mut().zip(&mine) {
                    tracers::attach_tracer_set(sim, std::mem::take(&mut per_tile[flat]), order)?;
                }
            }
            session_over!(IsothermalMhd, 3, tiles)
        }};
    }
    // one arm per chart the flat spacetime is gridded on
    // the meridional plane of a black hole on the horizon-penetrating chart, built only on a
    // two-dimensional grid: the rows choose one momentum per axis or the swirl's three, as the
    // single grid's dispatch chooses (spinning kerr always carries the swirl)
    macro_rules! kerr_schild_plane {
        (2, $arm:ident, $regime:expr, $regime_ty:ty) => {{
            let dof = primitive_row_dof(cfg, prims.first().map_or(0, |row| row.len()))?;
            match (cfg.spacetime.as_str(), dof) {
                ("kerr_ks", _) => $arm!(KerrKS { mass: cfg.schwarzschild_mass, spin: cfg.kerr_spin }, KerrKS<f64>, $regime, $regime_ty, 3),
                (_, 3) => $arm!(SchwarzschildKS { mass: cfg.schwarzschild_mass }, SchwarzschildKS<f64>, $regime, $regime_ty, 3),
                _ => $arm!(SchwarzschildKS { mass: cfg.schwarzschild_mass }, SchwarzschildKS<f64>, $regime, $regime_ty, 2),
            }
        }};
        ($other:tt, $arm:ident, $regime:expr, $regime_ty:ty) => {
            Err(format!("the {} spacetime on the {}-dimensional spherical chart is outside the distributed first release", cfg.spacetime, $other))
        };
    }
    // a black hole on the horizon-penetrating cylindrical chart, built as the single grid builds
    // it: the (R, phi) plane with one momentum per axis, the (R, z) plane with the azimuthal
    // momentum, the full three-dimensional chart, schwarzschild or spinning
    // the relativistic magnetized gas on the horizon-penetrating charts, built as the single grid's
    // `mhd_dispatch` builds it: the radial line, the spinning (r, theta) plane, the three-dimensional
    // box and the cylindrical planes, each only on its own dimension
    macro_rules! kerr_schild_mhd {
        (1) => {
            match (cfg.coord_system.as_str(), cfg.spacetime.as_str()) {
                ("spherical", "schwarzschild_ks") => rmhd_tiles!(SchwarzschildKS { mass: cfg.schwarzschild_mass }, SchwarzschildKS<f64>),
                (chart, spacetime) => Err(format!("the {spacetime} spacetime on the 1-dimensional {chart} chart is outside the distributed first release")),
            }
        };
        (2) => {
            match (cfg.coord_system.as_str(), cfg.spacetime.as_str(), cfg.cyl_plane) {
                ("spherical", "kerr_ks", _) => rmhd_tiles!(KerrKS { mass: cfg.schwarzschild_mass, spin: cfg.kerr_spin }, KerrKS<f64>),
                ("cylindrical", "schwarzschild_ks", CylPlane::RPhi) => {
                    rmhd_tiles!(SchwarzschildKSCylindrical { mass: cfg.schwarzschild_mass }, SchwarzschildKSCylindrical<f64>)
                }
                ("cylindrical", "schwarzschild_ks", CylPlane::Rz) => {
                    rmhd_tiles!(SchwarzschildKSCylindricalRz { mass: cfg.schwarzschild_mass }, SchwarzschildKSCylindricalRz<f64>)
                }
                (chart, spacetime, _) => Err(format!("the {spacetime} spacetime on the 2-dimensional {chart} chart is outside the distributed first release")),
            }
        };
        (3) => {
            match (cfg.coord_system.as_str(), cfg.spacetime.as_str()) {
                ("cartesian", "schwarzschild_ks") => {
                    rmhd_tiles!(SchwarzschildKSCartesian { mass: cfg.schwarzschild_mass }, SchwarzschildKSCartesian<f64>)
                }
                ("cartesian", "kerr_ks") => {
                    rmhd_tiles!(KerrKSCartesian { mass: cfg.schwarzschild_mass, spin: cfg.kerr_spin }, KerrKSCartesian<f64>)
                }
                (chart, spacetime) => Err(format!("the {spacetime} spacetime on the 3-dimensional {chart} chart is outside the distributed first release")),
            }
        };
    }
    macro_rules! kerr_schild_cylinder {
        (2, $arm:ident, $regime:expr, $regime_ty:ty) => {
            match (cfg.spacetime.as_str(), cfg.cyl_plane) {
                ("schwarzschild_ks", CylPlane::RPhi) => {
                    $arm!(SchwarzschildKSCylindrical { mass: cfg.schwarzschild_mass }, SchwarzschildKSCylindrical<f64>, $regime, $regime_ty, 2)
                }
                ("schwarzschild_ks", CylPlane::Rz) => {
                    $arm!(SchwarzschildKSCylindricalRz { mass: cfg.schwarzschild_mass }, SchwarzschildKSCylindricalRz<f64>, $regime, $regime_ty, 3)
                }
                (spacetime, _) => Err(format!("the {spacetime} spacetime on the 2-dimensional cylindrical chart is outside the distributed first release")),
            }
        };
        (3, $arm:ident, $regime:expr, $regime_ty:ty) => {
            match cfg.spacetime.as_str() {
                "kerr_ks" => $arm!(KerrKSCylindrical { mass: cfg.schwarzschild_mass, spin: cfg.kerr_spin }, KerrKSCylindrical<f64>, $regime, $regime_ty, 3),
                _ => $arm!(SchwarzschildKSCylindrical { mass: cfg.schwarzschild_mass }, SchwarzschildKSCylindrical<f64>, $regime, $regime_ty, 3),
            }
        };
        ($other:tt, $arm:ident, $regime:expr, $regime_ty:ty) => {
            Err(format!("the {} spacetime on the {}-dimensional cylindrical chart is outside the distributed first release", cfg.spacetime, $other))
        };
    }
    // a flat curvilinear plane, built only on a two-dimensional grid: the rows choose one momentum
    // per axis or the azimuthal momentum's three, as the single grid's dispatch chooses
    macro_rules! flat_axisymmetric_plane {
        (2, $arm:ident, $geom:expr, $geom_ty:ty, $regime:expr, $regime_ty:ty) => {{
            match primitive_row_dof(cfg, prims.first().map_or(0, |row| row.len()))? {
                3 => $arm!($geom, $geom_ty, $regime, $regime_ty, 3),
                _ => $arm!($geom, $geom_ty, $regime, $regime_ty),
            }
        }};
        ($other:tt, $arm:ident, $geom:expr, $geom_ty:ty, $regime:expr, $regime_ty:ty) => {
            $arm!($geom, $geom_ty, $regime, $regime_ty)
        };
    }
    // the isothermal tiles on a chart, built only as a plane on a two-dimensional grid: the
    // declared rows choose one momentum per axis or three
    macro_rules! iso_plane {
        (2, $geom:expr, $geom_ty:ty) => {{
            match primitive_row_dof(cfg, prims.first().map_or(0, |row| row.len()))? {
                3 => iso_tiles!($geom, $geom_ty, 3),
                _ => iso_tiles!($geom, $geom_ty),
            }
        }};
        ($other:tt, $geom:expr, $geom_ty:ty) => {
            iso_tiles!($geom, $geom_ty)
        };
    }
    macro_rules! charted {
        ($arm:ident) => {
            match cfg.coord_system.as_str() {
                "cartesian" => $arm!(Cartesian, Cartesian),
                "spherical" => $arm!(Spherical, Spherical),
                "cylindrical" => $arm!(Cylindrical, Cylindrical),
                other => Err(format!("the {other} chart is outside the distributed first release")),
            }
        };
        // a gas regime also on the horizon-penetrating charts of a black hole: the three-dimensional
        // kerr-schild box and the radial line, charts the single grid bakes with one momentum per axis
        ($arm:ident, $regime:expr, $regime_ty:ty) => {
            match (cfg.coord_system.as_str(), cfg.spacetime.as_str(), $d) {
                ("cartesian", "minkowski", _) => flat_axisymmetric_plane!($d, $arm, Cartesian, Cartesian, $regime, $regime_ty),
                ("spherical", "minkowski", _) => flat_axisymmetric_plane!($d, $arm, Spherical, Spherical, $regime, $regime_ty),
                ("cylindrical", "minkowski", _) => flat_axisymmetric_plane!($d, $arm, Cylindrical, Cylindrical, $regime, $regime_ty),
                ("cartesian", "schwarzschild_ks", 3) => $arm!(
                    SchwarzschildKSCartesian { mass: cfg.schwarzschild_mass },
                    SchwarzschildKSCartesian<f64>,
                    $regime,
                    $regime_ty
                ),
                ("cartesian", "kerr_ks", 3) => $arm!(
                    KerrKSCartesian { mass: cfg.schwarzschild_mass, spin: cfg.kerr_spin },
                    KerrKSCartesian<f64>,
                    $regime,
                    $regime_ty
                ),
                ("spherical", "schwarzschild_ks", 1) => $arm!(
                    SchwarzschildKS { mass: cfg.schwarzschild_mass },
                    SchwarzschildKS<f64>,
                    $regime,
                    $regime_ty
                ),
                ("spherical", "schwarzschild_ks" | "kerr_ks", 2) => kerr_schild_plane!($d, $arm, $regime, $regime_ty),
                ("cylindrical", "schwarzschild_ks" | "kerr_ks", _) => kerr_schild_cylinder!($d, $arm, $regime, $regime_ty),
                (chart, "minkowski", _) => Err(format!("the {chart} chart is outside the distributed first release")),
                (chart, spacetime, d) => Err(format!(
                    "the {spacetime} spacetime on the {d}-dimensional {chart} chart is outside the distributed first release"
                )),
            }
        };
    }
    // the precision this worker holds its fields in: the run's, the other one under the fault
    let held = match (field_precision_of(cfg)?, fault.other_precision) {
        (FieldPrecision::Single, false) | (FieldPrecision::Double, true) => FieldPrecision::Single,
        _ => FieldPrecision::Double,
    };
    if held == FieldPrecision::Single {
        macro_rules! narrow_tiles {
            ($regime:expr, $regime_ty:ty, $geom:expr, $geom_ty:ty) => {{
                let mut tiles = Vec::with_capacity(mine.len());
                for &flat in &mine {
                    let place = whole.place(&partition, unflatten(flat, counts));
                    let sim = assembly::magnetized_state!(cfg, prims, bufs, $regime, $regime_ty, $d, $geom, $geom_ty, f32, &whole, &place, owned, flat);
                    let kernels = sim
                        .substrate()
                        .theta(kernels::build_theta(cfg))
                        .with_solver(cfg.solver)
                        .map_err(|e| format!("substrate/solver: {e:?}"))?
                        .ct_method(cfg.ct_method);
                    tiles.push((sim, kernels));
                }
                let built = build_clock.elapsed();
                grid_worker_session(cfg, launch, fault, drained, built, &partition, placement, &topology, me, &mine, &offsets, tiles)
            }};
        }
        // the schwarzschild hole on the three-dimensional kerr-schild box: each tile's kernels
        // evaluate the metric at the whole grid's coordinates of its cells, the mass in the
        // fields' precision
        macro_rules! narrow_box {
            (3) => {
                narrow_tiles!(Rmhd, Rmhd, SchwarzschildKSCartesian { mass: cfg.schwarzschild_mass as f32 }, SchwarzschildKSCartesian<f32>)
            };
            ($other:tt) => {
                Err(format!("field_precision = f32 on launched workers on the {} spacetime in {} dimensions runs in f64", cfg.spacetime, $other))
            };
        }
        // the flat grid of a gas: each tile from the gas builder the one-host run uses
        macro_rules! narrow_plane {
            (Newtonian, 1) => {
                narrow_plane!(@tiles Newtonian, 1)
            };
            (Newtonian, 3) => {
                narrow_plane!(@tiles Newtonian, 3)
            };
            ($regime:ident, 2) => {
                narrow_plane!(@tiles $regime, 2)
            };
            (@tiles $regime:ident, $n:literal) => {
                narrow_plane!(@tiles $regime, $n, Cartesian, Cartesian)
            };
            // the spherical (r, theta) shell of the newtonian gas
            (@shell 2) => {
                narrow_plane!(@tiles Newtonian, 2, Spherical, Spherical)
            };
            (@shell $other:tt) => {
                Err(format!("field_precision = f32 on launched workers on the spherical chart in {} dimensions runs in f64", $other))
            };
            // the axisymmetric cylindrical (r, z) plane of the newtonian or special-relativistic gas
            (@rz $regime:ident, 2) => {
                narrow_plane!(@tiles $regime, 2, Cylindrical, Cylindrical)
            };
            (@rz $regime:ident, $other:tt) => {
                Err(format!("field_precision = f32 on launched workers on the cylindrical chart in {} dimensions runs in f64", $other))
            };
            (@tiles $regime:ident, $n:literal, $geom:expr, $geom_ty:ty) => {{
                let mut tiles = Vec::with_capacity(mine.len());
                for &flat in &mine {
                    let place = whole.place(&partition, unflatten(flat, counts));
                    tiles.push(assembly::gas_tile!(cfg, prims, $regime, $n, f32, $geom, $geom_ty, &whole, &place, owned, flat));
                }
                let built = build_clock.elapsed();
                grid_worker_session(cfg, launch, fault, drained, built, &partition, placement, &topology, me, &mine, &offsets, tiles)
            }};
            ($regime:ident, $other:tt) => {
                Err(format!("field_precision = f32 on launched workers with the {} regime in {} dimensions runs in f64", cfg.regime, $other))
            };
        }
        // a plane of an isothermal gas, flat or the cylindrical (r, z) one: each tile from the
        // builder the one-host run uses
        macro_rules! narrow_isothermal_plane {
            (2) => {
                narrow_isothermal_plane!(2, Cartesian, Cartesian)
            };
            (2, $geom:expr, $geom_ty:ty) => {{
                let mut tiles = Vec::with_capacity(mine.len());
                for &flat in &mine {
                    let place = whole.place(&partition, unflatten(flat, counts));
                    tiles.push(assembly::isothermal_plane_tile!(cfg, prims, f32, $geom, $geom_ty, &whole, &place, owned, flat));
                }
                let built = build_clock.elapsed();
                grid_worker_session(cfg, launch, fault, drained, built, &partition, placement, &topology, me, &mine, &offsets, tiles)
            }};
            ($other:tt) => {
                Err(format!("field_precision = f32 on launched workers with the isothermal regime in {} dimensions runs in f64", $other))
            };
            ($other:tt, $geom:expr, $geom_ty:ty) => {
                narrow_isothermal_plane!($other)
            };
        }
        return match (cfg.regime.as_str(), cfg.spacetime.as_str()) {
            ("rmhd", "minkowski") => narrow_tiles!(Rmhd, Rmhd, Cartesian, Cartesian),
            ("nmhd", "minkowski") => narrow_tiles!(NewtonianMhd, NewtonianMhd, Cartesian, Cartesian),
            ("rmhd", "schwarzschild_ks") => narrow_box!($d),
            ("newtonian", "minkowski") if cfg.coord_system == "spherical" => narrow_plane!(@shell $d),
            ("newtonian", "minkowski") if cfg.coord_system == "cylindrical" => narrow_plane!(@rz Newtonian, $d),
            ("newtonian", "minkowski") => narrow_plane!(Newtonian, $d),
            ("rhd", "minkowski") if cfg.coord_system == "cylindrical" => narrow_plane!(@rz Rhd, $d),
            ("rhd", "minkowski") => narrow_plane!(Rhd, $d),
            ("isothermal", "minkowski") if cfg.coord_system == "cylindrical" => narrow_isothermal_plane!($d, Cylindrical, Cylindrical),
            ("isothermal", "minkowski") => narrow_isothermal_plane!($d),
            (regime, spacetime) => Err(format!("field_precision = f32 on launched workers with the {regime} regime on the {spacetime} spacetime runs in f64")),
        };
    }
    // the tiles this worker holds, built as the single path builds them, per regime and chart
    match cfg.regime.as_str() {
        "newtonian" => charted!(gas_tiles, Newtonian, Newtonian),
        "rhd" => charted!(gas_tiles, Rhd, Rhd),
        "nmhd" => charted!(nmhd_tiles),
        "rmhd" if cfg.spacetime != "minkowski" => kerr_schild_mhd!($d),
        "rmhd" => charted!(rmhd_tiles),
        "isothermal" => match cfg.coord_system.as_str() {
            "cartesian" => iso_plane!($d, Cartesian, Cartesian),
            "spherical" => iso_plane!($d, Spherical, Spherical),
            "cylindrical" => iso_plane!($d, Cylindrical, Cylindrical),
            other => Err(format!("the {other} chart is outside the distributed first release")),
        },
        "imhd" => charted!(imhd_tiles),
        other => Err(format!("the {other} regime is outside the distributed first release")),
    }
        }};
    }
    match cfg.dims {
        1 => worker_of_dims!(1),
        2 => worker_of_dims!(2),
        3 => worker_of_dims!(3),
        other => Err(format!("a {other}-dimensional grid is outside the distributed first release")),
    }
}
