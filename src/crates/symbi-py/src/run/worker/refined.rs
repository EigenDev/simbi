// =============================================================================
// refined.rs
//
// build the refined levels and seed the tracers of one worker's root tiles.
//
// usage:
//  run_refined_worker_process
// =============================================================================

use symbi::prelude::{
    Cartesian, DefaultMemory, DefaultSpace, EosSelect, Isothermal, IsothermalMhd, KernelSet,
    Metric, MhdPrim, Newtonian, NewtonianMhd, Prim, Rhd, Rmhd, SimDefault, SimDefaultGeneric,
    SimSubstrate,
};
use symbi::sim::refinement::Hierarchy;
use symbi::symbi_grid::Field;
use symbi_algebra::Tensor;
use symbi_geometry::{KerrKSCartesian, SchwarzschildKSCartesian};
use symbi_hydro::energy::IsoModel;
use symbi_hydro::isothermal::IsoNewtonian;
use symbi_hydro::mhd_state::MhdPrimG;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::regime::Regime;
use symbi_hydro::state::PrimG;
use symbi_seed::global_lin;
use symbi_seed::magnetic::{cell_magnetic, tile_face_buffer};
use symbi_sim::placement::{PlacedTile, WholeGrid};

use super::refined_session::refined_session;

use crate::{
    LaunchFault, WorkerLaunch, bodies, magnetic_components, seed_tile_dye,
    tracers,
};
use crate::config::Config;
use crate::kernels;
use crate::run::seed_run_state;
use crate::run::assembly;
use crate::run::layout;
use crate::run::partition::{Root, Select};
use symbi_launch::Assignment;

/// the root tiling of a refined launch as this worker sees it: the partition, the owners of its
/// tiles, the tiles this worker holds, and the refined patch in root cells
pub(super) struct RefinedLayout<const D: usize> {
    pub(super) n: [usize; D],
    pub(super) partition: std::sync::Arc<symbi::sim::decomp::Partition<D>>,
    pub(super) placement: symbi_sim::atlas::Placement,
    pub(super) me: symbi_fabric::WorkerId,
    pub(super) mine: Vec<usize>,
    pub(super) patch: [(usize, usize); D],
}

fn refined_layout<const D: usize>(
    cfg: &Config,
    assigned: Assignment,
    cells: usize,
) -> Result<RefinedLayout<D>, String>
where
    Root: Select<D>,
{
    let n = super::placement::root_shape::<D>(cfg, Some(cells))?;
    let partition = cfg.partition::<D>()?.clone();
    let Assignment { placement, me, mine } = assigned;
    let patch = layout::launch_patch::<D>(cfg)?;
    Ok(RefinedLayout { n, partition, placement, me, mine, patch })
}

/// a refined worker's share of the discrete population: the population seeds once from the whole
/// seeded hierarchy, built from `whole` with the levels' kernels, as the single hierarchy seeds its
/// own, and the held tiles keep the records their cells own
fn seed_refined_worker_tracers<R, const D: usize, const DOF: usize, M, E, K>(
    cfg: &Config,
    tiles: &mut [Hierarchy<R, D, DOF, M, E, DefaultSpace, DefaultMemory, K>],
    whole: impl FnOnce() -> Result<SimDefaultGeneric<R, D, DOF, M, E>, String>,
    kernels_of: impl Fn(&SimDefaultGeneric<R, D, DOF, M, E>) -> K,
) -> Result<(), String>
where
    R: Regime<f64, D, Energy = <R as Regime<f64, DOF>>::Energy> + Regime<f64, DOF> + Copy,
    M: Metric<f64, D> + Metric<f64, DOF> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<f64, <R as Regime<f64, D>>::Energy> + Copy + Send + Sync,
    K: KernelSet<D, DOF, DefaultMemory, f64>,
    <R as Regime<f64, DOF>>::Cons: symbi_hydro::state::SeedableCons<f64, DOF>,
    <R as Regime<f64, DOF>>::Prim: symbi_hydro::state::PrimFromSlots<f64, DOF>,
{
    if cfg.n_tracers == 0 {
        return Ok(());
    }
    let sim = whole()?;
    let regions = layout::refinement_regions_nd::<D>(&cfg.refinement_regions)?;
    let sub = kernels_of(&sim);
    let global = Hierarchy::with_refinement(sim, sub, &regions, layout::prolong_order_for(&cfg.reconstruction_name), |s| kernels_of(s))
        .map_err(|e| format!("tracer seeding hierarchy: {e:?}"))?;
    global.seed_fine_from_coarse().map_err(|e| format!("tracer seeding fine seed: {e:?}"))?;
    symbi::sim::refinement::seed_held_hierarchy_tracers(&global, tiles, cfg.n_tracers);
    // an ito run carries the seeded population as continuous tracers, advancing against the whole
    // domain's extent and boundaries where a tile's own faces include cuts
    if let Some(order) = tracers::configured_ito_order(cfg)? {
        let bounds: [(f64, f64); D] = std::array::from_fn(|ax| (cfg.x_lo[ax], cfg.x_lo[ax] + cfg.n_cells[ax] as f64 * cfg.dx[ax]));
        let boundaries = layout::boundaries_nd::<D>(&cfg.boundaries);
        for tile in tiles.iter_mut() {
            tile.set_continuous_domain(bounds, boundaries);
            for level in &mut tile.levels {
                tracers::convert_seeded_tracers(&mut level.state, order)?;
            }
        }
    }
    Ok(())
}

/// one held root tile's hierarchy, the tile at its own origin so the levels index the parent's
/// absolute cells from it: the patch clipped to the tile with the whole patch beside it (a patch
/// face on a cut as a contributing register face), or the receiving register of the shell beside
/// the patch; a magnetized tile carries the step-entry faces its neighbors' parent face stencils
/// gather, and a refined one the stencil itself
fn refined_tile<R, const D: usize, const DOF: usize, M, E, K, Sc>(
    cfg: &Config,
    layout: &RefinedLayout<D>,
    flat: usize,
    grid: &WholeGrid<D>,
    tile: &PlacedTile<D>,
    sim: symbi::sim::state::SimStateGeneric<R, D, DOF, M, E, DefaultSpace, DefaultMemory, Sc>,
    kernels_of: impl Fn(&symbi::sim::state::SimStateGeneric<R, D, DOF, M, E, DefaultSpace, DefaultMemory, Sc>, kernels::LevelRole) -> K,
) -> Result<Hierarchy<R, D, DOF, M, E, DefaultSpace, DefaultMemory, K, Sc>, String>
where
    Sc: symbi_sim::distributed_checkpoint::BlockScalar,
    R: Regime<Sc, D> + Copy,
    M: Metric<Sc, D> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, D>>::Energy> + Copy + Send + Sync,
    K: KernelSet<D, DOF, DefaultMemory, Sc>,
{
    use symbi::sim::refinement::launched::receiving_faces_of_tile;
    use symbi_sim::atlas::TileId;
    let regions = layout::refinement_regions_nd::<D>(&cfg.refinement_regions)?;
    // the physical clock starts at start_time on the root, and the hierarchy built from it
    // starts every fine level there, as on the single hierarchy; the root carries the user
    // timestep clamp the hierarchy applies
    let mut sim = sim;
    seed_run_state(&mut sim, cfg)?;
    // the root carries the excision; every fine level is built as the single hierarchy builds it
    let sub = kernels_of(&sim, kernels::LevelRole::Root);
    let clipped = layout::clip_regions_to_tile::<D>(&regions, grid, tile);
    let mut h = if clipped.is_empty() {
        let h = Hierarchy::single(sim, sub);
        match receiving_faces_of_tile(&layout.partition, layout.patch, TileId(flat as u32)) {
            Some((patch_local, faces)) => h
                .with_receiving_register(&patch_local, faces)
                .map_err(|e| format!("tile {flat} receiving register: {e:?}"))?,
            None => h,
        }
    } else {
        let (clip, whole): (Vec<_>, Vec<_>) = clipped.into_iter().unzip();
        let prolong = layout::prolong_order_for(&cfg.reconstruction_name);
        let ring = grid.topology(layout.partition.counts());
        Hierarchy::with_refinement_placed(sim, sub, &clip, &whole, prolong, |s| kernels_of(s, kernels::LevelRole::Fine), layout.n, std::array::from_fn(|ax| ring.is_periodic(ax)), symbi::sim::refinement::CutFaces::Donate)
            .map_err(|e| format!("tile {flat} refinement build: {e:?}"))?
    };
    // the parent prim stencils of the session, derived from the partition alone: this tile's own
    // equals its builder's, and the cells it gives to any of them are kept at every attempt's entry
    {
        let ng = h.levels[0].state.geom.ng;
        let ring = grid.topology(layout.partition.counts());
        let wraps: [bool; D] = std::array::from_fn(|ax| ring.is_periodic(ax));
        let boxes = symbi::sim::refinement::launched::prim_stencil_boxes(&layout.partition, layout.patch, ng, ng + 1, layout::prolong_order_for(&cfg.reconstruction_name), wraps);
        let held = h.prim_stencil().map(|st| -> [symbi_sim::atlas::Span; D] {
            std::array::from_fn(|ax| symbi_sim::atlas::Span { lo: st.domain.spaces[ax].lo + tile.offset[ax] as isize, hi: st.domain.spaces[ax].hi + tile.offset[ax] as isize })
        });
        if held != boxes[flat] {
            return Err(format!("tile {flat}: its parent prim stencil {held:?} differs from the session's {:?}", boxes[flat]));
        }
        if let Some(cells) = symbi_sim::atlas::ExchangePlan::cell_stencil_sources(&layout.partition, &ring, &boxes, ng, TileId(flat as u32)) {
            let cells = symbi_algebra::Domain::new(std::array::from_fn(|ax| symbi_algebra::Space { name: symbi_sim::state::axis_name(ax), lo: cells[ax].lo, hi: cells[ax].hi }));
            h.enable_prim_entry(&cells).map_err(|e| format!("tile {flat} prim entry: {e:?}"))?;
        }
    }
    // the nested levels: a tile whose finest level lies beside a finer patch face on a cut of that
    // level holds the receiving register of the cells the face's units correct, and each nested
    // level's parent prim stencils, derived from the level partitions alone, equal the builder's on
    // this tile while the parent cells this tile gives to any of them are kept at every parent step's
    // entry
    {
        use symbi::sim::decomp::unflatten;
        use symbi::sim::refinement::launched::{nested_partitions, nested_receiving_faces_of_tile, nested_tile_of, prim_stencil_boxes};
        let patches = layout::nested_patches::<D>(cfg)?;
        let parts = nested_partitions(&layout.partition, &patches)?;
        let finest = h.levels.len() - 1;
        if finest >= 1 && finest < patches.len() {
            if let Some((patch_local, faces)) = nested_receiving_faces_of_tile(&layout.partition, &parts, &patches, TileId(flat as u32), finest) {
                h = h
                    .with_receiving_register_at(finest, &patch_local, faces)
                    .map_err(|e| format!("tile {flat} level-{finest} receiving register: {e:?}"))?;
            }
        }
        let ng = h.levels[0].state.geom.ng + 1;
        let open = symbi::sim::decomp::Topology::open();
        for parent in 1..patches.len() {
            let Some((t, frame)) = nested_tile_of(&layout.partition, &parts, &patches, TileId(flat as u32), parent) else { continue };
            let part = &parts[parent - 1].partition;
            let boxes = prim_stencil_boxes(part, patches[parent], ng, ng, layout::prolong_order_for(&cfg.reconstruction_name), [false; D]);
            let ext = part.tile_extents(unflatten(t.0 as usize, part.counts()));
            let held = h.prim_stencil_at(parent + 1).map(|st| -> [symbi_sim::atlas::Span; D] {
                std::array::from_fn(|ax| {
                    let shift = ext[ax].0 as isize - frame[ax];
                    symbi_sim::atlas::Span { lo: st.domain.spaces[ax].lo + shift, hi: st.domain.spaces[ax].hi + shift }
                })
            });
            if held != boxes[t.0 as usize] {
                return Err(format!(
                    "tile {flat}: its level-{} parent prim stencil {held:?} differs from the session's {:?}",
                    parent + 1,
                    boxes[t.0 as usize]
                ));
            }
            if let Some(cells) = symbi_sim::atlas::ExchangePlan::cell_stencil_sources_shifted(part, &open, &boxes, ng, t, frame) {
                let cells = symbi_algebra::Domain::new(std::array::from_fn(|ax| symbi_algebra::Space { name: symbi_sim::state::axis_name(ax), lo: cells[ax].lo, hi: cells[ax].hi }));
                h.enable_prim_entry_at(parent, &cells).map_err(|e| format!("tile {flat} level-{parent} prim entry: {e:?}"))?;
            }
        }
    }
    // immersed bodies at their global positions: the finest level owns the full bodies, coarser
    // levels a gravity-only proxy, as on the in-process refined tiles
    if bodies::carries_bodies(cfg) {
        h = h.try_with_bodies(bodies::build_bodies_and_horizon::<D>(cfg)).map_err(|e| format!("tile {flat}: {e}"))?;
        h.attach_body_shapes(bodies::build_body_shapes_and_horizon(cfg));
    }
    h.enable_face_stencil().map_err(|e| format!("tile {flat} face stencil: {e:?}"))?;
    h.enable_nested_face_stencils(1 + regions.len()).map_err(|e| format!("tile {flat} nested face stencils: {e:?}"))?;
    // the tracer containers address the whole root lattice from the tile's first cell, the root
    // closed across its periodic seams
    let ring = grid.topology(layout.partition.counts());
    h.set_root_layout(layout.n, tile.offset, std::array::from_fn(|ax| ring.is_periodic(ax)));
    Ok(h)
}

/// evolve this worker's refined hierarchies through the fabric, the tiles built per regime:
/// newtonian, relativistic or isothermal hydro, or newtonian, relativistic or isothermal MHD with
/// each tile seeded from its slice of the global staggered faces, on a 2D or 3D grid
pub(super) fn run_refined_worker_process(
    cfg: &Config,
    prims: &[Vec<f64>],
    bufs: &[Vec<f64>],
    launch: &WorkerLaunch,
    assigned: Assignment,
    fault: LaunchFault,
    drained: std::time::Duration,
) -> Result<(), String> {
    use symbi::sim::decomp::unflatten;
    if cfg.field_precision == crate::config::FieldPrecision::Single {
        use crate::run::assembly;
        use symbi_seed::magnetic::{cell_field, face_avg_cell_b};
        use symbi_seed::rows::{OwnedRows, tile_magnetic};
        let build_clock = std::time::Instant::now();
        macro_rules! held_mhd {
            ($regime:ident, $d:literal) => {{
                let layout = refined_layout::<$d>(cfg, assigned, prims.len())?;
                let whole = layout::whole_grid::<$d>(cfg);
                let mut tiles = Vec::with_capacity(layout.mine.len());
                for &flat in &layout.mine {
                    let place = whole.place(&layout.partition, unflatten(flat, layout.partition.counts()));
                    let sim = assembly::magnetized_state!(
                        cfg, prims, bufs, $regime, $regime, $d, Cartesian, Cartesian, f32, &whole, &place
                    ).with_rollback_snapshot().map_err(|err| format!("tile {flat} rollback snapshot: {err:?}"))?;
                    kernels::single_mhd_level(sim.substrate(), cfg)?;
                    tiles.push(refined_tile(cfg, &layout, flat, &whole, &place, sim,
                        |level, _| kernels::single_mhd_level(level.substrate(), cfg).expect("solver admitted on the root"),
                    )?);
                }
                refined_session(cfg, launch, fault, drained, build_clock, &layout, tiles, None, |_| Ok(()))
            }};
        }
        return match (cfg.regime.as_str(), cfg.dims) {
            ("nmhd", 2) => held_mhd!(NewtonianMhd, 2),
            ("nmhd", 3) => held_mhd!(NewtonianMhd, 3),
            ("rmhd", 2) => held_mhd!(Rmhd, 2),
            ("rmhd", 3) => held_mhd!(Rmhd, 3),
            other => Err(format!("single-precision refinement has no {other:?} worker")),
        };
    }
    // the arms of one grid dimension
    macro_rules! refined_worker_of_dims {
        ($d:literal) => {{
    let build_clock = std::time::Instant::now();
            let layout = refined_layout::<$d>(cfg, assigned, prims.len())?;
            let n = layout.n;
            let counts = layout.partition.counts();
            // each held tile's place on the whole grid
            let whole = layout::whole_grid::<$d>(cfg);
            let place = |flat: usize| whole.place(&layout.partition, unflatten(flat, counts));
            // the refined tiles of a gas regime (newtonian or relativistic hydro): each level installs
            // the numerics the single hierarchy installs
            macro_rules! refined_gas {
                ($regime:ident, $geom:expr, $geom_ty:ty) => {{
                    type Sim = SimDefault<$regime, $d, $geom_ty, EosSelect<f64>>;
                    // the numerics, sources, driven boundaries and gradient walls the single hierarchy
                    // installs, on every level a worker holds; the root alone carries the excision
                    let settings = kernels::KernelSettings::of(cfg, <$regime as Regime<f64, $d>>::SPEC);
                    let kernels_of = |s: &Sim, role: kernels::LevelRole| kernels::gas_kernels(s.substrate(), &settings, role).expect("refined kernel set");
                    let mut tiles = Vec::with_capacity(layout.mine.len());
                    for &flat in &layout.mine {
                        let tile = place(flat);
                        let tile_lo = tile.offset;
                        let sim = Sim::build($regime, kernels::host_eos(cfg), $geom)
                            .placed(&whole, &tile)
                            .ghosts(kernels::ghost_width(cfg))
                            .cfl(cfg.cfl)
                            .timestepping(cfg.timestepping)
                            .allocate()
                            .map_err(|e| format!("tile {flat} allocate: {e:?}"))?
                            .set_initial_indexed(|idx, _x| {
                                let row = &prims[global_lin::<$d>(&tile_lo, &idx, &n)];
                                Prim::adiabatic(Density(row[0]), Tensor::new(std::array::from_fn(|k| row[1 + k])), Pressure(row[1 + $d]))
                            })
                            .build();
                        // the dye on the root; the hierarchy carries it onto the fine levels
                        let sim = assembly::with_tile_dye!(sim, cfg, tile_lo, n, flat);
                        tiles.push(refined_tile(cfg, &layout, flat, &whole, &tile, sim, kernels_of)?);
                    }
                    seed_refined_worker_tracers(cfg, &mut tiles, || {
                        Ok(Sim::build($regime, kernels::host_eos(cfg), $geom)
                            .placed(&whole, &whole.single())
                            .ghosts(kernels::ghost_width(cfg))
                            .cfl(cfg.cfl)
                            .timestepping(cfg.timestepping)
                            .allocate()
                            .map_err(|e| format!("tracer seeding allocate: {e:?}"))?
                            .set_initial_indexed(|idx, _x| {
                                let row = &prims[global_lin::<$d>(&[0; $d], &idx, &n)];
                                Prim::adiabatic(Density(row[0]), Tensor::new(std::array::from_fn(|k| row[1 + k])), Pressure(row[1 + $d]))
                            })
                            .build())
                    }, |s: &Sim| kernels_of(s, kernels::LevelRole::Fine))?;
                    // the declared stationary target, seeded on every held level for the probe the
                    // session runs once the levels are seeded; a fresh run seeded from it starts there
                    let has_energy = tiles[0].levels[0].state.fields.cons.has_energy();
                    let expression = assembly::declared_equilibrium!(cfg, $d, has_energy);
                    let mut seed = |h: &Hierarchy<$regime, $d, $d, $geom_ty, EosSelect<f64>, DefaultSpace, DefaultMemory, _>| -> Result<(), String> {
                        let Some(expression) = expression.as_ref() else { return Ok(()) };
                        h.seed_declared_target(&|x: [f64; $d]| {
                            let at = |aa: usize| x.get(aa).copied().unwrap_or(0.0);
                            symbi_hydro::state::PrimFromSlots::from_slots(&expression.eval(at(0), at(1), at(2), 0.0))
                        })
                    };
                    let declared = expression.is_some();
                    refined_session(cfg, launch, fault, drained, build_clock, &layout, tiles, declared.then_some(&mut seed as _), |h| {
                        if declared && cfg.seed_from_equilibrium {
                            h.seed_equilibrium();
                        }
                        // the declared perturbation over the seeded levels, as the single hierarchy lays it
                        let has_energy = h.levels[0].state.fields.cons.has_energy();
                        if assembly::lay_perturbation!(h, cfg, $d, $d, has_energy) {
                            h.sync_perturbed();
                        }
                        Ok(())
                    })
                }};
            }
            // the refined tiles of a magnetized regime on the 2.5D plane (newtonian or relativistic MHD),
            // each seeded from its slice of the global staggered faces
            macro_rules! refined_mhd {
                ($regime:ident, $geom:expr, $geom_ty:ty) => {{
                    type Sim = SimDefaultGeneric<$regime, $d, 3, $geom_ty, EosSelect<f64>>;
                    if bufs.len() < 3 {
                        return Err(format!("mhd needs 3 staggered b-field generators, got {}", bufs.len()));
                    }
                    // the numerics, sources, driven boundaries and gradient walls the single hierarchy
                    // installs, on every level a worker holds; the root alone carries the excision
                    let settings = kernels::KernelSettings::of(cfg, <$regime as Regime<f64, $d>>::SPEC);
                    let kernels_of = |s: &Sim, role: kernels::LevelRole| kernels::mhd_kernels(s.substrate(), &settings, role).expect("refined kernel set");
                    let mut tiles = Vec::with_capacity(layout.mine.len());
                    for &flat in &layout.mine {
                        let tile = place(flat);
                        let (tile_lo, m) = (tile.offset, tile.cells);
                        let tile_faces: Vec<Vec<f64>> = (0..$d).map(|d| tile_face_buffer::<$d, f64>(&bufs[d], n, m, tile_lo, d)).collect();
                        // the rollback snapshot restores every level's faces when a step is rejected
                        let sim = Sim::build($regime, kernels::host_eos(cfg), $geom)
                            .placed(&whole, &tile)
                            .ghosts(kernels::ghost_width(cfg))
                            .cfl(cfg.cfl)
                            .timestepping(cfg.timestepping)
                            .allocate()
                            .map_err(|e| format!("tile {flat} allocate: {e:?}"))?
                            .set_initial_indexed(|idx, _x| {
                                let row = &prims[global_lin::<$d>(&tile_lo, &idx, &n)];
                                let mag = cell_magnetic::<$d>(magnetic_components::<$d>(cfg), bufs, &tile_lo, idx, n);
                                MhdPrim::new(Prim::adiabatic(Density(row[0]), Tensor::new([row[1], row[2], row[3]]), Pressure(row[4])), Tensor::new(mag))
                            })
                            .seed_faces_indexed(&tile_faces)
                            .build()
                            .with_rollback_snapshot()
                            .map_err(|e| format!("tile {flat} rollback snapshot: {e:?}"))?;
                        tiles.push(refined_tile(cfg, &layout, flat, &whole, &tile, sim, kernels_of)?);
                    }
                    seed_refined_worker_tracers(cfg, &mut tiles, || {
                        Ok(Sim::build($regime, kernels::host_eos(cfg), $geom)
                            .placed(&whole, &whole.single())
                            .ghosts(kernels::ghost_width(cfg))
                            .cfl(cfg.cfl)
                            .timestepping(cfg.timestepping)
                            .allocate()
                            .map_err(|e| format!("tracer seeding allocate: {e:?}"))?
                            .set_initial_indexed(|idx, _x| {
                                let row = &prims[global_lin::<$d>(&[0; $d], &idx, &n)];
                                let mag = cell_magnetic::<$d>(magnetic_components::<$d>(cfg), bufs, &[0; $d], idx, n);
                                MhdPrim::new(Prim::adiabatic(Density(row[0]), Tensor::new([row[1], row[2], row[3]]), Pressure(row[4])), Tensor::new(mag))
                            })
                            .seed_faces_indexed(&bufs[0..$d])
                            .build())
                    }, |s: &Sim| kernels_of(s, kernels::LevelRole::Fine))?;
                    refined_session(cfg, launch, fault, drained, build_clock, &layout, tiles, None, |_| Ok(()))
                }};
            }
            match cfg.regime.as_str() {
                "newtonian" => refined_gas!(Newtonian, Cartesian, Cartesian),
                // the relativistic gas on the horizon-penetrating kerr-schild box
                "rhd" if cfg.spacetime == "schwarzschild_ks" => refined_gas!(
                    Rhd,
                    SchwarzschildKSCartesian { mass: cfg.schwarzschild_mass },
                    SchwarzschildKSCartesian<f64>
                ),
                "rhd" if cfg.spacetime == "kerr_ks" => refined_gas!(
                    Rhd,
                    KerrKSCartesian { mass: cfg.schwarzschild_mass, spin: cfg.kerr_spin },
                    KerrKSCartesian<f64>
                ),
                "rhd" => refined_gas!(Rhd, Cartesian, Cartesian),
                "nmhd" => refined_mhd!(NewtonianMhd, Cartesian, Cartesian),
                // the relativistic magnetized gas on the kerr-schild box, its face transfers carrying
                // the densitized flux
                "rmhd" if cfg.spacetime == "schwarzschild_ks" => refined_mhd!(
                    Rmhd,
                    SchwarzschildKSCartesian { mass: cfg.schwarzschild_mass },
                    SchwarzschildKSCartesian<f64>
                ),
                "rmhd" if cfg.spacetime == "kerr_ks" => refined_mhd!(
                    Rmhd,
                    KerrKSCartesian { mass: cfg.schwarzschild_mass, spin: cfg.kerr_spin },
                    KerrKSCartesian<f64>
                ),
                "rmhd" => refined_mhd!(Rmhd, Cartesian, Cartesian),
                "isothermal" => {
                    type Sim = SimDefault<IsoNewtonian, $d, Cartesian, Isothermal<f64>>;
                    // the numerics, sources, driven boundaries and gradient walls the single hierarchy
                    // installs, on every level a worker holds; a launched refined run carries no
                    // excision, so its root is built as every other level
                    let settings = kernels::KernelSettings::of(cfg, <IsoNewtonian as Regime<f64, $d>>::SPEC);
                    let kernels_of = |s: &Sim, _role: kernels::LevelRole| kernels::iso_kernels(s.substrate(), &settings).expect("refined kernel set");
                    let mut tiles = Vec::with_capacity(layout.mine.len());
                    for &flat in &layout.mine {
                        let tile = place(flat);
                        let tile_lo = tile.offset;
                        let sim = Sim::build(IsoNewtonian, Isothermal { cs: cfg.cs }, Cartesian)
                            .placed(&whole, &tile)
                            .ghosts(kernels::ghost_width(cfg))
                            .cfl(cfg.cfl)
                            .timestepping(cfg.timestepping)
                            .allocate()
                            .map_err(|e| format!("tile {flat} allocate: {e:?}"))?
                            .set_initial_indexed(|idx, _x| {
                                let row = &prims[global_lin::<$d>(&tile_lo, &idx, &n)];
                                PrimG::<f64, $d, IsoModel>::isothermal(Density(row[0]), Tensor::new(std::array::from_fn(|k| row[1 + k])))
                            })
                            .build();
                        // the dye on the root; the hierarchy carries it onto the fine levels
                        let sim = assembly::with_tile_dye!(sim, cfg, tile_lo, n, flat);
                        tiles.push(refined_tile(cfg, &layout, flat, &whole, &tile, sim, kernels_of)?);
                    }
                    // a locally isothermal closure: every level's cs^2 rebuilt from the whole patch,
                    // in the kernel set and the state alike, every worker of the host holding one
                    if cfg.locally_isothermal {
                        assembly::install_refined_closure!(
                            tiles, cfg, prims, $d, 1 + $d, symbi::sim::refinement::closure_patch::ClosureRule::Interior, launch.workers,
                            set = |level, cell, value| {
                                level.kernels.cs2.set(cell, value);
                                if let Some(dst) = level.state.fields.cs2.as_ref() {
                                    dst.set(cell, value);
                                }
                            }
                        );
                    }
                    seed_refined_worker_tracers(cfg, &mut tiles, || {
                        Ok(Sim::build(IsoNewtonian, Isothermal { cs: cfg.cs }, Cartesian)
                            .placed(&whole, &whole.single())
                            .ghosts(kernels::ghost_width(cfg))
                            .cfl(cfg.cfl)
                            .timestepping(cfg.timestepping)
                            .allocate()
                            .map_err(|e| format!("tracer seeding allocate: {e:?}"))?
                            .set_initial_indexed(|idx, _x| {
                                let row = &prims[global_lin::<$d>(&[0; $d], &idx, &n)];
                                PrimG::<f64, $d, IsoModel>::isothermal(Density(row[0]), Tensor::new(std::array::from_fn(|k| row[1 + k])))
                            })
                            .build())
                    }, |s: &Sim| kernels_of(s, kernels::LevelRole::Fine))?;
                    let expression = assembly::declared_equilibrium!(cfg, $d, false);
                    let mut seed = |h: &Hierarchy<IsoNewtonian, $d, $d, Cartesian, Isothermal<f64>, DefaultSpace, DefaultMemory, _>| -> Result<(), String> {
                        let Some(expression) = expression.as_ref() else { return Ok(()) };
                        h.seed_declared_target(&|x: [f64; $d]| {
                            let at = |aa: usize| x.get(aa).copied().unwrap_or(0.0);
                            symbi_hydro::state::PrimFromSlots::from_slots(&expression.eval(at(0), at(1), at(2), 0.0))
                        })
                    };
                    let declared = expression.is_some();
                    refined_session(cfg, launch, fault, drained, build_clock, &layout, tiles, declared.then_some(&mut seed as _), |h| {
                        if declared && cfg.seed_from_equilibrium {
                            h.seed_equilibrium();
                        }
                        // the declared perturbation over the seeded levels, as the single hierarchy lays it
                        if assembly::lay_perturbation!(h, cfg, $d, $d, false) {
                            h.sync_perturbed();
                        }
                        Ok(())
                    })
                }
                "imhd" => {
                    type Sim = SimDefaultGeneric<IsothermalMhd, $d, 3, Cartesian, Isothermal<f64>>;
                    if bufs.len() < 3 {
                        return Err(format!("imhd needs 3 staggered b-field generators, got {}", bufs.len()));
                    }
                    // the numerics, sources, driven boundaries and gradient walls the single hierarchy
                    // installs, on every level a worker holds; a launched refined run carries no
                    // excision, so its root is built as every other level
                    let settings = kernels::KernelSettings::of(cfg, <IsothermalMhd as Regime<f64, $d>>::SPEC);
                    let kernels_of = |s: &Sim, role: kernels::LevelRole| kernels::mhd_kernels(s.substrate(), &settings, role).expect("refined kernel set");
                    let mut tiles = Vec::with_capacity(layout.mine.len());
                    for &flat in &layout.mine {
                        let tile = place(flat);
                        let (tile_lo, m) = (tile.offset, tile.cells);
                        let tile_faces: Vec<Vec<f64>> = (0..$d).map(|d| tile_face_buffer::<$d, f64>(&bufs[d], n, m, tile_lo, d)).collect();
                        // the rollback snapshot restores every level's faces when a step is rejected
                        let sim = Sim::build(IsothermalMhd, Isothermal { cs: cfg.cs }, Cartesian)
                            .placed(&whole, &tile)
                            .ghosts(kernels::ghost_width(cfg))
                            .cfl(cfg.cfl)
                            .timestepping(cfg.timestepping)
                            .allocate()
                            .map_err(|e| format!("tile {flat} allocate: {e:?}"))?
                            .set_initial_indexed(|idx, _x| {
                                let row = &prims[global_lin::<$d>(&tile_lo, &idx, &n)];
                                let mag = cell_magnetic::<$d>(magnetic_components::<$d>(cfg), bufs, &tile_lo, idx, n);
                                MhdPrimG::<f64, 3, IsoModel>::new(PrimG::isothermal(Density(row[0]), Tensor::new([row[1], row[2], row[3]])), Tensor::new(mag))
                            })
                            .seed_faces_indexed(&tile_faces)
                            .build()
                            .with_rollback_snapshot()
                            .map_err(|e| format!("tile {flat} rollback snapshot: {e:?}"))?;
                        tiles.push(refined_tile(cfg, &layout, flat, &whole, &tile, sim, kernels_of)?);
                    }
                    // a locally isothermal closure: every level's cs^2 rebuilt from the whole patch, as
                    // the single hierarchy's seed builds it, every worker of the host holding one
                    if cfg.locally_isothermal {
                        assembly::install_refined_closure!(
                            tiles, cfg, prims, $d, 4, symbi::sim::refinement::closure_patch::ClosureRule::Extend, launch.workers,
                            set = |level, cell, value| {
                                if let Some(dst) = level.state.fields.cs2.as_ref() {
                                    dst.set(cell, value);
                                }
                            }
                        );
                    }
                    seed_refined_worker_tracers(cfg, &mut tiles, || {
                        Ok(Sim::build(IsothermalMhd, Isothermal { cs: cfg.cs }, Cartesian)
                            .placed(&whole, &whole.single())
                            .ghosts(kernels::ghost_width(cfg))
                            .cfl(cfg.cfl)
                            .timestepping(cfg.timestepping)
                            .allocate()
                            .map_err(|e| format!("tracer seeding allocate: {e:?}"))?
                            .set_initial_indexed(|idx, _x| {
                                let row = &prims[global_lin::<$d>(&[0; $d], &idx, &n)];
                                let mag = cell_magnetic::<$d>(magnetic_components::<$d>(cfg), bufs, &[0; $d], idx, n);
                                MhdPrimG::<f64, 3, IsoModel>::new(PrimG::isothermal(Density(row[0]), Tensor::new([row[1], row[2], row[3]])), Tensor::new(mag))
                            })
                            .seed_faces_indexed(&bufs[0..$d])
                            .build())
                    }, |s: &Sim| kernels_of(s, kernels::LevelRole::Fine))?;
                    refined_session(cfg, launch, fault, drained, build_clock, &layout, tiles, None, |_| Ok(()))
                }
                other => Err(format!("the {other} regime with mesh refinement is outside the distributed first release")),
            }
        }};
    }
    match cfg.dims {
        1 => refined_worker_of_dims!(1),
        2 => refined_worker_of_dims!(2),
        3 => refined_worker_of_dims!(3),
        d => Err(format!("a {d}-dimensional grid with mesh refinement is outside the distributed first release")),
    }
}
