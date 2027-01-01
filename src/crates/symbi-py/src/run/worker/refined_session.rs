// =============================================================================
// refined_session.rs
//
// connect refined workers and advance their hierarchies as one transaction.
//
// usage:
//  refined_session
// =============================================================================

use symbi_launch::Level;
use symbi::prelude::{DefaultMemory, DefaultSpace, KernelSet, Metric};
use symbi::sim::refinement::Hierarchy;
use symbi_hydro::regime::Regime;

use symbi_launch::{ExchangeSequence, connection};
use super::{DEADLINE, agree_devices, closing_snapshot, end_launch, record_line, worker_config};
use super::refined::RefinedLayout;

use crate::{
    LaunchFault, WorkerLaunch, attach_configured_censuses, checkpoint,
    launched_band_seams, tracers,
};
use crate::bodies::samples;
use crate::checkpoint::{
    checkpoint_cadence, checkpoint_tag, checkpoint_name, checkpoint_time_width, checkpoint_writers, metadata,
};
use crate::config::Config;
use crate::report::DecomposedReporter;
use crate::run::{announce_retry_guard, retry_exclusion_of, retry_guard_of, step_cap_reached};
use crate::run::layout::{
    chart_topology, decomposed_grid, prolong_order_for, refinement_regions_nd, whole_grid,
};

/// the refined session over the held tiles: the fine level partitioned under the root's cuts;
/// the plans of the root state, the root seed, the fine level and the flux contributions, and
/// for a magnetized run the EMF contributions, the interface faces, the corrected faces and the
/// two temporal levels of the parent face stencil; the refined transaction with the checkpoints
/// of both levels at the linear cadence, a final checkpoint, and a restart onto any partition
#[allow(clippy::too_many_arguments)]
pub(super) fn refined_session<R, const D: usize, const DOF: usize, M, E, K, Sc>(
    cfg: &Config,
    launch: &WorkerLaunch,
    fault: LaunchFault,
    drained: std::time::Duration,
    build_clock: std::time::Instant,
    layout: &RefinedLayout<D>,
    mut tiles: Vec<Hierarchy<R, D, DOF, M, E, DefaultSpace, DefaultMemory, K, Sc>>,
    seed_target: Option<&mut dyn FnMut(&Hierarchy<R, D, DOF, M, E, DefaultSpace, DefaultMemory, K, Sc>) -> Result<(), String>>,
    on_seeded: impl FnMut(&mut Hierarchy<R, D, DOF, M, E, DefaultSpace, DefaultMemory, K, Sc>) -> Result<(), String>,
) -> Result<(), String>
where
    Sc: symbi_sim::distributed_checkpoint::BlockScalar,
    R: Regime<Sc, D, Energy = <R as Regime<Sc, DOF>>::Energy> + Regime<Sc, DOF> + Copy,
    M: Metric<Sc, D> + Metric<Sc, DOF> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, D>>::Energy> + Copy + Send + Sync,
    K: KernelSet<D, DOF, DefaultMemory, Sc>,
    <R as Regime<Sc, DOF>>::Cons: symbi_hydro::state::SeedableCons<Sc, DOF>,
    <R as Regime<Sc, DOF>>::Prim: symbi_hydro::state::PrimFromSlots<Sc, DOF>,
{
    use symbi::sim::decomp::{LocalCopy, plan_cons_schema, stage_schema, unflatten};
    use symbi::sim::refinement::launched::{
        Held, NestedHeld, NestedPlans, RefinedConfig, RefinedGrids, RefinedPlans, evolve_refined_worker, face_stencil_boxes_of_tile,
        load_refined_tiles, refined_checkpoint,
    };
    use symbi_fabric::{Fnv, WorkerId};
    use symbi_sim::atlas::{ExchangePlan, Span, TileId};
    use symbi_sim::checkpoint::PhysicsIdentity;
    use symbi_sim::distributed_checkpoint::CheckpointRequest;
    use symbi_sim::phase_table::PhaseTable;
    use symbi_sim::plan_exchange::{PlanExchange, PlanRole};
    use symbi_sim::substrate_seam::RegimeKind;
    use symbi_sim::worker::WorkerError;

    // the hierarchies compute on device memory under the gpu build; a tracer population, a horizon
    // body and a magnetic-slip body have no device path there, so each is refused before any
    // session is built, alike on every worker
    if <DefaultMemory as symbi::symbi_xpu::MemoryStorage>::IS_DEVICE_ACCESSIBLE {
        let refusal = (cfg.n_tracers > 0).then_some("a tracer population on device memory").or_else(|| {
            tiles.iter().flat_map(|h| h.levels.iter()).find_map(|l| symbi_sim::worker::device_scope_refusal(&l.state))
        });
        if let Some(what) = refusal {
            return Err(format!("{what} with mesh refinement is outside the distributed first release"));
        }
    }
    let RefinedLayout { n, partition, placement, me, mine, patch } = layout;
    let (n, patch, me) = (*n, *patch, *me);
    if fault.injection.time_exchange_at.is_some() {
        return Err("SIMBI_FABRIC_INJECT: a hold acts on the halo exchange of a flat launch".into());
    }
    if let Some((step, level, substep, stage)) = fault.level_rejection {
        for h in tiles.iter_mut().filter(|h| h.levels.len() > level) {
            h.reject_level_once_at(step, level, substep, stage);
        }
    }
    let counts = partition.counts();
    let n_root = partition.n_tiles();
    let total: usize = n.iter().product();

    // the fine level's tiles under the root's cuts, each owned by the worker owning its root tile
    let whole = whole_grid::<D>(cfg);
    let wrap = chart_topology(cfg, &whole, counts);
    let periodic = std::array::from_fn(|axis| whole.periodic(axis));
    let first = Level::first(partition, placement, &wrap, periodic, patch)?;
    let n_fine = first.grid.partition.n_tiles();
    let root_ids: Vec<_> = mine.iter().map(|&flat| TileId(flat as u32)).collect();
    let fine_ids = first.ids(mine);
    for (k, h) in tiles.iter().enumerate() {
        if (h.levels.len() > 1) != fine_ids[k].is_some() {
            return Err(format!("tile {}: the hierarchy and the fine partition disagree on its fine level", mine[k]));
        }
    }

    // the plans of the session in their fabric id order
    let root_store = &*tiles[0].levels[0].state;
    let ng = root_store.geom.ng;
    let magnetized = root_store.fields.mhd.is_some();
    let schema = stage_schema(root_store, &tiles[0].levels[0].kernels)?;
    let cons_schema = plan_cons_schema(root_store);
    let open = symbi::sim::decomp::Topology::open();
    let root_plan = ExchangePlan::compile(partition, &wrap, &schema, ng).map_err(|e| e.to_string())?;
    let seed_plan = ExchangePlan::compile(partition, &wrap, &cons_schema, ng).map_err(|e| e.to_string())?;
    let fine_plan = first.exchange(&schema, ng + 1)?;
    // the register slots: the conserved gas fields, on a magnetized plane the out-of-plane cell
    // field, and the unit's coefficient
    let n_comp = cons_schema.len() + if magnetized { DOF - D } else { 0 } + 1;
    let flux_plan = ExchangePlan::flux_contributions(partition, &open, patch, ng, n_comp).map_err(|e| e.to_string())?.held_in(Sc::ELEMENT);
    let mut digests = vec![root_plan.digest, seed_plan.digest, fine_plan.digest, flux_plan.digest];
    let magnetized_plans = if magnetized {
        let emf = ExchangePlan::emf_contributions(partition, &open, patch, ng).map_err(|e| e.to_string())?.held_in(Sc::ELEMENT);
        let faces = ExchangePlan::interface_faces(partition, &open, patch, ng).map_err(|e| e.to_string())?.held_in(Sc::ELEMENT);
        let corrected = ExchangePlan::corrected_faces(partition, &open, patch, ng).map_err(|e| e.to_string())?.held_in(Sc::ELEMENT);
        // every refined tile's stencil boxes in whole-grid face indices, derived from the
        // partition and the patch
        let mut boxes: Vec<Option<Vec<[Span; D]>>> = Vec::with_capacity(n_root);
        for f in 0..n_root {
            let ext = partition.tile_extents(unflatten(f, counts));
            let tile = match face_stencil_boxes_of_tile(partition, patch, TileId(f as u32)) {
                None => None,
                Some(components) => Some(
                    components
                        .iter()
                        .map(|d| {
                            let d = d.as_ref().ok_or_else(|| format!("tile {f}: a face component without a stencil box"))?;
                            Ok(std::array::from_fn(|a| Span { lo: d.spaces[a].lo + ext[a].0 as isize, hi: d.spaces[a].hi + ext[a].0 as isize }))
                        })
                        .collect::<Result<Vec<_>, String>>()?,
                ),
            };
            boxes.push(tile);
        }
        // the parent face stencil of a patch spanning a periodic axis reads past the domain face,
        // at the periodic image of the faces, on an uncut axis the tile's own
        let periodic = symbi::sim::decomp::Topology::wrapping(periodic);
        let stencil = ExchangePlan::face_stencil(partition, &periodic, &boxes, ng).map_err(|e| e.to_string())?.held_in(Sc::ELEMENT);
        digests.extend([emf.digest, faces.digest, corrected.digest, stencil.digest]);
        Some((emf, faces, corrected, stencil))
    } else {
        None
    };
    // a gas patch face on a cut whose prolongation reaches past the root halo reads a parent prim
    // stencil gathered from the cells' owners, one component per conserved gas field
    let prim_stencil_plan = if magnetized {
        None
    } else {
        let boxes = symbi::sim::refinement::launched::prim_stencil_boxes(partition, patch, ng, ng + 1, prolong_order_for(&cfg.reconstruction_name), std::array::from_fn(|ax| wrap.is_periodic(ax)));
        if boxes.iter().any(Option::is_some) {
            let schema = (0..cons_schema.len()).fold(symbi_sim::atlas::FieldSchema::new(), |schema, k| schema.cell(&format!("prim_stencil_{k}")));
            let plan = ExchangePlan::cell_stencil(partition, &wrap, &boxes, &schema, ng).map_err(|e| e.to_string())?.held_in(Sc::ELEMENT);
            digests.push(plan.digest);
            Some(plan)
        } else {
            None
        }
    };

    // levels[0] is the first refined level. each adjacent pair shares a
    // parent-child interface, in the same order on every worker.
    let regions = refinement_regions_nd::<D>(&cfg.refinement_regions)?;
    let mut levels = vec![first];
    for (ii, region) in regions.iter().enumerate().skip(1) {
        let parent = &levels[ii - 1];
        let scale = (1u64 << ii) as f64;
        let mut patch = [(0, 0); D];
        for aa in 0..D {
            let cell = |x: f64| ((x - cfg.x_lo[aa]) / (cfg.dx[aa] / scale)).round() as isize - parent.origin[aa];
            let (lo, hi) = (cell(region.x_lo[aa]), cell(region.x_hi[aa]));
            if lo < 0 || hi <= lo {
                return Err(format!("refinement region {ii} lies outside its parent level on axis {aa}"));
            }
            patch[aa] = (lo as usize, hi as usize);
        }
        levels.push(parent.child(patch)?);
    }
    let depth = levels.len() + 1;
    let nested = &levels[1..];
    let nested_state_plans = nested.iter().map(|child| child.exchange(&schema, ng + 1)).collect::<Result<Vec<_>, _>>()?;

    // coefficient and band fields use each level's state layout and halo depth.
    let level_plans = |fields: &symbi_sim::atlas::FieldSchema| -> Result<_, String> {
        let mut plans = Vec::with_capacity(depth);
        plans.push(ExchangePlan::compile(partition, &wrap, fields, ng).map_err(|e| e.to_string())?);
        for level in &levels {
            plans.push(level.exchange(fields, ng + 1)?);
        }
        Ok(plans)
    };
    let continuous_traced = cfg.n_tracers > 0 && tracers::configured_ito_order(cfg)?.is_some();
    let coefficient_plans: Vec<ExchangePlan<D>> = if continuous_traced {
        let coefficient_schema = (0..3 * D).fold(symbi_sim::atlas::FieldSchema::new(), |schema, ii| schema.cell(&format!("ito_coefficient_{ii}")));
        level_plans(&coefficient_schema)?
    } else {
        Vec::new()
    };
    // the balanced bands a cut runs inside: at each such seam's band point the restricted density
    // and the band equilibria cross the cuts on the plans of the band's coarse and fine levels,
    // each on its level's partition with the level's own ghost width
    let band_seams = launched_band_seams::<D>(cfg, partition)?;
    let band_plans: Vec<ExchangePlan<D>> = if band_seams.is_empty() {
        Vec::new()
    } else {
        level_plans(&symbi_sim::decomp::plan_band_schema().held_in(Sc::ELEMENT))?
    };
    digests.extend(band_plans.iter().map(|p| p.digest));
    let nested_seed_plans = levels.iter().take(nested.len())
        .map(|parent| parent.exchange(&cons_schema, ng + 1))
        .collect::<Result<Vec<_>, _>>()?;
    // a magnetized nested level reads its parent's faces past a tile's face lattice from a stencil
    // gathered on the parent's partition: the boxes of the level's patch on every parent tile, in
    // whole-parent-level face indices, the parent partition's outer edges its coarse-fine boundary
    // except along an axis the parent wraps, where the stencil reads the periodic image
    let nested_stencil_plans: Vec<Option<ExchangePlan<D>>> = levels.iter().zip(nested).enumerate()
        .map(|(ii, (parent, child))| {
            if !magnetized {
                return Ok(None);
            }
            let (parent_part, frames) = (&parent.grid.partition, &parent.frames);
            let rel = child.grid.patch;
            let parent_counts = parent_part.counts();
            let mut boxes: Vec<Option<Vec<[Span; D]>>> = Vec::with_capacity(parent_part.n_tiles());
            for t in 0..parent_part.n_tiles() {
                let ext = parent_part.tile_extents(unflatten(t, parent_counts));
                let tile = match symbi::sim::refinement::launched::face_stencil_boxes_of_level_tile(parent_part, rel, TileId(t as u32), false, child.spans) {
                    None => None,
                    Some(components) => Some(
                        components
                            .iter()
                            .map(|d| {
                                let d = d.as_ref().ok_or_else(|| format!("level {}: a face component without a stencil box", ii + 2))?;
                                Ok(std::array::from_fn(|a| Span { lo: d.spaces[a].lo + ext[a].0 as isize, hi: d.spaces[a].hi + ext[a].0 as isize }))
                            })
                            .collect::<Result<Vec<_>, String>>()?,
                    ),
                };
                boxes.push(tile);
            }
            let topology = symbi::sim::decomp::Topology::wrapping(parent.spans);
            ExchangePlan::face_stencil_shifted(parent_part, &topology, &boxes, ng + 1, &|t: TileId| frames[t.0 as usize])
                .map(|plan| Some(plan.held_in(Sc::ELEMENT)))
                .map_err(|e| e.to_string())
        })
        .collect::<Result<_, String>>()?;
    // a gas nested level's patch faces on cuts of its parent: their flux-register units cross on the
    // parent's partition, and where the face's prolongation reaches past the parent's halo the level
    // reads a parent prim stencil gathered there
    let mut nested_flux_plans: Vec<Option<ExchangePlan<D>>> = Vec::with_capacity(nested.len());
    let mut nested_prim_plans: Vec<Option<ExchangePlan<D>>> = Vec::with_capacity(nested.len());
    for (parent, child) in levels.iter().zip(nested) {
        let (parent_part, frames) = (&parent.grid.partition, &parent.frames);
        let rel = child.grid.patch;
        if magnetized {
            nested_flux_plans.push(None);
            nested_prim_plans.push(None);
            continue;
        }
        // the gas register slots and the unit's coefficient
        let flux = ExchangePlan::flux_contributions_shifted(parent_part, &open, rel, ng + 1, cons_schema.len() + 1, &|t: TileId| frames[t.0 as usize])
            .map_err(|e| e.to_string())?.held_in(Sc::ELEMENT);
        nested_flux_plans.push((flux.transfers().count() > 0).then_some(flux));
        let boxes = symbi::sim::refinement::launched::prim_stencil_boxes(parent_part, rel, ng + 1, ng + 1, prolong_order_for(&cfg.reconstruction_name), [false; D]);
        nested_prim_plans.push(if boxes.iter().any(Option::is_some) {
            let schema = (0..cons_schema.len()).fold(symbi_sim::atlas::FieldSchema::new(), |schema, k| schema.cell(&format!("prim_stencil_{k}")));
            Some(
                ExchangePlan::cell_stencil_shifted(parent_part, &open, &boxes, &schema, ng + 1, &|t: TileId| frames[t.0 as usize])
                    .map_err(|e| e.to_string())?.held_in(Sc::ELEMENT),
            )
        } else {
            None
        });
    }
    for ((((state, seed), stencil), flux), prim) in
        nested_state_plans.iter().zip(&nested_seed_plans).zip(&nested_stencil_plans).zip(&nested_flux_plans).zip(&nested_prim_plans)
    {
        digests.extend([state.digest, seed.digest]);
        for plan in [stencil, flux, prim].into_iter().flatten() {
            digests.push(plan.digest);
        }
    }
    // each held root tile's tile on every nested level, when the level reaches it
    let nested_ids: Vec<_> = nested.iter().map(|child| child.ids(mine)).collect();
    for (k, h) in tiles.iter().enumerate() {
        for (i, ids) in nested_ids.iter().enumerate() {
            if (h.levels.len() > i + 2) != ids[k].is_some() {
                return Err(format!("tile {}: the hierarchy and the partition of level {} disagree on its tile", mine[k], i + 2));
            }
        }
    }
    let stages = cfg.timestepping.stages().len() as u8;
    let table = PhaseTable::nested_banded(stages, 2, depth as u8, &band_seams).map_err(|e| format!("{depth} refinement levels: {e}"))?;
    // a magnetic-slip run's table carries the palindrome's points; its solve moves the finest
    // level's shared faces and one cell field through their own plans, in that level's frames
    let slipping = cfg.bodies.iter().any(|b| b.magnetic_slip.is_some());
    let table = if slipping { table.with_slip().map_err(|e| format!("{depth} refinement levels with a slip body: {e}"))? } else { table };
    let finest = &levels[depth - 2];
    let slip_compiled = if slipping {
        let part = &finest.grid.partition;
        let frames = &finest.frames;
        let topology = if depth == 2 { &finest.topology } else { &open };
        let shared = symbi_sim::atlas::ExchangePlan::shared_faces_shifted(part, topology, ng + 1, &|t: TileId| frames[t.0 as usize]).map_err(|e| e.to_string())?.held_in(Sc::ELEMENT);
        let schema = symbi_sim::atlas::FieldSchema::new().cell("slip").held_in(Sc::ELEMENT);
        let cells = ExchangePlan::compile_shifted(part, topology, &schema, ng + 1, &|t: TileId| frames[t.0 as usize]).map_err(|e| e.to_string())?;
        digests.extend([shared.digest, cells.digest]);
        Some((shared, cells))
    } else {
        None
    };
    let mut sequence = ExchangeSequence::new(me, table);
    let root = sequence.place(&root_plan, placement, PlanRole::RootState);
    let seed = sequence.place(&seed_plan, placement, PlanRole::RootSeed);
    let fine = sequence.place(&fine_plan, &levels[0].placement, PlanRole::Fine);
    let transported = flux_plan.transfers().count() > 0;
    let flux = transported.then(|| sequence.place(&flux_plan, placement, PlanRole::FluxContribution));
    let (emf, faces, corrected, stencil) = match magnetized_plans.as_ref() {
        Some((emf, faces, corrected, stencil)) => {
            let emf = transported.then(|| sequence.place(emf, placement, PlanRole::EmfContribution));
            let faces = transported.then(|| sequence.place(faces, placement, PlanRole::InterfaceFace));
            let corrected = (corrected.transfers().count() > 0).then(|| sequence.place(corrected, placement, PlanRole::CorrectedFace));
            let old = sequence.place(stencil, placement, PlanRole::FaceStencil);
            let new = sequence.place(stencil, placement, PlanRole::FaceStencil);
            (emf, faces, corrected, Some((old, new)))
        }
        None => (None, None, None, None),
    };
    let prim_stencil = prim_stencil_plan.as_ref().map(|plan| {
        let old = sequence.place(plan, placement, PlanRole::PrimStencil);
        let new = sequence.place(plan, placement, PlanRole::PrimStencil);
        (old, new)
    });
    // the nested levels' plans take the ids after every plan of the first refined level, the
    // order every worker lists the plans in
    let mut nested_plans = Vec::with_capacity(nested_state_plans.len());
    for i in 0..nested_state_plans.len() {
        let level = (i + 2) as u8;
        let parent_placement = &levels[i].placement;
        let state = sequence.place(&nested_state_plans[i], &nested[i].placement, PlanRole::Nested { level });
        let seed = sequence.place(&nested_seed_plans[i], parent_placement, PlanRole::NestedSeed { level });
        let stencil = nested_stencil_plans[i].as_ref().map(|plan| {
            let old = sequence.place(plan, parent_placement, PlanRole::NestedFaceStencil { level });
            let new = sequence.place(plan, parent_placement, PlanRole::NestedFaceStencil { level });
            (old, new)
        });
        let flux = nested_flux_plans[i].as_ref().map(|plan| sequence.place(plan, parent_placement, PlanRole::NestedFluxContribution { level }));
        let prim_stencil = nested_prim_plans[i].as_ref().map(|plan| {
            let old = sequence.place(plan, parent_placement, PlanRole::NestedPrimStencil { level });
            let new = sequence.place(plan, parent_placement, PlanRole::NestedPrimStencil { level });
            (old, new)
        });
        nested_plans.push(NestedPlans { state, seed, stencil, flux, prim_stencil });
    }
    let placement_at = |level: usize| if level == 0 { placement } else { &levels[level - 1].placement };
    // the coefficient plans take the ids after every level's plans
    let coefficients: Vec<_> = coefficient_plans
        .iter()
        .enumerate()
        .map(|(level, plan)| sequence.place(plan, placement_at(level), PlanRole::LevelCoefficients { level: level as u8 }))
        .collect();
    // the band plans take the ids after the coefficient plans
    let bands: Vec<_> = band_plans
        .iter()
        .enumerate()
        .map(|(level, plan)| sequence.place(plan, placement_at(level), PlanRole::BandSeam { level: level as u8 }))
        .collect();
    // the slip plans take the ids after the band plans, on the finest level's placement
    let slip_placement = &finest.placement;
    let slip_shared = slip_compiled.as_ref().map(|(shared, _)| sequence.place(shared, slip_placement, PlanRole::SlipSharedFaces));
    let slip_cells = slip_compiled.as_ref().map(|(_, cells)| sequence.place(cells, slip_placement, PlanRole::SlipCells));
    let plan_digest = {
        let mut h = Fnv::new();
        for d in digests {
            h.u32((d.0 >> 32) as u32);
            h.u32(d.0 as u32);
        }
        h.finish()
    };
    let budget = launch.checkpoint_budget();
    let mut all: Vec<&PlanExchange<'_, D>> = vec![&root, &seed, &fine];
    all.extend(flux.as_ref());
    all.extend(emf.as_ref());
    all.extend(faces.as_ref());
    all.extend(corrected.as_ref());
    if let Some((old, new)) = stencil.as_ref() {
        all.extend([old, new]);
    }
    if let Some((old, new)) = prim_stencil.as_ref() {
        all.extend([old, new]);
    }
    for level in &nested_plans {
        all.extend([&level.state, &level.seed]);
        if let Some((old, new)) = level.stencil.as_ref() {
            all.extend([old, new]);
        }
        all.extend(level.flux.as_ref());
        if let Some((old, new)) = level.prim_stencil.as_ref() {
            all.extend([old, new]);
        }
    }
    all.extend(coefficients.iter());
    all.extend(bands.iter());
    all.extend(slip_shared.iter());
    all.extend(slip_cells.iter());
    let built = build_clock.elapsed();
    let (mut fabric, connected) = connection::open(launch, &all, plan_digest, Sc::ELEMENT)?;
    record_line(&format!(
        "SIMBI launch startup: worker={}/{} drain={:.3}s build={:.3}s connect={:.3}s refined=1",
        launch.worker, launch.workers, drained.as_secs_f64(), built.as_secs_f64(), connected.as_secs_f64(),
    ));
    agree_devices(&mut fabric, launch, &fault)?;
    // by plan role, the transfers this worker's compiled plans schedule to other workers, summed
    // over every point of the phase table, the initialization points included: a property of the
    // plans, read before any exchange runs
    {
        let mut remote: std::collections::BTreeMap<String, u64> = std::collections::BTreeMap::new();
        for plan in &all {
            let sends: u64 = plan
                .phase_counts()
                .iter()
                .flat_map(|by_peer| by_peer.iter().enumerate())
                .filter(|(peer, _)| *peer != me.0 as usize)
                .map(|(_, by_axis)| by_axis.iter().map(|&c| u64::from(c)).sum::<u64>())
                .sum();
            *remote.entry(format!("{:?}", plan.role()).replace(' ', "")).or_default() += sends;
        }
        let roles: Vec<String> = remote.iter().map(|(role, n)| format!("{role}:{n}")).collect();
        record_line(&format!("SIMBI launch refined plans: worker={}/{} remote_sends={}", launch.worker, launch.workers, roles.join(",")));
    }
    let plans = RefinedPlans { root, seed, fine, flux, emf, faces, corrected, stencil, prim_stencil, nested: nested_plans, coefficients, bands, band_seams, slip_shared, slip_cells };
    let root_devices = vec![0i32; n_root];
    let fine_devices = vec![0i32; n_fine];
    let nested_held: Vec<NestedHeld> = nested_ids
        .into_iter()
        .zip(nested)
        .map(|(ids, child)| {
            let n = child.grid.partition.n_tiles();
            NestedHeld { ids, n, devices: vec![0i32; n] }
        })
        .collect();
    let held = Held {
        root_ids: &root_ids,
        fine_ids: &fine_ids,
        n_root,
        n_fine,
        root_devices: &root_devices,
        fine_devices: &fine_devices,
        nested: &nested_held,
    };
    let root_grid = decomposed_grid::<D>(cfg, ng);
    let mut grids = RefinedGrids::of(n, root_grid.x_lo, root_grid.dx, ng, patch);
    for child in nested {
        grids = grids.with_nested(child.grid.partition.n_cells(), child.origin);
    }
    symbi::sim::refinement::launched::record_level_spans(&mut tiles, &held, &plans, &grids);
    // every tile's root carries the registrations and records the whole hierarchy's samples
    for tile in tiles.iter_mut() {
        attach_configured_censuses(&mut tile.levels[0].state, cfg)?;
    }
    let restart = cfg.restart_path.is_some();
    if let Some(path) = cfg.restart_path.as_deref() {
        symbi_sim::checkpoint::require_restartable(path)?;
        // the censuses are checked before the tiles load; the tiles' levels are checked inside
        // the load before any is written
        let levels = 2 + plans.nested.len();
        for tile in tiles.iter_mut() {
            symbi_sim::checkpoint::check_census_state(path, &mut tile.levels[0].state.store.censuses, levels, 0.0)
                .map_err(|e| format!("census restart from '{path}': {e}"))?;
        }
        // the restored blocks are written on the host, after every kernel the build launched
        symbi::sim::refinement::launched::drain_held::<DefaultMemory>(&held);
        load_refined_tiles(&mut tiles, &held, &plans, &grids, path).map_err(|e| e.to_string())?;
        // the censuses continue the file's sampling schedule and accumulations on every tile
        for (k, tile) in tiles.iter_mut().enumerate() {
            let restart_time = tile.levels[0].state.time;
            let warnings = symbi_sim::checkpoint::restore_census_state(path, &mut tile.levels[0].state.store.censuses, levels, restart_time)
                .map_err(|e| format!("census restart from '{path}': {e}"))?;
            if k == 0 && launch.worker == 0 {
                for warning in warnings {
                    eprintln!("warning: {warning}");
                }
            }
        }
    }
    let identity = PhysicsIdentity::of(&tiles[0].levels[0].state);
    let refined_cfg = RefinedConfig {
        base: worker_config(cfg, RegimeKind::of::<Sc, D, R>(), fault.injection),
        invalid_level_cfl_at: None,
        fine_trouble_at: None,
        contribution_fault: None,
        nested_contribution_fault: fault.nested_contribution,
        restart,
        perturb_fine_face_after: None,
        clock_fault: None,
    };
    let slabs: Vec<Vec<usize>> = (0..D).map(|ax| (0..counts[ax]).map(|i| partition.tile_range(ax, i).1).collect()).collect();
    let mut reporter = (me == WorkerId(0)).then(|| DecomposedReporter::new(cfg, total as u64, &counts, &slabs));
    // the root iteration this segment starts from: the checkpoint's on a restart. the worker counts
    // its accepted root steps from zero, and each advances the root iteration by one
    let start_iteration = tiles[0].levels[0].state.iteration;
    // the checkpoint schedule the single grid walks
    let mut cadence = checkpoint_cadence(cfg);
    let cp_width = checkpoint_time_width(cfg);
    // the last accepted step whose state an audit certified: the final checkpoint after a cadence
    // write of the same step reuses that certification, its audit epoch being spent
    let certified = std::cell::Cell::new(None::<u64>);
    // a crash file's restartable mark, set before the crash write; ordinary checkpoints carry none
    let crash_mark = std::cell::Cell::new(None);
    let write = |tiles: &[Hierarchy<R, D, DOF, M, E, DefaultSpace, DefaultMemory, K, Sc>], fabric: &mut symbi_fabric::Fabric<_>, path: &str, cp_index: u64, accepted: u64| -> Result<(), WorkerError> {
        let audit = certified.get() != Some(accepted);
        certified.set(Some(accepted));
        let extras = metadata::failure_checkpoint_metadata(cfg, cp_index, crash_mark.get());
        let req = CheckpointRequest {
            path,
            extras: &extras,
            budget,
            deadline: DEADLINE,
            drop_block: None,
            duplicate_first_block: false,
            vote_no: false,
            hold_close: std::time::Duration::ZERO,
                writers: checkpoint_writers().map_err(WorkerError::Checkpoint)?,
        };
        refined_checkpoint(tiles, &held, &plans, &grids, &identity, &req, fabric, accepted, audit)
    };
    let write_initial = checkpoint::publishes_opening_checkpoint(cfg);
    // the body diagnostics, written by the coordinator from its first tile's finest bodies, which
    // carry the cross-tile-summed reaction as every tile's do; one `<dir>diagnostics.dat` per run.
    // a table from a later history ends the session ahead of any checkpoint, every peer told why
    let mut body_table = match samples::coordinator_body_table(cfg, me) {
        Ok(table) => table,
        Err(refusal) => return end_launch(cfg, &mut fabric, reporter, start_iteration, Err(refusal)),
    };
    if let Err(reason) = samples::record_start_sample(body_table.as_ref(), cfg, tiles[0].levels.last().and_then(|l| l.state.immersed.as_ref()).map(|im| &im.bodies)) {
        return end_launch(cfg, &mut fabric, reporter, start_iteration, Err(reason));
    }
    let guard = retry_guard_of(cfg);
    let exclusion = retry_exclusion_of(cfg);
    for tile in tiles.iter_mut() {
        for level in tile.levels.iter_mut() {
            level.state.retry_guard = guard;
            level.state.retry_exclusion = exclusion;
        }
    }
    if me == WorkerId(0) {
        announce_retry_guard(cfg, &tiles[0].levels[0].state);
    }
    let outcome = evolve_refined_worker(&mut tiles, &held, &plans, &LocalCopy, &mut fabric, &refined_cfg, seed_target, on_seeded, |accepted, time, tiles, fabric| {
        if accepted == 0 {
            if write_initial {
                let tag = checkpoint_tag(cfg, cadence.idx_width, cp_width, cfg.start_time, cfg.checkpoint_index);
                let path = checkpoint_name(cfg, &tag);
                write(tiles, fabric, &path, cfg.checkpoint_index, 0)?;
                if let Some(r) = reporter.as_mut() {
                    r.checkpoint_written(cfg, &path, cfg.start_time, 0.0);
                }
            }
            return Ok(std::ops::ControlFlow::Continue(()));
        }
        if fault.exit_after == Some(accepted) {
            std::process::exit(86);
        }
        if let Some(r) = reporter.as_mut() {
            r.progress(accepted, time);
        }
        // the step that reaches the `max_steps` root iteration publishes through the final
        // snapshot alone, as on the single grid
        if step_cap_reached(cfg, tiles[0].levels[0].state.iteration) {
            return Ok(std::ops::ControlFlow::Continue(()));
        }
        if cadence.due(time) {
            let tag = checkpoint_tag(cfg, cadence.idx_width, cp_width, time, cadence.index);
            let path = checkpoint_name(cfg, &tag);
            write(tiles, fabric, &path, cadence.index, accepted)?;
            if let Some(r) = reporter.as_mut() {
                r.checkpoint_written(cfg, &path, time, 0.0);
            }
            cadence.advance(time);
        }
        samples::record_step_sample(body_table.as_mut(), time, tiles[0].levels.last().and_then(|l| l.state.immersed.as_ref()).map(|im| &im.bodies))
            .map_err(WorkerError::Checkpoint)?;
        Ok(std::ops::ControlFlow::Continue(()))
    });
    let result: Result<(u64, f64, Option<String>), String> = outcome.map_err(|e| e.to_string()).and_then(|report| {
        // a march every worker agreed to halt publishes its step entry, the last accepted state,
        // as crashed in place of the final snapshot
        let final_path = closing_snapshot(cfg, &report, &crash_mark);
        write(&tiles, &mut fabric, &final_path, cadence.index, report.steps).map_err(|e| e.to_string())?;
        if let Some(r) = reporter.as_mut() {
            r.checkpoint_written(cfg, &final_path, report.time, 0.0);
        }
        fabric.finish(DEADLINE).map_err(|e| e.to_string())?;
        record_line(&format!(
            "SIMBI launch: worker={}/{} steps={} rejections={} refined=1",
            launch.worker, launch.workers, report.steps, report.rejections
        ));
        Ok((report.steps, report.time, report.halt))
    });
    end_launch(cfg, &mut fabric, reporter, start_iteration, result)
}

#[cfg(test)]
mod tests {
    use super::Level;
    use symbi_sim::decomp::{Partition, Topology};
    use symbi_sim::atlas::{Placement, TileId};
    use symbi::sim::refinement::launched::{nested_partitions, nested_tile_of};
    use symbi_fabric::WorkerId;

    #[test]
    fn ragged_nested_tiles_keep_their_root_owner_and_cell_frame() {
        let root = Partition::explicit([32, 24], [vec![7, 19], vec![9]]).unwrap();
        let owners = Placement::new(3, [2, 0, 1, 2, 0, 1].map(WorkerId).to_vec()).unwrap();
        let patches = [[(3, 29), (2, 20)], [(11, 46), (5, 31)], [(3, 18), (4, 14)]];
        let parts = nested_partitions(&root, &patches).unwrap();
        let first = Level::first(&root, &owners, &Topology::open(), [false; 2], patches[0]).unwrap();
        let second = first.child(patches[1]).unwrap();
        let third = second.child(patches[2]).unwrap();
        assert_eq!(second.origin, [34, 18]);
        assert_eq!(third.placement.owner, [WorkerId(1)]);
        let held = [5, 0, 3, 1, 4, 2];
        for (ii, level) in [first, second, third].iter().enumerate() {
            for (flat, tile) in held.into_iter().zip(level.ids(&held)) {
                let reference = nested_tile_of(&root, &parts, &patches, TileId(flat as u32), ii + 1);
                assert_eq!(tile.map(|id| (id, level.frames[id.0 as usize])), reference);
                if let Some(id) = tile {
                    assert_eq!(level.placement.owner[id.0 as usize], owners.owner[flat]);
                }
            }
        }
    }
}
