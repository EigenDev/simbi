// =============================================================================
// refined_session.rs
//
// connect refined workers and advance their hierarchies as one transaction.
//
// usage:
//  refined_session
// =============================================================================

use symbi::prelude::{DefaultMemory, DefaultSpace, KernelSet, Metric};
use symbi::sim::refinement::Hierarchy;
use symbi_hydro::regime::Regime;

use super::{closing_snapshot, end_launch, record_line, session_device_binding};
use super::refined::RefinedLayout;

use crate::{
    LaunchFault, WorkerLaunch, attach_configured_censuses, build_source_id, checkpoint,
    launched_band_seams, tracers,
};
use crate::bodies::samples;
use crate::checkpoint::{
    CheckpointCadence, checkpoint_name, checkpoint_time_width, checkpoint_writers, metadata,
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
pub(super) fn refined_session<R, const D: usize, const DOF: usize, M, E, K>(
    cfg: &Config,
    launch: &WorkerLaunch,
    fault: LaunchFault,
    drained: std::time::Duration,
    build_clock: std::time::Instant,
    layout: &RefinedLayout<D>,
    mut tiles: Vec<Hierarchy<R, D, DOF, M, E, DefaultSpace, DefaultMemory, K>>,
    seed_target: Option<&mut dyn FnMut(&Hierarchy<R, D, DOF, M, E, DefaultSpace, DefaultMemory, K>) -> Result<(), String>>,
    on_seeded: impl FnMut(&mut Hierarchy<R, D, DOF, M, E, DefaultSpace, DefaultMemory, K>) -> Result<(), String>,
) -> Result<(), String>
where
    R: Regime<f64, D, Energy = <R as Regime<f64, DOF>>::Energy> + Regime<f64, DOF> + Copy,
    M: Metric<f64, D> + Metric<f64, DOF> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<f64, <R as Regime<f64, D>>::Energy> + Copy + Send + Sync,
    K: KernelSet<D, DOF, DefaultMemory, f64>,
    <R as Regime<f64, DOF>>::Cons: symbi_hydro::state::SeedableCons<f64, DOF>,
    <R as Regime<f64, DOF>>::Prim: symbi_hydro::state::PrimFromSlots<f64, DOF>,
{
    use symbi::sim::decomp::{FinePartition, LocalCopy, flatten, plan_cons_schema, plan_schema, unflatten};
    use symbi::sim::refinement::launched::{
        Held, NestedHeld, NestedPlans, RefinedConfig, RefinedGrids, RefinedPlans, evolve_refined_worker, face_stencil_boxes_of_tile,
        load_refined_tiles, refined_checkpoint,
    };
    use symbi_fabric::rendezvous::{Identity, Rendezvous, connect};
    use symbi_fabric::{Fnv, WorkerId};
    use symbi_sim::atlas::{ExchangePlan, Placement, Span, TileId};
    use symbi_sim::checkpoint::PhysicsIdentity;
    use symbi_sim::distributed_checkpoint::{CheckpointRequest, block_credit_for};
    use symbi_sim::phase_table::PhaseTable;
    use symbi_sim::plan_exchange::{PlanExchange, PlanRole, fabric_for};
    use symbi_sim::substrate_seam::RegimeKind;
    use symbi_sim::worker::{WorkerConfig, WorkerError};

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
    let RefinedLayout { n, partition, owner, placement, me, mine, patch } = layout;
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
    let fine_partition = FinePartition::of(partition, patch, 2)?;
    let fine_counts = fine_partition.partition.counts();
    let n_fine = fine_partition.partition.n_tiles();
    let fine_owner: Vec<WorkerId> =
        (0..n_fine).map(|f| owner[flatten(fine_partition.root_tile_of(unflatten(f, fine_counts)), counts)]).collect();
    let fine_placement = Placement::with_idle_workers(launch.workers as u32, fine_owner)?;
    let root_ids: Vec<TileId> = mine.iter().map(|&f| TileId(f as u32)).collect();
    let fine_ids: Vec<Option<TileId>> = mine
        .iter()
        .map(|&f| fine_partition.fine_tile_of(unflatten(f, counts)).map(|tc| TileId(flatten(tc, fine_counts) as u32)))
        .collect();
    for (k, h) in tiles.iter().enumerate() {
        if (h.levels.len() > 1) != fine_ids[k].is_some() {
            return Err(format!("tile {}: the hierarchy and the fine partition disagree on its fine level", mine[k]));
        }
    }

    // the plans of the session in their fabric id order
    let root_store = &*tiles[0].levels[0].state;
    let ng = root_store.geom.ng;
    let magnetized = root_store.fields.mhd.is_some();
    let schema = plan_schema(root_store);
    let cons_schema = plan_cons_schema(root_store);
    let open = symbi::sim::decomp::Topology::open();
    // the root level wraps a periodic axis across its seam; the fine level lies inside the domain
    let wrap = chart_topology(cfg, &whole_grid::<D>(cfg), counts);
    let root_plan = ExchangePlan::compile(partition, &wrap, &schema, ng).map_err(|e| e.to_string())?;
    let seed_plan = ExchangePlan::compile(partition, &wrap, &cons_schema, ng).map_err(|e| e.to_string())?;
    let fine_lo = |t: TileId| -> [isize; D] {
        let tc = unflatten(t.0 as usize, fine_counts);
        let root_ext = partition.tile_extents(fine_partition.root_tile_of(tc));
        std::array::from_fn(|a| (2 * patch[a].0.saturating_sub(root_ext[a].0)) as isize)
    };
    // the fine level wraps an axis the root wraps where its patch spans the whole axis
    let fine_wraps: [bool; D] = std::array::from_fn(|ax| wrap.is_periodic(ax) && patch[ax] == (0, n[ax]));
    let fine_topology = symbi::sim::decomp::Topology::wrapping(fine_wraps);
    let fine_plan = ExchangePlan::compile_shifted(&fine_partition.partition, &fine_topology, &schema, ng + 1, &fine_lo)
        .map_err(|e| e.to_string())?;
    // the register slots: the conserved gas fields, on a magnetized plane the out-of-plane cell
    // field, and the unit's coefficient
    let n_comp = cons_schema.len() + if magnetized { DOF - D } else { 0 } + 1;
    let flux_plan = ExchangePlan::flux_contributions(partition, &open, patch, ng, n_comp).map_err(|e| e.to_string())?;
    let mut digests = vec![root_plan.digest, seed_plan.digest, fine_plan.digest, flux_plan.digest];
    let magnetized_plans = if magnetized {
        let emf = ExchangePlan::emf_contributions(partition, &open, patch, ng).map_err(|e| e.to_string())?;
        let faces = ExchangePlan::interface_faces(partition, &open, patch, ng).map_err(|e| e.to_string())?;
        let corrected = ExchangePlan::corrected_faces(partition, &open, patch, ng).map_err(|e| e.to_string())?;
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
        let whole = whole_grid::<D>(cfg);
        let periodic = symbi::sim::decomp::Topology::wrapping(std::array::from_fn(|ax| whole.periodic(ax)));
        let stencil = ExchangePlan::face_stencil(partition, &periodic, &boxes, ng).map_err(|e| e.to_string())?;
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
            let plan = ExchangePlan::cell_stencil(partition, &wrap, &boxes, &schema, ng).map_err(|e| e.to_string())?;
            digests.push(plan.digest);
            Some(plan)
        } else {
            None
        }
    };
    // the nested levels: each refines its parent level over its region, its tiles cut where the
    // parent's cuts cross the region and owned by the worker owning the root tile beneath; every
    // worker derives every level's tiles, owners and index frames from the partition alone
    let regions = refinement_regions_nd::<D>(&cfg.refinement_regions)?;
    let depth = 1 + regions.len();
    let fine_frames: Vec<[isize; D]> = (0..n_fine).map(|t| fine_lo(TileId(t as u32))).collect();
    let fine_roots: Vec<usize> =
        (0..n_fine).map(|t| flatten(fine_partition.root_tile_of(unflatten(t, fine_counts)), counts)).collect();
    // per nested level: its partition, each tile's index frame, its root tile, its grid origin
    let mut nested_parts: Vec<FinePartition<D>> = Vec::new();
    let mut nested_frames: Vec<Vec<[isize; D]>> = Vec::new();
    let mut nested_roots: Vec<Vec<usize>> = Vec::new();
    let mut nested_origins: Vec<[isize; D]> = Vec::new();
    // a nested level wraps an axis its parent wraps (a periodic axis cut into tiles) where its region
    // spans the whole parent level, as the first level wraps one the root wraps; its plans compile
    // on that topology
    let mut nested_topologies: Vec<symbi::sim::decomp::Topology<D>> = Vec::new();
    let mut parent_wraps = fine_wraps;
    // the axes each level spans whole along a periodic axis of the domain, cut or not: a parent face
    // stencil reads the periodic image of the parent's faces there, as the root's stencil does
    let whole_periodic: [bool; D] = std::array::from_fn(|ax| whole_grid::<D>(cfg).periodic(ax));
    let fine_spans: [bool; D] = std::array::from_fn(|ax| whole_periodic[ax] && patch[ax] == (0, n[ax]));
    let mut nested_spans: Vec<[bool; D]> = Vec::new();
    let mut parent_spans = fine_spans;
    let mut parent_origin: [isize; D] = std::array::from_fn(|a| (2 * patch[a].0) as isize);
    for level in 2..depth {
        let (parent_part, parent_frames, parent_roots) = if level == 2 {
            (&fine_partition.partition, &fine_frames, &fine_roots)
        } else {
            (&nested_parts[level - 3].partition, &nested_frames[level - 3], &nested_roots[level - 3])
        };
        let r = &regions[level - 1];
        let scale = (1u64 << (level - 1)) as f64;
        let cell = |x: f64, a: usize| ((x - cfg.x_lo[a]) / (cfg.dx[a] / scale)).round() as isize;
        let mut rel = [(0usize, 0usize); D];
        for a in 0..D {
            let (lo, hi) = (cell(r.x_lo[a], a) - parent_origin[a], cell(r.x_hi[a], a) - parent_origin[a]);
            if lo < 0 || hi <= lo {
                return Err(format!("refinement region {} lies outside its parent level on axis {a}", level - 1));
            }
            rel[a] = (lo as usize, hi as usize);
        }
        let parent_cells: [usize; D] = {
            let pc = parent_part.counts();
            std::array::from_fn(|a| (0..pc[a]).map(|ii| { let mut tc = [0; D]; tc[a] = ii; parent_part.tile_extents(tc)[a].1 }).sum())
        };
        let wraps: [bool; D] = std::array::from_fn(|a| parent_wraps[a] && rel[a] == (0, parent_cells[a]));
        nested_topologies.push(symbi::sim::decomp::Topology::wrapping(wraps));
        parent_wraps = wraps;
        let spans: [bool; D] = std::array::from_fn(|a| parent_spans[a] && rel[a] == (0, parent_cells[a]));
        nested_spans.push(spans);
        parent_spans = spans;
        let part = FinePartition::of(parent_part, rel, 2)?;
        let level_counts = part.partition.counts();
        let parent_counts = parent_part.counts();
        let mut frames = Vec::with_capacity(part.partition.n_tiles());
        let mut roots = Vec::with_capacity(part.partition.n_tiles());
        for t in 0..part.partition.n_tiles() {
            let parent_tc = part.root_tile_of(unflatten(t, level_counts));
            let parent = flatten(parent_tc, parent_counts);
            let ext = parent_part.tile_extents(parent_tc);
            frames.push(std::array::from_fn(|a| 2 * (parent_frames[parent][a] + rel[a].0.saturating_sub(ext[a].0) as isize)));
            roots.push(parent_roots[parent]);
        }
        let origin: [isize; D] = std::array::from_fn(|a| 2 * (parent_origin[a] + rel[a].0 as isize));
        nested_parts.push(part);
        nested_frames.push(frames);
        nested_roots.push(roots);
        nested_origins.push(origin);
        parent_origin = origin;
    }
    let nested_placements: Vec<Placement> = nested_roots
        .iter()
        .map(|roots| Placement::with_idle_workers(launch.workers as u32, roots.iter().map(|&r| owner[r]).collect()))
        .collect::<Result<_, _>>()?;
    let nested_state_plans: Vec<ExchangePlan<D>> = (0..nested_parts.len())
        .map(|i| {
            let frames = &nested_frames[i];
            ExchangePlan::compile_shifted(&nested_parts[i].partition, &nested_topologies[i], &schema, ng + 1, &|t: TileId| frames[t.0 as usize])
                .map_err(|e| e.to_string())
        })
        .collect::<Result<_, _>>()?;
    // a continuous population's ito coefficients cross every level's cuts through their own plans,
    // each on its level's partition with the level's own ghost width
    let continuous_traced = cfg.n_tracers > 0 && tracers::configured_ito_order(cfg)?.is_some();
    let coefficient_plans: Vec<ExchangePlan<D>> = if continuous_traced {
        let coefficient_schema = (0..3 * D).fold(symbi_sim::atlas::FieldSchema::new(), |schema, ii| schema.cell(&format!("ito_coefficient_{ii}")));
        let mut plans = vec![
            ExchangePlan::compile(partition, &wrap, &coefficient_schema, ng).map_err(|e| e.to_string())?,
            ExchangePlan::compile_shifted(&fine_partition.partition, &fine_topology, &coefficient_schema, ng + 1, &fine_lo).map_err(|e| e.to_string())?,
        ];
        for i in 0..nested_parts.len() {
            let frames = &nested_frames[i];
            plans.push(
                ExchangePlan::compile_shifted(&nested_parts[i].partition, &nested_topologies[i], &coefficient_schema, ng + 1, &|t: TileId| frames[t.0 as usize])
                    .map_err(|e| e.to_string())?,
            );
        }
        plans
    } else {
        Vec::new()
    };
    // the balanced bands a cut runs inside: at each such seam's band point the restricted density
    // and the band equilibria cross the cuts on the plans of the band's coarse and fine levels,
    // each on its level's partition with the level's own ghost width
    let band_seams = launched_band_seams::<D>(cfg)?;
    let band_plans: Vec<ExchangePlan<D>> = if band_seams.is_empty() {
        Vec::new()
    } else {
        let band_schema = symbi_sim::decomp::plan_band_schema();
        let mut plans = vec![
            ExchangePlan::compile(partition, &wrap, &band_schema, ng).map_err(|e| e.to_string())?,
            ExchangePlan::compile_shifted(&fine_partition.partition, &fine_topology, &band_schema, ng + 1, &fine_lo).map_err(|e| e.to_string())?,
        ];
        for i in 0..nested_parts.len() {
            let frames = &nested_frames[i];
            plans.push(
                ExchangePlan::compile_shifted(&nested_parts[i].partition, &nested_topologies[i], &band_schema, ng + 1, &|t: TileId| frames[t.0 as usize])
                    .map_err(|e| e.to_string())?,
            );
        }
        plans
    };
    digests.extend(band_plans.iter().map(|p| p.digest));
    let nested_seed_plans: Vec<ExchangePlan<D>> = (0..nested_parts.len())
        .map(|i| {
            let (parent_part, frames, topology) = if i == 0 {
                (&fine_partition.partition, &fine_frames, &fine_topology)
            } else {
                (&nested_parts[i - 1].partition, &nested_frames[i - 1], &nested_topologies[i - 1])
            };
            ExchangePlan::compile_shifted(parent_part, topology, &cons_schema, ng + 1, &|t: TileId| frames[t.0 as usize])
                .map_err(|e| e.to_string())
        })
        .collect::<Result<_, _>>()?;
    // a magnetized nested level reads its parent's faces past a tile's face lattice from a stencil
    // gathered on the parent's partition: the boxes of the level's patch on every parent tile, in
    // whole-parent-level face indices, the parent partition's outer edges its coarse-fine boundary
    // except along an axis the parent wraps, where the stencil reads the periodic image
    let nested_stencil_plans: Vec<Option<ExchangePlan<D>>> = (0..nested_parts.len())
        .map(|i| {
            if !magnetized {
                return Ok(None);
            }
            let (parent_part, frames) =
                if i == 0 { (&fine_partition.partition, &fine_frames) } else { (&nested_parts[i - 1].partition, &nested_frames[i - 1]) };
            let rel = nested_parts[i].patch;
            let parent_counts = parent_part.counts();
            let mut boxes: Vec<Option<Vec<[Span; D]>>> = Vec::with_capacity(parent_part.n_tiles());
            for t in 0..parent_part.n_tiles() {
                let ext = parent_part.tile_extents(unflatten(t, parent_counts));
                let tile = match symbi::sim::refinement::launched::face_stencil_boxes_of_level_tile(parent_part, rel, TileId(t as u32), false, nested_spans[i]) {
                    None => None,
                    Some(components) => Some(
                        components
                            .iter()
                            .map(|d| {
                                let d = d.as_ref().ok_or_else(|| format!("level {}: a face component without a stencil box", i + 2))?;
                                Ok(std::array::from_fn(|a| Span { lo: d.spaces[a].lo + ext[a].0 as isize, hi: d.spaces[a].hi + ext[a].0 as isize }))
                            })
                            .collect::<Result<Vec<_>, String>>()?,
                    ),
                };
                boxes.push(tile);
            }
            let topology = symbi::sim::decomp::Topology::wrapping(if i == 0 { fine_spans } else { nested_spans[i - 1] });
            ExchangePlan::face_stencil_shifted(parent_part, &topology, &boxes, ng + 1, &|t: TileId| frames[t.0 as usize])
                .map(Some)
                .map_err(|e| e.to_string())
        })
        .collect::<Result<_, String>>()?;
    // a gas nested level's patch faces on cuts of its parent: their flux-register units cross on the
    // parent's partition, and where the face's prolongation reaches past the parent's halo the level
    // reads a parent prim stencil gathered there
    let mut nested_flux_plans: Vec<Option<ExchangePlan<D>>> = Vec::with_capacity(nested_parts.len());
    let mut nested_prim_plans: Vec<Option<ExchangePlan<D>>> = Vec::with_capacity(nested_parts.len());
    for i in 0..nested_parts.len() {
        let (parent_part, frames) =
            if i == 0 { (&fine_partition.partition, &fine_frames) } else { (&nested_parts[i - 1].partition, &nested_frames[i - 1]) };
        let rel = nested_parts[i].patch;
        if magnetized {
            nested_flux_plans.push(None);
            nested_prim_plans.push(None);
            continue;
        }
        // the gas register slots and the unit's coefficient
        let flux = ExchangePlan::flux_contributions_shifted(parent_part, &open, rel, ng + 1, cons_schema.len() + 1, &|t: TileId| frames[t.0 as usize])
            .map_err(|e| e.to_string())?;
        nested_flux_plans.push((flux.transfers().count() > 0).then_some(flux));
        let boxes = symbi::sim::refinement::launched::prim_stencil_boxes(parent_part, rel, ng + 1, ng + 1, prolong_order_for(&cfg.reconstruction_name), [false; D]);
        nested_prim_plans.push(if boxes.iter().any(Option::is_some) {
            let schema = (0..cons_schema.len()).fold(symbi_sim::atlas::FieldSchema::new(), |schema, k| schema.cell(&format!("prim_stencil_{k}")));
            Some(
                ExchangePlan::cell_stencil_shifted(parent_part, &open, &boxes, &schema, ng + 1, &|t: TileId| frames[t.0 as usize])
                    .map_err(|e| e.to_string())?,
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
    let nested_ids: Vec<Vec<Option<TileId>>> = (0..nested_parts.len())
        .map(|i| {
            mine.iter()
                .map(|&f| (0..nested_roots[i].len()).find(|&t| nested_roots[i][t] == f).map(|t| TileId(t as u32)))
                .collect()
        })
        .collect();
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
    let slip_compiled = if slipping {
        let (part, frames, topology): (&symbi::sim::decomp::Partition<D>, &Vec<[isize; D]>, &symbi::sim::decomp::Topology<D>) =
            if depth == 2 { (&fine_partition.partition, &fine_frames, &fine_topology) } else { (&nested_parts[depth - 3].partition, &nested_frames[depth - 3], &open) };
        let shared = symbi_sim::atlas::ExchangePlan::shared_faces_shifted(part, topology, ng + 1, &|t: TileId| frames[t.0 as usize]).map_err(|e| e.to_string())?;
        let schema = symbi_sim::atlas::FieldSchema::new().cell("slip");
        let cells = ExchangePlan::compile_shifted(part, topology, &schema, ng + 1, &|t: TileId| frames[t.0 as usize]).map_err(|e| e.to_string())?;
        digests.extend([shared.digest, cells.digest]);
        Some((shared, cells))
    } else {
        None
    };
    // each plan takes the fabric ids after the last one's
    fn placed<'a, const D2: usize>(
        plan: &'a ExchangePlan<D2>,
        placement: &'a Placement,
        me: WorkerId,
        table: &PhaseTable,
        role: PlanRole,
        offset: &mut u32,
    ) -> PlanExchange<'a, D2> {
        let p = PlanExchange::new(plan, placement, me, table.clone()).with_role(role, *offset);
        *offset += p.lens().len() as u32;
        p
    }
    let root = PlanExchange::new(&root_plan, placement, me, table.clone());
    let mut offset = root.lens().len() as u32;
    let mut next = |plan, placement, role| placed(plan, placement, me, &table, role, &mut offset);
    let seed = next(&seed_plan, placement, PlanRole::RootSeed);
    let fine = next(&fine_plan, &fine_placement, PlanRole::Fine);
    let transported = flux_plan.transfers().count() > 0;
    let flux = transported.then(|| next(&flux_plan, placement, PlanRole::FluxContribution));
    let (emf, faces, corrected, stencil) = match magnetized_plans.as_ref() {
        Some((emf, faces, corrected, stencil)) => {
            let emf = transported.then(|| next(emf, placement, PlanRole::EmfContribution));
            let faces = transported.then(|| next(faces, placement, PlanRole::InterfaceFace));
            let corrected = (corrected.transfers().count() > 0).then(|| next(corrected, placement, PlanRole::CorrectedFace));
            let old = next(stencil, placement, PlanRole::FaceStencil);
            let new = next(stencil, placement, PlanRole::FaceStencil);
            (emf, faces, corrected, Some((old, new)))
        }
        None => (None, None, None, None),
    };
    let prim_stencil = prim_stencil_plan.as_ref().map(|plan| {
        let old = next(plan, placement, PlanRole::PrimStencil);
        let new = next(plan, placement, PlanRole::PrimStencil);
        (old, new)
    });
    // the nested levels' plans take the ids after every plan of the first refined level, the
    // order every worker lists the plans in
    let mut nested_plans = Vec::with_capacity(nested_state_plans.len());
    for i in 0..nested_state_plans.len() {
        let level = (i + 2) as u8;
        let parent_placement = if i == 0 { &fine_placement } else { &nested_placements[i - 1] };
        let state = next(&nested_state_plans[i], &nested_placements[i], PlanRole::Nested { level });
        let seed = next(&nested_seed_plans[i], parent_placement, PlanRole::NestedSeed { level });
        let stencil = nested_stencil_plans[i].as_ref().map(|plan| {
            let old = next(plan, parent_placement, PlanRole::NestedFaceStencil { level });
            let new = next(plan, parent_placement, PlanRole::NestedFaceStencil { level });
            (old, new)
        });
        let flux = nested_flux_plans[i].as_ref().map(|plan| next(plan, parent_placement, PlanRole::NestedFluxContribution { level }));
        let prim_stencil = nested_prim_plans[i].as_ref().map(|plan| {
            let old = next(plan, parent_placement, PlanRole::NestedPrimStencil { level });
            let new = next(plan, parent_placement, PlanRole::NestedPrimStencil { level });
            (old, new)
        });
        nested_plans.push(NestedPlans { state, seed, stencil, flux, prim_stencil });
    }
    // the coefficient plans take the ids after every level's plans
    let coefficients: Vec<_> = coefficient_plans
        .iter()
        .enumerate()
        .map(|(level, plan)| {
            let placement = match level {
                0 => placement,
                1 => &fine_placement,
                _ => &nested_placements[level - 2],
            };
            next(plan, placement, PlanRole::LevelCoefficients { level: level as u8 })
        })
        .collect();
    // the band plans take the ids after the coefficient plans
    let bands: Vec<_> = band_plans
        .iter()
        .enumerate()
        .map(|(level, plan)| {
            let placement = match level {
                0 => placement,
                1 => &fine_placement,
                _ => &nested_placements[level - 2],
            };
            next(plan, placement, PlanRole::BandSeam { level: level as u8 })
        })
        .collect();
    // the slip plans take the ids after the band plans, on the finest level's placement
    let slip_placement = if depth == 2 { &fine_placement } else { &nested_placements[depth - 3] };
    let slip_shared = slip_compiled.as_ref().map(|(shared, _)| next(shared, slip_placement, PlanRole::SlipSharedFaces));
    let slip_cells = slip_compiled.as_ref().map(|(_, cells)| next(cells, slip_placement, PlanRole::SlipCells));
    let plan_digest = {
        let mut h = Fnv::new();
        for d in digests {
            h.u32((d.0 >> 32) as u32);
            h.u32(d.0 as u32);
        }
        h.finish()
    };
    let budget = launch.staging_cells.max(1);
    let credit = block_credit_for(budget, D);
    let bind: std::net::IpAddr = launch.bind.parse().map_err(|e| format!("bind address '{}': {e}", launch.bind))?;
    let rendezvous = Rendezvous {
        me,
        coordinator: std::net::SocketAddr::new(bind, 0),
        announce: Some(std::path::PathBuf::from(&launch.rendezvous)),
        bind: Some(bind),
        advertise: Some(launch.advertise.clone()),
        identity: Identity {
            credential: launch.credential,
            build_id: build_source_id(),
            config_digest: symbi_fabric::Digest(launch.config_digest),
            plan_digest,
            placement_digest: placement.digest(),
            phase_table_digest: table.digest(),
            ng: ng as u32,
            workers: launch.workers as u32,
            block_credit: credit,
            field_element: symbi_fabric::Element::F64,
        },
        startup: std::time::Duration::from_secs(120),
    };
    let deadline = std::time::Duration::from_secs(600);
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
    let max_payload = (all.iter().flat_map(|p| p.lens()).max().unwrap_or(0) * 8).max(credit as usize);
    let built = build_clock.elapsed();
    let connect_clock = std::time::Instant::now();
    let (link, session) = connect(&rendezvous, max_payload).map_err(|e| e.to_string())?;
    {
        use std::io::Write;
        let line = format!(
            "SIMBI launch startup: worker={}/{} drain={:.3}s build={:.3}s connect={:.3}s refined=1\n",
            launch.worker,
            launch.workers,
            drained.as_secs_f64(),
            built.as_secs_f64(),
            connect_clock.elapsed().as_secs_f64(),
        );
        let _ = std::io::stderr().write_all(line.as_bytes());
    }
    let mut fabric = fabric_for(&all, link, session).with_block_credit(credit);
    // a worker computes on the one gpu its process sees: the launcher (or the scheduler's per-task
    // binding) masks the others, so logical device 0 is this worker's own. the session compares
    // the physical bindings before any state moves and ends on every worker together when two
    // share a gpu or one could not bind
    let binding = session_device_binding(launch.worker, &fault);
    symbi_sim::device_identity::agree_device_bindings(&mut fabric, launch.worker, launch.workers, &binding, deadline)
        .map_err(|e| e.to_string())?;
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
        .zip(&nested_parts)
        .map(|(ids, part)| {
            let n = part.partition.n_tiles();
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
    for (part, origin) in nested_parts.iter().zip(&nested_origins) {
        grids = grids.with_nested(part.partition.n_cells(), *origin);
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
        base: WorkerConfig {
            regime: RegimeKind::of::<f64, D, R>(),
            timestepping: cfg.timestepping,
            start_time: cfg.start_time,
            t_final: cfg.t_final,
            max_steps: cfg.max_steps,
            deadline,
            injection: fault.injection.clone(),
            audit_every_point: std::env::var("SIMBI_FABRIC_AUDIT").is_ok_and(|v| v == "all"),
        },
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
    let mut cadence = CheckpointCadence::of(cfg);
    let cp_width = checkpoint_time_width(cfg);
    // the last accepted step whose state an audit certified: the final checkpoint after a cadence
    // write of the same step reuses that certification, its audit epoch being spent
    let certified = std::cell::Cell::new(None::<u64>);
    // a crash file's restartable mark, set before the crash write; ordinary checkpoints carry none
    let crash_mark = std::cell::Cell::new(None);
    let write = |tiles: &[Hierarchy<R, D, DOF, M, E, DefaultSpace, DefaultMemory, K>], fabric: &mut symbi_fabric::Fabric<_>, path: &str, cp_index: u64, accepted: u64| -> Result<(), WorkerError> {
        let audit = certified.get() != Some(accepted);
        certified.set(Some(accepted));
        let extras = metadata::failure_checkpoint_metadata(cfg, cp_index, crash_mark.get());
        let req = CheckpointRequest {
            path,
            extras: &extras,
            budget,
            deadline,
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
    samples::record_start_sample(body_table.as_ref(), cfg.start_time, tiles[0].levels.last().and_then(|l| l.state.immersed.as_ref()).map(|im| &im.bodies));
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
                let tag = cadence.tag(cfg, cp_width, cfg.start_time, cfg.checkpoint_index);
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
            let tag = cadence.tag(cfg, cp_width, time, cadence.index);
            let path = checkpoint_name(cfg, &tag);
            write(tiles, fabric, &path, cadence.index, accepted)?;
            if let Some(r) = reporter.as_mut() {
                r.checkpoint_written(cfg, &path, time, 0.0);
            }
            cadence.advance(time);
        }
        samples::record_step_sample(body_table.as_mut(), time, tiles[0].levels.last().and_then(|l| l.state.immersed.as_ref()).map(|im| &im.bodies));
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
        fabric.finish(deadline).map_err(|e| e.to_string())?;
        {
            use std::io::Write;
            let line = format!(
                "SIMBI launch: worker={}/{} steps={} rejections={} refined=1\n",
                launch.worker, launch.workers, report.steps, report.rejections
            );
            let _ = std::io::stderr().write_all(line.as_bytes());
        }
        Ok((report.steps, report.time, report.halt))
    });
    end_launch(cfg, &mut fabric, reporter, start_iteration, result)
}
