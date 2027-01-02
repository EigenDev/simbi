// =============================================================================
// partitioned_restore.rs
//
// check or apply a partitioned restart by reading the hyperslabs and auxiliary state
// that belong to this tile.
//
// usage:
//   let precision = checkpoint_field_precision(path)?;
// =============================================================================

use super::body_restore::{check_bodies, restore_bodies};
use super::metadata::{CONSERVED_DENSITIZATION_ATTR, conserved_densitization, regime_name};
use super::tracer_restore::{read_continuous_population, read_tracer_population, tile_holds_owner};
use super::validation::verify_level_region;
use super::{
    Attr, FIELD_PRECISION_ATTR, FieldScalar, GlobalGrid, IoError, RestorePass, Result,
    cell_datasets, chunk_region, for_each_cell_axis0, refuse_diagnostic, slab_start_and_count,
    staging_budget_cells,
};
use crate::state::{FieldStore, SimStateGeneric};
use crate::tracers as symbi_sim_tracers;
use std::path::Path;
use symbi_geometry::Metric;
use symbi_hydro::eos::Eos;
use symbi_hydro::regime::Regime;
use symbi_io::{dataset_shape, read_attrs, read_group, read_slab};
use symbi_xpu::{ExecutionSpace, MemorySpace};

// =============================================================================
// partitioned restart: a tile reads its own block of each global dataset
// =============================================================================

/// read `region` of the dataset at `dataset_path` into `field`, one box of at most `budget`
/// cells at a time.
fn read_region<const D: usize, Mem: MemorySpace, Sc: FieldScalar>(
    path: &Path,
    dataset_path: &str,
    field: &symbi_grid::Field<Sc, D, Mem>,
    region: &symbi_algebra::Domain<D>,
    file_of: &dyn Fn(usize, isize) -> usize,
    budget: usize,
) -> Result<()> {
    let mut view = field.view_mut();
    for chunk in chunk_region(region, budget) {
        let (start, count) = slab_start_and_count(&chunk, file_of);
        let data = read_slab::<Sc>(path, dataset_path, &start, &count)?;
        let mut ii = 0usize;
        for_each_cell_axis0(&chunk, |coord| {
            view.set(coord, data[ii]);
            ii += 1;
        });
    }
    Ok(())
}

/// the read `read_region` makes, checked without reading a value: the dataset is stored in the
/// field element `Sc`, by its header, and holds every file index the region maps to
fn check_region<const D: usize, Sc: FieldScalar>(
    path: &Path,
    dataset_path: &str,
    region: &symbi_algebra::Domain<D>,
    file_of: &dyn Fn(usize, isize) -> usize,
) -> Result<()> {
    let stored = symbi_io::dataset_dtype(path, dataset_path)?;
    if stored != Sc::DTYPE {
        return Err(IoError::TypeMismatch {
            path: dataset_path.into(),
            expected: Sc::DTYPE.name(),
            actual: stored.name(),
        });
    }
    let shape = dataset_shape(path, dataset_path)?;
    if region.volume() == 0 {
        return Ok(());
    }
    let (start, count) = slab_start_and_count(region, file_of);
    let fits = shape.len() == start.len()
        && start
            .iter()
            .zip(&count)
            .zip(&shape)
            .all(|((s, c), n)| s + c <= *n);
    if !fits {
        return Err(IoError::ShapeMismatch {
            path: dataset_path.into(),
            expected: start.iter().zip(&count).map(|(s, c)| s + c).collect(),
            actual: shape,
        });
    }
    Ok(())
}

/// the retry guard state a checkpoint recorded: the consecutive severely reduced root steps onto
/// the store, and the thresholds as the recorded ones the opening report compares with the
/// configured ones. a file written before the guard existed records neither: the streak starts at 0
pub(super) fn restore_retry_guard<
    const D: usize,
    const DOF: usize,
    Mem: MemorySpace,
    Sc: FieldScalar,
>(
    store: &mut FieldStore<D, DOF, Mem, Sc>,
    get: impl Fn(&str) -> Option<Attr>,
    pass: RestorePass,
) -> Result<()> {
    if let Some(a) = get("retry_severe_streak") {
        let streak = a.as_u64("metadata/retry_severe_streak")? as u32;
        if pass.writes() {
            store.severe_streak = streak;
        }
    }
    if let (Some(max), Some(ratio), Some(steps)) = (
        get("retry_max_rejections"),
        get("retry_severe_ratio"),
        get("retry_sustained_steps"),
    ) {
        let recorded = crate::retry_guard::RetryGuard {
            max_rejections: max.as_u64("metadata/retry_max_rejections")? as u32,
            severe_ratio: ratio.as_f64("metadata/retry_severe_ratio")?,
            sustained_steps: steps.as_u64("metadata/retry_sustained_steps")? as u32,
        };
        if pass.writes() {
            store.retry_guard_recorded = Some(recorded);
        }
    }
    Ok(())
}

pub(super) fn attr_of<'a>(attrs: &'a [(String, Attr)], name: &str) -> Option<&'a Attr> {
    attrs.iter().find(|(k, _)| k == name).map(|(_, v)| v)
}

/// load level `level_index` of the checkpoint at `path` into one tile of a partition of the
/// level's grid: the tile's cells over its allocated box clipped to the file's cell box, so a
/// cut halo arrives from the neighbor's interior and a domain halo from the file's own, its
/// faces over its owned face domain (the shared cut face included), the level clock, and the
/// body state. the file carries the global grid alone, so the partition it is read into is
/// free. tracer populations are refused, since they need repartitioning by owner.
pub fn load_partitioned_level<R, const D: usize, const DOF: usize, M, E, S, Mem, Sc: FieldScalar>(
    sim: &mut SimStateGeneric<R, D, DOF, M, E, S, Mem, Sc>,
    path: &str,
    level_index: usize,
    offset: [isize; D],
    grid: &GlobalGrid<D>,
) -> Result<()>
where
    R: Regime<Sc, D>,
    M: Metric<Sc, D> + Copy,
    E: Eos<Sc>,
    S: ExecutionSpace,
    Mem: MemorySpace,
{
    partitioned_level_pass(sim, path, level_index, offset, grid, RestorePass::Check)?;
    partitioned_level_pass(sim, path, level_index, offset, grid, RestorePass::Apply)
}

/// every read and check `load_partitioned_level` performs, with no write to the tile: the
/// datasets' extents are checked against the tile's region in place of streaming them
pub fn check_partitioned_level<R, const D: usize, const DOF: usize, M, E, S, Mem, Sc: FieldScalar>(
    sim: &mut SimStateGeneric<R, D, DOF, M, E, S, Mem, Sc>,
    path: &str,
    level_index: usize,
    offset: [isize; D],
    grid: &GlobalGrid<D>,
) -> Result<()>
where
    R: Regime<Sc, D>,
    M: Metric<Sc, D> + Copy,
    E: Eos<Sc>,
    S: ExecutionSpace,
    Mem: MemorySpace,
{
    partitioned_level_pass(sim, path, level_index, offset, grid, RestorePass::Check)
}

/// the field precision the checkpoint at `path` holds: the element type its required conserved
/// density dataset is stored in, by the dataset's header. the stored datasets are the authority;
/// the `field_precision` attribute, where the file carries one, must name the same type.
pub fn checkpoint_field_precision(path: &str) -> Result<symbi_io::DType> {
    let file = Path::new(path);
    let dataset_path = "level_0/conserved/den";
    let stored = symbi_io::dataset_dtype(file, dataset_path)?;
    if !matches!(stored, symbi_io::DType::F32 | symbi_io::DType::F64) {
        return Err(IoError::TypeMismatch {
            path: dataset_path.into(),
            expected: "f32 or f64",
            actual: stored.name(),
        });
    }
    let meta = read_attrs(file, "metadata")?;
    if let Some(named) = attr_of(&meta, FIELD_PRECISION_ATTR) {
        let named = named.as_str(&format!("metadata/{FIELD_PRECISION_ATTR}"))?;
        if named != stored.name() {
            return Err(IoError::Backend(format!(
                "checkpoint '{path}': metadata/{FIELD_PRECISION_ATTR} names {named} and {dataset_path} is stored as {}; the file's attribute and its field datasets disagree",
                stored.name()
            )));
        }
    }
    Ok(stored)
}

/// one pass of the partitioned load: `Check` reads and checks, `Apply` also writes. a caller that
/// loads several tiles or levels runs `Check` over all of them before `Apply` over any
pub fn partitioned_level_pass<R, const D: usize, const DOF: usize, M, E, S, Mem, Sc: FieldScalar>(
    sim: &mut SimStateGeneric<R, D, DOF, M, E, S, Mem, Sc>,
    path: &str,
    level_index: usize,
    offset: [isize; D],
    grid: &GlobalGrid<D>,
    pass: RestorePass,
) -> Result<()>
where
    R: Regime<Sc, D>,
    M: Metric<Sc, D> + Copy,
    E: Eos<Sc>,
    S: ExecutionSpace,
    Mem: MemorySpace,
{
    partitioned_fields_pass(sim, path, level_index, offset, grid, pass)?;
    partitioned_sidecars_pass(sim, path, level_index, offset, grid, pass)
}

/// restore the fields of level `level_index` of the checkpoint at `path` into `sim`, a tile of a
/// partition of the level's grid whose first interior cell sits at `offset`: every check of
/// `partitioned_fields_pass` over every dataset, then the load. a refused file leaves `sim` as
/// it was.
pub fn restore_partitioned_fields<R, const D: usize, const DOF: usize, M, E, S, Mem, Sc>(
    sim: &mut SimStateGeneric<R, D, DOF, M, E, S, Mem, Sc>,
    path: &str,
    level_index: usize,
    offset: [isize; D],
    grid: &GlobalGrid<D>,
) -> Result<()>
where
    R: Regime<Sc, D>,
    M: Metric<Sc, D> + Copy,
    E: Eos<Sc>,
    S: ExecutionSpace,
    Mem: MemorySpace,
    Sc: FieldScalar,
{
    partitioned_fields_pass(sim, path, level_index, offset, grid, RestorePass::Check)?;
    partitioned_fields_pass(sim, path, level_index, offset, grid, RestorePass::Apply)
}

/// the part of `partitioned_level_pass` a run's field precision governs: the file's identity
/// and clocks, then every cell dataset the store carries (conserved and saved primitives) and
/// every face of the staggered field, each stored in the run's field element `Sc`. the check
/// pass reads each dataset's stored type from its header and refuses another type by the
/// dataset's path with both types, so a field of another precision reaches no store.
pub fn partitioned_fields_pass<R, const D: usize, const DOF: usize, M, E, S, Mem, Sc>(
    sim: &mut SimStateGeneric<R, D, DOF, M, E, S, Mem, Sc>,
    path: &str,
    level_index: usize,
    offset: [isize; D],
    grid: &GlobalGrid<D>,
    pass: RestorePass,
) -> Result<()>
where
    R: Regime<Sc, D>,
    M: Metric<Sc, D> + Copy,
    E: Eos<Sc>,
    S: ExecutionSpace,
    Mem: MemorySpace,
    Sc: FieldScalar,
{
    let file = Path::new(path);
    let root = read_attrs(file, "")?;
    let stored = attr_of(&root, CONSERVED_DENSITIZATION_ATTR).map(|a| format!("{a:?}"));
    let expected =
        conserved_densitization(&sim.store).map(|t| format!("{:?}", Attr::Str(t.into())));
    if stored != expected {
        return Err(IoError::Backend(format!(
            "checkpoint '{path}' stores conserved variables with densitization {stored:?}; this run evolves {expected:?}"
        )));
    }
    let meta = read_attrs(file, "metadata")?;
    refuse_diagnostic(path, &meta).map_err(IoError::Backend)?;
    let regime = attr_of(&meta, "regime")
        .ok_or_else(|| IoError::MissingPath("metadata/regime".into()))?
        .as_str("metadata/regime")?;
    if regime != regime_name(&sim.physics.regime) {
        return Err(IoError::Backend(format!(
            "checkpoint '{path}' holds a {regime} run; this run is {}",
            regime_name(&sim.physics.regime)
        )));
    }
    if let Some(named) = attr_of(&meta, FIELD_PRECISION_ATTR) {
        let named = named.as_str(&format!("metadata/{FIELD_PRECISION_ATTR}"))?;
        if named != Sc::DTYPE.name() {
            return Err(IoError::TypeMismatch {
                path: format!("metadata/{FIELD_PRECISION_ATTR}"),
                expected: Sc::DTYPE.name(),
                actual: if named == "f32" {
                    "f32"
                } else if named == "f64" {
                    "f64"
                } else {
                    "an unknown precision"
                },
            });
        }
    }
    restore_retry_guard(&mut sim.store, |name| attr_of(&meta, name).cloned(), pass)?;
    let level_path = format!("level_{level_index}");
    let level_attrs = read_attrs(file, &level_path)?;
    let time = attr_of(&level_attrs, "time")
        .map(|a| a.as_f64(&format!("{level_path}/time")))
        .transpose()?;
    let iteration = attr_of(&level_attrs, "iteration")
        .map(|a| a.as_u64(&format!("{level_path}/iteration")))
        .transpose()?;
    // the last step's timestep, which bounds the next one's growth: the run's, then the level's
    // own where the file carries one, as the single loader restores it
    let run_dt = attr_of(&meta, "dt")
        .map(|a| a.as_f64("metadata/dt"))
        .transpose()?;
    let level_dt = attr_of(&level_attrs, "dt")
        .map(|a| a.as_f64(&format!("{level_path}/dt")))
        .transpose()?;
    if pass.writes() {
        if let Some(time) = time {
            sim.time = time;
        }
        if let Some(iteration) = iteration {
            sim.iteration = iteration;
        }
        if let Some(dt) = level_dt.or(run_dt) {
            sim.dt = dt;
        }
    }
    let mesh = read_group(file, &format!("{level_path}/mesh"))?;
    let a_checkpoint = match attr_of(&meta, "scale_factor") {
        Some(Attr::F64(v)) => *v,
        _ => 1.0,
    };
    verify_level_region(
        &mesh,
        path,
        level_index,
        grid,
        sim.physics.metric.geometry(),
        a_checkpoint,
    )?;
    if sim.fields.cons.chi_field().is_some()
        && dataset_shape(file, &format!("{level_path}/conserved/chi")).is_err()
    {
        return Err(IoError::Backend(format!(
            "checkpoint '{path}' records no passive scalar (conserved/chi); this run carries one, \
             which would restart from its initial concentration over the restored gas"
        )));
    }
    let halo = mesh
        .find_attr("halo_width")
        .ok_or_else(|| IoError::MissingPath(format!("{level_path}/mesh/halo_width")))?
        .as_u64("halo_width")? as usize;
    if halo != grid.ng {
        return Err(IoError::Backend(format!(
            "checkpoint '{path}' carries a halo of {halo} cells; this run allocates {}",
            grid.ng
        )));
    }
    let budget = staging_budget_cells();
    let interior = sim.geom.interior.clone();
    let alloc = sim.fields.cons.den.domain().clone();
    let ng = grid.ng as isize;
    let shift: [isize; D] =
        std::array::from_fn(|ax| offset[ax] - interior.spaces[ax].lo - grid.interior_lo[ax]);
    // the tile's cells whose file index lies inside the file's cell box.
    let cell_region = {
        let mut r = alloc.clone();
        for ax in 0..D {
            let lo = alloc.spaces[ax].lo.max(-shift[ax] - ng);
            let hi = alloc.spaces[ax]
                .hi
                .min(grid.cells[ax] as isize + ng - shift[ax]);
            r = r.slab(ax, (lo, hi));
        }
        r
    };
    let cell_file_of = |ax: usize, c: isize| (c + shift[ax] + ng) as usize;
    for (group, name, field) in cell_datasets::<R, D, DOF, Mem, _>(&sim.store) {
        let dataset_path = if group.is_empty() {
            format!("{level_path}/{name}")
        } else {
            format!("{level_path}/{group}/{name}")
        };
        match pass {
            RestorePass::Check => {
                check_region::<D, Sc>(file, &dataset_path, &cell_region, &cell_file_of)?
            }
            RestorePass::Apply => read_region(
                file,
                &dataset_path,
                field,
                &cell_region,
                &cell_file_of,
                budget,
            )?,
        }
    }
    if pass.writes() {
        sim.store.primitives_loaded = true;
    }
    if let Some(mhd) = sim.fields.mhd.as_ref() {
        let face_file_of = |ax: usize, c: isize| (c + shift[ax]) as usize;
        for d in 0..D {
            let dataset_path = format!("{level_path}/partition_0/hydro/magnetic/B{}/data", d + 1);
            let region = interior.extend(d, 0, 1);
            match pass {
                RestorePass::Check => {
                    check_region::<D, Sc>(file, &dataset_path, &region, &face_file_of)?
                }
                RestorePass::Apply => read_region(
                    file,
                    &dataset_path,
                    &mhd.bface[d],
                    &region,
                    &face_file_of,
                    budget,
                )?,
            }
        }
        if pass.writes() {
            mhd.bface_initialized
                .store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }
    Ok(())
}

/// the part of `partitioned_level_pass` held in double precision under every field precision:
/// the tracer populations repartitioned by owner and the body state
fn partitioned_sidecars_pass<R, const D: usize, const DOF: usize, M, E, S, Mem, Sc: FieldScalar>(
    sim: &mut SimStateGeneric<R, D, DOF, M, E, S, Mem, Sc>,
    path: &str,
    level_index: usize,
    offset: [isize; D],
    grid: &GlobalGrid<D>,
    pass: RestorePass,
) -> Result<()>
where
    R: Regime<Sc, D>,
    M: Metric<Sc, D> + Copy,
    E: Eos<Sc>,
    S: ExecutionSpace,
    Mem: MemorySpace,
{
    let file = Path::new(path);
    let interior = sim.geom.interior.clone();
    // the tracer populations: the tile keeps the tracers whose owner cell it holds, in stored
    // order; a tracer owned by no cell (escaped, or in a sink reservoir) rides the first tile
    let has_population =
        read_group(file, "tracers").is_ok() || read_group(file, "continuous_tracers").is_ok();
    if has_population && level_index > 0 {
        return Err(IoError::Backend(format!(
            "checkpoint '{path}' carries a tracer population; a partitioned restart repartitions root-level tracers only"
        )));
    }
    let local: [usize; D] =
        std::array::from_fn(|ax| (interior.spaces[ax].hi - interior.spaces[ax].lo) as usize);
    let first_tile = offset.iter().all(|&o| o == 0);
    let held = |owner: crate::mass_transport::ContainerId| -> Result<bool> {
        tile_holds_owner(owner, offset, local, grid.cells, first_tile)
            .map_err(|detail| IoError::Backend(format!("checkpoint '{path}': {detail}")))
    };
    if let Ok(group) = read_group(file, "tracers") {
        let all = read_tracer_population::<D>(&group)?;
        let mut own = symbi_sim_tracers::TracerSet::<D> {
            weight: all.weight,
            run_seed: all.run_seed,
            next_id: all.next_id,
            // one global remainder, booked on the first tile as the decomposed injection keeps it
            injection_remainder: if first_tile {
                all.injection_remainder
            } else {
                0.0
            },
            ..Default::default()
        };
        for ii in 0..all.len() {
            if held(all.owner[ii])? {
                own.x.push(all.x[ii]);
                own.id.push(all.id[ii]);
                own.cohort.push(all.cohort[ii]);
                own.flags.push(all.flags[ii]);
                own.owner.push(all.owner[ii]);
                own.step_owner.push(all.step_owner[ii]);
                own.step_flags.push(all.step_flags[ii]);
            }
        }
        if pass.writes() {
            sim.tracers = Some(own);
        }
        let geometry = sim.geom.block_geometry_at::<Sc, _>(sim.physics.metric);
        // the derived positions resolve each owner to its cell; the wrap flags take no part
        let layout = symbi_sim_tracers::TransportLayout {
            global_cells: grid.cells,
            tile_offset: std::array::from_fn(|ax| offset[ax] as usize),
            wraps: [false; D],
            level: level_index as u8,
        };
        if pass.writes() {
            symbi_sim_tracers::refresh_derived_positions_store(&mut sim.store, &geometry, layout);
        }
    }
    if let Ok(group) = read_group(file, "continuous_tracers") {
        let mut all = read_continuous_population::<D, Mem>(&group)?;
        let mut own = symbi_sim_tracers::ContinuousTracerSet::<D, Mem>::allocate(0, all.order)
            .map_err(IoError::Backend)?;
        own.weight = all.weight;
        own.run_seed = all.run_seed;
        own.next_id = all.next_id;
        own.injection_remainder = all.injection_remainder;
        let mut records = Vec::with_capacity(all.len);
        while all.len > 0 {
            records.push(
                all.swap_remove_host(all.len - 1)
                    .map_err(IoError::Backend)?,
            );
        }
        for record in records.into_iter().rev() {
            if held(record.owner)? {
                own.push_host(record).map_err(IoError::Backend)?;
            }
        }
        if pass.writes() {
            sim.continuous_tracers = Some(own);
        }
    }
    let chart = sim.geom.coords;
    if let Some(im) = sim.immersed.as_mut() {
        if let Ok(bodies) = read_group(file, "bodies") {
            match pass {
                RestorePass::Check => check_bodies::<D>(&bodies, im, chart)?,
                RestorePass::Apply => restore_bodies::<D>(&bodies, im)?,
            }
        }
    }
    Ok(())
}
