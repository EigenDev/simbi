// =============================================================================
// stream.rs
//
// create the HDF5 layout, write owned blocks within the staging budget, and publish the
// checkpoint.
//
// usage:
//   let budget = stream.budget();
// =============================================================================

use super::body_snapshot::{body_state_group, body_state_snap};
use super::census::{census_groups, census_schedule_groups};
use super::metadata::{
    CONSERVED_DENSITIZATION_ATTR, build_metadata_group, conserved_densitization, coord_name,
    mesh_facts, motion_axis_scale,
};
use super::tracer_snapshot::{
    TracerSnap, combine_continuous_tracer_snaps, combine_tracer_snaps, continuous_tracer_group,
    continuous_tracer_snap, tracer_group, tracer_snap, union_level_tracer_snaps,
};
use super::validation::grid_face_range;
use super::{
    Attr, FieldScalar, IoError, LevelTiles, Metadata, PhysicsIdentity, Result, cell_datasets,
    owned_blocks, slip_heat_dataset_name, staging_budget_cells,
};
use crate::tracers as symbi_sim_tracers;
use std::path::Path;
use symbi_hydro::regime::Regime;
use symbi_io::{DataRef, Dataset, Hdf5Stream, Tree};
use symbi_xpu::MemorySpace;

/// write a checkpoint from the tiles of every level, streaming each tile's owned block of every
/// field into the global datasets through a bounded staging buffer: cell datasets carry the
/// global halo, which the tiles on the domain boundary own; face datasets carry the global
/// interior faces plus the closing face on each axis, owned by the last tile along it; every
/// element has exactly one writer. tile 0 of each level supplies the clock, tile 0 of the coarse
/// level the physics identity, the finest level's tile 0 the body state, and the tiles together
/// the tracer population. the file takes its name only once every write succeeded.
pub fn write_partitioned_checkpoint<R, const D: usize, const DOF: usize, Mem, Sc>(
    identity: &PhysicsIdentity,
    levels: &[LevelTiles<'_, D, DOF, Mem, Sc>],
    path: &str,
    extras: &Metadata,
) -> Result<()>
where
    R: Regime<Sc, D>,
    Mem: MemorySpace,
    Sc: FieldScalar,
{
    write_partitioned_checkpoint_with_budget::<R, D, DOF, Mem, Sc>(
        identity,
        levels,
        path,
        extras,
        staging_budget_cells(),
    )
}

/// `write_partitioned_checkpoint` at an explicit staging budget in cells per slab.
pub fn write_partitioned_checkpoint_with_budget<R, const D: usize, const DOF: usize, Mem, Sc>(
    identity: &PhysicsIdentity,
    levels: &[LevelTiles<'_, D, DOF, Mem, Sc>],
    path: &str,
    extras: &Metadata,
    budget: usize,
) -> Result<()>
where
    R: Regime<Sc, D>,
    Mem: MemorySpace,
    Sc: FieldScalar,
{
    write_with::<R, D, DOF, Mem, Sc>(identity, levels, path, extras, budget, |_| Ok(()))
}

pub(super) fn write_with<R, const D: usize, const DOF: usize, Mem, Sc>(
    identity: &PhysicsIdentity,
    levels: &[LevelTiles<'_, D, DOF, Mem, Sc>],
    path: &str,
    extras: &Metadata,
    budget: usize,
    finish: impl FnOnce(&mut Hdf5Stream) -> Result<()>,
) -> Result<()>
where
    R: Regime<Sc, D>,
    Mem: MemorySpace,
    Sc: FieldScalar,
{
    let mut stream = CheckpointStream::open::<R, D, DOF, Mem, Sc>(
        identity, levels, path, extras, budget, None, None,
    )?;
    for (idx, level) in levels.iter().enumerate() {
        for tile in &level.tiles {
            let mut sink = |dataset_path: &str, start: &[usize], count: &[usize], data: &[Sc]| {
                stream.block(dataset_path, start, count, data)
            };
            owned_blocks::<R, D, DOF, Mem, Sc>(idx, tile, &level.grid, budget, &mut sink)?;
        }
    }
    finish(&mut stream.stream)?;
    stream.publish()
}

/// a checkpoint file being written: the temporary, its declared datasets, and the staging
/// budget. blocks arrive through `block`; the file takes its name at `publish` and the
/// temporary is removed if the stream is dropped before then.
pub struct CheckpointStream {
    stream: Hdf5Stream,
    budget: usize,
}

impl CheckpointStream {
    /// open the temporary at `path`, write the metadata tree, and declare every cell and face
    /// dataset at the global shape. `levels` supplies each level's grid and the authority
    /// tile (its first) for the clock, the physics identity, and the dataset list; the tiles
    /// listed need not cover the level. the authority carries the run's censuses, each tile
    /// holding the whole grid's samples, and writes them.
    pub fn open<R, const D: usize, const DOF: usize, Mem, Sc>(
        identity: &PhysicsIdentity,
        levels: &[LevelTiles<'_, D, DOF, Mem, Sc>],
        path: &str,
        extras: &Metadata,
        budget: usize,
        population: Option<&[symbi_sim_tracers::TracerSet<D>]>,
        continuous: Option<&[symbi_sim_tracers::ContinuousTracerSet<D, Mem>]>,
    ) -> Result<Self>
    where
        R: Regime<Sc, D>,
        Mem: MemorySpace,
        Sc: FieldScalar,
    {
        Self::open_as::<R, D, DOF, Mem, Sc>(
            identity, levels, path, extras, budget, population, continuous, false,
        )
    }

    /// `open` under the temporary name every worker of the run derives, each field dataset
    /// holding its file space from its declaration: the file `seal` hands to the workers that
    /// fill their own boxes.
    pub fn open_shared<R, const D: usize, const DOF: usize, Mem, Sc>(
        identity: &PhysicsIdentity,
        levels: &[LevelTiles<'_, D, DOF, Mem, Sc>],
        path: &str,
        extras: &Metadata,
        budget: usize,
        population: Option<&[symbi_sim_tracers::TracerSet<D>]>,
        continuous: Option<&[symbi_sim_tracers::ContinuousTracerSet<D, Mem>]>,
    ) -> Result<Self>
    where
        R: Regime<Sc, D>,
        Mem: MemorySpace,
        Sc: FieldScalar,
    {
        Self::open_as::<R, D, DOF, Mem, Sc>(
            identity, levels, path, extras, budget, population, continuous, true,
        )
    }

    /// close the file under its temporary name, its metadata written and its field datasets
    /// declared, for owner writers to fill.
    pub fn seal(self) -> Result<symbi_io::SealedFile> {
        self.stream.seal()
    }

    #[allow(clippy::too_many_arguments)]
    fn open_as<R, const D: usize, const DOF: usize, Mem, Sc>(
        identity: &PhysicsIdentity,
        levels: &[LevelTiles<'_, D, DOF, Mem, Sc>],
        path: &str,
        extras: &Metadata,
        budget: usize,
        population: Option<&[symbi_sim_tracers::TracerSet<D>]>,
        continuous: Option<&[symbi_sim_tracers::ContinuousTracerSet<D, Mem>]>,
        shared: bool,
    ) -> Result<Self>
    where
        R: Regime<Sc, D>,
        Mem: MemorySpace,
        Sc: FieldScalar,
    {
        if levels.is_empty()
            || levels
                .iter()
                .any(|l| l.tiles.is_empty() && l.header.is_none())
        {
            return Err(IoError::MissingPath(
                "hierarchy has no levels or a level has no tiles".into(),
            ));
        }
        #[cfg(feature = "gpu")]
        if Mem::IS_DEVICE_ACCESSIBLE {
            symbi_xpu::ctx_sync();
        }
        let authority = levels[0].template();
        let facts = mesh_facts(identity.geometry, authority.motion.a, &levels[0].grid);
        let mut root = Tree::new("")
            .with_attr("format_version", "2.0")
            .with_attr("symbi_version", "0.1.0");
        if let Some(tag) = conserved_densitization(authority) {
            root = root.with_attr(CONSERVED_DENSITIZATION_ATTR, tag);
        }
        root.push_group(build_metadata_group(identity, authority, &facts, extras));

        // the small per-level groups: mesh geometry, ownership, the face domains and the level clock.
        struct LevelSmall {
            mesh_cells: Vec<u64>,
            owned_start: Vec<i64>,
            owned_fin: Vec<i64>,
            face_domains: Vec<(Vec<i64>, Vec<i64>)>,
        }
        let smalls: Vec<LevelSmall> = levels
            .iter()
            .map(|level| {
                let grid = &level.grid;
                let faces = level.template().fields.mhd.as_ref().is_some_and(|m| {
                    m.bface_initialized
                        .load(std::sync::atomic::Ordering::Relaxed)
                });
                LevelSmall {
                    mesh_cells: (0..D).rev().map(|ax| grid.cells[ax] as u64).collect(),
                    owned_start: vec![0; D],
                    owned_fin: (0..D).rev().map(|ax| grid.cells[ax] as i64).collect(),
                    face_domains: if faces {
                        (0..D)
                            .map(|d| {
                                let start: Vec<i64> =
                                    (0..D).map(|ax| grid.interior_lo[ax] as i64).collect();
                                let fin: Vec<i64> = (0..D)
                                    .map(|ax| {
                                        grid.interior_lo[ax] as i64
                                            + grid.cells[ax] as i64
                                            + if ax == d { 1 } else { 0 }
                                    })
                                    .collect();
                                (start, fin)
                            })
                            .collect()
                    } else {
                        Vec::new()
                    },
                }
            })
            .collect();
        // the covered cells a level leaves out of the run-wide decisions, as an index box
        // (`CompositeOwnership::decision_excluded`), on a level that publishes NaN primitives for some of
        // them: a NaN primitive inside the box is a covered cell without an admissible recovery,
        // withheld on purpose. a level whose excluded cells all recover writes no box
        let unread_cores: Vec<Option<(Vec<i64>, Vec<i64>)>> = levels
            .iter()
            .map(|level| {
                let store = level.template();
                let withheld = store.has_unrecovered_excluded();
                store
                    .composite_ownership
                    .decision_excluded
                    .as_ref()
                    .filter(|_| withheld)
                    .map(|core| {
                        (
                            (0..D).map(|ax| core.spaces[ax].lo as i64).collect(),
                            (0..D).map(|ax| core.spaces[ax].hi as i64).collect(),
                        )
                    })
            })
            .collect();
        for (idx, ((level, small), unread_core)) in
            levels.iter().zip(&smalls).zip(&unread_cores).enumerate()
        {
            let sim = level.template();
            let (time, dt, iteration) = level.clock();
            let grid = &level.grid;
            let geometry_kind = identity.geometry;
            let mut geometry = Tree::new("geometry").with_attr("metric", coord_name(geometry_kind));
            for (slot, ax) in (0..D).rev().enumerate() {
                let scale = motion_axis_scale(geometry_kind, ax, D, sim.motion.a);
                let (start, end) = grid_face_range(grid, ax, scale);
                let (spacing_label, spacing_ratio) = match &grid.maps {
                    Some(maps) => match maps[ax] {
                        symbi_geometry::AxisMap::Uniform { .. } => ("linear", 1.0),
                        symbi_geometry::AxisMap::Log { .. } => ("log", 1.0),
                        symbi_geometry::AxisMap::Geometric { ratio, .. } => ("geometric", ratio),
                    },
                    None => ("linear", 1.0),
                };
                geometry.push_group(
                    Tree::new(format!("dim_{slot}"))
                        .with_attr("start", start)
                        .with_attr("end", end)
                        .with_attr("type", spacing_label)
                        .with_attr("ratio", spacing_ratio),
                );
            }
            let mesh = Tree::new("mesh")
                .with_attr("halo_width", grid.ng as u64)
                .with_dataset(Dataset::new(
                    "global_cells",
                    vec![D],
                    DataRef::U64(&small.mesh_cells),
                ))
                .with_group(geometry);
            let mut hydro = Tree::new("hydro").with_group(Tree::new("primitives"));
            if !small.face_domains.is_empty() {
                let mut magnetic = Tree::new("magnetic");
                for (d, (start, fin)) in small.face_domains.iter().enumerate() {
                    magnetic.push_group(
                        Tree::new(format!("B{}", d + 1)).with_group(
                            Tree::new("domain")
                                .with_dataset(Dataset::new("start", vec![D], DataRef::I64(start)))
                                .with_dataset(Dataset::new("fin", vec![D], DataRef::I64(fin))),
                        ),
                    );
                }
                hydro.push_group(magnetic);
            }
            let mut partition_0 = Tree::new("partition_0")
                .with_dataset(Dataset::new(
                    "owned_start",
                    vec![D],
                    DataRef::I64(&small.owned_start),
                ))
                .with_dataset(Dataset::new(
                    "owned_fin",
                    vec![D],
                    DataRef::I64(&small.owned_fin),
                ))
                .with_group(hydro);
            if let Some((start, fin)) = unread_core {
                partition_0.push_group(
                    Tree::new("unread_core")
                        .with_dataset(Dataset::new("start", vec![D], DataRef::I64(start)))
                        .with_dataset(Dataset::new("fin", vec![D], DataRef::I64(fin))),
                );
            }
            root.push_group(
                Tree::new(format!("level_{idx}"))
                    .with_attr("scale_factor_a", sim.motion.a)
                    .with_attr("scale_factor_adot", sim.motion.a_dot)
                    .with_attr("time", time)
                    .with_attr("dt", dt)
                    .with_attr("iteration", Attr::U64(iteration))
                    .with_group(mesh)
                    .with_group(partition_0)
                    .with_group(Tree::new("conserved")),
            );
        }
        // the sidecars every tile shares: the finest level's body state, the tiles' tracer union,
        // the continuous tracers, the body series, and the censuses.
        let finest_bodies = levels
            .iter()
            .filter_map(|l| l.template().immersed.as_ref())
            .last()
            .map(body_state_snap);
        let heat_name = slip_heat_dataset_name(authority.fields.cons.nrg_field().is_some());
        let _ = identity.has_energy;
        if let Some(bs) = finest_bodies.as_ref() {
            root.push_group(body_state_group::<D>(bs, heat_name));
        }
        // a level held whole writes its population in its own order; tiles combine theirs in id order.
        // a population gathered from every worker's tiles stands in for the tiles this file holds.
        let gathered = population.and_then(|sets| {
            let snaps: Vec<TracerSnap> = sets.iter().map(tracer_snap).collect();
            if snaps.len() == 1 {
                snaps.into_iter().next()
            } else {
                combine_tracer_snaps::<D>(snaps)
            }
        });
        let tracers = gathered.or_else(|| {
            let per_level: Vec<TracerSnap> = levels
                .iter()
                .filter_map(|l| {
                    let snaps: Vec<TracerSnap> = l
                        .tiles
                        .iter()
                        .filter_map(|t| t.state.tracers.as_ref().map(tracer_snap))
                        .collect();
                    if snaps.len() == 1 {
                        snaps.into_iter().next()
                    } else {
                        combine_tracer_snaps::<D>(snaps)
                    }
                })
                .collect();
            union_level_tracer_snaps::<D>(per_level)
        });
        if let Some(ts) = tracers.as_ref() {
            root.push_group(tracer_group::<D>(ts));
        }
        // a continuous population gathered from every worker's tiles stands in for this file's tiles
        let continuous = match continuous {
            Some(sets) => combine_continuous_tracer_snaps(sets.iter().map(continuous_tracer_snap)),
            None => combine_continuous_tracer_snaps(
                levels.iter().flat_map(|l| l.tiles.iter()).filter_map(|t| {
                    t.state
                        .continuous_tracers
                        .as_ref()
                        .map(continuous_tracer_snap)
                }),
            ),
        };
        if let Some(snap) = continuous.as_ref() {
            root.push_group(continuous_tracer_group::<D>(snap));
        }
        if let Some(im) = levels
            .iter()
            .filter_map(|l| l.template().immersed.as_ref())
            .find(|im| !im.history.is_empty())
        {
            let (n, nb) = (im.history.len(), im.history.n_bodies());
            root.push_group(
                Tree::new("body_diagnostics")
                    .with_attr("n_bodies", nb as u64)
                    .with_dataset(Dataset::new(
                        "time",
                        vec![n],
                        DataRef::F64(im.history.time()),
                    ))
                    .with_dataset(Dataset::new("dt", vec![n], DataRef::F64(im.history.dt())))
                    .with_dataset(Dataset::new(
                        "mass_delta",
                        vec![n, nb],
                        DataRef::F64(im.history.mass_delta()),
                    ))
                    .with_dataset(Dataset::new(
                        "energy_delta",
                        vec![n, nb],
                        DataRef::F64(im.history.energy_delta()),
                    ))
                    .with_dataset(Dataset::new(
                        "force",
                        vec![n, nb, D],
                        DataRef::F64(im.history.force()),
                    ))
                    .with_dataset(Dataset::new(
                        "force_normal",
                        vec![n, nb, D],
                        DataRef::F64(im.history.force_normal()),
                    ))
                    .with_dataset(Dataset::new(
                        "torque",
                        vec![n, nb, 3],
                        DataRef::F64(im.history.torque()),
                    )),
            );
        }
        for group in census_groups(authority) {
            root.push_group(group);
        }
        for group in census_schedule_groups(authority) {
            root.push_group(group);
        }

        let stream = if shared {
            Hdf5Stream::create_shared(Path::new(path))?
        } else {
            Hdf5Stream::create(Path::new(path))?
        };
        stream.write_tree(&root)?;
        for (idx, level) in levels.iter().enumerate() {
            let grid = &level.grid;
            let level_path = format!("level_{idx}");
            let cell_shape: Vec<usize> = (0..D)
                .rev()
                .map(|ax| grid.cells[ax] + 2 * grid.ng)
                .collect();
            let names = cell_datasets::<R, D, DOF, Mem, Sc>(level.template());
            for (group, name, _) in &names {
                let group_path = if group.is_empty() {
                    level_path.clone()
                } else {
                    format!("{level_path}/{group}")
                };
                stream.declare::<Sc>(&group_path, name, &cell_shape)?;
            }
            for d in 0..D {
                if level.template().fields.mhd.as_ref().is_some_and(|m| {
                    m.bface_initialized
                        .load(std::sync::atomic::Ordering::Relaxed)
                }) {
                    let face_shape: Vec<usize> = (0..D)
                        .rev()
                        .map(|ax| grid.cells[ax] + if ax == d { 1 } else { 0 })
                        .collect();
                    stream.declare::<Sc>(
                        &format!("{level_path}/partition_0/hydro/magnetic/B{}", d + 1),
                        "data",
                        &face_shape,
                    )?;
                }
            }
        }
        Ok(Self { stream, budget })
    }

    pub(crate) fn declare_step<Sc: FieldScalar>(
        &mut self,
        group: &str,
        name: &str,
        shape: &[usize],
    ) -> Result<()> {
        self.stream.declare::<Sc>(group, name, shape)
    }

    pub fn budget(&self) -> usize {
        self.budget
    }

    /// write one box of one dataset. `start` and `count` are in the file's storage order.
    pub fn block<Sc: FieldScalar>(
        &mut self,
        dataset_path: &str,
        start: &[usize],
        count: &[usize],
        data: &[Sc],
    ) -> Result<()> {
        if data.len() > self.budget {
            return Err(IoError::Backend(format!(
                "block of {} cells exceeds the staging budget of {}",
                data.len(),
                self.budget
            )));
        }
        self.stream.write_slab(dataset_path, start, count, data)
    }

    /// close and give the file its name.
    pub fn publish(self) -> Result<()> {
        self.stream.publish().map(|_| ())
    }
}
