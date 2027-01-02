// =============================================================================
// checkpoint.rs
//
// map simulation fields and metadata to the HDF5 schema in symbi-io.
// the root owns the single-grid entry points and the physics and mesh identifiers.
// streaming and partitioned restore use the same metadata and field precision.
//
// usage:
//   let metadata = read_checkpoint_meta(path)?;
// =============================================================================

mod body_restore;
mod body_snapshot;
#[cfg(test)]
mod body_tests;
mod census;
mod level_restore;
mod metadata;
#[cfg(test)]
mod partitioned_restart_tests;
mod partitioned_restore;
#[cfg(test)]
mod partitioned_tests;
#[cfg(test)]
mod partitioned_tests_support;
mod stream;
#[cfg(test)]
mod tests;
mod tiles;
mod tracer_restore;
mod tracer_snapshot;
mod validation;

pub use census::{check_census_state, restore_census_state};
pub use level_restore::{check_checkpoint_level, load_checkpoint_level};
pub use crate::state::spacetime_name;
pub use metadata::read_checkpoint_meta;
pub use partitioned_restore::{
    check_partitioned_level, checkpoint_field_precision, load_partitioned_level,
    partitioned_fields_pass, partitioned_level_pass, restore_partitioned_fields,
};
pub use stream::{
    CheckpointStream, write_partitioned_checkpoint, write_partitioned_checkpoint_with_budget,
};
pub use tiles::{
    GlobalGrid, LevelHeader, LevelTiles, TileView, dataset_paths, owned_block_count, owned_blocks,
    owned_cell_region, owned_face_region, staging_budget_cells, touches_domain_edges,
};
pub(crate) use tiles::{cell_datasets, chunk_region, slab_start_and_count};
pub use validation::{
    checkpoint_level_count, refuse_diagnostic, require_restartable,
    verify_checkpoint_level_geometry,
};

use crate::state::SimStateGeneric;
use metadata::regime_name;
use partitioned_restore::attr_of;
use std::path::Path;
use symbi_geometry::Metric;
use symbi_hydro::eos::Eos;
use symbi_hydro::regime::Regime;
use symbi_io::read_attrs;
use symbi_xpu::{ExecutionSpace, MemorySpace};

pub use symbi_io::{Attr, IoError, Metadata, Result};

pub use symbi_march::time_at_or_after;

// =============================================================================
// Snapshot — the materialized Vec<f64> buffers a write needs to borrow
// when building the Tree. one struct, holds every field's interior data,
// no copies during Tree construction.
// =============================================================================

/// visit every cell of `domain` in axis-0-fastest order (x varies fastest) — the on-disk
/// checkpoint layout, so numpy `arr.reshape((Nz, Ny, Nx))` puts physical x on the horizontal
/// `imshow` axis. gather (`extract_field`) and scatter (`restore_field`) must share this one
/// walk: if their orders diverge, a written-then-loaded D>=2 field comes back transposed.
pub(crate) fn for_each_cell_axis0<const D: usize>(
    domain: &symbi_algebra::Domain<D>,
    mut visit: impl FnMut([isize; D]),
) {
    let vol = domain.volume();
    let mut coord: [isize; D] = std::array::from_fn(|ax| domain.spaces[ax].lo);
    for _ in 0..vol {
        visit(coord);
        for ax in 0..D {
            coord[ax] += 1;
            if coord[ax] < domain.spaces[ax].hi {
                break;
            }
            coord[ax] = domain.spaces[ax].lo;
        }
    }
}

/// a scalar a run holds its fields in and a checkpoint stores them as: the run's field
/// precision. clocks, timesteps, receipts, bodies, tracers and metadata are double precision
/// under either.
pub trait FieldScalar:
    symbi_carrier::Scalar + symbi_algebra::OrderedNumeric + symbi_io::FieldElement
{
}

impl<T: symbi_carrier::Scalar + symbi_algebra::OrderedNumeric + symbi_io::FieldElement> FieldScalar
    for T
{
}

/// the metadata attribute naming the element type of a checkpoint's field datasets
pub const FIELD_PRECISION_ATTR: &str = "field_precision";

/// the metadata attribute naming the plane operator that evolved a checkpoint's state
pub const PLANE_OPERATOR_ATTR: &str = "plane_operator";

/// what a checkpoint records of the layout a plane operator belongs to
#[derive(Clone, Debug, PartialEq)]
pub struct StoredPlane {
    /// the recorded plane operator, absent on a file written without one
    pub operator: Option<String>,
    pub regime: String,
    pub coord_system: String,
    /// the plane of a two-dimensional cylindrical grid, "rz" or "rphi"
    pub cyl_plane: Option<String>,
    pub dimensions: u64,
    /// the momentum components the coarse level stores
    pub components: usize,
    /// the source revision of the build that wrote the file, where recorded
    pub build: Option<String>,
}

/// read the plane operator a checkpoint records and the layout it stores, from the metadata
/// attributes and the coarse level's momentum datasets
pub fn stored_plane(path: &str) -> std::result::Result<StoredPlane, String> {
    let file = Path::new(path);
    let attrs = read_attrs(file, "metadata").map_err(|e| format!("checkpoint '{path}': {e}"))?;
    let text = |name: &str| match attr_of(&attrs, name) {
        Some(Attr::Str(value)) => Some(value.clone()),
        _ => None,
    };
    let required = |name: &str| {
        text(name).ok_or_else(|| format!("checkpoint '{path}': metadata/{name} is absent"))
    };
    let dimensions = match attr_of(&attrs, "dimensions") {
        Some(Attr::U64(value)) => *value,
        _ => {
            return Err(format!(
                "checkpoint '{path}': metadata/dimensions is absent"
            ));
        }
    };
    Ok(StoredPlane {
        operator: text(PLANE_OPERATOR_ATTR),
        regime: required("regime")?,
        coord_system: required("coord_system")?,
        cyl_plane: text("cyl_plane"),
        dimensions,
        components: (1..=3)
            .filter(|k| symbi_io::dataset_dtype(file, &format!("level_0/conserved/m{k}")).is_ok())
            .count(),
        build: text("build_git_sha"),
    })
}

/// the global `/metadata` group — time/physics/scheme attrs (same across an AMR
/// hierarchy, so authored from the coarse level) + the coarse mesh datasets for
/// single-level readers.
/// the physics a checkpoint identifies its run by, read once from a state: the regime and its
/// closure, the equation of state's index, the isothermal sound speed when the closure has no
/// energy, and the coordinate chart. every tile of a decomposed run shares it.
#[derive(Clone, Debug)]
pub struct PhysicsIdentity {
    pub regime: &'static str,
    pub is_mhd: bool,
    pub is_relativistic: bool,
    pub has_energy: bool,
    pub gamma: f64,
    pub sound_speed: Option<f64>,
    pub geometry: symbi_geometry::Geometry,
    /// the plane of a two-dimensional cylindrical grid: "rz" (axisymmetric) or "rphi" (the
    /// disk), read from the grid-axis map; the chart family alone cannot tell them apart
    pub cyl_plane: Option<&'static str>,
    /// the tag of the plane operator the state evolves under, on a layout whose chart and
    /// plane labels leave its equations open: the predicate that selects the kernels gives it
    pub plane_operator: Option<&'static str>,
}

impl PhysicsIdentity {
    pub fn of<R, const D: usize, const DOF: usize, M, E, S, Mem, Sc>(
        sim: &SimStateGeneric<R, D, DOF, M, E, S, Mem, Sc>,
    ) -> Self
    where
        R: Regime<Sc, D>,
        M: Metric<Sc, D> + Copy,
        E: Eos<Sc>,
        S: ExecutionSpace,
        Mem: MemorySpace,
        Sc: FieldScalar,
    {
        let has_energy = sim.physics.regime.has_energy();
        Self {
            regime: regime_name(&sim.physics.regime),
            is_mhd: sim.physics.regime.is_mhd(),
            is_relativistic: sim.physics.regime.is_relativistic(),
            has_energy,
            // the closure's parameters enter the double-precision metadata here
            gamma: sim.physics.eos.gamma().to_f64(),
            sound_speed: (!has_energy).then(|| {
                sim.physics
                    .eos
                    .sound_speed(
                        symbi_hydro::quantity::Density(Sc::ONE),
                        symbi_hydro::quantity::Pressure(Sc::ONE),
                    )
                    .to_f64()
            }),
            geometry: sim.physics.metric.geometry(),
            cyl_plane: (sim.physics.metric.geometry() == symbi_geometry::Geometry::Cylindrical
                && D == 2)
                .then(|| if sim.geom.axes[1] == 1 { "rphi" } else { "rz" }),
            plane_operator: symbi_geometry::plane_operator(
                sim.physics.metric.geometry(),
                DOF,
                &sim.geom.axes,
            ),
        }
    }
}

/// the coarse level's mesh facts the metadata group records for single-level readers: interior
/// cell counts, physical cell widths and physical lower bounds per axis, all scaled by the
/// mesh motion.
pub struct MeshFacts {
    pub resolution: Vec<u64>,
    pub dx_phys: Vec<f64>,
    pub x_lo_phys: Vec<f64>,
}

/// the dataset naming the magnetic-slip heat by its fate under the run's closure: deposited in
/// the gas (adiabatic) or exported to the cooling bath (isothermal).
fn slip_heat_dataset_name(has_energy: bool) -> &'static str {
    if has_energy {
        "magnetic_slip_heating"
    } else {
        "exported_slip_heat"
    }
}

// =============================================================================
// public API: write_checkpoint / load_checkpoint / read_checkpoint_meta
// =============================================================================

/// write a checkpoint. typed `Metadata` carries naked typed values,
/// so there is no `to_string()` boilerplate at call sites:
///
/// ```ignore
/// let extras = Metadata::new()
///     .with("problem", "kepler")
///     .with("ring_r0", 1.0)
///     .with("gm",      gm);
/// write_checkpoint(&sim, "kepler_0001.h5", &extras)?;
/// ```
pub fn write_checkpoint<R, const D: usize, const DOF: usize, M, E, S, Mem, Sc>(
    sim: &SimStateGeneric<R, D, DOF, M, E, S, Mem, Sc>,
    path: &str,
    extras: &Metadata,
) -> Result<()>
where
    R: Regime<Sc, D, Energy = <R as Regime<Sc, DOF>>::Energy> + Regime<Sc, DOF>,
    M: Metric<Sc, D> + Metric<Sc, DOF> + Copy,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, D>>::Energy>,
    S: ExecutionSpace,
    Mem: MemorySpace,
    Sc: FieldScalar,
    <R as Regime<Sc, DOF>>::Cons: symbi_hydro::state::SeedableCons<Sc, DOF>,
    <R as Regime<Sc, DOF>>::Prim: symbi_hydro::state::PrimFromSlots<Sc, DOF>,
{
    write_hierarchy_checkpoint(&[sim], path, extras)
}

/// write one unrefined grid held by several tiles into one file: `tiles` pairs each tile with
/// the index of its first interior cell on `grid`, and the first tile authors the global
/// metadata. the file is the one `write_checkpoint` writes of the same grid held whole.
///
/// every tile's conserved halo is published as the conserved state of its halo primitives
/// (`prepare_checkpoint_halo`) and restored once the file is written.
pub fn write_tiled_checkpoint<R, const D: usize, const DOF: usize, M, E, S, Mem, Sc>(
    tiles: &[(&SimStateGeneric<R, D, DOF, M, E, S, Mem, Sc>, [isize; D])],
    grid: &GlobalGrid<D>,
    path: &str,
    extras: &Metadata,
) -> Result<()>
where
    R: Regime<Sc, D, Energy = <R as Regime<Sc, DOF>>::Energy> + Regime<Sc, DOF>,
    M: Metric<Sc, D> + Metric<Sc, DOF> + Copy,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, D>>::Energy>,
    S: ExecutionSpace,
    Mem: MemorySpace,
    Sc: FieldScalar,
    <R as Regime<Sc, DOF>>::Cons: symbi_hydro::state::SeedableCons<Sc, DOF>,
    <R as Regime<Sc, DOF>>::Prim: symbi_hydro::state::PrimFromSlots<Sc, DOF>,
{
    let saved: Vec<_> = tiles
        .iter()
        .map(|(s, _)| s.store.prepare_checkpoint_halo_with(&s.physics))
        .collect();
    let level = LevelTiles {
        tiles: tiles
            .iter()
            .map(|(s, offset)| TileView {
                state: &s.store,
                offset: *offset,
            })
            .collect(),
        grid: grid.clone(),
        header: None,
    };
    let written = write_partitioned_checkpoint::<R, D, DOF, Mem, Sc>(
        &PhysicsIdentity::of(tiles[0].0),
        &[level],
        path,
        extras,
    );
    for ((s, _), halo) in tiles.iter().zip(&saved) {
        s.store.restore_checkpoint_halo(halo);
    }
    written
}

/// read all components of an integrator dataset at their stored precision.
pub fn read_step_array<Sc: FieldScalar>(path: &str, name: &str, shape: &[usize]) -> Result<Vec<Sc>> {
    read_step_slab(path, name, shape, &vec![0; shape.len()], shape)
}

/// verify the global integrator shape before reading a tile at field precision.
pub fn read_step_slab<Sc: FieldScalar>(
    path: &str,
    name: &str,
    shape: &[usize],
    start: &[usize],
    count: &[usize],
) -> Result<Vec<Sc>> {
    let path = Path::new(path);
    let actual = symbi_io::dataset_shape(path, name)?;
    if actual != shape {
        return Err(IoError::ShapeMismatch {
            path: name.into(),
            expected: shape.to_vec(),
            actual,
        });
    }
    symbi_io::read_slab(path, name, start, count)
}

/// write every level of a hierarchy, each held whole by one state, into one file: `levels[0]`
/// is the coarse level and authors the global metadata.
///
/// every level's conserved halo is published as the conserved state of its halo primitives
/// (`prepare_checkpoint_halo`) and restored once the file is written.
pub fn write_hierarchy_checkpoint<R, const D: usize, const DOF: usize, M, E, S, Mem, Sc>(
    levels: &[&SimStateGeneric<R, D, DOF, M, E, S, Mem, Sc>],
    path: &str,
    extras: &Metadata,
) -> Result<()>
where
    R: Regime<Sc, D, Energy = <R as Regime<Sc, DOF>>::Energy> + Regime<Sc, DOF>,
    M: Metric<Sc, D> + Metric<Sc, DOF> + Copy,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, D>>::Energy>,
    S: ExecutionSpace,
    Mem: MemorySpace,
    Sc: FieldScalar,
    <R as Regime<Sc, DOF>>::Cons: symbi_hydro::state::SeedableCons<Sc, DOF>,
    <R as Regime<Sc, DOF>>::Prim: symbi_hydro::state::PrimFromSlots<Sc, DOF>,
{
    write_hierarchy_checkpoint_with(levels, path, extras, |_| Ok(()))
}

/// append integrator state to the same temporary file as the physical
/// fields. a failed append discards the temporary and restores the halos.
pub fn write_hierarchy_checkpoint_with<R, const D: usize, const DOF: usize, M, E, S, Mem, Sc>(
    levels: &[&SimStateGeneric<R, D, DOF, M, E, S, Mem, Sc>],
    path: &str,
    extras: &Metadata,
    finish: impl FnOnce(&mut symbi_io::Hdf5Stream) -> Result<()>,
) -> Result<()>
where
    R: Regime<Sc, D, Energy = <R as Regime<Sc, DOF>>::Energy> + Regime<Sc, DOF>,
    M: Metric<Sc, D> + Metric<Sc, DOF> + Copy,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, D>>::Energy>,
    S: ExecutionSpace,
    Mem: MemorySpace,
    Sc: FieldScalar,
    <R as Regime<Sc, DOF>>::Cons: symbi_hydro::state::SeedableCons<Sc, DOF>,
    <R as Regime<Sc, DOF>>::Prim: symbi_hydro::state::PrimFromSlots<Sc, DOF>,
{
    let saved: Vec<_> = levels
        .iter()
        .map(|s| s.store.prepare_checkpoint_halo_with(&s.physics))
        .collect();
    // an excluded covered cell without an admissible recovery is published with NaN primitives
    let withheld: Vec<_> = levels
        .iter()
        .map(|s| s.store.withhold_unrecovered_primitives())
        .collect();
    let tiles: Vec<LevelTiles<'_, D, DOF, Mem, Sc>> =
        levels.iter().map(|s| LevelTiles::whole(&s.store)).collect();
    let written = stream::write_with::<R, D, DOF, Mem, Sc>(
        &PhysicsIdentity::of(levels[0]),
        &tiles,
        path,
        extras,
        staging_budget_cells(),
        finish,
    );
    for ((s, halo), primitives) in levels.iter().zip(&saved).zip(&withheld) {
        s.store.restore_checkpoint_halo(halo);
        s.store.restore_withheld_primitives(primitives);
    }
    written
}

// =============================================================================
// CheckpointMeta — typed view of the metadata group, parsed once from the
// TreeBuf the read side returns.
// =============================================================================

#[derive(Clone, Debug)]
pub struct CheckpointMeta {
    pub time: f64,
    pub dt: f64,
    pub iteration: u64,
    pub gamma: f64,
    pub dimensions: u64,
    pub regime: String,
    pub coord_system: String,
}

/// a restart loader's pass over a checkpoint: `Check` reads and checks everything the load reads
/// and writes nothing; `Apply` performs the same reads and checks and writes the store. every
/// restart runs `Check` over every store it loads before any `Apply`, so a refused restart leaves
/// its stores as it found them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RestorePass {
    Check,
    Apply,
}

impl RestorePass {
    fn writes(self) -> bool {
        self == RestorePass::Apply
    }
}

/// load a checkpoint into an existing SimState. restores cons (and
/// prim if present, and bface if present) from disk; returns the typed
/// `CheckpointMeta` for the caller to consume time/iteration/etc.
pub fn load_checkpoint<R, const D: usize, const DOF: usize, M, E, S, Mem>(
    sim: &mut SimStateGeneric<R, D, DOF, M, E, S, Mem>,
    path: &str,
) -> Result<CheckpointMeta>
where
    R: Regime<f64, D>,
    M: Metric<f64, D> + Copy,
    E: Eos<f64>,
    S: ExecutionSpace,
    Mem: MemorySpace,
{
    load_checkpoint_level(sim, path, 0)
}
