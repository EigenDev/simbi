// =============================================================================
// step.rs
//
// stream the integrator's cell history alongside the conservative fields.
// spatial boxes use global level coordinates and a trailing component axis.
//
// usage:
//   distributed_checkpoint_with_step(fabric, plans, identity, levels, Some(&field), request)
// =============================================================================

use super::{BlockScalar, CheckpointStream, GlobalGrid, LevelTiles, Regime};
use crate::checkpoint::{
    TileView, chunk_region, dataset_paths, for_each_cell_axis0, owned_blocks, slab_start_and_count,
};
use crate::state::FieldStore;
use symbi_io::IoError;
use symbi_xpu::MemorySpace;

/// history of one completed step. the callback receives the level, global
/// cell coordinates and space for exactly one row of components.
pub struct StepField<'a, const D: usize, Sc> {
    pub name: &'a str,
    pub width: usize,
    pub read: &'a dyn Fn(usize, [isize; D], &mut [Sc]),
}

pub(super) fn declare<const D: usize, const DOF: usize, Mem: MemorySpace, Sc: BlockScalar>(
    mut stream: CheckpointStream,
    levels: &[LevelTiles<'_, D, DOF, Mem, Sc>],
    step: Option<&StepField<'_, D, Sc>>,
) -> Result<CheckpointStream, IoError> {
    if let Some(field) = step {
        for (ll, level) in levels.iter().enumerate() {
            let mut shape: Vec<_> = level.grid.cells.iter().rev().copied().collect();
            shape.push(field.width);
            stream.declare_step::<Sc>(&format!("level_{ll}"), field.name, &shape)?;
        }
    }
    Ok(stream)
}

pub(super) fn paths<
    R: Regime<Sc, D>,
    const D: usize,
    const DOF: usize,
    Mem: MemorySpace,
    Sc: BlockScalar,
>(
    ll: usize,
    state: &FieldStore<D, DOF, Mem, Sc>,
    step: Option<&StepField<'_, D, Sc>>,
) -> Vec<String> {
    let mut names = dataset_paths::<R, D, DOF, Mem, _>(ll, state);
    if let Some(field) = step {
        names.push(format!("level_{ll}/{}", field.name));
    }
    names
}

pub(super) fn blocks<
    R: Regime<Sc, D>,
    const D: usize,
    const DOF: usize,
    Mem: MemorySpace,
    Sc: BlockScalar,
>(
    ll: usize,
    view: &TileView<'_, D, DOF, Mem, Sc>,
    grid: &GlobalGrid<D>,
    step: Option<&StepField<'_, D, Sc>>,
    budget: usize,
    sink: &mut dyn FnMut(&str, &[usize], &[usize], &[Sc]) -> Result<(), IoError>,
) -> Result<(), IoError> {
    owned_blocks::<R, D, DOF, Mem, _>(ll, view, grid, budget, sink)?;
    let Some(field) = step else { return Ok(()) };
    let interior = &view.state.geom.interior;
    let global = |ax: usize, cell: isize| cell + view.offset[ax] - interior.spaces[ax].lo;
    let file = |ax, cell| (global(ax, cell) - grid.interior_lo[ax]) as usize;
    let path = format!("level_{ll}/{}", field.name);
    let mut data = Vec::new();
    for chunk in chunk_region(interior, budget / field.width) {
        data.clear();
        for_each_cell_axis0(&chunk, |cell| {
            let coords = std::array::from_fn(|ax| global(ax, cell[ax]));
            let base = data.len();
            data.resize(base + field.width, Sc::ZERO);
            (field.read)(ll, coords, &mut data[base..]);
        });
        let (start, count) = slab_start_and_count(&chunk, &file);
        sink(&path, &start, &count, &data)?;
    }
    Ok(())
}
