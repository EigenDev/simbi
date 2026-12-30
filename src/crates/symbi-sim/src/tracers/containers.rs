// =============================================================================
// containers.rs
//
// encode reservoir and cell ownership and recover the display position of a cell
// tracer.
//
// usage:
//   use crate::tracers::cell_container_id;
// =============================================================================

use super::TransportLayout;
use crate::state::FieldStore;
use symbi_xpu::MemorySpace;

const EXTERIOR_BIT: u64 = 1 << 63;

const ACCRETION_RESERVOIR_ID: u64 = 1 << 62;

const BODY_ACCRETION_BIT: u64 = 1 << 61;

const MATERIAL_REMOVAL_RESERVOIR_ID: u64 = (1 << 62) | 1;

const CELL_LEVEL_SHIFT: u32 = 56;

const CELL_LEVEL_MASK: u64 = 0x3f << CELL_LEVEL_SHIFT;

const CELL_LINEAR_MASK: u64 = (1 << CELL_LEVEL_SHIFT) - 1;

pub const ACCRETION_RESERVOIR: crate::mass_transport::ContainerId =
    crate::mass_transport::ContainerId(ACCRETION_RESERVOIR_ID);

pub const MATERIAL_REMOVAL_RESERVOIR: crate::mass_transport::ContainerId =
    crate::mass_transport::ContainerId(MATERIAL_REMOVAL_RESERVOIR_ID);

pub fn body_accretion_reservoir(body: usize) -> crate::mass_transport::ContainerId {
    crate::mass_transport::ContainerId(ACCRETION_RESERVOIR_ID | BODY_ACCRETION_BIT | body as u64)
}

pub fn accretion_reservoir_body(container: crate::mass_transport::ContainerId) -> Option<usize> {
    let prefix = ACCRETION_RESERVOIR_ID | BODY_ACCRETION_BIT;
    ((container.0 & prefix) == prefix).then_some((container.0 & (BODY_ACCRETION_BIT - 1)) as usize)
}

pub fn is_accretion_reservoir(container: crate::mass_transport::ContainerId) -> bool {
    container == ACCRETION_RESERVOIR || accretion_reservoir_body(container).is_some()
}

pub(super) fn is_exterior(container: crate::mass_transport::ContainerId) -> bool {
    container.0 & EXTERIOR_BIT != 0
}

pub(super) fn exterior_container(axis: usize, high: bool) -> crate::mass_transport::ContainerId {
    crate::mass_transport::ContainerId(EXTERIOR_BIT | ((axis as u64) << 1) | high as u64)
}

pub fn cell_container_id(linear: usize, level: u8) -> crate::mass_transport::ContainerId {
    assert!(level < 64, "tracer refinement level {level} exceeds 63");
    assert!(
        linear as u64 <= CELL_LINEAR_MASK,
        "tracer cell index {linear} exceeds the 56-bit cell-address space"
    );
    crate::mass_transport::ContainerId(((level as u64) << CELL_LEVEL_SHIFT) | linear as u64)
}

pub fn cell_container_address(
    container: crate::mass_transport::ContainerId,
) -> Option<(u8, usize)> {
    if container.0 & (EXTERIOR_BIT | ACCRETION_RESERVOIR_ID) != 0 {
        return None;
    }
    let level = ((container.0 & CELL_LEVEL_MASK) >> CELL_LEVEL_SHIFT) as u8;
    let linear = (container.0 & CELL_LINEAR_MASK) as usize;
    Some((level, linear))
}

pub fn refresh_derived_positions_store<
    const D: usize,
    const DOF: usize,
    M,
    Mem,
    Sc: symbi_carrier::Scalar + symbi_algebra::OrderedNumeric,
>(
    sim: &mut FieldStore<D, DOF, Mem, Sc>,
    geometry: &symbi_geometry::BlockGeometry<M, Sc, D>,
    layout: TransportLayout<D>,
) where
    M: symbi_geometry::Metric<Sc, D> + Copy,
    Mem: MemorySpace,
{
    let interior = sim.geom.interior.clone();
    let Some(tracers) = sim.tracers.as_mut() else {
        return;
    };
    for (ii, &owner) in tracers.owner.iter().enumerate() {
        let Some(coord) = container_cell(owner, &interior, layout) else {
            continue;
        };
        let center = geometry.centroid(coord);
        let mut position: [f64; D] = std::array::from_fn(|dd| center[dd].to_f64());
        if sim.motion.homologous {
            for value in &mut position {
                *value *= sim.motion.a;
            }
        } else if D > 0 {
            position[0] += sim.motion.a_dot * sim.time;
        }
        tracers.x[ii] = position;
    }
}

/// the ordinal of an interior cell in the domain's own iteration order, which walks the
/// last axis fastest. this indexes arrays built by collecting over `interior.iter()`,
/// such as the pre-step density an accretion receipt is measured against. the container
/// address of the same cell runs the first axis fastest and is a different number.
pub(super) fn interior_ordinal<const D: usize>(
    coord: [isize; D],
    interior: &symbi_algebra::Domain<D>,
) -> usize {
    let mut ordinal = 0usize;
    for dd in 0..D {
        ordinal =
            ordinal * interior.spaces[dd].size() + (coord[dd] - interior.spaces[dd].lo) as usize;
    }
    ordinal
}

/// the container address of an interior cell: its global index with the first axis
/// running fastest, tagged with the refinement level. this is the one place the address
/// is formed, so seeding, transport and the derived position all name the same cell.
/// `container_cell` inverts it.
pub(super) fn cell_container<const D: usize>(
    coord: [isize; D],
    domain: &symbi_algebra::Domain<D>,
    layout: TransportLayout<D>,
) -> crate::mass_transport::ContainerId {
    let global: [usize; D] = std::array::from_fn(|dd| {
        layout.tile_offset[dd] + (coord[dd] - domain.spaces[dd].lo) as usize
    });
    cell_container_id(cell_address(global, layout.global_cells), layout.level)
}

/// the linear address of a global cell with the first axis running fastest. `cell_container`
/// forms it from a tile-local coordinate; a caller already holding global indices uses this
/// directly and tags the level with `cell_container_id`.
pub fn cell_address<const D: usize>(cell: [usize; D], cells: [usize; D]) -> usize {
    let mut linear = 0usize;
    let mut stride = 1usize;
    for dd in 0..D {
        linear += cell[dd] * stride;
        stride *= cells[dd];
    }
    linear
}

pub(super) fn container_cell<const D: usize>(
    container: crate::mass_transport::ContainerId,
    domain: &symbi_algebra::Domain<D>,
    layout: TransportLayout<D>,
) -> Option<[isize; D]> {
    let (level, mut linear) = cell_container_address(container)?;
    if level != layout.level {
        return None;
    }
    let global: [usize; D] = std::array::from_fn(|dd| {
        let index = linear % layout.global_cells[dd];
        linear /= layout.global_cells[dd];
        index
    });
    let local: [isize; D] = std::array::from_fn(|dd| {
        global[dd] as isize - layout.tile_offset[dd] as isize + domain.spaces[dd].lo
    });
    domain.contains(local).then_some(local)
}

pub(super) fn face_destination<const D: usize>(
    coord: [isize; D],
    axis: usize,
    high: bool,
    domain: &symbi_algebra::Domain<D>,
    boundaries: &crate::state::Boundaries<D>,
    layout: TransportLayout<D>,
) -> crate::mass_transport::ContainerId {
    let local: [usize; D] = std::array::from_fn(|dd| (coord[dd] - domain.spaces[dd].lo) as usize);
    let mut global: [isize; D] =
        std::array::from_fn(|dd| (layout.tile_offset[dd] + local[dd]) as isize);
    global[axis] += if high { 1 } else { -1 };
    let address = |cell: [isize; D]| {
        cell_container_id(
            cell_address(
                std::array::from_fn(|dd| cell[dd] as usize),
                layout.global_cells,
            ),
            layout.level,
        )
    };
    if global[axis] >= 0 && global[axis] < layout.global_cells[axis] as isize {
        return address(global);
    }
    // a wrapping axis sends mass leaving the grid to the far end, whether the tile spells that
    // out on its own face or carries a cut there because the exchange fills it.
    let periodic = layout.wraps[axis]
        || boundaries.0[axis][high as usize] == crate::state::BoundaryType::Periodic;
    match if periodic {
        crate::state::BoundaryType::Periodic
    } else {
        boundaries.0[axis][high as usize]
    } {
        crate::state::BoundaryType::Periodic => {
            global[axis] = if high {
                0
            } else {
                layout.global_cells[axis] as isize - 1
            };
            address(global)
        }
        crate::state::BoundaryType::Reflect | crate::state::BoundaryType::Axis => {
            cell_container(coord, domain, layout)
        }
        crate::state::BoundaryType::CoarseFine => cell_container(coord, domain, layout),
        _ => exterior_container(axis, high),
    }
}
