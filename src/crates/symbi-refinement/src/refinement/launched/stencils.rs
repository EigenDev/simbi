// =============================================================================
// stencils.rs
//
// derive the receiving boxes and stencil extents for inter-level transfers.
//
// usage:
//   use super::stencils::prim_stencil_boxes;
// =============================================================================

use super::super::hierarchy::RATIO;
use symbi_sim::atlas::TileId;

/// the parent face stencil boxes of the fine level of root tile `tile`, in that tile's root
/// index space, derived from the partition and the patch alone as the hierarchy's builder
/// derives the fine level: its interior over the patch clipped to the tile at twice the
/// resolution; each side a coarse-fine boundary except where the clipped patch meets the
/// tile's physical boundary; a side on a cut the patch continues across takes its face halo
/// from the fine exchange. `None` for a tile the patch misses. every worker derives every
/// tile's boxes this way to compile the stencil plan; `Hierarchy::face_stencil_boxes` of a
/// held tile equals it
pub fn face_stencil_boxes_of_tile<const D: usize>(
    partition: &symbi_sim::decomp::Partition<D>,
    patch: [(usize, usize); D],
    tile: TileId,
) -> Option<[Option<symbi_algebra::Domain<D>>; D]> {
    face_stencil_boxes_of_level_tile(partition, patch, tile, true, [false; D])
}

/// `face_stencil_boxes_of_tile` on the partition of any level: `edges_physical` says whether the
/// partition's outer edges are the domain's walls (the root) or its patch's coarse-fine boundary (a
/// refined level parenting a nested one), and `spans` names the periodic axes the patch spans
/// whole, along which its level wraps (within a tile, or across the tiles at the seam) and takes
/// its face halo from its own wrap, as the builder's level does
pub fn face_stencil_boxes_of_level_tile<const D: usize>(
    partition: &symbi_sim::decomp::Partition<D>,
    patch: [(usize, usize); D],
    tile: TileId,
    edges_physical: bool,
    spans: [bool; D],
) -> Option<[Option<symbi_algebra::Domain<D>>; D]> {
    use symbi_algebra::{Domain, Space};
    use symbi_sim::state::{Boundaries, BoundaryType, axis_name};
    let counts = partition.counts();
    let tc = symbi_sim::decomp::unflatten(tile.0 as usize, counts);
    let ext = partition.tile_extents(tc);
    let lo: [usize; D] = std::array::from_fn(|a| patch[a].0.max(ext[a].0));
    let hi: [usize; D] = std::array::from_fn(|a| patch[a].1.min(ext[a].0 + ext[a].1));
    if (0..D).any(|a| hi[a] <= lo[a]) {
        return None;
    }
    let r = RATIO as isize;
    let interior = Domain::new(std::array::from_fn(|a| Space {
        name: axis_name(a),
        lo: (lo[a] - ext[a].0) as isize * r,
        hi: (hi[a] - ext[a].0) as isize * r,
    }));
    let boundaries = Boundaries(std::array::from_fn(|a| {
        let side = |at_tile_edge: bool, tile_is_domain_edge: bool, continues: bool| {
            if !at_tile_edge || continues {
                // a coarse-fine side, or a cut the patch continues across: the face halo comes
                // from the root lattice by prolongation, or from the fine exchange
                if at_tile_edge && continues {
                    BoundaryType::Outflow
                } else {
                    BoundaryType::CoarseFine
                }
            } else if tile_is_domain_edge && edges_physical {
                BoundaryType::Outflow
            } else {
                // the patch's real face on a cut: a coarse-fine side
                BoundaryType::CoarseFine
            }
        };
        [
            side(
                lo[a] == ext[a].0,
                tc[a] == 0,
                lo[a] > patch[a].0 || spans[a],
            ),
            side(
                hi[a] == ext[a].0 + ext[a].1,
                tc[a] + 1 == counts[a],
                hi[a] < patch[a].1 || spans[a],
            ),
        ]
    }));
    Some(super::super::transfer::face_stencil_boxes(
        &interior,
        &boundaries,
    ))
}

/// the parent prim stencil of the fine level of every tile of a partition, in whole-partition cell
/// indices, derived from the partition and the patch alone as the hierarchy's builder derives it:
/// a tile holding a real patch face on a cut, under a parent halo of `ng` cells shallower than the
/// prolongation reach of the fine level's `fine_ng` ghosts, holds the patch coverage grown by that
/// reach, past its allocation on those sides and clipped to it elsewhere; every other tile holds
/// none. every refined level carries one ghost cell more than the root, so a first level's
/// `fine_ng` is the root's `ng + 1` and a nested level's equals its parent's `ng`. `wraps` names the root axes
/// closed into a ring, where a cut domain face is a seam and a patch spanning the axis wraps across it.
/// `Hierarchy::prim_stencil` of a held tile equals its entry, in the tile's own index space
pub fn prim_stencil_boxes<const D: usize>(
    partition: &symbi_sim::decomp::Partition<D>,
    patch: [(usize, usize); D],
    ng: usize,
    fine_ng: usize,
    order: super::super::transfer::ProlongOrder,
    wraps: [bool; D],
) -> Vec<Option<[symbi_sim::atlas::Span; D]>> {
    use symbi_sim::atlas::Span;
    let counts = partition.counts();
    let reach = (fine_ng.div_ceil(RATIO) + order.ghost_width()) as isize;
    let cells: [usize; D] = std::array::from_fn(|a| {
        (0..counts[a])
            .map(|ii| {
                let mut tc = [0; D];
                tc[a] = ii;
                partition.tile_extents(tc)[a].1
            })
            .sum()
    });
    (0..partition.n_tiles())
        .map(|t| {
            let tc = symbi_sim::decomp::unflatten(t, counts);
            let ext = partition.tile_extents(tc);
            let lo: [isize; D] = std::array::from_fn(|a| patch[a].0.max(ext[a].0) as isize);
            let hi: [isize; D] =
                std::array::from_fn(|a| patch[a].1.min(ext[a].0 + ext[a].1) as isize);
            if (0..D).any(|a| hi[a] <= lo[a]) {
                return None;
            }
            let (tlo, thi): ([isize; D], [isize; D]) = (
                std::array::from_fn(|a| ext[a].0 as isize),
                std::array::from_fn(|a| (ext[a].0 + ext[a].1) as isize),
            );
            let donated: [[bool; 2]; D] = std::array::from_fn(|a| {
                let seams = wraps[a] && counts[a] > 1;
                let spans = wraps[a] && patch[a] == (0, cells[a]);
                let short = reach > ng as isize && !spans;
                [
                    short
                        && lo[a] == tlo[a]
                        && patch[a].0 as isize == tlo[a]
                        && (tc[a] > 0 || seams),
                    short
                        && hi[a] == thi[a]
                        && patch[a].1 as isize == thi[a]
                        && (tc[a] + 1 < counts[a] || seams),
                ]
            });
            if donated.iter().flatten().all(|&d| !d) {
                return None;
            }
            let g = ng as isize;
            Some(std::array::from_fn(|a| Span {
                lo: if donated[a][0] {
                    lo[a] - reach
                } else {
                    (lo[a] - reach).max(tlo[a] - g)
                },
                hi: if donated[a][1] {
                    hi[a] + reach
                } else {
                    (hi[a] + reach).min(thi[a] + g)
                },
            }))
        })
        .collect()
}

/// the receiving registers of root tile `tile` beside the patch, which it does not hold: the
/// patch box in the tile's root index space (clipped across the faces it does not sit beside)
/// and the patch faces on cuts it sits beside. `None` for a tile whose interior misses the
/// one-cell shell around the patch; a tile meeting the shell with no such face still carries
/// an empty register, whose recovery reconciles the corrected faces it receives
pub fn receiving_faces_of_tile<const D: usize>(
    partition: &symbi_sim::decomp::Partition<D>,
    patch: [(usize, usize); D],
    tile: TileId,
) -> Option<(symbi_algebra::Domain<D>, [[bool; 2]; D])> {
    use symbi_algebra::{Domain, Space};
    let ext = partition.tile_extents(symbi_sim::decomp::unflatten(
        tile.0 as usize,
        partition.counts(),
    ));
    let mut faces = [[false; 2]; D];
    for ax in 0..D {
        for side in 0..2 {
            let face_pos = if side == 0 { patch[ax].0 } else { patch[ax].1 };
            let beside = if side == 1 {
                ext[ax].0 == face_pos
            } else {
                ext[ax].0 + ext[ax].1 == face_pos
            };
            let across = (0..D).all(|aa| {
                aa == ax || (ext[aa].0 < patch[aa].1 && ext[aa].0 + ext[aa].1 > patch[aa].0)
            });
            faces[ax][side] = beside && across;
        }
    }
    let meets_shell = (0..D)
        .all(|a| ext[a].0 < patch[a].1 + 1 && ext[a].0 + ext[a].1 > patch[a].0.saturating_sub(1));
    if !faces.iter().flatten().any(|&f| f) && !meets_shell {
        return None;
    }
    let patch_local = Domain::new(std::array::from_fn(|a| {
        let origin = ext[a].0 as isize;
        let (lo, hi) = if faces[a].iter().any(|&f| f) {
            (patch[a].0 as isize - origin, patch[a].1 as isize - origin)
        } else {
            (
                patch[a].0.max(ext[a].0) as isize - origin,
                patch[a].1.min(ext[a].0 + ext[a].1) as isize - origin,
            )
        };
        Space {
            name: symbi_sim::state::axis_name(a),
            lo,
            hi,
        }
    }));
    Some((patch_local, faces))
}

/// the tile grids of the refined levels: entry `k` partitions level `k + 1`'s patch by the cuts
/// of the root falling inside it. `patches[0]` is the level-1 patch in root cells, `patches[k]`
/// the level-`k + 1` patch in level-`k` cells from the level-`k` patch's origin; every level
/// refines its parent by a ratio of two
pub fn nested_partitions<const D: usize>(
    root: &symbi_sim::decomp::Partition<D>,
    patches: &[[(usize, usize); D]],
) -> Result<Vec<symbi_sim::decomp::FinePartition<D>>, String> {
    let mut out: Vec<symbi_sim::decomp::FinePartition<D>> = Vec::with_capacity(patches.len());
    for patch in patches {
        let parent = out.last().map_or(root, |f| &f.partition);
        out.push(symbi_sim::decomp::FinePartition::of(parent, *patch, 2)?);
    }
    Ok(out)
}

/// root tile `root_tile`'s tile on refined level `level` (>= 1) and that tile's index frame: its
/// id in `fine[level - 1]`'s partition and the level index (whole-grid level index less the root
/// tile's origin times `2^level`) of its first interior cell. `None` for a root tile holding no
/// part of the level. `fine` is `nested_partitions(root, patches)`
pub fn nested_tile_of<const D: usize>(
    root: &symbi_sim::decomp::Partition<D>,
    fine: &[symbi_sim::decomp::FinePartition<D>],
    patches: &[[(usize, usize); D]],
    root_tile: TileId,
    level: usize,
) -> Option<(TileId, [isize; D])> {
    use symbi_sim::decomp::{flatten, unflatten};
    let root_tc = unflatten(root_tile.0 as usize, root.counts());
    let mut tc = root_tc;
    for f in &fine[..level] {
        tc = f.fine_tile_of(tc)?;
    }
    let part = &fine[level - 1].partition;
    // the level-`level` patch's whole-grid origin: each level doubles its parent's index and adds
    // its patch's offset in the parent's cells
    let origin: [isize; D] = std::array::from_fn(|a| {
        patches[..level]
            .iter()
            .fold(0isize, |o, p| 2 * (o + p[a].0 as isize))
    });
    let ext = part.tile_extents(tc);
    let root_ext = root.tile_extents(root_tc);
    let frame = std::array::from_fn(|a| {
        origin[a] + ext[a].0 as isize - ((root_ext[a].0 as isize) << level)
    });
    Some((TileId(flatten(tc, part.counts()) as u32), frame))
}

/// the receiving register of root tile `root_tile` on refined level `level` (>= 1), which it
/// holds while holding none of level `level + 1`: the level-`level + 1` patch box in the tile's
/// own level-`level` index frame (`nested_tile_of`) and the patch faces on cuts of level `level`
/// it sits beside. `None` for a tile holding no part of level `level` or beside no such face.
/// `fine` is `nested_partitions(root, patches)`
pub fn nested_receiving_faces_of_tile<const D: usize>(
    root: &symbi_sim::decomp::Partition<D>,
    fine: &[symbi_sim::decomp::FinePartition<D>],
    patches: &[[(usize, usize); D]],
    root_tile: TileId,
    level: usize,
) -> Option<(symbi_algebra::Domain<D>, [[bool; 2]; D])> {
    assert!(
        level >= 1 && level < patches.len(),
        "a nested receiving register lies on a refined level with a finer patch"
    );
    let (tile, frame) = nested_tile_of(root, fine, patches, root_tile, level)?;
    let part = &fine[level - 1].partition;
    let (patch_local, faces) = receiving_faces_of_tile(part, patches[level], tile)?;
    if !faces.iter().flatten().any(|&f| f) {
        return None;
    }
    // from the tile's partition-local cells to its own level frame
    let shifted = symbi_algebra::Domain::new(std::array::from_fn(|a| symbi_algebra::Space {
        name: patch_local.spaces[a].name,
        lo: patch_local.spaces[a].lo + frame[a],
        hi: patch_local.spaces[a].hi + frame[a],
    }));
    Some((shifted, faces))
}
