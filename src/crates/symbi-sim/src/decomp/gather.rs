// =============================================================================
// gather.rs
//
// assemble whole-grid cells, tracers and staggered faces from the interiors of tiles.
//
// usage:
//   gather_faces(global, tiles, counts);
// =============================================================================

use super::{HaloTransport, LocalCopy, Partition, unflatten};
use crate::state::FieldStore;
use symbi_grid::Field;
use symbi_xpu::MemorySpace;

/// every per-cell data component a checkpoint needs: the conserved set (den, momentum, energy)
/// plus the primitives (rho, velocity, pressure), and -- for MHD -- the cell-centered B `bcell`
/// (the checkpoint writer reads it for both the `mag` conserved slot and the `bcell` primitive).
/// used by `gather_interiors` to reassemble a decomposed run into one global store for output --
/// the gathered global then writes through the existing single-grid checkpoint path unchanged.
/// the staggered `bface` lives on a face domain, so it is gathered separately
/// by `gather_faces`. the cell-centered set is derived from the store's populated slots
/// (`ConsFields::exchange_fields` + `PrimFields::exchange_fields`), so an optional field like the
/// passive scalar rides along automatically and no hand-listed set can drop it. hydro/iso stores
/// have no `mhd`, so the bcell tail is empty there; global and tiles share a regime and dye opt-in,
/// so both lists align component-for-component.
fn data_fields<const D: usize, const DOF: usize, M: MemorySpace>(
    store: &FieldStore<D, DOF, M>,
) -> Vec<&Field<f64, D, M>> {
    let mut fields = store.fields.cons.exchange_fields();
    fields.extend(store.fields.prim.exchange_fields());
    if let Some(mhd) = store.fields.mhd.as_ref() {
        fields.extend(mhd.bcell.b.iter());
    }
    fields
}

/// reassemble a decomposed run into one full-size `global` store: copy each tile's interior
/// (cons + prim) into the matching sub-box of `global`. the inverse of the
/// tile build's IC scatter; the gathered `global` is then written by the existing single-grid
/// checkpoint writer, so decomposed output is byte-identical in format to a single-device run.
///
/// `tiles` are in flat tile order (matching `flatten`); `counts` is the per-axis tile grid.
/// each tile holds `global_interior / counts` cells per axis. the per-field copy reuses the
/// proven `LocalCopy` cell-walk (host-side over managed memory; the caller drains the devices
/// first), so the gather shares the exchange's tested index arithmetic.
pub fn gather_interiors<const D: usize, const DOF: usize, M: MemorySpace>(
    global: &FieldStore<D, DOF, M>,
    tiles: &[&FieldStore<D, DOF, M>],
    counts: [usize; D],
) {
    let gint = &global.geom.interior;
    // the tile extents come from the tiles' own interior sizes, so a ragged tile grid
    // gathers as correctly as a uniform one and a tiling that fails to cover the global
    // interior fails loudly here.
    let partition = Partition::from_tile_sizes(
        std::array::from_fn(|ax| gint.spaces[ax].size()),
        counts,
        |flat, ax| tiles[flat].geom.interior.spaces[ax].size(),
    )
    .expect("gather_interiors: the tiles tile the global interior");
    let glo: [isize; D] = std::array::from_fn(|ax| gint.spaces[ax].lo);

    for (flat, tile) in tiles.iter().enumerate() {
        let tc = unflatten(flat, counts);
        let src_region = tile.geom.interior.clone();
        // the sub-box of the global interior this tile owns (global coords).
        let mut dst_region = global.geom.interior.clone();
        for ax in 0..D {
            let (start, size) = partition.tile_range(ax, tc[ax]);
            let lo = glo[ax] + start as isize;
            dst_region = dst_region.slab(ax, (lo, lo + size as isize));
        }
        for (gf, tf) in data_fields(global).into_iter().zip(data_fields(tile)) {
            LocalCopy.copy_region(tf, &src_region, gf, &dst_region, 0, 0);
        }
    }
}

/// gather the staggered face-normal B `bface[d]` from every tile into `global` (MHD only). the
/// cell gather (`gather_interiors`) cannot carry `bface`: each axis-`d` face field lives on the
/// interior face domain (cells extended +1 on `d`). for each tile and axis,
/// copy the tile's interior face box into the matching sub-box of the global face domain. the
/// shared internal face (a tile's hi-`d` face == its neighbor's lo-`d` face) is written by both
/// neighbors from CT-consistent (bit-identical) values, so the overwrite is harmless. no-op when
/// the store carries no `mhd` fields (hydro/iso), so the shared run loop calls it unconditionally.
/// reassemble the decomposed tracer population into `global.tracers` for output: union every
/// tile's set, sorted by id, so the checkpoint's tracer order is identical to a single-grid run
/// (ids are the stable identity; tile membership is a decomposition detail). no-op when the run
/// carries no tracers.
pub fn gather_tracers<const D: usize, const DOF: usize, M: MemorySpace>(
    global: &mut FieldStore<D, DOF, M, f64>,
    tiles: &[&FieldStore<D, DOF, M>],
) {
    let Some(g) = global.tracers.as_mut() else {
        return;
    };
    g.x.clear();
    g.id.clear();
    g.cohort.clear();
    g.flags.clear();
    g.owner.clear();
    g.step_owner.clear();
    g.step_flags.clear();
    g.next_id = 0;
    g.injection_remainder = 0.0;
    for t in tiles {
        if let Some(tr) = t.tracers.as_ref() {
            g.x.extend_from_slice(&tr.x);
            g.id.extend_from_slice(&tr.id);
            g.cohort.extend_from_slice(&tr.cohort);
            g.flags.extend_from_slice(&tr.flags);
            g.owner.extend_from_slice(&tr.owner);
            g.step_owner.extend_from_slice(&tr.step_owner);
            g.step_flags.extend_from_slice(&tr.step_flags);
            g.weight = tr.weight;
            g.run_seed = tr.run_seed;
            g.next_id = g.next_id.max(tr.next_id);
            g.injection_remainder += tr.injection_remainder;
        }
    }
    // stable id order: build the permutation, apply to each SoA column.
    let mut perm: Vec<usize> = (0..g.id.len()).collect();
    perm.sort_by_key(|&i| g.id[i]);
    g.x = perm.iter().map(|&i| g.x[i]).collect();
    g.id = perm.iter().map(|&i| g.id[i]).collect();
    g.cohort = perm.iter().map(|&i| g.cohort[i]).collect();
    g.flags = perm.iter().map(|&i| g.flags[i]).collect();
    g.owner = perm.iter().map(|&i| g.owner[i]).collect();
    g.step_owner = perm.iter().map(|&i| g.step_owner[i]).collect();
    g.step_flags = perm.iter().map(|&i| g.step_flags[i]).collect();
}

pub fn gather_faces<const D: usize, const DOF: usize, M: MemorySpace>(
    global: &FieldStore<D, DOF, M>,
    tiles: &[&FieldStore<D, DOF, M>],
    counts: [usize; D],
) {
    let Some(gmhd) = global.fields.mhd.as_ref() else {
        return;
    };
    let gint = &global.geom.interior;
    // the tile extents come from the tiles' own interior sizes (see gather_interiors).
    let partition = Partition::from_tile_sizes(
        std::array::from_fn(|ax| gint.spaces[ax].size()),
        counts,
        |flat, ax| tiles[flat].geom.interior.spaces[ax].size(),
    )
    .expect("gather_faces: the tiles tile the global interior");
    let glo: [isize; D] = std::array::from_fn(|ax| gint.spaces[ax].lo);

    for (flat, tile) in tiles.iter().enumerate() {
        let Some(tmhd) = tile.fields.mhd.as_ref() else {
            continue;
        };
        let tc = unflatten(flat, counts);
        let tint = &tile.geom.interior;
        for d in 0..D {
            // the tile's interior face domain on axis d (interior extended +1 on d) -> the
            // matching sub-box of the global interior face domain (same extension).
            let src = tint.extend(d, 0, 1);
            let mut dst = gint.extend(d, 0, 1);
            for ax in 0..D {
                let (start, size) = partition.tile_range(ax, tc[ax]);
                let lo = glo[ax] + start as isize;
                let hi = lo + size as isize + if ax == d { 1 } else { 0 };
                dst = dst.slab(ax, (lo, hi));
            }
            LocalCopy.copy_region(&tmhd.bface[d], &src, &gmhd.bface[d], &dst, 0, 0);
        }
    }
}
