// =============================================================================
// interfaces.rs
//
// match interface flux contributions to corrected faces.
//
// usage:
//   cargo check -p symbi-sim
// =============================================================================

use super::{
    AxisPhase, CutFace, Digest, ExchangePlan, FieldLayout, FieldSchema, Partition, PlanError,
    Span, TileId, TileLayout, Topology, Transfer, TransferId, flatten, unflatten, volume,
};

impl<const D: usize> ExchangePlan<D> {

    /// the plan of the flux-register contributions of one refined patch of ratio 2 under a
    /// root partition: for every real face of `patch` (root cell ranges per axis) that lies
    /// on a cut, one transfer per register component from the tile holding the fine faces
    /// (the coverage ends at its interior boundary) to the neighbor across the cut, which
    /// holds the corrected coarse cell. the fields are the register slabs themselves,
    /// `2 * D * n_comp` per tile in `(2 * ax + side) * n_comp + comp` order: the contributing
    /// face on the sender, the inbox on the owner, both one cell thick along the face's axis
    /// and the patch's extent clipped to the tile across it, in the tile's root index space.
    /// a plan with no transfer means no patch face lies on a cut.
    pub fn flux_contributions(
        partition: &Partition<D>,
        topology: &Topology<D>,
        patch: [(usize, usize); D],
        ng: usize,
        n_comp: usize,
    ) -> Result<Self, PlanError> {
        Self::flux_contributions_shifted(partition, topology, patch, ng, n_comp, &|_| [0; D])
    }

    /// `flux_contributions` for tiles whose stores index their cells from `interior_lo(tile)` in
    /// place of zero: a refined parent level, whose tiles live in their own parents' index frames.
    /// `patch` is the finer patch in the level's cells from the partition's origin
    pub fn flux_contributions_shifted(
        partition: &Partition<D>,
        topology: &Topology<D>,
        patch: [(usize, usize); D],
        ng: usize,
        n_comp: usize,
        interior_lo: &dyn Fn(TileId) -> [isize; D],
    ) -> Result<Self, PlanError> {
        let counts = partition.counts();
        let n_tiles = partition.n_tiles();
        let tiles: Vec<TileLayout<D>> =
            (0..n_tiles).map(|t| TileLayout::of_partition(partition, TileId(t as u32), ng).shifted(interior_lo(TileId(t as u32)))).collect();
        let mut schema = FieldSchema::new();
        for idx in 0..2 * D {
            for comp in 0..n_comp {
                schema = schema.cell(&format!("register_{idx}_{comp}"));
            }
        }
        let empty = FieldLayout { interior: [Span { lo: 0, hi: 0 }; D], allocated: [Span { lo: 0, hi: 0 }; D], halo: [0; D] };
        let mut fields: Vec<Vec<FieldLayout<D>>> = vec![vec![empty; 2 * D * n_comp]; n_tiles];
        let mut axes: Vec<AxisPhase<D>> = (0..D).map(|ax| AxisPhase { axis: ax as u8, transfers: Vec::new() }).collect();
        let mut next = 0u32;
        for ax in 0..D {
            for side in 0..2 {
                let face_pos = if side == 0 { patch[ax].0 } else { patch[ax].1 };
                for src in 0..n_tiles {
                    let tc = unflatten(src, counts);
                    let ext = partition.tile_extents(tc);
                    // the sender: its interior ends at the patch's face on this side and it
                    // covers part of the patch across the face
                    let ends_at_face = if side == 0 { ext[ax].0 == face_pos } else { ext[ax].0 + ext[ax].1 == face_pos };
                    let covers = (0..D).all(|aa| ext[aa].0 < patch[aa].1 && ext[aa].0 + ext[aa].1 > patch[aa].0);
                    let neighbor_exists = if side == 0 { tc[ax] > 0 } else { tc[ax] + 1 < counts[ax] };
                    if !(ends_at_face && covers && neighbor_exists) {
                        continue;
                    }
                    let mut ntc = tc;
                    ntc[ax] = if side == 0 { tc[ax] - 1 } else { tc[ax] + 1 };
                    let dst = flatten(ntc, counts);
                    let dst_ext = partition.tile_extents(ntc);
                    // the slab across the face: the patch clipped to the tile's extent, which the
                    // neighbor shares on every transverse axis
                    let slab = |tile_ext: [(usize, usize); D], along: isize| -> [Span; D] {
                        std::array::from_fn(|aa| {
                            if aa == ax {
                                Span { lo: along, hi: along + 1 }
                            } else {
                                let lo = patch[aa].0.max(tile_ext[aa].0) as isize - tile_ext[aa].0 as isize;
                                let hi = patch[aa].1.min(tile_ext[aa].0 + tile_ext[aa].1) as isize - tile_ext[aa].0 as isize;
                                Span { lo, hi }
                            }
                        })
                    };
                    let frame = |region: [Span; D], t: usize| -> [Span; D] {
                        let lo = interior_lo(TileId(t as u32));
                        std::array::from_fn(|aa| Span { lo: region[aa].lo + lo[aa], hi: region[aa].hi + lo[aa] })
                    };
                    let src_region = frame(slab(ext, face_pos as isize - ext[ax].0 as isize), src);
                    let dst_region = frame(slab(dst_ext, face_pos as isize - dst_ext[ax].0 as isize), dst);
                    for comp in 0..n_comp {
                        let f = (2 * ax + side) * n_comp + comp;
                        fields[src][f] = FieldLayout { interior: src_region, allocated: src_region, halo: [0; D] };
                        fields[dst][f] = FieldLayout { interior: dst_region, allocated: dst_region, halo: [0; D] };
                        axes[ax].transfers.push(Transfer {
                            id: TransferId(next),
                            axis: ax as u8,
                            src: TileId(src as u32),
                            dst: TileId(dst as u32),
                            field: f as u16,
                            len: volume(&dst_region),
                            src_region,
                            dst_region,
                            audit: false,
                        });
                        next += 1;
                    }
                }
            }
        }
        let plan = Self { reach: ng, tiles, fields, schema, axes, seam: None, polar_bands: Vec::new(), wraps: std::array::from_fn(|ax| topology.is_periodic(ax)), digest: Digest(0) };
        plan.validate()?;
        let digest = plan.compute_digest(counts, topology);
        Ok(Self { digest, ..plan })
    }

    /// the sender and owner of every real face of `patch` lying on a cut, with the tiles'
    /// extents: `(ax, side, face_pos, src, src_ext, dst, dst_ext)`
    fn cut_faces(partition: &Partition<D>, patch: [(usize, usize); D]) -> Vec<CutFace<D>> {
        let counts = partition.counts();
        let mut out = Vec::new();
        for ax in 0..D {
            for side in 0..2 {
                let face_pos = if side == 0 { patch[ax].0 } else { patch[ax].1 };
                for src in 0..partition.n_tiles() {
                    let tc = unflatten(src, counts);
                    let ext = partition.tile_extents(tc);
                    let ends_at_face = if side == 0 { ext[ax].0 == face_pos } else { ext[ax].0 + ext[ax].1 == face_pos };
                    let covers = (0..D).all(|aa| ext[aa].0 < patch[aa].1 && ext[aa].0 + ext[aa].1 > patch[aa].0);
                    let neighbor_exists = if side == 0 { tc[ax] > 0 } else { tc[ax] + 1 < counts[ax] };
                    if !(ends_at_face && covers && neighbor_exists) {
                        continue;
                    }
                    let mut ntc = tc;
                    ntc[ax] = if side == 0 { tc[ax] - 1 } else { tc[ax] + 1 };
                    out.push(CutFace {
                        ax,
                        side,
                        face_pos,
                        src: TileId(src as u32),
                        src_ext: ext,
                        dst: TileId(flatten(ntc, counts) as u32),
                        dst_ext: partition.tile_extents(ntc),
                    });
                }
            }
        }
        out
    }

    /// a plan over slabs the caller lays out: `slabs` yields, per transfer, the field index,
    /// the source and destination tiles and their regions in each tile's index space
    fn slab_plan(
        partition: &Partition<D>,
        topology: &Topology<D>,
        ng: usize,
        schema: FieldSchema,
        slabs: Vec<(usize, TileId, [Span; D], TileId, [Span; D])>,
    ) -> Result<Self, PlanError> {
        let counts = partition.counts();
        let n_tiles = partition.n_tiles();
        let tiles: Vec<TileLayout<D>> = (0..n_tiles).map(|t| TileLayout::of_partition(partition, TileId(t as u32), ng)).collect();
        let empty = FieldLayout { interior: [Span { lo: 0, hi: 0 }; D], allocated: [Span { lo: 0, hi: 0 }; D], halo: [0; D] };
        let mut fields: Vec<Vec<FieldLayout<D>>> = vec![vec![empty; schema.len()]; n_tiles];
        let mut axes: Vec<AxisPhase<D>> = (0..D).map(|ax| AxisPhase { axis: ax as u8, transfers: Vec::new() }).collect();
        // a tile's field covers every slab it sources or receives: the bounding box of those slabs
        let mut covered: Vec<Vec<bool>> = vec![vec![false; schema.len()]; n_tiles];
        let mut cover = |fields: &mut Vec<Vec<FieldLayout<D>>>, tile: TileId, f: usize, region: [Span; D]| {
            let (t, seen) = (tile.0 as usize, &mut covered[tile.0 as usize][f]);
            let grown = if *seen {
                let old = fields[t][f].allocated;
                std::array::from_fn(|a| Span { lo: old[a].lo.min(region[a].lo), hi: old[a].hi.max(region[a].hi) })
            } else {
                region
            };
            *seen = true;
            fields[t][f] = FieldLayout { interior: grown, allocated: grown, halo: [0; D] };
        };
        for (f, src, src_region, dst, dst_region) in slabs {
            cover(&mut fields, src, f, src_region);
            cover(&mut fields, dst, f, dst_region);
            // the axis whose extent is one: the plane's normal
            let ax = (0..D).find(|&a| src_region[a].size() == 1 && dst_region[a].size() == 1).unwrap_or(0);
            axes[ax].transfers.push(Transfer {
                id: TransferId(0),
                axis: ax as u8,
                src,
                dst,
                field: f as u16,
                len: volume(&dst_region),
                src_region,
                dst_region,
                audit: false,
            });
        }
        let mut next = 0u32;
        for phase in axes.iter_mut() {
            for t in phase.transfers.iter_mut() {
                t.id = TransferId(next);
                next += 1;
            }
        }
        let plan = Self { reach: ng, tiles, fields, schema, axes, seam: None, polar_bands: Vec::new(), wraps: std::array::from_fn(|ax| topology.is_periodic(ax)), digest: Digest(0) };
        plan.validate()?;
        let digest = plan.compute_digest(counts, topology);
        Ok(Self { digest, ..plan })
    }

    /// the plan of the EMF-register contributions of one refined patch of ratio 2 under a
    /// root partition: for every real face of `patch` lying on a cut and every edge family
    /// with edges in that plane (the three grid axes in 3D, the missing axis on a 2.5D grid),
    /// one transfer of the in-plane edge slab from the tile holding the fine sub-edges to the
    /// neighbor across the cut, which holds the corrected outside faces. the fields are the
    /// slabs themselves, `2 * D * families` per tile in `(2 * bb + side) * families + family`
    /// order, one node thick along the plane's normal, the patch's node range clipped to the
    /// tile along the corrected faces' axis (both box corners included) and its cell range
    /// along the edge, in the tile's root index space.
    pub fn emf_contributions(
        partition: &Partition<D>,
        topology: &Topology<D>,
        patch: [(usize, usize); D],
        ng: usize,
    ) -> Result<Self, PlanError> {
        let families: Vec<usize> = if D == 3 { vec![0, 1, 2] } else { vec![2] };
        let mut schema = FieldSchema::new();
        for plane in 0..2 * D {
            for family in 0..families.len() {
                schema = schema.cell(&format!("emf_{plane}_{family}"));
            }
        }
        let mut slabs = Vec::new();
        for face in Self::cut_faces(partition, patch) {
            let bb = face.ax;
            for (family, &tt) in families.iter().enumerate() {
                if tt == bb {
                    continue;
                }
                let aa = 3 - tt - bb;
                let region = |ext: [(usize, usize); D]| -> [Span; D] {
                    std::array::from_fn(|axis| {
                        let lo_abs = patch[axis].0.max(ext[axis].0) as isize;
                        let hi_abs = patch[axis].1.min(ext[axis].0 + ext[axis].1) as isize;
                        let origin = ext[axis].0 as isize;
                        if axis == bb {
                            let at = face.face_pos as isize - origin;
                            Span { lo: at, hi: at + 1 }
                        } else if axis == aa {
                            Span { lo: lo_abs - origin, hi: hi_abs + 1 - origin }
                        } else {
                            Span { lo: lo_abs - origin, hi: hi_abs - origin }
                        }
                    })
                };
                let f = (2 * bb + face.side) * families.len() + family;
                slabs.push((f, face.src, region(face.src_ext), face.dst, region(face.dst_ext)));
            }
        }
        Self::slab_plan(partition, topology, ng, schema, slabs)
    }

    /// the plan carrying every face a cut shares from its owner to the tile below: on each cut
    /// axis, and across the seam of a periodic cut axis, the upper tile's first face layer of the
    /// face field normal to the cut (its lower face 0) over the tile's interior transverse span,
    /// into the lower tile's closing face layer; the transverse halo rows follow with the state's
    /// exchange. the fields are the face fields, one per axis, in each tile's index space
    pub fn shared_faces(partition: &Partition<D>, topology: &Topology<D>, ng: usize) -> Result<Self, PlanError> {
        Self::shared_faces_shifted(partition, topology, ng, &|_| [0; D])
    }

    /// `shared_faces` for tiles whose stores index their cells from `interior_lo(tile)` in place
    /// of zero: a refined level, whose tiles live in their parents' index frames
    pub fn shared_faces_shifted(
        partition: &Partition<D>,
        topology: &Topology<D>,
        ng: usize,
        interior_lo: &dyn Fn(TileId) -> [isize; D],
    ) -> Result<Self, PlanError> {
        let counts = partition.counts();
        let mut schema = FieldSchema::new();
        for ax in 0..D {
            schema = schema.face(&format!("bface{ax}"), ax as u8);
        }
        let mut slabs = Vec::new();
        for tile in 0..partition.n_tiles() {
            let tc = unflatten(tile, counts);
            let ext = partition.tile_extents(tc);
            for ax in 0..D {
                if counts[ax] < 2 {
                    continue;
                }
                let last = tc[ax] + 1 == counts[ax];
                if last && !topology.is_periodic(ax) {
                    continue;
                }
                let mut uc = tc;
                uc[ax] = if last { 0 } else { tc[ax] + 1 };
                let upper = flatten(uc, counts);
                let region = |t: TileId, e: [(usize, usize); D], at: isize| -> [Span; D] {
                    let lo = interior_lo(t);
                    std::array::from_fn(|axis| {
                        if axis == ax {
                            Span { lo: lo[axis] + at, hi: lo[axis] + at + 1 }
                        } else {
                            Span { lo: lo[axis], hi: lo[axis] + e[axis].1 as isize }
                        }
                    })
                };
                let (upper, lower) = (TileId(upper as u32), TileId(tile as u32));
                let uext = partition.tile_extents(uc);
                slabs.push((ax, upper, region(upper, uext, 0), lower, region(lower, ext, ext[ax].1 as isize)));
            }
        }
        Self::slab_plan(partition, topology, ng, schema, slabs)
    }

    /// the plan replacing the neighbor's copy of the staggered faces on a cut that the
    /// restriction and the corner refluxes wrote on the tile holding the fine faces: for
    /// every real face of `patch` lying on a cut, the face field normal to the cut over the
    /// patch's transverse extent widened by one cell on each side (the corner-corrected
    /// faces), from that tile's copy to the neighbor's. the fields are the face fields, one
    /// per axis, in each tile's root index space.
    pub fn interface_faces(
        partition: &Partition<D>,
        topology: &Topology<D>,
        patch: [(usize, usize); D],
        ng: usize,
    ) -> Result<Self, PlanError> {
        let mut schema = FieldSchema::new();
        for ax in 0..D {
            schema = schema.face(&format!("bface{ax}"), ax as u8);
        }
        let mut slabs = Vec::new();
        for face in Self::cut_faces(partition, patch) {
            let region = |ext: [(usize, usize); D]| -> [Span; D] {
                std::array::from_fn(|axis| {
                    let origin = ext[axis].0 as isize;
                    if axis == face.ax {
                        let at = face.face_pos as isize - origin;
                        Span { lo: at, hi: at + 1 }
                    } else {
                        let lo_abs = (patch[axis].0 as isize - 1).max(ext[axis].0 as isize);
                        let hi_abs = (patch[axis].1 as isize + 1).min((ext[axis].0 + ext[axis].1) as isize);
                        Span { lo: lo_abs - origin, hi: hi_abs - origin }
                    }
                })
            };
            slabs.push((face.ax, face.src, region(face.src_ext), face.dst, region(face.dst_ext)));
        }
        Self::slab_plan(partition, topology, ng, schema, slabs)
    }

    /// the plan carrying the staggered faces a tile beside a neighbor's patch corrected on
    /// one of its own cuts: for every real face of `patch` lying on a cut, the tile across
    /// it applies edge slabs whose corrected faces run along the plane over the patch's node
    /// range; a face at an end node of that range lying on the tile's transverse cut is
    /// held by the tile across that cut too, which receives the corrected copy. one
    /// transfer per such node and edge family, the face field normal to the corrected
    /// faces over the cell beside the plane and the patch's cell range along the edge.
    pub fn corrected_faces(
        partition: &Partition<D>,
        topology: &Topology<D>,
        patch: [(usize, usize); D],
        ng: usize,
    ) -> Result<Self, PlanError> {
        let counts = partition.counts();
        let families: Vec<usize> = if D == 3 { vec![0, 1, 2] } else { vec![2] };
        let mut schema = FieldSchema::new();
        for ax in 0..D {
            schema = schema.face(&format!("bface{ax}"), ax as u8);
        }
        let mut slabs = Vec::new();
        for face in Self::cut_faces(partition, patch) {
            let bb = face.ax;
            let owner = face.dst;
            let owner_tc = unflatten(owner.0 as usize, counts);
            let owner_ext = face.dst_ext;
            // the cell beside the plane on the owner: at the plane beyond a hi face, below it
            // beyond a lo face
            let beside = if face.side == 1 { face.face_pos as isize } else { face.face_pos as isize - 1 };
            for &tt in &families {
                if tt == bb {
                    continue;
                }
                let aa = 3 - tt - bb;
                for (node, upper) in [(patch[aa].0, false), (patch[aa].1, true)] {
                    let on_cut = if upper {
                        node == owner_ext[aa].0 + owner_ext[aa].1 && owner_tc[aa] + 1 < counts[aa]
                    } else {
                        node == owner_ext[aa].0 && owner_tc[aa] > 0
                    };
                    if !on_cut {
                        continue;
                    }
                    let mut across_tc = owner_tc;
                    across_tc[aa] = if upper { owner_tc[aa] + 1 } else { owner_tc[aa] - 1 };
                    let across = TileId(flatten(across_tc, counts) as u32);
                    let across_ext = partition.tile_extents(across_tc);
                    let region = |ext: [(usize, usize); D]| -> [Span; D] {
                        std::array::from_fn(|axis| {
                            let origin = ext[axis].0 as isize;
                            if axis == bb {
                                Span { lo: beside - origin, hi: beside - origin + 1 }
                            } else if axis == aa {
                                Span { lo: node as isize - origin, hi: node as isize - origin + 1 }
                            } else {
                                let lo = patch[axis].0.max(ext[axis].0) as isize - origin;
                                let hi = patch[axis].1.min(ext[axis].0 + ext[axis].1) as isize - origin;
                                Span { lo, hi }
                            }
                        })
                    };
                    slabs.push((aa, owner, region(owner_ext), across, region(across_ext)));
                }
            }
        }
        Self::slab_plan(partition, topology, ng, schema, slabs)
    }
}
