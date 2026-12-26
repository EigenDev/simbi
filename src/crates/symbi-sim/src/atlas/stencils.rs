// =============================================================================
// stencils.rs
//
// map stencil locations to their source cells.
//
// usage:
//   cargo check -p symbi-sim
// =============================================================================

use super::{
    AxisPhase, Digest, ExchangePlan, FieldKind, FieldLayout, FieldSchema, Partition, PlanError,
    Span, TileId, TileLayout, Topology, Transfer, TransferId, unflatten, volume,
};

impl<const D: usize> ExchangePlan<D> {

    /// the plan gathering each refined tile's parent face stencil from the tiles owning those
    /// faces: `boxes[tile][component]` is the stencil box in whole-grid face indices. a tile
    /// owns the faces of component `d` from its first face to its last cell along `d` (its
    /// closing face too where it ends the grid) and its own cells across; along a periodic axis
    /// of `topology` a box face past the domain is owned at its periodic image, the closing face
    /// by its unshifted copy alone. every box face has exactly one owner, the tile itself
    /// included, and a face no tile owns is an error. the
    /// sources are the owners' face fields, the destinations the stencil fields, both in each
    /// tile's own index space; a transfer's field index names the component.
    pub fn face_stencil(
        partition: &Partition<D>,
        topology: &Topology<D>,
        boxes: &[Option<Vec<[Span; D]>>],
        ng: usize,
    ) -> Result<Self, PlanError> {
        Self::face_stencil_shifted(partition, topology, boxes, ng, &|_| [0; D])
    }

    /// `face_stencil` for tiles whose stores index their cells from `interior_lo(tile)` in place
    /// of zero: a nested level's parent, whose tiles live in their own parents' index frames.
    /// the boxes stay in whole-level face indices; sources and destinations land in each tile's
    /// own frame
    pub fn face_stencil_shifted(
        partition: &Partition<D>,
        topology: &Topology<D>,
        boxes: &[Option<Vec<[Span; D]>>],
        ng: usize,
        interior_lo: &dyn Fn(TileId) -> [isize; D],
    ) -> Result<Self, PlanError> {
        let counts = partition.counts();
        let n_tiles = partition.n_tiles();
        assert_eq!(boxes.len(), n_tiles, "one stencil entry per tile");
        let tiles: Vec<TileLayout<D>> = (0..n_tiles)
            .map(|t| TileLayout::of_partition(partition, TileId(t as u32), ng).shifted(interior_lo(TileId(t as u32))))
            .collect();
        let frames: Vec<[isize; D]> = (0..n_tiles).map(|t| interior_lo(TileId(t as u32))).collect();
        let mut schema = FieldSchema::new();
        for d in 0..D {
            schema = schema.face(&format!("stencil{d}"), d as u8);
        }
        let exts: Vec<[(usize, usize); D]> = (0..n_tiles).map(|t| partition.tile_extents(unflatten(t, counts))).collect();
        // each tile's field layout: its face lattice widened to its stencil box
        let mut fields: Vec<Vec<FieldLayout<D>>> = (0..n_tiles)
            .map(|t| (0..D).map(|d| FieldLayout::of(&tiles[t], FieldKind::Face(d as u8))).collect())
            .collect();
        let local = |g: &[Span; D], t: usize| -> [Span; D] {
            let (ext, frame) = (&exts[t], &frames[t]);
            std::array::from_fn(|a| Span { lo: g[a].lo - ext[a].0 as isize + frame[a], hi: g[a].hi - ext[a].0 as isize + frame[a] })
        };
        let mut axes: Vec<AxisPhase<D>> = (0..D).map(|ax| AxisPhase { axis: ax as u8, transfers: Vec::new() }).collect();
        // the cells per axis of the whole grid, and the periodic images of the grid a stencil box
        // may reach: one period either way along each periodic axis of the topology
        let grid: [isize; D] = std::array::from_fn(|a| exts.iter().map(|e| e[a].0 + e[a].1).max().unwrap_or(0) as isize);
        let mut images: Vec<[isize; D]> = vec![[0; D]];
        for a in 0..D {
            if topology.is_periodic(a) {
                images = images
                    .iter()
                    .flat_map(|img| [-1, 0, 1].map(|k| { let mut next = *img; next[a] = k; next }))
                    .collect();
            }
        }
        for (dst, entry) in boxes.iter().enumerate() {
            let Some(entry) = entry else { continue };
            for (d, gbox) in entry.iter().enumerate() {
                let lbox = local(gbox, dst);
                let f = &mut fields[dst][d];
                f.allocated = std::array::from_fn(|a| Span {
                    lo: f.allocated[a].lo.min(lbox[a].lo),
                    hi: f.allocated[a].hi.max(lbox[a].hi),
                });
                let mut covered = 0usize;
                for (src, ext) in exts.iter().enumerate() {
                    let tc = unflatten(src, counts);
                    for image in &images {
                        // the owned faces at this periodic image: the domain's faces 0..=N of the
                        // component's axis belong to the unshifted copies, the closing face N to its
                        // own, so an image shifted along that axis keeps to the faces past them
                        let own: [Span; D] = std::array::from_fn(|a| {
                            let lo = ext[a].0 as isize;
                            let closes = a == d && tc[a] + 1 == counts[a] && image[a] == 0;
                            let shift = image[a] * grid[a];
                            let span = Span { lo: lo + shift, hi: (ext[a].0 + ext[a].1) as isize + isize::from(closes) + shift };
                            if a == d && image[a] > 0 { Span { lo: span.lo.max(grid[a] + 1), hi: span.hi } } else { span }
                        });
                        let piece: [Span; D] = std::array::from_fn(|a| Span { lo: gbox[a].lo.max(own[a].lo), hi: gbox[a].hi.min(own[a].hi) });
                        if piece.iter().any(|s| s.hi <= s.lo) {
                            continue;
                        }
                        covered += volume(&piece);
                        let unshifted: [Span; D] =
                            std::array::from_fn(|a| Span { lo: piece[a].lo - image[a] * grid[a], hi: piece[a].hi - image[a] * grid[a] });
                        let src_region = local(&unshifted, src);
                        let dst_region = local(&piece, dst);
                        axes[d].transfers.push(Transfer {
                            id: TransferId(0),
                            axis: d as u8,
                            src: TileId(src as u32),
                            dst: TileId(dst as u32),
                            field: d as u16,
                            len: volume(&dst_region),
                            src_region,
                            dst_region,
                            audit: false,
                        });
                    }
                }
                if covered != volume(gbox) {
                    return Err(PlanError::Partition(format!(
                        "the parent face stencil of tile {dst} reads faces of component {d} no tile owns: {gbox:?}"
                    )));
                }
            }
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

    /// the plan gathering every cell of each tile's parent prim stencil from the cells' owners: a
    /// patch face on a cut prolongs its fine ghosts from parent cells past the root halo. `boxes`
    /// holds each tile's stencil in whole-grid cell indices, `schema` the gathered cell fields. a
    /// tile owns its interior grown into its ghosts across the domain's faces along the axes
    /// `topology` leaves open; along a periodic axis a box reads the periodic image of the cells.
    /// every cell of every box has exactly one owner, or the plan is refused
    pub fn cell_stencil(
        partition: &Partition<D>,
        topology: &Topology<D>,
        boxes: &[Option<[Span; D]>],
        schema: &FieldSchema,
        ng: usize,
    ) -> Result<Self, PlanError> {
        Self::cell_stencil_shifted(partition, topology, boxes, schema, ng, &|_| [0; D])
    }

    /// `cell_stencil` for tiles whose stores index their cells from `interior_lo(tile)` in place of
    /// zero: a refined parent level. the boxes stay in whole-level cell indices from the
    /// partition's origin; sources and destinations land in each tile's own frame
    pub fn cell_stencil_shifted(
        partition: &Partition<D>,
        topology: &Topology<D>,
        boxes: &[Option<[Span; D]>],
        schema: &FieldSchema,
        ng: usize,
        interior_lo: &dyn Fn(TileId) -> [isize; D],
    ) -> Result<Self, PlanError> {
        let counts = partition.counts();
        let n_tiles = partition.n_tiles();
        assert_eq!(boxes.len(), n_tiles, "one stencil entry per tile");
        assert!(schema.entries.iter().all(|e| e.kind == FieldKind::Cell), "a prim stencil gathers cell fields");
        let tiles: Vec<TileLayout<D>> =
            (0..n_tiles).map(|t| TileLayout::of_partition(partition, TileId(t as u32), ng).shifted(interior_lo(TileId(t as u32)))).collect();
        let n_fields = schema.entries.len();
        let exts: Vec<[(usize, usize); D]> = (0..n_tiles).map(|t| partition.tile_extents(unflatten(t, counts))).collect();
        let mut fields: Vec<Vec<FieldLayout<D>>> =
            (0..n_tiles).map(|t| (0..n_fields).map(|_| FieldLayout::of(&tiles[t], FieldKind::Cell)).collect()).collect();
        let local = |g: &[Span; D], t: usize| -> [Span; D] {
            let frame = interior_lo(TileId(t as u32));
            std::array::from_fn(|a| Span { lo: g[a].lo - exts[t][a].0 as isize + frame[a], hi: g[a].hi - exts[t][a].0 as isize + frame[a] })
        };
        let (_, owned, images) = Self::stencil_owners(partition, topology, ng);
        let mut transfers = Vec::new();
        for (dst, gbox) in boxes.iter().enumerate() {
            let Some(gbox) = gbox else { continue };
            let lbox = local(gbox, dst);
            for f in fields[dst].iter_mut() {
                f.allocated = std::array::from_fn(|a| Span { lo: f.allocated[a].lo.min(lbox[a].lo), hi: f.allocated[a].hi.max(lbox[a].hi) });
            }
            let mut covered = 0usize;
            for (src, own) in owned.iter().enumerate() {
                for image in &images {
                    let at: [Span; D] = std::array::from_fn(|a| Span { lo: own[a].lo + image[a], hi: own[a].hi + image[a] });
                    let piece: [Span; D] = std::array::from_fn(|a| Span { lo: gbox[a].lo.max(at[a].lo), hi: gbox[a].hi.min(at[a].hi) });
                    if piece.iter().any(|s| s.hi <= s.lo) {
                        continue;
                    }
                    covered += volume(&piece);
                    let unshifted: [Span; D] = std::array::from_fn(|a| Span { lo: piece[a].lo - image[a], hi: piece[a].hi - image[a] });
                    let (src_region, dst_region) = (local(&unshifted, src), local(&piece, dst));
                    for f in 0..n_fields {
                        transfers.push(Transfer {
                            id: TransferId(0),
                            axis: 0,
                            src: TileId(src as u32),
                            dst: TileId(dst as u32),
                            field: f as u16,
                            len: volume(&dst_region),
                            src_region,
                            dst_region,
                            audit: false,
                        });
                    }
                }
            }
            if covered != volume(gbox) {
                return Err(PlanError::Partition(format!("the parent prim stencil of tile {dst} reads cells no tile owns once: {gbox:?}")));
            }
        }
        for (k, t) in transfers.iter_mut().enumerate() {
            t.id = TransferId(k as u32);
        }
        let mut axes: Vec<AxisPhase<D>> = (0..D).map(|ax| AxisPhase { axis: ax as u8, transfers: Vec::new() }).collect();
        axes[0].transfers = transfers;
        let plan = Self {
            reach: ng,
            tiles,
            fields,
            schema: schema.clone(),
            axes,
            seam: None,
            polar_bands: Vec::new(),
            wraps: std::array::from_fn(|ax| topology.is_periodic(ax)),
            digest: Digest(0),
        };
        plan.validate()?;
        let digest = plan.compute_digest(counts, topology);
        Ok(Self { digest, ..plan })
    }

    /// the whole-grid extent per axis, the cells each tile owns for a cell stencil (its interior,
    /// grown into its ghosts across a domain face along an axis `topology` leaves open), and the
    /// periodic images a stencil box may reach (one period either way along each periodic axis)
    #[allow(clippy::type_complexity)]
    fn stencil_owners(partition: &Partition<D>, topology: &Topology<D>, ng: usize) -> ([isize; D], Vec<[Span; D]>, Vec<[isize; D]>) {
        let counts = partition.counts();
        let exts: Vec<[(usize, usize); D]> = (0..partition.n_tiles()).map(|t| partition.tile_extents(unflatten(t, counts))).collect();
        let grid: [isize; D] = std::array::from_fn(|a| exts.iter().map(|e| e[a].0 + e[a].1).max().unwrap_or(0) as isize);
        let owned = (0..exts.len())
            .map(|t| {
                let tc = unflatten(t, counts);
                std::array::from_fn(|a| {
                    let (lo, hi) = (exts[t][a].0 as isize, (exts[t][a].0 + exts[t][a].1) as isize);
                    let open = !topology.is_periodic(a);
                    let grow_lo = if open && tc[a] == 0 { ng as isize } else { 0 };
                    let grow_hi = if open && tc[a] + 1 == counts[a] { ng as isize } else { 0 };
                    Span { lo: lo - grow_lo, hi: hi + grow_hi }
                })
            })
            .collect();
        let mut images: Vec<[isize; D]> = vec![[0; D]];
        for a in 0..D {
            if topology.is_periodic(a) {
                images = images.iter().flat_map(|img| [-1, 0, 1].map(|k| { let mut next = *img; next[a] = k; next })).collect();
            }
        }
        let images = images.into_iter().map(|k| std::array::from_fn(|a| k[a] * grid[a])).collect();
        (grid, owned, images)
    }

    /// the cells tile `tile` gives to the parent prim stencils of `boxes` (`cell_stencil`), as the
    /// smallest box in the tile's own index space holding them all; `None` when it gives none
    pub fn cell_stencil_sources(
        partition: &Partition<D>,
        topology: &Topology<D>,
        boxes: &[Option<[Span; D]>],
        ng: usize,
        tile: TileId,
    ) -> Option<[Span; D]> {
        Self::cell_stencil_sources_shifted(partition, topology, boxes, ng, tile, [0; D])
    }

    /// `cell_stencil_sources` for a tile whose store indexes its cells from `interior_lo` in place
    /// of zero (`cell_stencil_shifted`)
    pub fn cell_stencil_sources_shifted(
        partition: &Partition<D>,
        topology: &Topology<D>,
        boxes: &[Option<[Span; D]>],
        ng: usize,
        tile: TileId,
        interior_lo: [isize; D],
    ) -> Option<[Span; D]> {
        let (_, owned, images) = Self::stencil_owners(partition, topology, ng);
        let own = &owned[tile.0 as usize];
        let lo = partition.tile_extents(unflatten(tile.0 as usize, partition.counts()));
        let mut hull: Option<[Span; D]> = None;
        for gbox in boxes.iter().flatten() {
            for image in &images {
                let piece: [Span; D] = std::array::from_fn(|a| Span {
                    lo: gbox[a].lo.max(own[a].lo + image[a]) - image[a] - lo[a].0 as isize + interior_lo[a],
                    hi: gbox[a].hi.min(own[a].hi + image[a]) - image[a] - lo[a].0 as isize + interior_lo[a],
                });
                if piece.iter().any(|s| s.hi <= s.lo) {
                    continue;
                }
                hull = Some(match hull {
                    None => piece,
                    Some(h) => std::array::from_fn(|a| Span { lo: h[a].lo.min(piece[a].lo), hi: h[a].hi.max(piece[a].hi) }),
                });
            }
        }
        hull
    }
}
