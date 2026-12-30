// =============================================================================
// atlas.rs
//
// the index-space description of a decomposed level that a worker needs to
// exchange halos with tiles it does not hold: per-tile layouts derived from the
// partition, per-field layouts derived from each field's centering, and the
// compiled exchange plan of region moves in axis-phase order. everything is
// plain data over index spans; no field store is read to compile a plan, so a
// process holding one tile derives the same plan as a process holding them all.
//
// two digests answer two different questions. the plan digest covers the
// numerical plan (partition, topology, reach, schema, layouts, transfers) and is
// independent of placement. the placement digest covers who holds which tile.
//
// usage:
//  let schema = FieldSchema::new().cell("rho").cell("v1").cell("v2").cell("p");
//  let plan = ExchangePlan::compile(&partition, &Topology::open(), &schema, ng)?;
//  let placement = Placement::new(2, vec![WorkerId(0), WorkerId(0), WorkerId(1), WorkerId(1)])?;
// =============================================================================

mod interfaces;

mod points;
pub use points::{ExchangePoint, SLIP_STATE, SLIP_SHARED_FACES, SLIP_CELLS, FinePoint, AuditAt};

mod schema;
pub use schema::{FieldKind, FieldEntry, FieldSchema, FieldLayout, HaloSource};

mod stencils;

use crate::decomp::{Partition, PolarSeam, Schedule, Topology, flatten, leg_regions, unflatten};

use crate::state::{PartitionGeometry, axis_name};

use symbi_algebra::{Domain, Side, Space};

pub use symbi_fabric::{Digest, Epoch, Fnv, TransferId, WorkerId};

/// a tile of the level, numbered flat over the tile grid (`decomp::flatten`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TileId(pub u32);

/// a closed-open index span on one axis in a tile's local index space.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Span {
    pub lo: isize,
    pub hi: isize,
}

impl Span {
    pub fn size(&self) -> usize {
        (self.hi - self.lo).max(0) as usize
    }

    pub fn of(space: &Space) -> Self {
        Self {
            lo: space.lo,
            hi: space.hi,
        }
    }

    pub fn contains(&self, other: &Span) -> bool {
        other.lo >= self.lo && other.hi <= self.hi
    }

    pub fn overlaps(&self, other: &Span) -> bool {
        self.lo < other.hi && other.lo < self.hi
    }
}

pub fn spans_of<const D: usize>(domain: &Domain<D>) -> [Span; D] {
    std::array::from_fn(|ax| Span::of(&domain.spaces[ax]))
}

pub fn domain_of<const D: usize>(spans: &[Span; D]) -> Domain<D> {
    Domain::new(std::array::from_fn(|ax| Space {
        name: axis_name(ax),
        lo: spans[ax].lo,
        hi: spans[ax].hi,
    }))
}

fn volume<const D: usize>(spans: &[Span; D]) -> usize {
    spans.iter().map(Span::size).product()
}

fn boxes_overlap<const D: usize>(a: &[Span; D], b: &[Span; D]) -> bool {
    (0..D).all(|ax| a[ax].overlaps(&b[ax]))
}

/// the first two transfers, in plan order, that write one field of one tile over a common
/// cell: the earliest transfer with a later partner, and its earliest such partner. two
/// transfers can share a cell only where they share a destination tile and a field, so each
/// is compared with the later transfers of its own destination and field, a number the
/// tile's neighbors bound, whatever the number of tiles
fn first_overlap<const D: usize>(all: &[&Transfer<D>]) -> Option<(TransferId, TransferId)> {
    let mut by_destination: std::collections::HashMap<(TileId, u16), Vec<usize>> = std::collections::HashMap::new();
    for (ii, t) in all.iter().enumerate() {
        by_destination.entry((t.dst, t.field)).or_default().push(ii);
    }
    for (ii, a) in all.iter().enumerate() {
        let sharing = &by_destination[&(a.dst, a.field)];
        let later = sharing.partition_point(|&jj| jj <= ii);
        for &jj in &sharing[later..] {
            if boxes_overlap(&a.dst_region, &all[jj].dst_region) {
                return Some((a.id, all[jj].id));
            }
        }
    }
    None
}

/// a tile's cell layout: interior and allocated span per axis in its local
/// index space, the cell halo width, and the global index of its first
/// interior cell. a tile built by the simulation builder has its interior at
/// zero, so the layout is a function of the partition and ng alone;
/// `of_geometry` reads the same numbers off a built tile.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TileLayout<const D: usize> {
    pub tile: TileId,
    pub interior: [Span; D],
    pub allocated: [Span; D],
    pub ng: usize,
    pub offset: [isize; D],
}

impl<const D: usize> TileLayout<D> {
    pub fn of_partition(partition: &Partition<D>, tile: TileId, ng: usize) -> Self {
        let tc = unflatten(tile.0 as usize, partition.counts());
        let ext = partition.tile_extents(tc);
        let ng_i = ng as isize;
        Self {
            tile,
            interior: std::array::from_fn(|ax| Span {
                lo: 0,
                hi: ext[ax].1 as isize,
            }),
            allocated: std::array::from_fn(|ax| Span {
                lo: -ng_i,
                hi: ext[ax].1 as isize + ng_i,
            }),
            ng,
            offset: std::array::from_fn(|ax| ext[ax].0 as isize),
        }
    }

    pub fn of_geometry(tile: TileId, geom: &PartitionGeometry<D>, offset: [isize; D]) -> Self {
        Self {
            tile,
            interior: spans_of(&geom.interior),
            allocated: spans_of(&geom.allocated),
            ng: geom.ng,
            offset,
        }
    }

    /// the same tile in an index space whose first interior cell sits at `lo`: a fine level
    /// indexes its cells in its parent's frame, so its plan's layouts start where its
    /// stores do. the global index of the first interior cell is unchanged.
    pub fn shifted(mut self, lo: [isize; D]) -> Self {
        for ax in 0..D {
            let shift = lo[ax] - self.interior[ax].lo;
            self.interior[ax] = Span { lo: self.interior[ax].lo + shift, hi: self.interior[ax].hi + shift };
            self.allocated[ax] = Span { lo: self.allocated[ax].lo + shift, hi: self.allocated[ax].hi + shift };
        }
        self
    }
}

/// the scalar a field's values are held in and exchanged as
pub use symbi_fabric::Element;

/// a real patch face lying on a cut: the tile holding the fine faces and the neighbor
/// across the cut, with their extents
struct CutFace<const D: usize> {
    ax: usize,
    side: usize,
    face_pos: usize,
    src: TileId,
    src_ext: [(usize, usize); D],
    dst: TileId,
    dst_ext: [(usize, usize); D],
}

/// one region move: `len` values of field `field` from `src_region` of tile
/// `src` to `dst_region` of tile `dst`, both in the tiles' local index spaces
/// and of equal shape. ids run in plan order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Transfer<const D: usize> {
    pub id: TransferId,
    pub axis: u8,
    pub src: TileId,
    pub dst: TileId,
    pub field: u16,
    pub src_region: [Span; D],
    pub dst_region: [Span; D],
    pub len: usize,
    /// an interface audit: the source's copy of a shared interface face, which the
    /// destination compares with its own copy of the same face and never stores.
    pub audit: bool,
}

/// the transfers of one axis, in order. an axis closes before the next opens.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AxisPhase<const D: usize> {
    pub axis: u8,
    pub transfers: Vec<Transfer<D>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlanError {
    Partition(String),
    ZeroVolume { transfer: TransferId },
    ShapeMismatch { transfer: TransferId },
    OutsideAllocated { transfer: TransferId },
    OverlappingDestinations { a: TransferId, b: TransferId },
    PolarSeam,
}

impl std::fmt::Display for PlanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PlanError::Partition(detail) => write!(f, "partition: {detail}"),
            PlanError::ZeroVolume { transfer } => write!(f, "transfer {transfer:?} moves no cells"),
            PlanError::ShapeMismatch { transfer } => {
                write!(
                    f,
                    "transfer {transfer:?} has unequal source and destination shapes"
                )
            }
            PlanError::OutsideAllocated { transfer } => {
                write!(
                    f,
                    "transfer {transfer:?} leaves its field's allocated domain"
                )
            }
            PlanError::OverlappingDestinations { a, b } => {
                write!(
                    f,
                    "transfers {a:?} and {b:?} write overlapping destinations"
                )
            }
            PlanError::PolarSeam => write!(f, "a polar seam needs an even azimuth cell count"),
        }
    }
}

impl std::error::Error for PlanError {}

/// the compiled exchange of one level: the tile and field layouts and every
/// region move, grouped by axis in the order the axes close.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExchangePlan<const D: usize> {
    counts: [usize; D],
    pub reach: usize,
    pub tiles: Vec<TileLayout<D>>,
    /// indexed `[tile][field]`
    pub fields: Vec<Vec<FieldLayout<D>>>,
    pub schema: FieldSchema,
    pub axes: Vec<AxisPhase<D>>,
    /// the polar seam the plan carries antipodal transfers for: a polar axis face on a
    /// chart whose azimuth is gridded and cut, so the ghost band beyond the pole is the
    /// interior half a period away on other tiles
    pub seam: Option<PolarSeam>,
    /// every (tile, side) whose band beyond the pole the antipodal transfers fill; the band's
    /// odd components take their sign after every state exchange
    pub polar_bands: Vec<(TileId, Side)>,
    /// the axes the domain closes into a ring, as the topology the plan was compiled under
    pub wraps: [bool; D],
    pub digest: Digest,
}

impl<const D: usize> ExchangePlan<D> {
    pub fn compile(
        partition: &Partition<D>,
        topology: &Topology<D>,
        schema: &FieldSchema,
        ng: usize,
    ) -> Result<Self, PlanError> {
        Self::compile_with_seam(partition, topology, schema, ng, None)
    }

    /// `compile` plus the antipodal transfers of a polar seam whose azimuth is cut: for every
    /// tile on a declared pole face, every halo row beyond the pole reads the interior row
    /// the same distance inside the pole of the tiles holding the azimuth window half a
    /// period away, one row per transfer since the mirror reverses the row order. the
    /// transfers run in the mirror axis's phase after its ordinary ones; the axes still to
    /// come clip the window to the interior and carry the band's corners afterwards. the
    /// mirror-axis face field carries no band beyond the pole face, which the seed and the
    /// constrained-transport update own; the azimuth face field carries one face past the
    /// window so a slab's closing face lands on its physical partner.
    pub fn compile_with_seam(
        partition: &Partition<D>,
        topology: &Topology<D>,
        schema: &FieldSchema,
        ng: usize,
        seam: Option<PolarSeam>,
    ) -> Result<Self, PlanError> {
        Self::compile_placed(partition, topology, schema, ng, seam, &|_| None)
    }

    /// `compile` for tiles whose stores index their cells from `interior_lo(tile)` in place
    /// of zero: the fine level of a refined run, whose tiles live in their parents' index
    /// frames. every worker derives the same origins from the partition, so the plan is the
    /// same on every worker.
    pub fn compile_shifted(
        partition: &Partition<D>,
        topology: &Topology<D>,
        schema: &FieldSchema,
        ng: usize,
        interior_lo: &dyn Fn(TileId) -> [isize; D],
    ) -> Result<Self, PlanError> {
        Self::compile_placed(partition, topology, schema, ng, None, &|t| Some(interior_lo(t)))
    }

    fn compile_placed(
        partition: &Partition<D>,
        topology: &Topology<D>,
        schema: &FieldSchema,
        ng: usize,
        seam: Option<PolarSeam>,
        interior_lo: &dyn Fn(TileId) -> Option<[isize; D]>,
    ) -> Result<Self, PlanError> {
        schema.check_reach(ng).map_err(PlanError::Partition)?;
        let counts = partition.counts();
        if let Some(s) = &seam {
            if s.slabs.iter().sum::<usize>() % 2 != 0 {
                return Err(PlanError::PolarSeam);
            }
        }
        let schedule = Schedule::derive_with_seam(counts, ng, topology, seam);
        let tiles: Vec<TileLayout<D>> = (0..partition.n_tiles())
            .map(|t| {
                let id = TileId(t as u32);
                let layout = TileLayout::of_partition(partition, id, ng);
                match interior_lo(id) {
                    Some(lo) => layout.shifted(lo),
                    None => layout,
                }
            })
            .collect();
        let fields: Vec<Vec<FieldLayout<D>>> = tiles
            .iter()
            .map(|t| {
                schema
                    .entries
                    .iter()
                    .map(|e| FieldLayout::of(t, e.kind))
                    .collect()
            })
            .collect();
        let mut axes: Vec<AxisPhase<D>> = (0..D)
            .map(|ax| AxisPhase {
                axis: ax as u8,
                transfers: Vec::new(),
            })
            .collect();
        let mut next = 0u32;
        for leg in schedule.legs() {
            for (f, entry) in schema.entries.iter().enumerate() {
                // a face field's own axis is the shared interface: the CT curl output on
                // both tiles, never a halo.
                if let FieldKind::Face(d) = entry.kind {
                    if d as usize == leg.axis {
                        // the wrap leg of an axis with distinct ends joins two different
                        // faces: nothing to audit.
                        let wraps = unflatten(leg.lo, counts)[leg.axis] + 1 == counts[leg.axis];
                        if wraps && !topology.ends_coincide(leg.axis) {
                            continue;
                        }
                        // the audit of that interface: the lower tile's closing face against
                        // the upper tile's opening face, over the faces both tiles own.
                        let lo = &fields[leg.lo][f];
                        let hi = &fields[leg.hi][f];
                        let face = |tile: usize, at: isize| -> [Span; D] {
                            std::array::from_fn(|ax| {
                                if ax == leg.axis {
                                    Span { lo: at, hi: at + 1 }
                                } else {
                                    tiles[tile].interior[ax]
                                }
                            })
                        };
                        let src_region = face(leg.lo, lo.interior[leg.axis].hi - 1);
                        let dst_region = face(leg.hi, hi.interior[leg.axis].lo);
                        axes[leg.axis].transfers.push(Transfer {
                            id: TransferId(next),
                            axis: leg.axis as u8,
                            src: TileId(leg.lo as u32),
                            dst: TileId(leg.hi as u32),
                            field: f as u16,
                            len: volume(&dst_region),
                            src_region,
                            dst_region,
                            audit: true,
                        });
                        next += 1;
                        continue;
                    }
                }
                let lo = &fields[leg.lo][f];
                let hi = &fields[leg.hi][f];
                let h = lo.halo[leg.axis].min(hi.halo[leg.axis]).min(ng);
                let r = leg_regions(lo, hi, leg, h);
                let mut push =
                    |src: usize, src_region: &Domain<D>, dst: usize, dst_region: &Domain<D>| {
                        let src_region = spans_of(src_region);
                        let dst_region = spans_of(dst_region);
                        axes[leg.axis].transfers.push(Transfer {
                            id: TransferId(next),
                            axis: leg.axis as u8,
                            src: TileId(src as u32),
                            dst: TileId(dst as u32),
                            field: f as u16,
                            len: volume(&dst_region),
                            src_region,
                            dst_region,
                            audit: false,
                        });
                        next += 1;
                    };
                push(leg.hi, &r.hi_src, leg.lo, &r.lo_ghost);
                push(leg.lo, &r.lo_src, leg.hi, &r.hi_ghost);
            }
        }
        if let Some(s) = schedule.seam() {
            let (mirror, az) = (s.mirror, s.azimuth);
            let within = |span: &Span, row: isize| span.lo <= row && row < span.hi;
            for leg in schedule.polar_legs() {
                let (dst_tile, src_tile) = (&tiles[leg.dst], &tiles[leg.src]);
                for k in 0..ng as isize {
                    // row k beyond the pole reads interior row k counted from the pole
                    let (drow, srow) = match leg.side {
                        Side::Lo => (dst_tile.interior[mirror].lo - 1 - k, src_tile.interior[mirror].lo + k),
                        Side::Hi => (dst_tile.interior[mirror].hi + k, src_tile.interior[mirror].hi - 1 - k),
                    };
                    for (f, entry) in schema.entries.iter().enumerate() {
                        let d = match entry.kind {
                            FieldKind::Face(d) => d as usize,
                            _ => D,
                        };
                        if d == mirror {
                            continue;
                        }
                        let (dl, sl) = (&fields[leg.dst][f], &fields[leg.src][f]);
                        if !within(&dl.allocated[mirror], drow) || !within(&sl.allocated[mirror], srow) {
                            continue;
                        }
                        // the azimuth face field carries one face past the window where the
                        // window closes the destination slab; a window ending inside the slab
                        // shares that face with the next leg's opening face
                        let closes = leg.dst_lo + leg.len == dst_tile.interior[az].size() as isize;
                        let region = |layout: &FieldLayout<D>, tile: &TileLayout<D>, row: isize, az_lo: isize| -> [Span; D] {
                            std::array::from_fn(|b| {
                                if b == mirror {
                                    Span { lo: row, hi: row + 1 }
                                } else if b == az {
                                    let lo = tile.interior[az].lo + az_lo;
                                    Span { lo, hi: lo + leg.len + isize::from(d == az && closes) }
                                } else {
                                    let (i, a) = (layout.interior[b], layout.allocated[b]);
                                    Span {
                                        lo: if leg.clip[b][0] { i.lo } else { a.lo },
                                        hi: if leg.clip[b][1] { i.hi } else { a.hi },
                                    }
                                }
                            })
                        };
                        let src_region = region(sl, src_tile, srow, leg.src_lo);
                        let dst_region = region(dl, dst_tile, drow, leg.dst_lo);
                        axes[mirror].transfers.push(Transfer {
                            id: TransferId(next),
                            axis: mirror as u8,
                            src: TileId(leg.src as u32),
                            dst: TileId(leg.dst as u32),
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
        // the ids run in plan order, axis by axis, the antipodal transfers of the mirror
        // axis included
        let mut next = 0u32;
        for phase in axes.iter_mut() {
            for t in phase.transfers.iter_mut() {
                t.id = TransferId(next);
                next += 1;
            }
        }
        let polar_bands = schedule
            .polar_bands()
            .into_iter()
            .map(|(tile, side)| (TileId(tile as u32), side))
            .collect();
        let plan = Self {
            counts,
            reach: ng,
            tiles,
            fields,
            schema: schema.clone(),
            axes,
            seam: schedule.seam().cloned(),
            polar_bands,
            wraps: std::array::from_fn(|ax| topology.is_periodic(ax)),
            digest: Digest(0),
        };
        plan.validate()?;
        let digest = plan.compute_digest();
        Ok(Self { digest, ..plan })
    }

    /// the producer chooses the root barrier. shared faces have a separate
    /// audit point, and each refined role maps its own points onto the root.
    pub fn moves_at(&self, transfer: &Transfer<D>, point: ExchangePoint) -> bool {
        let source = self.schema.entries[transfer.field as usize].source;
        match point {
            ExchangePoint::Fine { .. }
            | ExchangePoint::CorrectedFaces
            | ExchangePoint::Nested { .. }
            | ExchangePoint::NestedRestrict { .. }
            | ExchangePoint::Seed { .. }
            | ExchangePoint::PrimedLevel { .. }
            | ExchangePoint::TracerCoefficients
            | ExchangePoint::RootCoefficients
            | ExchangePoint::Closure
            | ExchangePoint::BandSeam { .. } => false,
            // a slip point moves what the plan's role names there
            ExchangePoint::SlipDrain { .. }
            | ExchangePoint::SlipSolve { .. }
            | ExchangePoint::SlipCommit { .. }
            | ExchangePoint::SlipRebuild { .. }
            | ExchangePoint::SlipSync { .. } => false,
            ExchangePoint::Audit(_) => transfer.audit,
            ExchangePoint::Troubled(_)
            | ExchangePoint::EquilibriumTroubled
            | ExchangePoint::EquilibriumLevel { troubled: true, .. } => source == HaloSource::Mark && !transfer.audit,
            _ => source == HaloSource::State && !transfer.audit,
        }
    }

    fn validate(&self) -> Result<(), PlanError> {
        for t in self.transfers() {
            if t.len == 0 {
                return Err(PlanError::ZeroVolume { transfer: t.id });
            }
            if (0..D).any(|ax| t.src_region[ax].size() != t.dst_region[ax].size()) {
                return Err(PlanError::ShapeMismatch { transfer: t.id });
            }
            let src_alloc = &self.fields[t.src.0 as usize][t.field as usize].allocated;
            let dst_alloc = &self.fields[t.dst.0 as usize][t.field as usize].allocated;
            let inside = (0..D).all(|ax| {
                src_alloc[ax].contains(&t.src_region[ax])
                    && dst_alloc[ax].contains(&t.dst_region[ax])
            });
            if !inside {
                return Err(PlanError::OutsideAllocated { transfer: t.id });
            }
        }
        let all: Vec<&Transfer<D>> = self.transfers().collect();
        match first_overlap(&all) {
            Some((a, b)) => Err(PlanError::OverlappingDestinations { a, b }),
            None => Ok(()),
        }
    }

    /// bind a geometric exchange to the precision of its payload. the
    /// rendezvous digest includes the element type of every field.
    #[must_use]
    pub fn held_in(mut self, element: Element) -> Self {
        self.schema = self.schema.held_in(element);
        self.digest = self.compute_digest();
        self
    }

    fn compute_digest(&self) -> Digest {
        let mut h = Fnv::new();
        h.u32(D as u32);
        h.u64(self.reach as u64);
        for ax in 0..D {
            h.u64(self.counts[ax] as u64);
            h.u8(u8::from(self.wraps[ax]));
        }
        match &self.seam {
            Some(s) => {
                h.u8(1);
                h.u64(s.mirror as u64);
                h.u8(u8::from(s.sides[0]));
                h.u8(u8::from(s.sides[1]));
                h.u64(s.azimuth as u64);
                for w in &s.slabs {
                    h.u64(*w as u64);
                }
            }
            None => h.u8(0),
        }
        h.u32(self.tiles.len() as u32);
        for t in &self.tiles {
            h.u32(t.tile.0);
            h.u64(t.ng as u64);
            for ax in 0..D {
                h.i64(t.interior[ax].lo as i64);
                h.i64(t.interior[ax].hi as i64);
                h.i64(t.allocated[ax].lo as i64);
                h.i64(t.allocated[ax].hi as i64);
                h.i64(t.offset[ax] as i64);
            }
        }
        h.u32(self.schema.len() as u32);
        for e in &self.schema.entries {
            h.str(&e.name);
            // preserve the original tags for state cells, faces and mark bands.
            let tags = match e.source {
                HaloSource::State => [0, 1, 3],
                HaloSource::Mark => [4, 5, 2],
            };
            match e.kind {
                FieldKind::Cell => h.u8(tags[0]),
                FieldKind::Face(d) => {
                    h.u8(tags[1]);
                    h.u8(d);
                }
                FieldKind::CellBand(band) => {
                    h.u8(tags[2]);
                    h.u8(band);
                }
            }
            // the element's stable tag: two schemas apart in precision alone digest apart
            h.u8(e.element.tag());
        }
        for per_tile in &self.fields {
            for f in per_tile {
                for ax in 0..D {
                    h.i64(f.interior[ax].lo as i64);
                    h.i64(f.interior[ax].hi as i64);
                    h.i64(f.allocated[ax].lo as i64);
                    h.i64(f.allocated[ax].hi as i64);
                    h.u64(f.halo[ax] as u64);
                }
            }
        }
        for t in self.transfers() {
            h.u32(t.id.0);
            h.u8(t.axis);
            h.u32(t.src.0);
            h.u32(t.dst.0);
            h.u16(t.field);
            h.u8(u8::from(t.audit));
            h.u64(t.len as u64);
            for ax in 0..D {
                h.i64(t.src_region[ax].lo as i64);
                h.i64(t.src_region[ax].hi as i64);
                h.i64(t.dst_region[ax].lo as i64);
                h.i64(t.dst_region[ax].hi as i64);
            }
        }
        h.finish()
    }

    /// every transfer in plan order.
    pub fn transfers(&self) -> impl Iterator<Item = &Transfer<D>> {
        self.axes.iter().flat_map(|a| a.transfers.iter())
    }

    pub fn n_tiles(&self) -> usize {
        self.tiles.len()
    }
}

/// which worker holds each tile. every worker holds at least one tile and every
/// tile has exactly one holder.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Placement {
    pub workers: u32,
    pub owner: Vec<WorkerId>,
}

impl Placement {
    pub fn new(workers: u32, owner: Vec<WorkerId>) -> Result<Self, String> {
        if workers == 0 {
            return Err("a placement needs at least one worker".into());
        }
        if let Some(bad) = owner.iter().find(|w| w.0 >= workers) {
            return Err(format!(
                "tile owner {bad:?} is outside the {workers} workers"
            ));
        }
        for w in 0..workers {
            if !owner.iter().any(|o| o.0 == w) {
                return Err(format!("worker {w} holds no tile"));
            }
        }
        Ok(Self { workers, owner })
    }

    /// a placement of a level some workers hold no tile of: the fine level of a refined run,
    /// whose patch reaches only some of the root tiles. every worker still walks the level's
    /// phases; one without a tile sends and receives nothing there.
    pub fn with_idle_workers(workers: u32, owner: Vec<WorkerId>) -> Result<Self, String> {
        if workers == 0 {
            return Err("a placement needs at least one worker".into());
        }
        if let Some(bad) = owner.iter().find(|w| w.0 >= workers) {
            return Err(format!("tile owner {bad:?} is outside the {workers} workers"));
        }
        Ok(Self { workers, owner })
    }

    pub fn digest(&self) -> Digest {
        let mut h = Fnv::new();
        h.u32(self.workers);
        h.u32(self.owner.len() as u32);
        for o in &self.owner {
            h.u32(o.0);
        }
        h.finish()
    }

    pub fn owner_of(&self, tile: TileId) -> WorkerId {
        self.owner[tile.0 as usize]
    }
}

#[cfg(test)]
mod tests;
