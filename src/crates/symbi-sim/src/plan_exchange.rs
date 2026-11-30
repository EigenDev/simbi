// =============================================================================
// plan_exchange.rs
//
// the halo exchange of one axis phase driven by a compiled exchange plan and a
// placement: transfers with both ends on this worker move by the local halo
// transport, sends pack their source region into the fabric's buffer for the
// transfer, receives are posted and their payloads scattered once landed. the
// fabric sees transfer ids and values in the field's element; the field, its region, and the
// iteration order live here.
//
// a phase runs in three calls so a driver can interleave workers: `open_axis`
// (post, grant, pack, local copies), `progress` until done, `finish_axis`
// (scatter and close).
//
// usage:
//  let exchange = PlanExchange::new(&plan, &placement, me, PhaseTable::flat(stages)?);
//  let mut fabric = exchange.fabric(link, session);
//  exchange.open_axis(&fields, &devices, &LocalCopy, &mut fabric, epoch)?;
//  while fabric.progress()? == Progress::Pending {}
//  exchange.finish_axis(&fields, &mut fabric, axis)?;
// =============================================================================

use crate::atlas::{AuditAt, ExchangePlan, ExchangePoint, FinePoint, Placement, SLIP_CELLS, SLIP_SHARED_FACES, SLIP_STATE, Span, TileId, domain_of};
use crate::decomp::HaloTransport;
use crate::phase_table::PhaseTable;

/// which level's phases a plan moves at. the root plan carries the root state, bands and
/// audits at the root points; the seed plan carries the root conserved halos at the prime
/// alone (the fine level's seeding prolongs from them); the fine plan carries the fine
/// state, bands and audits at the fine points and the fine state at the rollback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlanRole {
    RootState,
    /// the continuous-tracer coefficients: every transfer moves at the tracer-coefficient point
    TracerCoefficients,
    RootSeed,
    Fine,
    /// the flux-register contributions: every transfer moves at every fine stage point
    FluxContribution,
    /// the EMF-register contributions: every transfer moves at every fine post-tail point
    EmfContribution,
    /// the neighbor's copies of the staggered faces on a cut: every transfer moves at the
    /// last substep's post-tail point, after the restriction on the tile holding the fine faces
    InterfaceFace,
    /// the copies across a tile's own cut of the faces its received units corrected: every
    /// transfer moves at the corrected-faces point
    CorrectedFace,
    /// a refined tile's parent face stencil gathered from the faces' owners: every transfer
    /// moves at the last root stage point, after the root stages and before the fine subcycle
    FaceStencil,
    /// a refined tile's parent prim stencil gathered from the cells' owners: every transfer moves
    /// at the last root stage point, after the root stages and before the fine subcycle, and at
    /// the primed point, before the stencil's tiles prolong their primed levels
    PrimStencil,
    /// the state of nested level `level >= 2`: its state, bands and audits at its own points,
    /// its state after the primed restriction, after the restriction of the level below it,
    /// and at the rollback
    Nested { level: u8 },
    /// the conserved halos of level `level - 1` at the seed of nested level `level`
    NestedSeed { level: u8 },
    /// nested level `level`'s parent face stencil gathered from the faces' owners on the parent's
    /// partition: every transfer moves at the parent's last stage point of each of its substeps
    NestedFaceStencil { level: u8 },
    /// the flux-register contributions of nested level `level`'s patch faces lying on cuts of
    /// level `level - 1`, on that level's partition: every transfer moves at every stage point of
    /// level `level`
    NestedFluxContribution { level: u8 },
    /// nested level `level`'s parent prim stencil gathered from the cells' owners on the parent's
    /// partition: every transfer moves at the parent's last stage point of each of its substeps,
    /// and at the parent level's primed point
    NestedPrimStencil { level: u8 },
    /// the continuous-tracer coefficients of level `level` on a refined run: every transfer moves
    /// at the level's coefficient point (the root after its stages, a refined level in each of its
    /// substeps)
    LevelCoefficients { level: u8 },
    /// level `level`'s restricted density and band equilibria beside its cuts: every transfer
    /// moves at the band points of the restriction into level `level` (the coarse side of the
    /// band) and into level `level - 1` (the fine side)
    BandSeam { level: u8 },
    /// the faces each cut shares, from their owner to the tile below, at the slip points
    SlipSharedFaces,
    /// one cell field of the slip level at the slip points
    SlipCells,
    /// the fixed isothermal closure field: every transfer moves at the closure point
    Closure,
}

/// a fault injected into one plan's staging at one point, for the gates of the
/// exactly-once rule
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StagingFault {
    /// list every send of this worker twice
    Duplicate,
    /// pack and list none of this worker's sends
    Drop,
}
use symbi_fabric::{Epoch, Fabric, FabricError, Link, PhaseSpec, TransferId, WorkerId};
use symbi_grid::Field;
use symbi_xpu::MemorySpace;

/// a scalar the exchange carries in a field: a halo value of the fabric whose bits an audit
/// compares and which widens into a report
pub trait WireScalar: symbi_fabric::HaloValue + Default + Into<f64> {
    fn bits(self) -> u64;
}

impl WireScalar for f64 {
    fn bits(self) -> u64 {
        self.to_bits()
    }
}

impl WireScalar for f32 {
    fn bits(self) -> u64 {
        u64::from(self.to_bits())
    }
}

/// what one kind of strip cost a worker: the strips moved, their payload, and the time in them
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StripCost {
    pub strips: u64,
    pub bytes: u64,
    pub nanos: u64,
}

impl StripCost {
    fn add(&mut self, cells: usize, spent: std::time::Duration) {
        self.strips += 1;
        self.bytes += 8 * cells as u64;
        self.nanos += spent.as_nanos() as u64;
    }
}

/// what the halo exchange of one axis cost a worker over a part of its march
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AxisExchangeCost {
    /// the phases opened on the axis
    pub phases: u64,
    /// strips gathered into send buffers for another worker
    pub pack: StripCost,
    /// strips scattered from another worker's payloads
    pub unpack: StripCost,
    /// strips copied between two tiles of this worker
    pub copy: StripCost,
    /// staging and opening the phase, the packs and copies included
    pub stage_nanos: u64,
    /// the wait for the phase's transfers
    pub wait_nanos: u64,
    /// scattering the receives and closing the phase
    pub finish_nanos: u64,
}

/// the parts of a march an exchange profile keeps apart: the prime exchange, the first step, and
/// every later step
pub const PROFILE_PARTS: [&str; 3] = ["prime", "first", "steady"];

/// a worker's halo-exchange costs by part of the march and axis
#[derive(Debug, Clone, Default)]
pub struct ExchangeProfile {
    pub parts: [Vec<AxisExchangeCost>; 3],
}

thread_local! {
    static PROFILE: std::cell::RefCell<Option<ExchangeProfile>> = const { std::cell::RefCell::new(None) };
    static PROFILED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// start this thread's exchange profile over `axes` axes
pub fn profile_start(axes: usize) {
    PROFILE.with(|p| *p.borrow_mut() = Some(ExchangeProfile { parts: std::array::from_fn(|_| vec![AxisExchangeCost::default(); axes]) }));
    PROFILED.with(|on| on.set(true));
}

/// end this thread's exchange profile and hand it over
pub fn profile_take() -> Option<ExchangeProfile> {
    PROFILED.with(|on| on.set(false));
    PROFILE.with(|p| p.borrow_mut().take())
}

/// a clock when this thread profiles its exchanges
fn profile_clock() -> Option<std::time::Instant> {
    PROFILED.with(|on| on.get()).then(std::time::Instant::now)
}

fn profile_part(point: ExchangePoint, step: u64) -> usize {
    match (point, step) {
        (ExchangePoint::Prime, _) => 0,
        (_, 0) => 1,
        _ => 2,
    }
}

fn profile_add(point: ExchangePoint, step: u64, axis: usize, add: impl FnOnce(&mut AxisExchangeCost)) {
    PROFILE.with(|p| {
        if let Some(cost) = p.borrow_mut().as_mut().and_then(|profile| profile.parts[profile_part(point, step)].get_mut(axis)) {
            add(cost);
        }
    });
}

/// book one phase of `axis` at `point` of `step` into this thread's exchange profile: the time
/// staging and opening it, waiting on it, and finishing it
pub fn profile_phase(point: ExchangePoint, step: u64, axis: usize, stage: std::time::Duration, wait: std::time::Duration, finish: std::time::Duration) {
    profile_add(point, step, axis, |cost| {
        cost.phases += 1;
        cost.stage_nanos += stage.as_nanos() as u64;
        cost.wait_nanos += wait.as_nanos() as u64;
        cost.finish_nanos += finish.as_nanos() as u64;
    });
}

fn cells_of<const D: usize>(region: &[Span; D]) -> usize {
    region.iter().map(Span::size).product()
}

/// the fields of the tiles a worker holds, found by a tile's whole-grid number: each tile's
/// fields in its plan's schema order
pub trait TileFields<Sc, const D: usize, M: MemorySpace> {
    /// the fields of `tile`, or `None` for a tile this list holds no fields of
    fn of(&self, tile: TileId) -> Option<&[&Field<Sc, D, M>]>;

    /// field `field` of `tile`, which the list holds
    fn at(&self, tile: TileId, field: usize) -> &Field<Sc, D, M> {
        self.of(tile).unwrap_or_else(|| panic!("the field list holds no fields of {tile:?}"))[field]
    }
}

/// one list for every tile of the grid, at the tile's whole-grid number, empty for a tile
/// held elsewhere: the form of a process that holds every tile
impl<Sc, const D: usize, M: MemorySpace> TileFields<Sc, D, M> for Vec<Vec<&Field<Sc, D, M>>> {
    fn of(&self, tile: TileId) -> Option<&[&Field<Sc, D, M>]> {
        self.get(tile.0 as usize).map(Vec::as_slice)
    }
}

/// the lists of the tiles one worker holds and no others: its size follows the worker's
/// tiles, whatever the grid holds elsewhere. each tile's place in it was bound once, where
/// the worker's share of the plan was derived (`PlanExchange::held_tiles`)
pub struct HeldFields<'a, Sc, const D: usize, M: MemorySpace> {
    /// the held tiles by ascending whole-grid number, each with its place in `lists`
    places: &'a HeldTiles,
    lists: Vec<Vec<&'a Field<Sc, D, M>>>,
}

/// the tiles a worker holds and each tile's place among them, found by its whole-grid number
pub struct HeldTiles {
    by_number: Vec<(TileId, u32)>,
}

impl HeldTiles {
    /// `tiles` in the order of their places
    pub fn new(tiles: &[TileId]) -> Self {
        let mut by_number: Vec<(TileId, u32)> = tiles.iter().enumerate().map(|(place, &tile)| (tile, place as u32)).collect();
        by_number.sort_by_key(|&(tile, _)| tile.0);
        Self { by_number }
    }

    /// the tiles held
    pub fn len(&self) -> usize {
        self.by_number.len()
    }

    /// true where the worker holds no tile
    pub fn is_empty(&self) -> bool {
        self.by_number.is_empty()
    }

    /// the place of `tile` in the worker's order
    pub fn place_of(&self, tile: TileId) -> Option<usize> {
        self.by_number.binary_search_by_key(&tile.0, |&(held, _)| held.0).ok().map(|at| self.by_number[at].1 as usize)
    }
}

impl<'a, Sc, const D: usize, M: MemorySpace> HeldFields<'a, Sc, D, M> {
    /// an empty list for each tile of `places`
    pub fn new(places: &'a HeldTiles) -> Self {
        Self { places, lists: vec![Vec::new(); places.len()] }
    }

    /// set the fields of `tile`, which the worker holds
    pub fn set(&mut self, tile: TileId, fields: Vec<&'a Field<Sc, D, M>>) {
        let place = self.places.place_of(tile).unwrap_or_else(|| panic!("a field list for {tile:?}, which this worker's share of the plan leaves to another worker"));
        self.lists[place] = fields;
    }

    /// the field lists built, one for each held tile
    pub fn len(&self) -> usize {
        self.lists.len()
    }

    /// true where no tile is held
    pub fn is_empty(&self) -> bool {
        self.lists.is_empty()
    }
}

impl<Sc, const D: usize, M: MemorySpace> TileFields<Sc, D, M> for HeldFields<'_, Sc, D, M> {
    fn of(&self, tile: TileId) -> Option<&[&Field<Sc, D, M>]> {
        self.places.place_of(tile).map(|place| self.lists[place].as_slice())
    }
}

#[cfg(test)]
mod held_tiles_tests {
    use super::{HeldTiles, TileId};

    #[test]
    fn a_held_tile_is_found_by_its_whole_grid_number_and_a_tile_held_elsewhere_is_absent() {
        // the places follow the order given, whatever the tiles' numbers
        let held = HeldTiles::new(&[TileId(7), TileId(2), TileId(9000)]);
        assert_eq!(held.len(), 3);
        assert_eq!([7, 2, 9000].map(|tile| held.place_of(TileId(tile))), [Some(0), Some(1), Some(2)]);
        assert_eq!([0, 3, 8999, 9001].map(|tile| held.place_of(TileId(tile))), [None; 4]);
        assert!(HeldTiles::new(&[]).is_empty());
    }
}

pub struct PlanExchange<'p, const D: usize> {
    plan: &'p ExchangePlan<D>,
    placement: &'p Placement,
    me: WorkerId,
    table: PhaseTable,
    role: PlanRole,
    /// the fabric transfer id of this plan's first transfer: several plans share one fabric
    /// with disjoint id ranges
    id_offset: u32,
    /// per axis, the places in the plan's transfer list of the transfers this worker has a part
    /// in, as source or destination, in plan order: the worker's share of the validated plan,
    /// derived once
    held: Vec<Vec<u32>>,
    /// the tiles this worker holds, each bound to its place among them by ascending
    /// whole-grid number: the order a field list of the held tiles stands in
    mine: HeldTiles,
}

impl<'p, const D: usize> PlanExchange<'p, D> {
    /// `table` is the phase table every worker of the session walks; its digest is part of
    /// the handshake identity
    pub fn new(plan: &'p ExchangePlan<D>, placement: &'p Placement, me: WorkerId, table: PhaseTable) -> Self {
        debug_assert_eq!(placement.owner.len(), plan.n_tiles());
        let mine = |tile: TileId| placement.owner_of(tile) == me;
        let held = plan
            .axes
            .iter()
            .map(|phase| phase.transfers.iter().enumerate().filter(|(_, t)| mine(t.src) || mine(t.dst)).map(|(at, _)| at as u32).collect())
            .collect();
        Self {
            plan,
            placement,
            me,
            table,
            role: PlanRole::RootState,
            id_offset: 0,
            held,
            mine: HeldTiles::new(&(0..plan.n_tiles() as u32).map(TileId).filter(|&tile| mine(tile)).collect::<Vec<_>>()),
        }
    }

    /// the tiles this worker holds and each one's place in a field list of them
    pub fn held_tiles(&self) -> &HeldTiles {
        &self.mine
    }

    /// the transfers of `axis` this worker has a part in, as source or destination, in plan order
    pub fn held_transfers(&self, axis: usize) -> impl Iterator<Item = &'p crate::atlas::Transfer<D>> + '_ {
        let listed = &self.plan.axes[axis].transfers;
        self.held[axis].iter().map(move |&at| &listed[at as usize])
    }

    /// every transfer's value count where this worker has a part in it and zero elsewhere,
    /// indexed by transfer id: the buffers this worker's endpoint fills or reads
    pub fn held_lens(&self) -> Vec<usize> {
        let mut lens = vec![0; self.plan.transfers().count()];
        for axis in 0..self.plan.axes.len() {
            for t in self.held_transfers(axis) {
                lens[t.id.0 as usize] = t.len;
            }
        }
        lens
    }

    /// this plan's role in the session and the fabric id its transfers start at
    pub fn with_role(mut self, role: PlanRole, id_offset: u32) -> Self {
        self.role = role;
        self.id_offset = id_offset;
        self
    }

    pub fn role(&self) -> PlanRole {
        self.role
    }

    pub fn id_offset(&self) -> u32 {
        self.id_offset
    }

    fn fabric_id(&self, t: &crate::atlas::Transfer<D>) -> TransferId {
        TransferId(t.id.0 + self.id_offset)
    }

    /// whether `t` moves in the exchange of kind `kind` at `point` under this plan's role. a slip
    /// point moves the slip level's state (the run's finest), its shared faces or one of its cell
    /// fields by the exchange's kind, and every coarser level's state at the sync; every other
    /// point has the one kind of its own exchange
    pub fn moves_in(&self, t: &crate::atlas::Transfer<D>, point: ExchangePoint, kind: u8) -> bool {
        if !point.is_slip() {
            return kind == SLIP_STATE && self.moves(t, point);
        }
        let slip_level = self.table.depth().saturating_sub(1);
        let state_level = match self.role {
            PlanRole::RootState => Some(0),
            PlanRole::Fine => Some(1),
            PlanRole::Nested { level } => Some(level),
            _ => None,
        };
        let state = || self.plan.moves_at(t, ExchangePoint::Stage(0));
        match point {
            ExchangePoint::SlipDrain { .. } | ExchangePoint::SlipRebuild { .. } => kind == SLIP_STATE && state_level == Some(slip_level) && state(),
            ExchangePoint::SlipSync { .. } => kind == SLIP_STATE && state_level.is_some_and(|l| l < slip_level) && state(),
            ExchangePoint::SlipSolve { .. } | ExchangePoint::SlipCommit { .. } => match kind {
                SLIP_STATE => state_level == Some(slip_level) && state(),
                SLIP_SHARED_FACES => self.role == PlanRole::SlipSharedFaces,
                SLIP_CELLS => self.role == PlanRole::SlipCells && state(),
                _ => false,
            },
            _ => false,
        }
    }

    /// the kind of the exchange `epoch` names: its `op`'s low bits at an iterative point
    fn kind_of(point: ExchangePoint, op: u8) -> u8 {
        if point.is_iterative() { op % symbi_fabric::PASS_KINDS } else { SLIP_STATE }
    }

    /// whether `t` moves at `point` under this plan's role
    pub fn moves(&self, t: &crate::atlas::Transfer<D>, point: ExchangePoint) -> bool {
        if point.is_slip() {
            return !point.is_iterative() && self.moves_in(t, point, SLIP_STATE);
        }
        match self.role {
            PlanRole::SlipSharedFaces | PlanRole::SlipCells => false,
            PlanRole::RootState => match point {
                ExchangePoint::EquilibriumLevel { level, .. } => level == 0 && self.plan.moves_at(t, point),
                _ => self.plan.moves_at(t, point),
            },
            PlanRole::TracerCoefficients => {
                point == ExchangePoint::TracerCoefficients && self.plan.moves_at(t, ExchangePoint::Stage(0))
            }
            PlanRole::Closure => point == ExchangePoint::Closure && self.plan.moves_at(t, ExchangePoint::Stage(0)),
            PlanRole::RootSeed => point == ExchangePoint::Prime && self.plan.moves_at(t, point),
            PlanRole::Fine => match point {
                ExchangePoint::Fine { point: fine, .. } => {
                    let as_root = match fine {
                        FinePoint::Prolong | FinePoint::Stage(_) | FinePoint::PostTail => ExchangePoint::Stage(0),
                        FinePoint::Troubled(_) => ExchangePoint::Troubled(0),
                        FinePoint::Audit(_) | FinePoint::AuditTail => ExchangePoint::Audit(AuditAt::Prime),
                        FinePoint::Coefficients => return false,
                    };
                    self.plan.moves_at(t, as_root)
                }
                ExchangePoint::Rollback => self.plan.moves_at(t, ExchangePoint::Rollback),
                ExchangePoint::EquilibriumLevel { level: 1, .. } => self.plan.moves_at(t, point),
                // the primed fine state, the fine state after a nested level restricted into it,
                // and the fine state the second level's seed prolongs from
                ExchangePoint::PrimedLevel { level: 1 } | ExchangePoint::NestedRestrict { level: 1, .. } | ExchangePoint::Seed { level: 2 } => {
                    self.plan.moves_at(t, ExchangePoint::Stage(0))
                }
                // the fine level's shared faces are audited with the root's after the prime and
                // before a checkpoint
                ExchangePoint::Audit(AuditAt::Prime) | ExchangePoint::Audit(AuditAt::Checkpoint) => {
                    self.plan.moves_at(t, point)
                }
                _ => false,
            },
            PlanRole::Nested { level } => match point {
                ExchangePoint::Nested { level: l, point: fine, .. } if l == level => {
                    let as_root = match fine {
                        FinePoint::Prolong | FinePoint::Stage(_) | FinePoint::PostTail => ExchangePoint::Stage(0),
                        FinePoint::Troubled(_) => ExchangePoint::Troubled(0),
                        FinePoint::Audit(_) | FinePoint::AuditTail => ExchangePoint::Audit(AuditAt::Prime),
                        FinePoint::Coefficients => return false,
                    };
                    self.plan.moves_at(t, as_root)
                }
                ExchangePoint::NestedRestrict { level: l, .. } if l == level => self.plan.moves_at(t, ExchangePoint::Stage(0)),
                // the level's state the next level's seed prolongs from
                ExchangePoint::Seed { level: l } if l == level + 1 => self.plan.moves_at(t, ExchangePoint::Stage(0)),
                ExchangePoint::EquilibriumLevel { level: l, .. } if l == level => self.plan.moves_at(t, point),
                ExchangePoint::PrimedLevel { level: l } if l == level => self.plan.moves_at(t, ExchangePoint::Stage(0)),
                ExchangePoint::Rollback => self.plan.moves_at(t, ExchangePoint::Rollback),
                ExchangePoint::Audit(AuditAt::Prime) | ExchangePoint::Audit(AuditAt::Checkpoint) => {
                    self.plan.moves_at(t, point)
                }
                _ => false,
            },
            PlanRole::NestedSeed { level } => {
                point == ExchangePoint::Seed { level } && self.plan.moves_at(t, ExchangePoint::Prime)
            }
            PlanRole::NestedFaceStencil { level } => {
                let last = self.table.fine_stages().saturating_sub(1);
                match point {
                    ExchangePoint::Fine { point: FinePoint::Stage(k), .. } => level == 2 && k == last,
                    ExchangePoint::Nested { level: l, point: FinePoint::Stage(k), .. } => l + 1 == level && k == last,
                    _ => false,
                }
            }
            PlanRole::NestedPrimStencil { level } => {
                let last = self.table.fine_stages().saturating_sub(1);
                match point {
                    ExchangePoint::Fine { point: FinePoint::Stage(k), .. } => level == 2 && k == last,
                    ExchangePoint::Nested { level: l, point: FinePoint::Stage(k), .. } => l + 1 == level && k == last,
                    ExchangePoint::PrimedLevel { level: l } => l + 1 == level,
                    _ => false,
                }
            }
            PlanRole::NestedFluxContribution { level } => {
                matches!(point, ExchangePoint::Nested { level: l, point: FinePoint::Stage(_), .. } if l == level)
            }
            PlanRole::FluxContribution => matches!(point, ExchangePoint::Fine { point: FinePoint::Stage(_), .. }),
            PlanRole::EmfContribution => matches!(point, ExchangePoint::Fine { point: FinePoint::PostTail, .. }),
            PlanRole::InterfaceFace => matches!(
                point,
                ExchangePoint::Fine { substep, point: FinePoint::PostTail } if substep + 1 == self.table.substeps()
            ),
            PlanRole::CorrectedFace => point == ExchangePoint::CorrectedFaces,
            PlanRole::FaceStencil => point == ExchangePoint::Stage(self.table.stages() - 1),
            PlanRole::PrimStencil => point == ExchangePoint::Stage(self.table.stages() - 1) || point == ExchangePoint::Primed,
            PlanRole::BandSeam { level } => match point {
                ExchangePoint::BandSeam { level: l, .. } => (l == level || l + 1 == level) && !t.audit,
                _ => false,
            },
            PlanRole::LevelCoefficients { level } => {
                let at_level = match point {
                    ExchangePoint::RootCoefficients => level == 0,
                    ExchangePoint::Fine { point: FinePoint::Coefficients, .. } => level == 1,
                    ExchangePoint::Nested { level: l, point: FinePoint::Coefficients, .. } => l == level,
                    _ => false,
                };
                at_level && self.plan.moves_at(t, ExchangePoint::Stage(0))
            }
        }
    }

    /// the point at which this plan's troubled bands move, for the trouble regions
    fn troubled_point(&self) -> ExchangePoint {
        match self.role {
            PlanRole::Fine => ExchangePoint::Fine { substep: 0, point: FinePoint::Troubled(0) },
            PlanRole::Nested { level } => ExchangePoint::Nested { level, path: 0, point: FinePoint::Troubled(0) },
            _ => ExchangePoint::Troubled(0),
        }
    }

    pub fn plan(&self) -> &'p ExchangePlan<D> {
        self.plan
    }

    pub fn placement(&self) -> &'p Placement {
        self.placement
    }

    pub fn table(&self) -> &PhaseTable {
        &self.table
    }

    /// the epoch of `point`'s phase on `axis`; a point the table lacks is a driver error
    pub fn epoch(&self, point: ExchangePoint, step: u64, attempt: u16, axis: usize) -> Epoch {
        let byte = self
            .table
            .byte_of(point)
            .unwrap_or_else(|| panic!("exchange point {point:?} outside the session's phase table"));
        Epoch {
            round: 0,
            op: 0,
            step,
            attempt,
            point: byte,
            axis: axis as u8,
        }
    }

    fn owns(&self, tile: TileId) -> bool {
        self.placement.owner_of(tile) == self.me
    }

    /// every transfer's value count, indexed by transfer id.
    pub fn lens(&self) -> Vec<usize> {
        let lens: Vec<usize> = self.plan.transfers().map(|t| t.len).collect();
        debug_assert!(
            self.plan
                .transfers()
                .enumerate()
                .all(|(i, t)| t.id == TransferId(i as u32)),
            "transfer ids run in plan order"
        );
        lens
    }

    /// the transfers this worker sends to `[peer][axis]` at the state exchange points.
    pub fn sends_per_peer_axis(&self) -> Vec<Vec<u32>> {
        self.sends_at(ExchangePoint::Prime)
    }

    /// the transfers this worker sends to `[peer][axis]` at a `Troubled` exchange point.
    pub fn trouble_sends_per_peer_axis(&self) -> Vec<Vec<u32>> {
        self.sends_at(ExchangePoint::Troubled(0))
    }

    /// the send counts of every phase of the table, `[byte][peer][axis]`: what this plan
    /// moves at each point under its role
    pub fn phase_counts(&self) -> Vec<Vec<Vec<u32>>> {
        self.table
            .phases()
            .iter()
            .map(|phase| self.sends_at(phase.point))
            .collect()
    }

    /// the send counts of every exchange kind of every iterative point, `(byte, kind, [peer][axis])`
    pub fn pass_counts(&self) -> Vec<(usize, u8, Vec<Vec<u32>>)> {
        let mut out = Vec::new();
        for (byte, phase) in self.table.phases().iter().enumerate() {
            if phase.point.is_iterative() {
                for kind in [SLIP_STATE, SLIP_SHARED_FACES, SLIP_CELLS] {
                    out.push((byte, kind, self.sends_in(phase.point, kind)));
                }
            }
        }
        out
    }

    /// the epoch of the exchange `op` of pass `round` at the iterative `point`, on `axis`
    pub fn pass_epoch(&self, point: ExchangePoint, round: u32, op: u8, step: u64, attempt: u16, axis: usize) -> Epoch {
        Epoch { round, op, ..self.epoch(point, step, attempt, axis) }
    }

    /// the fabric endpoint for this plan alone: every transfer's buffer, the send counts of
    /// every phase of the table, and the table's sequence rules.
    pub fn fabric<L: Link>(&self, link: L, session: symbi_fabric::SessionId) -> Fabric<L> {
        fabric_for(&[self], link, session)
    }

    /// audit every shared interface face after the exchange `at`: the tile below each cut
    /// sends its copy of the face, the tile above compares it with its own bit for bit, and
    /// neither copy is written. both copies are the output of each tile's own curl of the
    /// edge EMFs, so they agree exactly when the two tiles started from the same face values
    /// and computed the same EMFs on the cut; the first differing face is returned as the
    /// error. a pair of tiles held by one worker is compared in place.
    pub fn audit<Sc: WireScalar, M: MemorySpace, L: Link>(
        &self,
        fields: &dyn TileFields<Sc, D, M>,
        fabric: &mut Fabric<L>,
        at: AuditAt,
        step: u64,
        attempt: u16,
        deadline: std::time::Duration,
    ) -> Result<AuditCost, AuditError> {
        self.audit_at(fields, fabric, ExchangePoint::Audit(at), step, attempt, deadline)
    }

    /// `audit` at any audit point of the table, a fine level's included
    pub fn audit_at<Sc: WireScalar, M: MemorySpace, L: Link>(
        &self,
        fields: &dyn TileFields<Sc, D, M>,
        fabric: &mut Fabric<L>,
        point: ExchangePoint,
        step: u64,
        attempt: u16,
        deadline: std::time::Duration,
    ) -> Result<AuditCost, AuditError> {
        let clock = std::time::Instant::now();
        let mut cost = AuditCost::default();
        for axis in 0..D {
            let epoch = self.epoch(point, step, attempt, axis);
            self.audit_open_axis(fields, fabric, epoch, &mut cost)?;
            fabric.wait(deadline)?;
            self.audit_finish_axis(fields, fabric, axis, &mut cost)?;
        }
        cost.elapsed = clock.elapsed();
        Ok(cost)
    }

    /// open the audit phase of `epoch.axis`: compare the interfaces whose two tiles this
    /// worker holds, pack the lower copies bound for another worker, post the receives. the
    /// phase's grants leave on the fabric's next pass, so the caller waits on it at once.
    pub fn audit_open_axis<Sc: WireScalar, M: MemorySpace, L: Link>(
        &self,
        fields: &dyn TileFields<Sc, D, M>,
        fabric: &mut Fabric<L>,
        epoch: Epoch,
        cost: &mut AuditCost,
    ) -> Result<(), AuditError> {
        let (sends, receives) = self.audit_stage_axis(fields, fabric, epoch.axis as usize, cost)?;
        Ok(fabric.open(PhaseSpec {
            epoch,
            sends: &sends,
            receives: &receives,
        })?)
    }

    /// the staging half of `audit_open_axis`: compare the interfaces whose two tiles this
    /// worker holds, pack the lower copies bound for another worker, and name the sends and
    /// receives the phase opens with
    #[allow(clippy::type_complexity)]
    pub fn audit_stage_axis<Sc: WireScalar, M: MemorySpace, L: Link>(
        &self,
        fields: &dyn TileFields<Sc, D, M>,
        fabric: &mut Fabric<L>,
        axis: usize,
        cost: &mut AuditCost,
    ) -> Result<(Vec<(TransferId, WorkerId)>, Vec<(TransferId, WorkerId)>), AuditError> {
        let mut sends = Vec::new();
        let mut receives = Vec::new();
        for t in self.audits(axis) {
            let f = t.field as usize;
            match (self.owns(t.src), self.owns(t.dst)) {
                (true, true) => {
                    let mut below = vec![Sc::default(); t.len];
                    gather(fields.at(t.src, f), &t.src_region, &mut below);
                    compare(self.plan, t, fields.at(t.dst, f), &below)?;
                    cost.faces += t.len as u64;
                }
                (true, false) => {
                    let field = fields.at(t.src, f);
                    fabric.pack_as::<Sc>(self.fabric_id(t), |buf| gather(field, &t.src_region, buf))?;
                    sends.push((self.fabric_id(t), self.placement.owner_of(t.dst)));
                    cost.wire_bytes += 8 * t.len as u64;
                }
                (false, true) => receives.push((self.fabric_id(t), self.placement.owner_of(t.src))),
                (false, false) => {}
            }
        }
        Ok((sends, receives))
    }

    /// compare every landed lower copy of `axis` with this worker's upper copy and close
    /// the phase.
    pub fn audit_finish_axis<Sc: WireScalar, M: MemorySpace, L: Link>(
        &self,
        fields: &dyn TileFields<Sc, D, M>,
        fabric: &mut Fabric<L>,
        axis: usize,
        cost: &mut AuditCost,
    ) -> Result<(), AuditError> {
        self.audit_land_axis(fields, fabric, axis, cost)?;
        Ok(fabric.close()?)
    }

    /// compare every landed lower copy of `axis` with this worker's upper copy, the phase
    /// left open for the other plans sharing it
    pub fn audit_land_axis<Sc: WireScalar, M: MemorySpace, L: Link>(
        &self,
        fields: &dyn TileFields<Sc, D, M>,
        fabric: &mut Fabric<L>,
        axis: usize,
        cost: &mut AuditCost,
    ) -> Result<(), AuditError> {
        for t in self.audits(axis) {
            if self.owns(t.dst) && !self.owns(t.src) {
                let field = fields.at(t.dst, t.field as usize);
                compare(self.plan, t, field, fabric.payload_as::<Sc>(self.fabric_id(t))?)?;
                fabric.mark_unpacked(self.fabric_id(t))?;
                cost.faces += t.len as u64;
            }
        }
        Ok(())
    }

    /// whether the plan audits any interface: true exactly when it carries a face field
    /// and a cut along that field's axis. a plan-wide fact, so every worker agrees on it.
    pub fn has_audits(&self) -> bool {
        self.plan.transfers().any(|t| t.audit)
    }

    /// the audits of `axis` this worker has a part in
    fn audits(&self, axis: usize) -> impl Iterator<Item = &crate::atlas::Transfer<D>> {
        self.held_transfers(axis).filter(|t| t.audit)
    }

    /// the ghost regions of `tile` that a `Troubled` exchange writes, from every neighbor,
    /// local or remote: where a neighbor's troubled cell shows up on this tile.
    pub fn trouble_regions(&self, tile: TileId) -> Vec<symbi_algebra::Domain<D>> {
        let at = self.troubled_point();
        let lands = |t: &&crate::atlas::Transfer<D>| t.dst == tile && self.moves(t, at);
        if self.owns(tile) {
            // every transfer into a held tile is in the worker's share of the plan
            return (0..self.plan.axes.len()).flat_map(|axis| self.held_transfers(axis)).filter(lands).map(|t| domain_of(&t.dst_region)).collect();
        }
        self.plan.transfers().filter(lands).map(|t| domain_of(&t.dst_region)).collect()
    }

    /// whether the exchange at `point` leaves the primitive halo of held tile `tile` holding its
    /// neighbors' values as they stand: every transfer of the state into the tile, the cell and
    /// face fields a stage exchange moves, moves at `point`. a troubled point moves the flag
    /// band alone and an audit point compares faces, so a tile with a neighbor across a cut
    /// keeps the halo it had there; a tile with no such neighbor has no halo to bring up
    pub fn refreshes_state_halo(&self, tile: TileId, point: ExchangePoint) -> bool {
        (0..self.plan.axes.len())
            .flat_map(|axis| self.held_transfers(axis))
            .filter(|t| t.dst == tile && self.plan.moves_at(t, ExchangePoint::Stage(0)))
            .all(|t| self.moves(t, point))
    }

    /// the local index of global cell `cell` on `tile`, when the tile's interior holds it.
    pub fn local_cell(&self, tile: TileId, cell: [isize; D]) -> Option<[isize; D]> {
        let layout = &self.plan.tiles[tile.0 as usize];
        let local: [isize; D] = std::array::from_fn(|ax| layout.interior[ax].lo + (cell[ax] - layout.offset[ax]));
        (0..D)
            .all(|ax| layout.interior[ax].lo <= local[ax] && local[ax] < layout.interior[ax].hi)
            .then_some(local)
    }

    fn sends_at(&self, point: ExchangePoint) -> Vec<Vec<u32>> {
        self.sends_in(point, SLIP_STATE)
    }

    /// the transfers this worker sends to `[peer][axis]` in the exchange of kind `kind` at `point`
    fn sends_in(&self, point: ExchangePoint, kind: u8) -> Vec<Vec<u32>> {
        let mut counts = vec![vec![0u32; D]; self.placement.workers as usize];
        for t in self.plan.transfers().filter(|t| self.moves_in(t, point, kind)) {
            if self.owns(t.src) && !self.owns(t.dst) {
                counts[self.placement.owner_of(t.dst).0 as usize][t.axis as usize] += 1;
            }
        }
        counts
    }

    /// open the phase of `epoch.axis`: move the both-local transfers, pack the sends, post
    /// the receives. `fields[tile][field]` lists each held tile's fields in schema order;
    /// tiles this worker does not hold are never indexed.
    pub fn open_axis<Sc: WireScalar, M: MemorySpace, T: HaloTransport<Sc>, L: Link>(
        &self,
        fields: &dyn TileFields<Sc, D, M>,
        devices: &[i32],
        transport: &T,
        fabric: &mut Fabric<L>,
        epoch: Epoch,
    ) -> Result<(), FabricError> {
        let (sends, receives) = self.stage_axis(fields, devices, transport, fabric, epoch)?;
        fabric.open(PhaseSpec {
            epoch,
            sends: &sends,
            receives: &receives,
        })
    }

    /// the first half of `open_axis`: the both-local transfers moved, the sends packed, and
    /// the sends and receives of the phase returned for the caller to open, so several
    /// plans can share one phase
    pub fn stage_axis<Sc: WireScalar, M: MemorySpace, T: HaloTransport<Sc>, L: Link>(
        &self,
        fields: &dyn TileFields<Sc, D, M>,
        devices: &[i32],
        transport: &T,
        fabric: &mut Fabric<L>,
        epoch: Epoch,
    ) -> Result<(Vec<(TransferId, WorkerId)>, Vec<(TransferId, WorkerId)>), FabricError> {
        self.stage_axis_faulted(fields, devices, transport, fabric, epoch, None)
    }

    /// `stage_axis` with a fault injected into this worker's sends
    pub fn stage_axis_faulted<Sc: WireScalar, M: MemorySpace, T: HaloTransport<Sc>, L: Link>(
        &self,
        fields: &dyn TileFields<Sc, D, M>,
        devices: &[i32],
        transport: &T,
        fabric: &mut Fabric<L>,
        epoch: Epoch,
        fault: Option<StagingFault>,
    ) -> Result<(Vec<(TransferId, WorkerId)>, Vec<(TransferId, WorkerId)>), FabricError> {
        self.stage_axis_into(fields, fields, devices, transport, fabric, epoch, fault)
    }

    /// `stage_axis_faulted` for a plan reading `fields` and writing `dst_fields`: a transfer
    /// held within this worker copies from the one list into the other
    #[allow(clippy::too_many_arguments)]
    pub fn stage_axis_into<Sc: WireScalar, M: MemorySpace, T: HaloTransport<Sc>, L: Link>(
        &self,
        fields: &dyn TileFields<Sc, D, M>,
        dst_fields: &dyn TileFields<Sc, D, M>,
        devices: &[i32],
        transport: &T,
        fabric: &mut Fabric<L>,
        epoch: Epoch,
        fault: Option<StagingFault>,
    ) -> Result<(Vec<(TransferId, WorkerId)>, Vec<(TransferId, WorkerId)>), FabricError> {
        let point = self
            .table
            .point_of(epoch.point)
            .expect("an exchange epoch names a point of the session's phase table");
        let kind = Self::kind_of(point, epoch.op);
        let mut sends = Vec::new();
        let mut receives = Vec::new();
        // a transfer between two tiles of other workers is no part of this worker's stage
        for t in self.held_transfers(epoch.axis as usize).filter(|t| self.moves_in(t, point, kind)) {
            let (src, dst) = (t.src.0 as usize, t.dst.0 as usize);
            let f = t.field as usize;
            let clock = profile_clock();
            match (self.owns(t.src), self.owns(t.dst)) {
                (true, true) => {
                    transport.copy_region(
                        fields.at(t.src, f),
                        &domain_of(&t.src_region),
                        dst_fields.at(t.dst, f),
                        &domain_of(&t.dst_region),
                        devices[src],
                        devices[dst],
                    );
                    if let Some(clock) = clock {
                        profile_add(point, epoch.step, epoch.axis as usize, |cost| cost.copy.add(cells_of(&t.src_region), clock.elapsed()));
                    }
                }
                (true, false) => {
                    if fault == Some(StagingFault::Drop) {
                        continue;
                    }
                    let field = fields.at(t.src, f);
                    fabric.pack_as::<Sc>(self.fabric_id(t), |buf| gather(field, &t.src_region, buf))?;
                    if let Some(clock) = clock {
                        profile_add(point, epoch.step, epoch.axis as usize, |cost| cost.pack.add(cells_of(&t.src_region), clock.elapsed()));
                    }
                    sends.push((self.fabric_id(t), self.placement.owner_of(t.dst)));
                    if fault == Some(StagingFault::Duplicate) {
                        sends.push((self.fabric_id(t), self.placement.owner_of(t.dst)));
                    }
                }
                (false, true) => receives.push((self.fabric_id(t), self.placement.owner_of(t.src))),
                (false, false) => unreachable!("a held transfer names a tile of this worker"),
            }
        }
        transport.complete();
        Ok((sends, receives))
    }

    /// scatter every landed receive of `axis` into its destination region and close the phase.
    pub fn finish_axis<Sc: WireScalar, M: MemorySpace, L: Link>(
        &self,
        fields: &dyn TileFields<Sc, D, M>,
        fabric: &mut Fabric<L>,
        axis: usize,
    ) -> Result<(), FabricError> {
        self.finish_axis_at(fields, fabric, axis, ExchangePoint::Prime)
    }

    /// `finish_axis` for the phase opened at `point`, which selects the fields that moved.
    pub fn finish_axis_at<Sc: WireScalar, M: MemorySpace, L: Link>(
        &self,
        fields: &dyn TileFields<Sc, D, M>,
        fabric: &mut Fabric<L>,
        axis: usize,
        point: ExchangePoint,
    ) -> Result<(), FabricError> {
        self.unpack_axis_at(fields, fabric, axis, point)?;
        fabric.close()
    }

    /// the first half of `finish_axis_at`: every landed receive of `axis` scattered into its
    /// destination region, the phase left open for the caller to close
    /// whether every transfer this worker receives lands inside the destination field it names:
    /// `fields` holds, per destination tile, the fields the plan writes. a gathered stencil's
    /// boxes are derived from the partition on every worker and the held fields by the builder, so
    /// this compares the two before the session moves a value; the first transfer landing past
    /// its field is named
    pub fn check_destinations<Sc: WireScalar, M: MemorySpace>(&self, fields: &dyn TileFields<Sc, D, M>) -> Result<(), String> {
        for t in self.plan.transfers().filter(|t| self.owns(t.dst)) {
            let field = fields
                .of(t.dst)
                .and_then(|list| list.get(t.field as usize))
                .ok_or_else(|| format!("{:?} plan: tile {:?} holds no field {} the plan writes", self.role, t.dst, t.field))?;
            let dom = field.domain();
            if !(0..D).all(|a| t.dst_region[a].lo >= dom.spaces[a].lo && t.dst_region[a].hi <= dom.spaces[a].hi) {
                return Err(format!(
                    "{:?} plan: transfer {:?} lands field {} of tile {:?} over {:?}, past the held field's domain {:?}",
                    self.role, t.id, t.field, t.dst, t.dst_region, dom.spaces
                ));
            }
        }
        Ok(())
    }

    pub fn unpack_axis_at<Sc: WireScalar, M: MemorySpace, L: Link>(
        &self,
        fields: &dyn TileFields<Sc, D, M>,
        fabric: &mut Fabric<L>,
        axis: usize,
        point: ExchangePoint,
    ) -> Result<(), FabricError> {
        let kind = Self::kind_of(point, fabric.phase_epoch().map_or(0, |e| e.op));
        let step = fabric.phase_epoch().map_or(0, |e| e.step);
        let moved = self.held_transfers(axis).filter(|t| self.moves_in(t, point, kind));
        for t in moved {
            if self.owns(t.dst) && !self.owns(t.src) {
                let field = fields.at(t.dst, t.field as usize);
                let dom = field.domain();
                assert!(
                    (0..D).all(|a| t.dst_region[a].lo >= dom.spaces[a].lo && t.dst_region[a].hi <= dom.spaces[a].hi),
                    "{:?} plan at {point:?}: transfer {:?} from tile {:?} lands field {} of tile {:?} over {:?}, past the \
                     field's domain {:?}",
                    self.role,
                    t.id,
                    t.src,
                    t.field,
                    t.dst,
                    t.dst_region,
                    dom.spaces
                );
                let clock = profile_clock();
                scatter(field, &t.dst_region, fabric.payload_as::<Sc>(self.fabric_id(t))?);
                fabric.mark_unpacked(self.fabric_id(t))?;
                if let Some(clock) = clock {
                    profile_add(point, step, axis, |cost| cost.unpack.add(cells_of(&t.dst_region), clock.elapsed()));
                }
            }
        }
        Ok(())
    }
}

/// the send counts of every phase of a session, summed over its plans, each distinct `[peer][axis]`
/// row held once. a plan's counts at a nested point read the point's level and kind and never its
/// substep path (the move rules match the path away), so the summed row is computed once per point
/// with its path cleared and every phase along the paths names that row; a computed row joins the
/// row it equals in every count. the session's table is walked phase by phase, holding one summed
/// row at a time
pub fn session_phase_counts<const D: usize>(plans: &[&PlanExchange<'_, D>]) -> symbi_fabric::PhaseCounts {
    let first = plans.first().expect("at least one plan");
    let workers = first.placement.workers as usize;
    let mut class_of_point: std::collections::HashMap<ExchangePoint, u32> = std::collections::HashMap::new();
    let mut builder = symbi_fabric::PhaseCountsBuilder::default();
    for phase in first.table.phases() {
        let key = phase.point.without_path();
        let class = match class_of_point.get(&key) {
            Some(&class) => class,
            None => {
                let mut row = vec![vec![0u32; D]; workers];
                for plan in plans {
                    for (sum, per_axis) in row.iter_mut().zip(plan.sends_at(phase.point)) {
                        for (s, c) in sum.iter_mut().zip(per_axis) {
                            *s += c;
                        }
                    }
                }
                let class = builder.class_for(row);
                class_of_point.insert(key, class);
                class
            }
        };
        builder.push_class(class);
    }
    builder.finish()
}

/// one fabric endpoint for several plans of one session: the plans' transfers occupy
/// disjoint id ranges in offset order (each plan's `id_offset` is the sum of the lengths of
/// the plans before it), the send counts of every phase are summed over the plans, and the
/// sequence rules come from the shared phase table. every plan names the same worker, the
/// same worker count and the same table.
pub fn fabric_for<const D: usize, L: Link>(
    plans: &[&PlanExchange<'_, D>],
    link: L,
    session: symbi_fabric::SessionId,
) -> Fabric<L> {
    let first = plans.first().expect("at least one plan");
    let mut lens = Vec::new();
    for plan in plans {
        assert_eq!(plan.me, first.me, "every plan of a session names one worker");
        assert_eq!(plan.placement.workers, first.placement.workers);
        assert_eq!(plan.table.digest(), first.table.digest(), "every plan walks one phase table");
        assert_eq!(plan.id_offset as usize, lens.len(), "plans occupy disjoint id ranges in offset order");
        // a buffer for each transfer this worker fills or reads; the ids keep their plan places
        lens.extend(plan.held_lens());
    }
    let counts = session_phase_counts(plans);
    let mut passes: std::collections::BTreeMap<(usize, u8), Vec<Vec<u32>>> = std::collections::BTreeMap::new();
    for plan in plans {
        for (byte, kind, per_peer) in plan.pass_counts() {
            let entry = passes.entry((byte, kind)).or_insert_with(|| vec![vec![0u32; D]; first.placement.workers as usize]);
            for (peer, per_axis) in per_peer.into_iter().enumerate() {
                for (axis, c) in per_axis.into_iter().enumerate() {
                    entry[peer][axis] += c;
                }
            }
        }
    }
    let prime = first.table.byte_of(ExchangePoint::Prime).expect("every table holds the prime") as usize;
    let default = counts.get(prime).expect("the prime has counts").clone();
    // every transfer holds its values in the element of the field it carries
    let elements: Vec<symbi_fabric::Element> =
        plans.iter().flat_map(|plan| plan.plan.transfers().map(|t| plan.plan.schema.entries[t.field as usize].element)).collect();
    let fabric = Fabric::new(link, first.me, session, first.placement.workers as usize, D, &lens, default)
        .with_elements(&elements)
        .with_count_classes(counts)
        .with_phase_rules(first.table.rules());
    passes.into_iter().fold(fabric, |f, ((byte, kind), c)| f.with_pass_counts(byte, kind, c))
}

/// what one interface audit cost this worker.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AuditCost {
    /// faces this worker compared
    pub faces: u64,
    /// payload bytes this worker sent
    pub wire_bytes: u64,
    pub elapsed: std::time::Duration,
}

/// two tiles hold different values for one shared interface face.
#[derive(Debug, Clone, PartialEq)]
pub struct InterfaceMismatch {
    pub below: TileId,
    pub above: TileId,
    pub axis: u8,
    pub field: String,
    /// the face's index in the upper tile's local index space
    pub face: Vec<isize>,
    pub below_value: f64,
    pub above_value: f64,
}

impl std::fmt::Display for InterfaceMismatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "shared-face mismatch on {} across axis {}: tile {:?} holds {:e} ({:#018x}) and tile \
             {:?} holds {:e} ({:#018x}) at face {:?} of the upper tile",
            self.field,
            self.axis,
            self.below,
            self.below_value,
            self.below_value.to_bits(),
            self.above,
            self.above_value,
            self.above_value.to_bits(),
            self.face
        )
    }
}

#[derive(Debug)]
pub enum AuditError {
    Fabric(FabricError),
    Mismatch(InterfaceMismatch),
}

impl From<FabricError> for AuditError {
    fn from(e: FabricError) -> Self {
        AuditError::Fabric(e)
    }
}

impl From<InterfaceMismatch> for AuditError {
    fn from(e: InterfaceMismatch) -> Self {
        AuditError::Mismatch(e)
    }
}

/// compare the lower tile's copy `theirs` of an audited face with the upper tile's own copy
/// in `field`, bit for bit, in region iteration order.
fn compare<const D: usize, Sc: WireScalar, M: MemorySpace>(
    plan: &ExchangePlan<D>,
    t: &crate::atlas::Transfer<D>,
    field: &Field<Sc, D, M>,
    theirs: &[Sc],
) -> Result<(), InterfaceMismatch> {
    let view = field.view();
    for (c, below) in domain_of(&t.dst_region).iter().zip(theirs) {
        let above = *view.at(c);
        if above.bits() != below.bits() {
            return Err(InterfaceMismatch {
                below: t.src,
                above: t.dst,
                axis: t.axis,
                field: plan.schema.entries[t.field as usize].name.clone(),
                face: c.to_vec(),
                below_value: (*below).into(),
                above_value: above.into(),
            });
        }
    }
    Ok(())
}

/// read `region` of `field` into `buf` in region iteration order.
pub fn gather<const D: usize, Sc: WireScalar, M: MemorySpace>(
    field: &Field<Sc, D, M>,
    region: &[Span; D],
    buf: &mut [Sc],
) {
    let dom = field.domain();
    for a in 0..D {
        assert!(
            region[a].lo >= dom.spaces[a].lo && region[a].hi <= dom.spaces[a].hi,
            "a transfer's source region {region:?} lies outside its field's domain {:?} on axis {a}: the \
             plan's tile layout and the tile's store disagree",
            dom.spaces
        );
    }
    let view = field.view();
    for (slot, c) in buf.iter_mut().zip(domain_of(region).iter()) {
        *slot = *view.at(c);
    }
}

/// write `buf` over `region` of `field` in region iteration order.
pub fn scatter<const D: usize, Sc: WireScalar, M: MemorySpace>(
    field: &Field<Sc, D, M>,
    region: &[Span; D],
    buf: &[Sc],
) {
    let dom = field.domain();
    for a in 0..D {
        assert!(
            region[a].lo >= dom.spaces[a].lo && region[a].hi <= dom.spaces[a].hi,
            "a transfer's destination region {region:?} lies outside its field's domain {:?} on axis {a}: the \
             plan's tile layout and the tile's store disagree",
            dom.spaces
        );
    }
    let mut view = field.view_mut();
    for (c, value) in domain_of(region).iter().zip(buf) {
        *view.at_mut(c) = *value;
    }
}

/// audit the shared interface faces of several plans of one session in one phase per axis at
/// `point`: each plan compares its local pairs and stages its remote copies, the phase opens
/// once with the union, and every landed copy is compared against its plan's upper copy. the
/// first differing face ends the audit as an error
pub fn audit_plans<const D: usize, Sc: WireScalar, M: MemorySpace, L: Link>(
    parts: &[(&PlanExchange<'_, D>, &dyn TileFields<Sc, D, M>)],
    fabric: &mut Fabric<L>,
    point: ExchangePoint,
    step: u64,
    attempt: u16,
    deadline: std::time::Duration,
) -> Result<AuditCost, AuditError> {
    let clock = std::time::Instant::now();
    let mut cost = AuditCost::default();
    let first = parts.first().expect("at least one plan").0;
    for axis in 0..D {
        let epoch = first.epoch(point, step, attempt, axis);
        let mut sends = Vec::new();
        let mut receives = Vec::new();
        for (plan, fields) in parts {
            let (s, r) = plan.audit_stage_axis(*fields, fabric, axis, &mut cost)?;
            sends.extend(s);
            receives.extend(r);
        }
        fabric.open(PhaseSpec { epoch, sends: &sends, receives: &receives })?;
        fabric.wait(deadline)?;
        for (plan, fields) in parts {
            plan.audit_land_axis(*fields, fabric, axis, &mut cost)?;
        }
        fabric.close()?;
    }
    cost.elapsed = clock.elapsed();
    Ok(cost)
}
