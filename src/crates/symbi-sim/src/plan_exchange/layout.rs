// =============================================================================
// layout.rs
//
// lay out data by exchange role.
//
// usage:
//   cargo check -p symbi-sim
// =============================================================================

use super::{ExchangePoint, Field, MemorySpace, Span, TileId};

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

/// a scalar the exchange carries in a field: a halo value of the fabric whose bits an audit
/// compares and which widens into a report
pub trait WireScalar: symbi_fabric::HaloValue + Default + Into<f64> {
    fn bits(self) -> u64;

    /// toggle one mantissa bit to exercise interface audits at field width
    fn perturb_low_bit(self) -> Self;
}

impl WireScalar for f64 {
    fn perturb_low_bit(self) -> Self {
        Self::from_bits(self.to_bits() ^ 1)
    }

    fn bits(self) -> u64 {
        self.to_bits()
    }
}

impl WireScalar for f32 {
    fn perturb_low_bit(self) -> Self {
        Self::from_bits(self.to_bits() ^ 1)
    }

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
    pub(super) fn add(&mut self, cells: usize, spent: std::time::Duration) {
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
pub(super) fn profile_clock() -> Option<std::time::Instant> {
    PROFILED.with(|on| on.get()).then(std::time::Instant::now)
}

fn profile_part(point: ExchangePoint, step: u64) -> usize {
    match (point, step) {
        (ExchangePoint::Prime, _) => 0,
        (_, 0) => 1,
        _ => 2,
    }
}

pub(super) fn profile_add(point: ExchangePoint, step: u64, axis: usize, add: impl FnOnce(&mut AxisExchangeCost)) {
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

pub(super) fn cells_of<const D: usize>(region: &[Span; D]) -> usize {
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
    pub(super) by_number: Vec<(TileId, u32)>,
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
