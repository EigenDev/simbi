// =============================================================================
// points.rs
//
// locate data exchanges on the mesh.
//
// usage:
//   cargo check -p symbi-sim
// =============================================================================


/// the position of an exchange inside a step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExchangePoint {
    Prime,
    /// after the refined levels are seeded and primed: the primed root, whose covered cells and
    /// faces now hold the restriction of the seeded fine level, reaches the neighbors' halos
    /// before the first stage reads them
    Primed,
    Stage(u8),
    /// inside stage `k`, between the troubled-cell mark and the correction: the flags cross
    /// the cuts so both tiles sharing a face take one flux there.
    Troubled(u8),
    /// after the accepted step's post-step operations recovered the primitives: the cut halos
    /// carry them before the next step's first reader and the checkpoint
    PostStep,
    /// after the immersed bodies' surface operations rescaled the conserved state and the
    /// primitives were recovered from it: the cut halos carry the drained gas before the next
    /// step's reconstruction and the checkpoint
    PostBody,
    /// after the accepted step's continuous-tracer coefficients were materialized and their
    /// physical ghosts filled: the cut ghosts carry the neighbors' coefficients before the
    /// tracers interpolate them
    TracerCoefficients,
    /// before every other point of a run under a fixed isothermal closure field: each tile's
    /// stored closure crosses the cuts once, so every cut ghost holds its neighbor's cell before
    /// the first kernel reads it
    Closure,
    /// before the prime of a run that declares a stationary target: the target seeded on every
    /// tile crosses the cuts, so the probe stage that reads its imbalance off sees whole stencils
    EquilibriumPrime,
    /// the probe stage's troubled flags across the cuts
    EquilibriumTroubled,
    /// inside the restriction into level `level` along its substep path `path`: the restricted
    /// densities and the band chains' equilibria beside the cuts inside the band of the seam on
    /// `axis` (its `high` side) of the finer level's patch, the start the far tiles resume their
    /// chains from, across the `hop`-th cut from the seam
    BandSeam { level: u8, path: u32, axis: u8, high: bool, hop: u8 },
    /// inside the restriction into level `level` along its substep path `path`, before its bands:
    /// the level's halos carry the uncovered cells the tiles beside a neighbor's patch refluxed and
    /// recovered, the start of a band whose patch face lies on a cut
    BandStart { level: u8, path: u32 },
    Rollback,
    /// after the named exchange: each tile below a cut sends its copy of the shared
    /// interface face to the tile above, which compares it with its own bit for bit. the
    /// audit reads both copies and writes neither.
    Audit(AuditAt),
    /// one point of one fine substep of a refined run: the fine plan moves here, the root
    /// plan carries nothing
    Fine { substep: u8, point: FinePoint },
    /// after the tiles beside a neighbor's patch applied their received register units: the
    /// staggered faces those applications wrote on a cut reach the tile across it before any
    /// tile recovers its cells beside the patch
    CorrectedFaces,
    /// after the restriction and the reflux into the root: the root halos carry the
    /// restricted covered cells before the next step's prolongation snapshot and the
    /// checkpoint read them
    Restrict,
    /// one point of one substep of a nested refined level `level >= 2`: `path` numbers the
    /// substep along the subcycles of every level above it (`path = parent_path * 2 + s`);
    /// that level's plan moves here
    Nested { level: u8, path: u32, point: FinePoint },
    /// after the restriction of level `level + 1` into level `level` within the substep
    /// `path` of level `level`: that level's halos carry the restricted covered cells
    NestedRestrict { level: u8, path: u32 },
    /// at initialization, before level `level >= 2` is seeded by prolongation: the conserved
    /// halos of level `level - 1` cross its cuts
    /// refined level `level`'s state after the prime, its cut halos crossing coarsest level
    /// first: each level primes from its parent's crossed halos before its own cross, and the next
    /// level's parent prim stencils gather from it here
    PrimedLevel { level: u8 },
    Seed { level: u8 },
    /// after the horizon-excision sweep of stage `k`, or of the accepted step's post-step
    /// operations when `k` is the stage count: the cut halos carry the swept cells before the
    /// rebuild reads them
    ExciseSweep(u8),
    /// after the excision rebuild of stage `k`, or of the post-step when `k` is the stage count:
    /// the cut halos carry the rebuilt cells before the stage exchange or the next step reads them
    ExciseRebuild(u8),
    /// a declared stationary target's probe on a refined run, at initialization once every level
    /// is seeded: level `level`'s primed target crosses its cuts, or, `troubled`, its probe
    /// stage's troubled flags do
    EquilibriumLevel { level: u8, troubled: bool },
    /// after the root stages of a refined run carrying continuous tracers: the root's accepted ito
    /// coefficients cross the cuts before the fine level prolongs them
    RootCoefficients,
    /// a magnetic-slip run's material drain over half the root step `half` (0 opening, 1
    /// closing): the slip level's halos after its recovery
    SlipDrain { half: u8 },
    /// the implicit slip solve of half `half`, iterative: each pass (0 the prologue, r the r-th
    /// iteration) refreshes the slip level's faces and cell fields across the cuts
    SlipSolve { half: u8 },
    /// the slip commit of half `half`, iterative in one pass: the midpoint faces and cells, then
    /// the committed faces and cells
    SlipCommit { half: u8 },
    /// the slip level's halos after the recovery that follows a slip half
    SlipRebuild { half: u8 },
    /// on a refined run, every coarser level's halos after the finest state synced onto it
    SlipSync { half: u8 },
}

/// the kinds of exchange inside a pass of an iterative slip point, in the low two bits of its
/// `op`: the slip level's production halos, the faces each cut shares carried from their owner,
/// one cell field
pub const SLIP_STATE: u8 = 0;

pub const SLIP_SHARED_FACES: u8 = 1;

pub const SLIP_CELLS: u8 = 2;

impl ExchangePoint {
    /// whether the point's exchanges repeat inside one attempt, each numbered by its pass and its
    /// place in the pass
    pub fn is_iterative(&self) -> bool {
        matches!(self, ExchangePoint::SlipSolve { .. } | ExchangePoint::SlipCommit { .. })
    }

    /// whether the point belongs to a magnetic-slip root step
    pub fn is_slip(&self) -> bool {
        matches!(
            self,
            ExchangePoint::SlipDrain { .. }
                | ExchangePoint::SlipSolve { .. }
                | ExchangePoint::SlipCommit { .. }
                | ExchangePoint::SlipRebuild { .. }
                | ExchangePoint::SlipSync { .. }
        )
    }
}

/// the points of one fine substep, in order
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FinePoint {
    /// after the prolongation and the physical fill: the fine cut halos
    Prolong,
    Troubled(u8),
    Stage(u8),
    Audit(u8),
    /// after the fine tail's recovery and physical fill: the fine cut halos again, and the
    /// EMF contributions of the substep
    PostTail,
    /// the interface audit of the post-tail exchange
    AuditTail,
    /// after the substep's stages of a run carrying continuous tracers: the level's accepted ito
    /// coefficients cross its cuts before a finer level prolongs them and its tracers read them
    Coefficients,
}

/// the exchange an interface audit follows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AuditAt {
    Prime,
    Stage(u8),
    Rollback,
    Restrict,
    /// before a checkpoint is opened, after the step's last exchange
    Checkpoint,
}

impl ExchangePoint {
    /// whether this point is a `Troubled` exchange on any level
    pub fn is_troubled(self) -> bool {
        matches!(
            self,
            ExchangePoint::Troubled(_)
                | ExchangePoint::Fine { point: FinePoint::Troubled(_), .. }
                | ExchangePoint::Nested { point: FinePoint::Troubled(_), .. }
        )
    }

    /// whether this point is an interface audit on any level
    pub fn is_audit(self) -> bool {
        matches!(
            self,
            ExchangePoint::Audit(_)
                | ExchangePoint::Fine { point: FinePoint::Audit(_) | FinePoint::AuditTail, .. }
                | ExchangePoint::Nested { point: FinePoint::Audit(_) | FinePoint::AuditTail, .. }
        )
    }

    /// whether this point belongs to a refined level
    pub fn is_fine(self) -> bool {
        matches!(
            self,
            ExchangePoint::Fine { .. }
                | ExchangePoint::Nested { .. }
                | ExchangePoint::NestedRestrict { .. }
                | ExchangePoint::Seed { .. }
                | ExchangePoint::PrimedLevel { .. }
        )
    }

    /// a stable code of the point's kind and indices for the phase table's digest: the kind in
    /// the top byte, the first index in the next 32 bits, the second in the low 16
    pub fn kind_code(self) -> u64 {
        let (kind, a, b): (u64, u32, u32) = match self {
            ExchangePoint::Prime => (0, 0, 0),
            ExchangePoint::Primed => (18, 0, 0),
            ExchangePoint::Stage(k) => (1, k as u32, 0),
            ExchangePoint::Troubled(k) => (2, k as u32, 0),
            ExchangePoint::PostStep => (3, 0, 0),
            ExchangePoint::PostBody => (27, 0, 0),
            ExchangePoint::TracerCoefficients => (28, 0, 0),
            ExchangePoint::EquilibriumPrime => (29, 0, 0),
            ExchangePoint::EquilibriumTroubled => (30, 0, 0),
            ExchangePoint::Rollback => (4, 0, 0),
            ExchangePoint::Audit(AuditAt::Prime) => (5, 0, 0),
            ExchangePoint::Audit(AuditAt::Stage(k)) => (6, k as u32, 0),
            ExchangePoint::Audit(AuditAt::Rollback) => (7, 0, 0),
            ExchangePoint::Audit(AuditAt::Restrict) => (8, 0, 0),
            ExchangePoint::Audit(AuditAt::Checkpoint) => (9, 0, 0),
            ExchangePoint::Restrict => (10, 0, 0),
            ExchangePoint::CorrectedFaces => (17, 0, 0),
            ExchangePoint::Fine { substep, point } => match point {
                FinePoint::Prolong => (11, substep as u32, 0),
                FinePoint::Troubled(k) => (12, substep as u32, k as u32),
                FinePoint::Stage(k) => (13, substep as u32, k as u32),
                FinePoint::Audit(k) => (14, substep as u32, k as u32),
                FinePoint::PostTail => (15, substep as u32, 0),
                FinePoint::AuditTail => (16, substep as u32, 0),
                FinePoint::Coefficients => (34, substep as u32, 0),
            },
            // the level in the high byte of `a`, the path in its low 24 bits
            ExchangePoint::Nested { level, path, point } => {
                let a = (level as u32) << 24 | path;
                match point {
                    FinePoint::Prolong => (19, a, 0),
                    FinePoint::Troubled(k) => (20, a, k as u32),
                    FinePoint::Stage(k) => (21, a, k as u32),
                    FinePoint::Audit(k) => (22, a, k as u32),
                    FinePoint::PostTail => (23, a, 0),
                    FinePoint::AuditTail => (24, a, 0),
                    FinePoint::Coefficients => (35, a, 0),
                }
            }
            ExchangePoint::NestedRestrict { level, path } => (25, (level as u32) << 24 | path, 0),
            ExchangePoint::Seed { level } => (26, level as u32, 0),
            ExchangePoint::ExciseSweep(k) => (31, k as u32, 0),
            ExchangePoint::ExciseRebuild(k) => (32, k as u32, 0),
            ExchangePoint::EquilibriumLevel { level, troubled } => (33, level as u32, troubled as u32),
            ExchangePoint::RootCoefficients => (36, 0, 0),
            ExchangePoint::SlipDrain { half } => (38, half as u32, 0),
            ExchangePoint::SlipSolve { half } => (39, half as u32, 0),
            ExchangePoint::SlipCommit { half } => (40, half as u32, 0),
            ExchangePoint::SlipRebuild { half } => (41, half as u32, 0),
            ExchangePoint::SlipSync { half } => (42, half as u32, 0),
            ExchangePoint::BandSeam { level, path, axis, high, hop } => {
                (37, (level as u32) << 24 | path, (hop as u32) << 3 | (axis as u32) << 1 | high as u32)
            }
            ExchangePoint::BandStart { level, path } => (43, (level as u32) << 24 | path, 0),
            ExchangePoint::PrimedLevel { level } => (44, level as u32, 0),
            ExchangePoint::Closure => (45, 0, 0),
        };
        kind << 56 | (a as u64) << 16 | (b as u64 & 0xffff)
    }

    /// the largest substep path a nested point carries: its code holds the path in 24 bits
    pub const MAX_PATH: u32 = (1 << 24) - 1;

    /// the point with its substep path cleared: every substep of a level carries the same kind
    /// of exchange at the same place in its own substep
    pub fn without_path(self) -> Self {
        match self {
            ExchangePoint::Nested { level, point, .. } => ExchangePoint::Nested { level, path: 0, point },
            ExchangePoint::NestedRestrict { level, .. } => ExchangePoint::NestedRestrict { level, path: 0 },
            ExchangePoint::BandSeam { level, axis, high, hop, .. } => ExchangePoint::BandSeam { level, path: 0, axis, high, hop },
            ExchangePoint::BandStart { level, .. } => ExchangePoint::BandStart { level, path: 0 },
            other => other,
        }
    }
}
