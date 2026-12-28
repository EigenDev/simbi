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

mod audit;
pub use audit::{AuditCost, InterfaceMismatch, AuditError, audit_plans};

mod layout;
pub use layout::{
    PlanRole, StagingFault, WireScalar, StripCost, AxisExchangeCost, PROFILE_PARTS,
    ExchangeProfile, profile_start, profile_take, profile_phase, TileFields, HeldFields,
    HeldTiles,
};
use layout::{profile_clock, profile_add, cells_of};

mod transfer;
pub use transfer::{gather, scatter};

use crate::atlas::{
    AuditAt, ExchangePlan, ExchangePoint, FinePoint, Placement, SLIP_CELLS, SLIP_SHARED_FACES,
    SLIP_STATE, Span, TileId, domain_of,
};

use crate::decomp::HaloTransport;

use crate::phase_table::PhaseTable;

use symbi_fabric::{Epoch, Fabric, FabricError, Link, PhaseSpec, TransferId, WorkerId};

use symbi_grid::Field;

use symbi_xpu::MemorySpace;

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

    /// the first phase with a send or receive on this worker at the given point
    pub fn first_remote_axis(&self, point: ExchangePoint) -> Option<usize> {
        (0..self.plan.axes.len()).find(|&axis| {
            self.held_transfers(axis).any(|transfer| {
                self.placement.owner_of(transfer.src) != self.placement.owner_of(transfer.dst)
                    && self.moves(transfer, point)
            })
        })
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
