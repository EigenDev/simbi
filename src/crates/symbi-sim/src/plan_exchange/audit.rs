// =============================================================================
// audit.rs
//
// verify exchange plans agree.
//
// usage:
//   cargo check -p symbi-sim
// =============================================================================

use super::{
    AuditAt, Epoch, ExchangePlan, ExchangePoint, Fabric, FabricError, Field, Link, MemorySpace,
    PhaseSpec, PlanExchange, SLIP_STATE, TileFields, TileId, TransferId, WireScalar, WorkerId,
    domain_of, gather,
};

impl<'p, const D: usize> PlanExchange<'p, D> {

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

    pub(super) fn sends_at(&self, point: ExchangePoint) -> Vec<Vec<u32>> {
        self.sends_in(point, SLIP_STATE)
    }

    /// the transfers this worker sends to `[peer][axis]` in the exchange of kind `kind` at `point`
    pub(super) fn sends_in(&self, point: ExchangePoint, kind: u8) -> Vec<Vec<u32>> {
        let mut counts = vec![vec![0u32; D]; self.placement.workers as usize];
        for t in self.plan.transfers().filter(|t| self.moves_in(t, point, kind)) {
            if self.owns(t.src) && !self.owns(t.dst) {
                counts[self.placement.owner_of(t.dst).0 as usize][t.axis as usize] += 1;
            }
        }
        counts
    }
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
