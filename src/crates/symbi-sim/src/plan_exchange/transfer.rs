// =============================================================================
// transfer.rs
//
// gather and scatter data across open axes.
//
// usage:
//   cargo check -p symbi-sim
// =============================================================================

use super::{
    Epoch, ExchangePoint, Fabric, FabricError, Field, HaloTransport, Link, MemorySpace,
    PhaseSpec, PlanExchange, Span, StagingFault, TileFields, TransferId, WireScalar, WorkerId,
    cells_of, domain_of, profile_add, profile_clock,
};

impl<'p, const D: usize> PlanExchange<'p, D> {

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
