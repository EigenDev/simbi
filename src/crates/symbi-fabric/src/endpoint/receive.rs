// =============================================================================
// receive.rs
//
// dispatch incoming messages to their handlers.
//
// usage:
//   cargo check -p symbi-fabric
// =============================================================================

use super::{
    AbortReason, Fabric, FabricError, Header, Kind, Link, OpKind, RecvState, SendState,
    TransferId, WorkerId, decode_op,
};

impl<L: Link> Fabric<L> {

    pub(super) fn handle(
        &mut self,
        from: WorkerId,
        header: Header,
        payload: &[u8],
    ) -> Result<(), FabricError> {
        if header.session != self.session {
            return Err(FabricError::protocol(
                from,
                format!("frame from session {:?}", header.session),
            ));
        }
        if payload.len() != header.payload_len as usize {
            return Err(FabricError::protocol(
                from,
                format!(
                    "payload of {} bytes under a header stating {}",
                    payload.len(),
                    header.payload_len
                ),
            ));
        }
        match header.kind {
            Kind::Grant => {
                let axis = header.epoch.axis as usize;
                let counts = self.counts_at(header.epoch).ok_or_else(|| {
                    FabricError::protocol(from, format!("grant for {:?}, a phase or exchange kind outside the table", header.epoch))
                })?;
                let expected = counts
                    .get(from.0 as usize)
                    .and_then(|p| p.get(axis))
                    .copied()
                    .unwrap_or(0);
                if expected == 0 {
                    return Err(FabricError::protocol(
                        from,
                        format!(
                            "grant for {:?}, a phase in which this worker sends it nothing",
                            header.epoch
                        ),
                    ));
                }
                if header.id != expected {
                    return Err(FabricError::protocol(
                        from,
                        format!(
                            "grant for {:?} expects {} transfers; this worker sends {expected}",
                            header.epoch, header.id
                        ),
                    ));
                }
                if let Some(rules) = self.phase_rules.as_ref() {
                    let reached = self.grants.reached(from);
                    rules
                        .allows(reached, header.epoch, |b| self.owed_by(from, b), None)
                        .map_err(|why| FabricError::protocol(from, format!("grant for {:?}: {why}", header.epoch)))?;
                }
                self.grants.table(from, header.epoch, header.id)
            }
            Kind::Halo => {
                if !self.phase.open {
                    return Err(FabricError::protocol(
                        from,
                        format!(
                            "halo {} for {:?} with no phase open",
                            header.id, header.epoch
                        ),
                    ));
                }
                if header.epoch != self.phase.epoch {
                    return Err(FabricError::protocol(
                        from,
                        format!(
                            "halo {} for {:?} while {:?} is open",
                            header.id, header.epoch, self.phase.epoch
                        ),
                    ));
                }
                let id = TransferId(header.id);
                let Some(slot) = self.slots.get(id.0 as usize) else {
                    return Err(FabricError::protocol(
                        from,
                        format!("halo for unknown transfer {id:?}"),
                    ));
                };
                if slot.recv != RecvState::Expected {
                    return Err(FabricError::protocol(
                        from,
                        format!("halo for {id:?} while its receive is {:?}", slot.recv),
                    ));
                }
                if slot.peer != Some(from) {
                    return Err(FabricError::protocol(
                        from,
                        format!("halo for {id:?} expected from {:?}", slot.peer),
                    ));
                }
                if header.payload_len as usize != slot.buf.encoded_len() {
                    return Err(FabricError::protocol(
                        from,
                        format!(
                            "halo for {id:?} carries {} bytes for {} {} values",
                            header.payload_len,
                            slot.buf.len(),
                            slot.buf.element().name()
                        ),
                    ));
                }
                let slot = &mut self.slots[id.0 as usize];
                slot.buf.decode(payload);
                slot.recv = RecvState::Received;
                self.stats.halo_frames_received += 1;
                Ok(())
            }
            Kind::Contribute => {
                if !self.is_coordinator() {
                    return Err(FabricError::protocol(from, "Contribute sent to a worker"));
                }
                let Some((kind, words)) = decode_op(payload) else {
                    return Err(FabricError::protocol(from, "malformed Contribute payload"));
                };
                self.table_contribution(from, header.id, kind, words)
            }
            Kind::Result => {
                if self.is_coordinator() {
                    return Err(FabricError::protocol(
                        from,
                        "Result sent to the coordinator",
                    ));
                }
                if from != WorkerId(0) {
                    return Err(FabricError::protocol(from, "Result from a worker"));
                }
                let Some((kind, words)) = decode_op(payload).or_else(|| {
                    // an assembled result is the dense vector, any length but at least one word
                    let kind = OpKind::from_byte(*payload.first()?)?;
                    (kind == OpKind::Assemble && payload.len() > 1 && (payload.len() - 1) % 8 == 0)
                        .then(|| {
                            let words = payload[1..]
                                .chunks_exact(8)
                                .map(|c| u64::from_le_bytes(c.try_into().expect("eight bytes")))
                                .collect();
                            (kind, words)
                        })
                }) else {
                    return Err(FabricError::protocol(from, "malformed Result payload"));
                };
                if let Some(trace) = self.trace.as_mut() {
                    trace.event("recv", u64::from(header.id), 0, 0);
                }
                match self.collective.pending {
                    Some((op, k)) if op == header.id && k == kind => {
                        self.collective.result = Some(words);
                        Ok(())
                    }
                    other => Err(FabricError::protocol(
                        from,
                        format!(
                            "Result for op {} ({kind:?}) while waiting on {other:?}",
                            header.id
                        ),
                    )),
                }
            }
            Kind::Block => {
                if !self.is_coordinator() {
                    return Err(FabricError::protocol(from, "Block sent to a worker"));
                }
                if self.blocks.staged.is_some() {
                    return Err(FabricError::protocol(from, "Block while one is staged"));
                }
                let len = header.payload_len;
                if len > self.blocks.granted[from.0 as usize] {
                    return Err(FabricError::protocol(
                        from,
                        format!(
                            "block of {len} bytes exceeds its credit of {}",
                            self.blocks.granted[from.0 as usize]
                        ),
                    ));
                }
                self.blocks.granted[from.0 as usize] -= len;
                self.blocks.staged_payload.clear();
                self.blocks.staged_payload.extend_from_slice(payload);
                self.blocks.staged = Some((from, header.id));
                Ok(())
            }
            Kind::Credit => {
                if self.is_coordinator() || from != WorkerId(0) {
                    return Err(FabricError::protocol(from, "Credit from a worker"));
                }
                if header.id > self.blocks.outstanding {
                    return Err(FabricError::protocol(
                        from,
                        format!(
                            "credit of {} returned against {} outstanding",
                            header.id, self.blocks.outstanding
                        ),
                    ));
                }
                self.blocks.outstanding -= header.id;
                Ok(())
            }
            Kind::Abort => Err(FabricError::PeerAborted {
                peer: from,
                reason: AbortReason::Protocol,
                detail: String::from_utf8_lossy(payload).into_owned(),
            }),
            Kind::Done => {
                if self.done_from[from.0 as usize] {
                    return Err(FabricError::protocol(from, "duplicate Done"));
                }
                // a peer may finish while this worker still has a phase open, as long as
                // nothing in that phase depends on it.
                if self.phase.open {
                    let owed = self.phase.receives.iter().any(|id| {
                        let s = &self.slots[id.0 as usize];
                        s.recv == RecvState::Expected && s.peer == Some(from)
                    }) || self.phase.sends.iter().any(|(id, to)| {
                        *to == from && self.slots[id.0 as usize].send != SendState::Sent
                    });
                    if owed {
                        return Err(FabricError::protocol(
                            from,
                            format!("Done while {:?} still exchanges with it", self.phase.epoch),
                        ));
                    }
                }
                self.done_from[from.0 as usize] = true;
                Ok(())
            }
            other => Err(FabricError::protocol(
                from,
                format!("unexpected {other:?} frame"),
            )),
        }
    }
}
