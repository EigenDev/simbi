// =============================================================================
// neighbors.rs
//
// bounded, variable-length exchanges on a dedicated halo endpoint.
// each neighbor pair exchanges lengths and then matching windows. shorter
// streams contribute empty frames until both streams finish.
//
// usage:
//   fabric.enable_neighbors()?;
//   fabric.exchange_words(&mut packets, deadline)?;
// =============================================================================
use super::*;

// each endpoint sees a different xor for every neighbor. both ends agree
// on the index and the direction bit distinguishes simultaneous transfers.
fn transfer(from: WorkerId, to: WorkerId) -> TransferId {
    TransferId(2 * (from.0 ^ to.0) + u32::from(from > to))
}

impl<L: Link> Fabric<L> {
    /// dedicate a collective-only endpoint to variable halos before the
    /// first collective. early grants then have their expected count.
    pub fn enable_neighbors(&mut self) -> Result<(), FabricError> {
        if self.neighbors {
            return Ok(());
        }
        if self.axes == 0
            || !self.slots.is_empty()
            || self.phase_rules.is_some()
            || self.phase_counts.is_some()
            || !self.pass_counts.is_empty()
            || self.last_opened.is_some()
            || self.workers > (1 << 30)
            || self.sends_per_peer_axis.iter().flatten().any(|&n| n != 0)
        {
            return Err(self.local("neighbor exchange requires a dedicated fabric"));
        }
        self.install_neighbors();
        Ok(())
    }

    /// collectively retire the fixed seed schedule before exchanging
    /// variable stencils. each side keeps its connection, collective
    /// sequence, checkpoint credits and last consumed halo epoch.
    pub fn finish_seed_exchanges(&mut self, deadline: Duration) -> Result<(), FabricError> {
        let busy = self.phase.open
            || self.neighbors
            || self.axes == 0
            || self.workers > (1 << 30)
            || self
                .slots
                .iter()
                .any(|slot| slot.send != SendState::Idle || slot.recv != RecvState::Idle)
            || self.grants.assert_drained().is_err();
        if self.collective(OpKind::Any, u64::from(busy), deadline)? != 0 {
            return Err(
                self.local("neighbor exchange requires completed seed transfers on every worker")
            );
        }
        self.grants.assert_drained()?;
        self.slots = Vec::new();
        self.phase_counts = None;
        self.phase_rules = None;
        self.pass_counts.clear();
        self.install_neighbors();
        Ok(())
    }

    fn install_neighbors(&mut self) {
        for (ii, counts) in self.sends_per_peer_axis.iter_mut().enumerate() {
            counts.fill(0);
            counts[0] = u32::from(ii != self.me.0 as usize);
        }
        self.slots
            .resize_with(2 * self.workers.next_power_of_two(), || Slot {
                buf: Values::F64(Vec::new()),
                send: SendState::Idle,
                recv: RecvState::Idle,
                peer: None,
            });
        self.neighbors = true;
    }

    /// call once per exchange on every worker, including idle participants.
    /// packets list distinct peers in ascending order. each pair lists one
    /// another, even for a unidirectional transfer. replies replace sends.
    pub fn exchange_words(
        &mut self,
        packets: &mut [(WorkerId, Vec<u64>)],
        deadline: Duration,
    ) -> Result<(), FabricError> {
        if !self.neighbors
            || self.phase.open
            || packets
                .iter()
                .any(|(peer, _)| *peer == self.me || peer.0 as usize >= self.workers)
            || packets.windows(2).any(|pair| pair[0].0 >= pair[1].0)
        {
            return Err(self.local("invalid neighbor exchange"));
        }
        let capacity = self.agreed_max_payload(deadline)?.min(u32::MAX as usize) / 8;
        if capacity == 0 {
            return Err(self.local("frame cannot hold a word"));
        }
        let step = match self.last_opened {
            Some(last) => last
                .step
                .checked_add(1)
                .ok_or_else(|| self.local("neighbor epoch exhausted"))?,
            None => 0,
        };
        let mut incoming = vec![Vec::new(); packets.len()];
        let mut counts = vec![1usize; packets.len()];
        let mut point = 0;
        let mut offset = 0;
        let mut sends = Vec::with_capacity(packets.len());
        let mut receives = Vec::with_capacity(packets.len());
        loop {
            sends.clear();
            receives.clear();
            for (ii, (peer, words)) in packets.iter().enumerate() {
                if point > 0 && offset >= words.len().max(counts[ii]) {
                    continue;
                }
                let header = [words.len() as u64];
                let out = if point == 0 {
                    &header[..]
                } else {
                    &words[offset.min(words.len())..(offset + capacity).min(words.len())]
                };
                let send = transfer(self.me, *peer);
                let recv = transfer(*peer, self.me);
                for (id, len) in [
                    (send, out.len()),
                    (recv, counts[ii].saturating_sub(offset).min(capacity)),
                ] {
                    let Values::F64(buf) = &mut self.slots[id.0 as usize].buf else {
                        unreachable!()
                    };
                    buf.resize(len, 0.);
                }
                self.pack(send, |dst| {
                    for (value, &bits) in dst.iter_mut().zip(out) {
                        *value = f64::from_bits(bits);
                    }
                })?;
                sends.push((send, *peer));
                receives.push((recv, *peer));
            }
            if point > 0 && sends.is_empty() {
                break;
            }
            self.open(PhaseSpec {
                epoch: Epoch::at(step, 0, point, 0),
                sends: &sends,
                receives: &receives,
            })?;
            self.wait(deadline)?;
            for (id, peer) in &receives {
                let ii = packets.binary_search_by_key(peer, |p| p.0).unwrap();
                let payload = self.payload(*id)?;
                if point == 0 {
                    counts[ii] = usize::try_from(payload[0].to_bits())
                        .ok()
                        .filter(|&n| n <= isize::MAX as usize / 8)
                        .ok_or_else(|| {
                            FabricError::protocol(*peer, "invalid neighbor word count")
                        })?;
                } else {
                    incoming[ii].extend(payload.iter().map(|v| v.to_bits()));
                }
                self.mark_unpacked(*id)?;
            }
            self.close()?;
            if point > 0 {
                offset += capacity;
            }
            point = point
                .checked_add(1)
                .ok_or_else(|| self.local("neighbor frame count exhausted"))?;
        }
        for ((_, words), received) in packets.iter_mut().zip(incoming) {
            *words = received;
        }
        Ok(())
    }
}
