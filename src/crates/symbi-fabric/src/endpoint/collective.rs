// =============================================================================
// collective.rs
//
// combine peer contributions to a collective.
//
// usage:
//   cargo check -p symbi-fabric
// =============================================================================

use super::{
    ABSENT, Deadline, Duration, Fabric, FabricError, Header, Instant, Kind, Link, OpKind,
    WorkerId, assemble_windows, encode_op, none_epoch, window_entries,
};

impl<L: Link> Fabric<L> {

    /// the coordinator records one worker's contribution to `op`; the operation completes
    /// once every worker has contributed, and its result goes to every peer and to the
    /// coordinator's own pending slot. a contribution beyond the next operation, a duplicate,
    /// a kind that differs from the others', or a Min value outside the finite positive
    /// range is a protocol error.
    pub(super) fn table_contribution(
        &mut self,
        from: WorkerId,
        op: u32,
        kind: OpKind,
        words: Vec<u64>,
    ) -> Result<(), FabricError> {
        if let Some(trace) = self.trace.as_mut() {
            trace.event("arrive", u64::from(op), u64::from(from.0), 0);
        }
        let workers = self.workers;
        let current = self.collective.gathers[0].op;
        let slot = if op == current {
            0
        } else if op == current + 1 {
            1
        } else {
            return Err(FabricError::protocol(
                from,
                format!("contribution to op {op} while the coordinator gathers {current}"),
            ));
        };
        if kind == OpKind::Min {
            let v = f64::from_bits(words[0]);
            if !v.is_finite() || v <= 0.0 {
                return Err(FabricError::protocol(
                    from,
                    format!("Min contribution {v:e}"),
                ));
            }
        }
        if kind == OpKind::Assemble {
            let len = words[0];
            if let Some(index) = words[1..].chunks_exact(2).map(|p| p[0]).find(|&i| i >= len) {
                return Err(FabricError::protocol(
                    from,
                    format!("assembled index {index} beyond the declared length {len}"),
                ));
            }
        }
        let gather = &mut self.collective.gathers[slot];
        match gather.kind {
            None => gather.kind = Some(kind),
            Some(k) if k == kind => {}
            Some(k) => {
                return Err(FabricError::protocol(
                    from,
                    format!("op {op} contributed as {kind:?} against {k:?}"),
                ));
            }
        }
        if gather.values[from.0 as usize].is_some() {
            return Err(FabricError::protocol(
                from,
                format!("duplicate contribution to op {op}"),
            ));
        }
        gather.values[from.0 as usize] = Some(words);
        gather.count += 1;
        if slot == 0 && gather.count == workers {
            let kind = gather.kind.expect("set with the first contribution");
            let contributions: Vec<&Vec<u64>> = gather
                .values
                .iter()
                .map(|v| v.as_ref().expect("every worker contributed"))
                .collect();
            let scalars = || contributions.iter().map(|w| w[0]);
            let result: Vec<u64> = match kind {
                OpKind::Min => vec![scalars().map(f64::from_bits).fold(f64::INFINITY, f64::min).to_bits()],
                OpKind::Any => vec![u64::from(scalars().any(|v| v != 0))],
                OpKind::CheckpointOpen | OpKind::CheckpointClose => {
                    vec![u64::from(scalars().all(|v| v != 0))]
                }
                OpKind::Assemble => {
                    let len = contributions[0][0];
                    if let Some(w) = contributions.iter().position(|c| c[0] != len) {
                        return Err(FabricError::protocol(
                            WorkerId(w as u32),
                            format!("op {op} assembled over {} words against {len}", contributions[w][0]),
                        ));
                    }
                    let mut dense = vec![ABSENT; len as usize];
                    for (w, c) in contributions.iter().enumerate() {
                        for pair in c[1..].chunks_exact(2) {
                            if dense[pair[0] as usize] != ABSENT {
                                return Err(FabricError::protocol(
                                    WorkerId(w as u32),
                                    format!("op {op} index {} supplied twice", pair[0]),
                                ));
                            }
                            dense[pair[0] as usize] = pair[1];
                        }
                    }
                    dense
                }
                OpKind::BitOr | OpKind::Deposit => vec![scalars().fold(0, |flags, word| flags | word)],
            };
            if kind == OpKind::Deposit {
                for (held, words) in self.collective.deposits.iter_mut().zip(&contributions) {
                    held.extend_from_slice(&words[1..]);
                }
            }
            if let Some(trace) = self.trace.as_mut() {
                trace.event("result", u64::from(op), 0, 0);
            }
            let payload = encode_op(kind, &result);
            let header = Header {
                kind: Kind::Result,
                session: self.session,
                epoch: none_epoch(),
                id: op,
                payload_len: payload.len() as u32,
            };
            for peer in 1..workers {
                let peer = WorkerId(peer as u32);
                match self.collective.delay {
                    Some((held, duration)) if held == peer => {
                        self.collective.held.push((
                            peer,
                            header,
                            payload.clone(),
                            Instant::now() + duration,
                        ));
                    }
                    _ => self.link.send(self.me, peer, header, &payload)?,
                }
            }
            // one nonblocking write attempt per peer, so the results leave before this collective
            // returns: the coordinator's next fabric call may lie a whole compute phase away.
            // bytes a full socket refuses stay queued in frame order and leave at the next drive
            // or flush; a peer that already sent Done is detached as on a drive
            self.tolerating_done(|link| link.flush_writes())?;
            if let Some((pending, _)) = self.collective.pending {
                if pending == op {
                    self.collective.result = Some(result);
                }
            }
            self.collective.gathers.swap(0, 1);
            self.collective.gathers[1].reset(op + 2);
        }
        Ok(())
    }

    pub(super) fn release_held_results(&mut self) -> Result<(), FabricError> {
        if self.collective.held.is_empty() {
            return Ok(());
        }
        let now = Instant::now();
        let mut i = 0;
        while i < self.collective.held.len() {
            if self.collective.held[i].3 <= now {
                let (peer, header, payload, _) = self.collective.held.remove(i);
                self.link.send(self.me, peer, header, &payload)?;
            } else {
                i += 1;
            }
        }
        Ok(())
    }

    /// issue the next collective operation with this worker's contribution. the result
    /// arrives through `collective_progress`.
    pub fn begin_collective(&mut self, kind: OpKind, value: u64) -> Result<u32, FabricError> {
        if kind == OpKind::Assemble {
            return Err(self.local("an assembled collective begins through begin_assemble"));
        }
        if kind == OpKind::Deposit {
            return Err(self.local("a deposit begins through begin_deposit"));
        }
        if kind == OpKind::Min {
            let v = f64::from_bits(value);
            if !v.is_finite() || v <= 0.0 {
                return Err(self.local(format!("Min contribution {v:e}")));
            }
        }
        self.begin_words(kind, vec![value])
    }

    /// issue an assembled collective over `len` words with this worker's (index, bits) entries.
    /// the result, `len` words with `ABSENT` at every index no worker supplied, arrives through
    /// `collective_vec_progress`.
    pub fn begin_assemble(&mut self, len: u64, entries: &[(u64, u64)]) -> Result<u32, FabricError> {
        if let Some(&(index, _)) = entries.iter().find(|(i, _)| *i >= len) {
            return Err(self.local(format!("assembled index {index} beyond the length {len}")));
        }
        let mut words = Vec::with_capacity(1 + 2 * entries.len());
        words.push(len);
        for &(index, bits) in entries {
            words.push(index);
            words.push(bits);
        }
        self.begin_words(OpKind::Assemble, words)
    }

    fn begin_words(&mut self, kind: OpKind, words: Vec<u64>) -> Result<u32, FabricError> {
        if let Some((op, k)) = self.collective.pending {
            return Err(self.local(format!(
                "collective {kind:?} begun while op {op} ({k:?}) is pending"
            )));
        }
        let op = self.collective.next_op;
        self.collective.next_op += 1;
        self.collective.pending = Some((op, kind));
        self.collective.result = None;
        if let Some(trace) = self.trace.as_mut() {
            trace.begin_collective(op, kind as u8);
        }
        if self.is_coordinator() {
            self.table_contribution(self.me, op, kind, words)?;
        } else {
            let payload = encode_op(kind, &words);
            let header = Header {
                kind: Kind::Contribute,
                session: self.session,
                epoch: none_epoch(),
                id: op,
                payload_len: payload.len() as u32,
            };
            self.link.send(self.me, WorkerId(0), header, &payload)?;
        }
        Ok(op)
    }

    /// service the link; the result bits once the pending operation has completed.
    pub fn collective_progress(&mut self) -> Result<Option<u64>, FabricError> {
        Ok(self.collective_vec_progress()?.map(|words| words[0]))
    }

    /// service the link; the result words once the pending operation has completed.
    pub fn collective_vec_progress(&mut self) -> Result<Option<Vec<u64>>, FabricError> {
        if self.collective.pending.is_none() {
            return Err(self.local("collective progress with no operation pending"));
        }
        self.service()?;
        if let Some(result) = self.collective.result.take() {
            if let (Some(trace), Some((op, _))) = (self.trace.as_mut(), self.collective.pending) {
                trace.end_collective(op);
            }
            self.collective.pending = None;
            return Ok(Some(result));
        }
        Ok(None)
    }

    /// issue a deposit: `flags` enters the bitwise or every worker receives, and `words` stay with
    /// the coordinator. the result arrives through `collective_progress`
    pub fn begin_deposit(&mut self, flags: u64, words: &[u64]) -> Result<u32, FabricError> {
        let mut contribution = Vec::with_capacity(1 + words.len());
        contribution.push(flags);
        contribution.extend_from_slice(words);
        self.begin_words(OpKind::Deposit, contribution)
    }

    /// the top flag of a deposit, set by a worker with words still to send
    const DEPOSIT_CONTINUES: u64 = 1 << 63;

    /// a complete deposit of `words` in frames of the session's agreed bound: one operation
    /// carrying `flags` and as many words as a frame holds, then further operations while any
    /// worker has words left, every worker issuing the same number. returns the bitwise or of
    /// every worker's flags and the count of operations issued. `flags` leaves the top bit clear
    pub fn deposit(&mut self, flags: u64, words: &[u64], deadline: Duration) -> Result<(u64, u32), FabricError> {
        if flags & Self::DEPOSIT_CONTINUES != 0 {
            return Err(self.local("a deposit's flags hold the bit that marks further words"));
        }
        let limit = self.agreed_max_payload(deadline)?;
        // a contribution frame holds the kind byte, the flag word and the words
        let per_frame = limit.saturating_sub(9) / 8;
        if per_frame == 0 && !words.is_empty() {
            return Err(self.local(format!("the frame bound {limit} carries no deposited word")));
        }
        let (mut sent, mut rounds, mut agreed, mut flags) = (0, 0, 0, flags);
        loop {
            let chunk = &words[sent..(sent + per_frame).min(words.len())];
            sent += chunk.len();
            let more = if sent < words.len() { Self::DEPOSIT_CONTINUES } else { 0 };
            let op = self.begin_deposit(flags | more, chunk)?;
            let start = Instant::now();
            let result = loop {
                let mark = self.advance_mark();
                if let Some(result) = self.collective_progress()? {
                    break result;
                }
                if start.elapsed() > deadline {
                    return Err(FabricError::Deadline { phase: Deadline::Transfer, peer: None, epoch: None, pending: 1 + usize::from(op == 0) });
                }
                self.pause_if_idle(mark);
            };
            rounds += 1;
            agreed |= result & !Self::DEPOSIT_CONTINUES;
            flags = 0;
            if result & Self::DEPOSIT_CONTINUES == 0 {
                return Ok((agreed, rounds));
            }
        }
    }

    /// the words every worker has deposited since the last call, by worker: the coordinator's
    /// alone holds any
    pub fn take_deposits(&mut self) -> Vec<Vec<u64>> {
        let workers = self.workers;
        std::mem::replace(&mut self.collective.deposits, vec![Vec::new(); workers])
    }

    /// the frame bound every worker of the session honors: the smallest link bound over the
    /// workers, agreed by one collective at the first call and held from then on. every worker
    /// reaches its first call at the same point of the collective sequence.
    pub fn agreed_max_payload(&mut self, deadline: Duration) -> Result<usize, FabricError> {
        if let Some(limit) = self.agreed_payload {
            return Ok(limit);
        }
        // exact in f64 below 2^53, the bound of every frame length a header can state
        let local = self.link.max_payload().min(1 << 52) as f64;
        let limit = f64::from_bits(self.collective(OpKind::Min, local.to_bits(), deadline)?) as usize;
        self.agreed_payload = Some(limit);
        Ok(limit)
    }

    /// an assembled collective over `len` words in the windows the session's agreed frame bound
    /// carries, one assembled collective per window: the dense result of every window in order.
    /// a bound that carries no word is refused before any window moves.
    pub fn assemble_windowed(
        &mut self,
        len: u64,
        entries: &[(u64, u64)],
        deadline: Duration,
    ) -> Result<Vec<u64>, FabricError> {
        let limit = self.agreed_max_payload(deadline)?;
        let windows = assemble_windows(len, limit).map_err(|detail| self.local(detail))?;
        let mut sorted = entries.to_vec();
        sorted.sort_unstable_by_key(|e| e.0);
        if let Some(&(index, _)) = sorted.last().filter(|e| e.0 >= len) {
            return Err(self.local(format!("assembled index {index} beyond the length {len}")));
        }
        let mut dense = Vec::with_capacity(len as usize);
        for window in &windows {
            dense.extend(self.assemble(window.end - window.start, &window_entries(&sorted, window), deadline)?);
        }
        Ok(dense)
    }

    /// a complete assembled collective: contribute `entries` over `len` words, then service
    /// until the dense result arrives or `deadline` passes
    pub fn assemble(
        &mut self,
        len: u64,
        entries: &[(u64, u64)],
        deadline: Duration,
    ) -> Result<Vec<u64>, FabricError> {
        let op = self.begin_assemble(len, entries)?;
        let start = Instant::now();
        loop {
            let mark = self.advance_mark();
            if let Some(result) = self.collective_vec_progress()? {
                return Ok(result);
            }
            if start.elapsed() > deadline {
                return Err(FabricError::Deadline {
                    phase: Deadline::Transfer,
                    peer: None,
                    epoch: None,
                    pending: 1 + usize::from(op == 0),
                });
            }
            self.pause_if_idle(mark);
        }
    }

    /// a complete collective: contribute, then service until the result arrives or
    /// `deadline` passes. the result is the coordinator's bits, consumed as sent.
    pub fn collective(
        &mut self,
        kind: OpKind,
        value: u64,
        deadline: Duration,
    ) -> Result<u64, FabricError> {
        let op = self.begin_collective(kind, value)?;
        let start = Instant::now();
        loop {
            let mark = self.advance_mark();
            if let Some(result) = self.collective_progress()? {
                return Ok(result);
            }
            if start.elapsed() > deadline {
                return Err(FabricError::Deadline {
                    phase: Deadline::Transfer,
                    peer: None,
                    epoch: None,
                    pending: 1 + usize::from(op == 0),
                });
            }
            self.pause_if_idle(mark);
        }
    }
}
