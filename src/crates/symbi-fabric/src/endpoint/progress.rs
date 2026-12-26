// =============================================================================
// progress.rs
//
// track endpoint progress through an exchange.
//
// usage:
//   cargo check -p symbi-fabric
// =============================================================================

use super::{
    Deadline, Duration, Epoch, Fabric, FabricError, HaloValue, Header, Instant, Kind, Link,
    POLL_PAUSE, PhaseSpec, Progress, RecvState, SERVICE_ROUNDS, SendState, TransferId, WorkerId,
};

impl<L: Link> Fabric<L> {

    /// open a phase: post its receives, grant every peer that feeds them, and register the
    /// packed sends. a send that was never packed, a transfer already in flight, a peer that
    /// has finished, or a phase already open is refused. the grants are queued here and leave on
    /// this worker's next pass over its link (`wait`, `progress`, `service`). a peer's transfer
    /// becomes eligible when the grant arrives and starts on that peer's own next pass. a caller
    /// that follows `open` with `wait` at once sends the grants ahead of any other work.
    pub fn open(&mut self, spec: PhaseSpec<'_>) -> Result<(), FabricError> {
        if self.phase.open {
            return Err(self.local(format!(
                "open of {:?} while {:?} is open",
                spec.epoch, self.phase.epoch
            )));
        }
        if self.finishing {
            return Err(self.local(format!("open of {:?} after finish began", spec.epoch)));
        }
        if spec.epoch.axis as usize >= self.axes {
            return Err(self.local(format!(
                "axis {} outside {} axes",
                spec.epoch.axis, self.axes
            )));
        }
        let exchanges_with = |peer: WorkerId| {
            spec.receives
                .iter()
                .chain(spec.sends.iter())
                .any(|&(_, p)| p == peer)
        };
        if let Some(rules) = self.phase_rules.as_ref() {
            // a worker opens every phase of the table itself: all of them are owed
            rules
                .allows(self.last_opened, spec.epoch, |_| true, Some(self.axes))
                .map_err(|why| self.local(format!("open of {:?}: {why}", spec.epoch)))?;
        }
        self.grants.open(spec.epoch, exchanges_with)?;
        if let Some(&(_, peer)) = spec
            .receives
            .iter()
            .chain(spec.sends.iter())
            .find(|(_, peer)| self.done_from[peer.0 as usize])
        {
            return Err(FabricError::protocol(
                peer,
                format!("{:?} exchanges with a peer that has finished", spec.epoch),
            ));
        }
        for &(id, _) in spec.receives {
            let state = self.slot(id)?.recv;
            if state != RecvState::Idle {
                return Err(self.local(format!("receive of {id:?} posted while {state:?}")));
            }
        }
        for &(id, _) in spec.sends {
            let state = self.slot(id)?.send;
            if state != SendState::Packed {
                return Err(self.local(format!("send of {id:?} opened while {state:?}")));
            }
        }
        // every check passed: commit the phase into the reused bookkeeping.
        self.phase.send_counts.iter_mut().for_each(|c| *c = 0);
        self.phase.granted.iter_mut().for_each(|g| *g = false);
        self.phase.sends.clear();
        self.phase.receives.clear();
        for &(id, from) in spec.receives {
            let slot = &mut self.slots[id.0 as usize];
            slot.recv = RecvState::Expected;
            slot.peer = Some(from);
            self.phase.receives.push(id);
        }
        for &(id, to) in spec.sends {
            self.phase.send_counts[to.0 as usize] += 1;
            self.phase.sends.push((id, to));
        }
        for peer in 0..self.workers {
            let count = spec
                .receives
                .iter()
                .filter(|(_, from)| from.0 as usize == peer)
                .count() as u32;
            if count > 0 {
                let header = Header {
                    kind: Kind::Grant,
                    session: self.session,
                    epoch: spec.epoch,
                    id: count,
                    payload_len: 0,
                };
                self.link
                    .send(self.me, WorkerId(peer as u32), header, &[])?;
            }
        }
        self.phase.epoch = spec.epoch;
        self.phase.open = true;
        self.last_opened = Some(spec.epoch);
        Ok(())
    }

    /// take every frame the link holds for this worker. runs inside `progress` and stands
    /// alone while the worker waits between phases, so grants from faster peers are tabled.
    pub fn service(&mut self) -> Result<(), FabricError> {
        self.release_held_results()?;
        // a stream link assembles one frame per peer per drive: the link is driven again after
        // every round that took a frame, up to `SERVICE_ROUNDS` rounds, so the frames a peer
        // sent together are taken in one call and the caller's deadline check stays in reach
        for _ in 0..SERVICE_ROUNDS {
            if let Err(closed) = self.tolerating_done(|link| link.drive(self.me)) {
                return Err(match closed {
                    FabricError::Disconnected { .. } => self.reason_stated_beside(closed),
                    other => other,
                });
            }
            if self.blocks.staged.is_some() {
                return Ok(());
            }
            let mut taken = false;
            loop {
                let mut inbox = std::mem::take(&mut self.inbox);
                let polled = self.link.poll(self.me, &mut inbox);
                let awaited = self.collective.result.is_none();
                let result = match polled {
                    Ok(Some((from, header))) => self.handle(from, header, &inbox).map(|()| true),
                    Ok(None) => Ok(false),
                    Err(e) => Err(e),
                };
                self.inbox = inbox;
                match result {
                    Ok(true) => {
                        taken = true;
                        self.stats.transitions += 1;
                        if self.blocks.staged.is_some() {
                            return Ok(());
                        }
                        // the frame that completes the pending collective ends the call: the
                        // caller takes the result, and whatever its sender sent or did after it,
                        // an abort or a close of the stream, is met by the next call
                        if awaited && self.collective.result.is_some() {
                            return Ok(());
                        }
                    }
                    Ok(false) => break,
                    Err(FabricError::Disconnected { peer, .. }) if self.done_from[peer.0 as usize] => {
                        self.link.detach(peer);
                    }
                    Err(e) => return Err(e),
                }
            }
            if !taken {
                return Ok(());
            }
        }
        Ok(())
    }

    /// the error a session ends on when a peer's stream has closed: the reason another peer
    /// stated before leaving, where the link holds one whole, and the closed stream otherwise.
    /// a worker that ends on a peer's word closes its own streams without one, so the worker
    /// that failed is the one whose reason every other worker reports
    fn reason_stated_beside(&mut self, closed: FabricError) -> FabricError {
        for _ in 0..SERVICE_ROUNDS {
            let mut taken = false;
            loop {
                let mut inbox = std::mem::take(&mut self.inbox);
                let handled = match self.link.poll(self.me, &mut inbox) {
                    Ok(Some((from, header))) => Some(self.handle(from, header, &inbox)),
                    _ => None,
                };
                self.inbox = inbox;
                match handled {
                    Some(Err(stated @ FabricError::PeerAborted { .. })) => return stated,
                    Some(_) => taken = true,
                    None => break,
                }
            }
            if !taken {
                break;
            }
            let _ = self.link.drive(self.me);
        }
        closed
    }

    /// run a link operation; a disconnect from a peer that has already sent Done is the
    /// peer leaving the session, so its slot is detached and the operation counts as done.
    pub(super) fn tolerating_done(
        &self,
        op: impl Fn(&L) -> Result<(), FabricError>,
    ) -> Result<(), FabricError> {
        match op(&self.link) {
            Err(FabricError::Disconnected { peer, .. }) if self.done_from[peer.0 as usize] => {
                self.link.detach(peer);
                Ok(())
            }
            other => other,
        }
    }

    /// the progress made so far: bytes the link moved plus frames taken and posted.
    /// pending work leaves it unchanged; only a moved byte or a state change raises it.
    pub(super) fn advance_mark(&self) -> u64 {
        self.link.bytes_moved().wrapping_add(self.stats.transitions)
    }

    /// end one waiting pass that began at `mark`: pause when the pass advanced nothing,
    /// so an idle wait yields the core and a productive one runs its next pass at once.
    /// every waiting loop checks its deadline on each pass, advancing or idle.
    pub(super) fn pause_if_idle(&mut self, mark: u64) {
        if self.advance_mark() == mark {
            self.stats.idle_pauses += 1;
            match self.trace.as_mut() {
                Some(trace) => {
                    let clock = Instant::now();
                    std::thread::sleep(POLL_PAUSE);
                    trace.slept(clock.elapsed());
                }
                None => std::thread::sleep(POLL_PAUSE),
            }
        } else {
            self.stats.advancing_passes += 1;
        }
    }

    /// service the link for `duration`: what a worker does while it waits for a collective
    /// result, so a faster peer's grant is tabled rather than left on the wire.
    pub fn service_for(&mut self, duration: Duration) -> Result<(), FabricError> {
        let start = Instant::now();
        while start.elapsed() < duration {
            let mark = self.advance_mark();
            self.service()?;
            self.pause_if_idle(mark);
        }
        self.service()
    }

    /// service the link and push the open phase forward: sends leave once their peer's
    /// grant is in hand and the link can take the frame. `Done` when every send has left
    /// and every receive has landed.
    pub fn progress(&mut self) -> Result<Progress, FabricError> {
        self.stats.passes += 1;
        self.service()?;
        if !self.phase.open {
            return Err(self.local("progress with no phase open"));
        }
        let epoch = self.phase.epoch;
        let mut all_sent = true;
        // the peer whose stream last refused bytes in this pass
        let mut refused: Option<usize> = None;
        for k in 0..self.phase.sends.len() {
            let (id, to) = self.phase.sends[k];
            let p = to.0 as usize;
            if self.slots[id.0 as usize].send == SendState::Sent {
                continue;
            }
            if !self.phase.granted[p] {
                match self.grants.consume(to, epoch) {
                    Some(count) => {
                        if count != self.phase.send_counts[p] {
                            let sends = self.phase.send_counts[p];
                            return Err(FabricError::protocol(
                                to,
                                format!(
                                    "grant carries {count} transfers; this phase sends it {sends}"
                                ),
                            ));
                        }
                        self.phase.granted[p] = true;
                    }
                    None => {
                        self.stats.grant_waits += 1;
                        all_sent = false;
                        continue;
                    }
                }
            }
            // a link holds the payload frames its buffer has room for: when this one has none,
            // the frames ahead of it are written out first, so every send of the phase leaves in
            // the pass its stream accepts it
            let bytes = self.slots[id.0 as usize].buf.encoded_len();
            if !self.link.ready_for(to, bytes) && refused != Some(p) {
                self.tolerating_done(|link| link.flush_writes())?;
            }
            if !self.link.ready_for(to, bytes) {
                refused = Some(p);
                self.stats.link_waits += 1;
                all_sent = false;
                continue;
            }
            let slot = &mut self.slots[id.0 as usize];
            slot.buf.encode(&mut self.scratch);
            let header = Header {
                kind: Kind::Halo,
                session: self.session,
                epoch,
                id: id.0,
                payload_len: self.scratch.len() as u32,
            };
            self.link.send(self.me, to, header, &self.scratch)?;
            slot.send = SendState::Sent;
            self.stats.transitions += 1;
            self.stats.halo_frames_sent += 1;
            self.stats.halo_payload_bytes_sent += header.payload_len as u64;
        }
        let all_received = self.phase.receives.iter().all(|id| {
            matches!(
                self.slots[id.0 as usize].recv,
                RecvState::Received | RecvState::Unpacked
            )
        });
        self.tolerating_done(|link| link.drive(self.me))?;
        Ok(if all_sent && all_received {
            Progress::Done
        } else {
            Progress::Pending
        })
    }

    /// progress until the open phase is done or `deadline` passes.
    pub fn wait(&mut self, deadline: Duration) -> Result<(), FabricError> {
        let start = Instant::now();
        if let Some(trace) = self.trace.as_mut() {
            trace.event("xbegin", 0, 0, 0);
        }
        loop {
            let mark = self.advance_mark();
            if self.progress()? == Progress::Done {
                if let Some(trace) = self.trace.as_mut() {
                    trace.event("xend", 0, 0, 0);
                }
                return Ok(());
            }
            if start.elapsed() > deadline {
                let pending = self
                    .phase
                    .sends
                    .iter()
                    .filter(|(id, _)| self.slots[id.0 as usize].send != SendState::Sent)
                    .count()
                    + self
                        .phase
                        .receives
                        .iter()
                        .filter(|id| self.slots[id.0 as usize].recv == RecvState::Expected)
                        .count();
                return Err(FabricError::Deadline {
                    phase: Deadline::Transfer,
                    peer: None,
                    epoch: Some(self.phase.epoch),
                    pending,
                });
            }
            self.pause_if_idle(mark);
        }
    }

    /// a received payload, for the caller to scatter, as values of the element the transfer
    /// carries.
    pub fn payload_as<S: HaloValue>(&self, id: TransferId) -> Result<&[S], FabricError> {
        let slot = self.slot(id)?;
        if slot.recv != RecvState::Received {
            return Err(self.local(format!("payload of {id:?} read while {:?}", slot.recv)));
        }
        S::slice(&slot.buf).ok_or_else(|| self.local(format!("payload of {id:?} read as {} values; it carries {}", S::ELEMENT.name(), slot.buf.element().name())))
    }

    pub fn mark_unpacked(&mut self, id: TransferId) -> Result<(), FabricError> {
        let state = self.slot(id)?.recv;
        if state != RecvState::Received {
            return Err(self.local(format!("unpack of {id:?} while {state:?}")));
        }
        self.slots[id.0 as usize].recv = RecvState::Unpacked;
        Ok(())
    }

    /// close the open phase: every send has left and every receive has been unpacked; every
    /// buffer returns to idle.
    pub fn close(&mut self) -> Result<(), FabricError> {
        if !self.phase.open {
            return Err(self.local("close with no phase open"));
        }
        for &(id, _) in &self.phase.sends {
            let s = self.slots[id.0 as usize].send;
            if s != SendState::Sent {
                return Err(self.local(format!("close with send {id:?} {s:?}")));
            }
        }
        for &id in &self.phase.receives {
            let r = self.slots[id.0 as usize].recv;
            if r != RecvState::Unpacked {
                return Err(self.local(format!("close with receive {id:?} {r:?}")));
            }
        }
        for &(id, _) in &self.phase.sends {
            self.slots[id.0 as usize].send = SendState::Idle;
        }
        for &id in &self.phase.receives {
            let slot = &mut self.slots[id.0 as usize];
            slot.recv = RecvState::Idle;
            slot.peer = None;
        }
        self.phase.sends.clear();
        self.phase.receives.clear();
        self.phase.open = false;
        Ok(())
    }

    /// the epoch of the open phase
    pub fn phase_epoch(&self) -> Option<Epoch> {
        self.phase.open.then_some(self.phase.epoch)
    }

    pub fn is_open(&self) -> bool {
        self.phase.open
    }
}
