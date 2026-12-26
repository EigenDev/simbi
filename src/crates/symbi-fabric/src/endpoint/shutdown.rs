// =============================================================================
// shutdown.rs
//
// finish a session or propagate an abort.
//
// usage:
//   cargo check -p symbi-fabric
// =============================================================================

use super::{
    Deadline, Duration, Fabric, FabricError, Header, Instant, Kind, Link, POLL_PAUSE, Progress,
    WorkerId, none_epoch,
};

impl<L: Link> Fabric<L> {

    /// tell every peer this worker is terminating. best effort: a peer already gone is not
    /// an error here, since the session is ending either way.
    pub fn abort(&mut self, detail: &str) {
        // the link carries payloads up to its bound: a longer reason travels as its leading
        // part, cut at a character boundary
        let mut fits = detail.len().min(self.link.max_payload());
        while !detail.is_char_boundary(fits) {
            fits -= 1;
        }
        let detail = &detail[..fits];
        let header = Header {
            kind: Kind::Abort,
            session: self.session,
            epoch: none_epoch(),
            id: 0,
            payload_len: detail.len() as u32,
        };
        for peer in 0..self.workers {
            let peer = WorkerId(peer as u32);
            if peer != self.me {
                let _ = self.link.send(self.me, peer, header, detail.as_bytes());
            }
        }
        // writes alone: the failure that ends the session may be this worker's inbound stream,
        // which a full drive reports again on every pass
        let start = Instant::now();
        while start.elapsed() < Duration::from_millis(200) {
            if self.link.flush_writes().is_err() || !self.link.outbound_pending() {
                break;
            }
            std::thread::sleep(POLL_PAUSE);
        }
    }

    /// the local end-of-session invariants: no phase open and no grant left tabled.
    pub fn shutdown(&self) -> Result<(), FabricError> {
        if self.phase.open {
            return Err(self.local("shutdown with a phase open"));
        }
        self.grants.assert_drained()
    }

    /// start leaving the session: the local invariants of `shutdown` hold and every peer is
    /// told Done. a socket may close only after both sides have said Done and this worker's
    /// own frames have all left, so a peer that is still driving the link never reads an
    /// unexpected end of file.
    pub fn begin_finish(&mut self) -> Result<(), FabricError> {
        self.shutdown()?;
        if self.collective.pending.is_some() {
            return Err(self.local("finish with a collective pending"));
        }
        if self.finishing {
            return Err(self.local("finish begun twice"));
        }
        self.finishing = true;
        let header = Header {
            kind: Kind::Done,
            session: self.session,
            epoch: none_epoch(),
            id: 0,
            payload_len: 0,
        };
        for peer in 0..self.workers {
            let peer = WorkerId(peer as u32);
            if peer != self.me {
                self.link.send(self.me, peer, header, &[])?;
            }
        }
        Ok(())
    }

    /// service the link; `Done` once every peer has said Done and nothing this worker sent
    /// is still queued or partially written.
    pub fn finish_progress(&mut self) -> Result<Progress, FabricError> {
        if !self.finishing {
            return Err(self.local("finish progress before begin_finish"));
        }
        self.service()?;
        let all_in = (0..self.workers).all(|p| p == self.me.0 as usize || self.done_from[p]);
        Ok(if all_in && !self.link.outbound_pending() {
            Progress::Done
        } else {
            Progress::Pending
        })
    }

    /// leave the session: Done to every peer, Done from every peer, own frames drained,
    /// within `deadline`.
    pub fn finish(&mut self, deadline: Duration) -> Result<(), FabricError> {
        self.begin_finish()?;
        let start = Instant::now();
        loop {
            let mark = self.advance_mark();
            if self.finish_progress()? == Progress::Done {
                return Ok(());
            }
            if start.elapsed() > deadline {
                let pending = (0..self.workers)
                    .filter(|&p| p != self.me.0 as usize && !self.done_from[p])
                    .count()
                    + usize::from(self.link.outbound_pending());
                return Err(FabricError::Deadline {
                    phase: Deadline::Shutdown,
                    peer: None,
                    epoch: None,
                    pending,
                });
            }
            self.pause_if_idle(mark);
        }
    }
}
