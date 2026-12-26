// =============================================================================
// blocks.rs
//
// send and drain data blocks.
//
// usage:
//   cargo check -p symbi-fabric
// =============================================================================

use super::{
    Deadline, Duration, Fabric, FabricError, Header, Instant, Kind, Link, WorkerId, none_epoch,
};

impl<L: Link> Fabric<L> {

    /// send one checkpoint block to the coordinator, waiting for credit up to `deadline`.
    /// the coordinator writes its own blocks directly and never calls this.
    pub fn send_block(&mut self, payload: &[u8], deadline: Duration) -> Result<(), FabricError> {
        if self.is_coordinator() {
            return Err(self.local("send_block on the coordinator"));
        }
        let len = payload.len() as u32;
        if len > self.blocks.credit {
            return Err(self.local(format!(
                "block of {len} bytes exceeds the credit of {}",
                self.blocks.credit
            )));
        }
        // both the byte credit and the link's payload slot must be free: two blocks can fit
        // the credit while the first still occupies the outbox
        let start = Instant::now();
        while self.blocks.outstanding + len > self.blocks.credit || !self.link.ready(WorkerId(0)) {
            let mark = self.advance_mark();
            self.service()?;
            if start.elapsed() > deadline {
                return Err(FabricError::Deadline {
                    phase: Deadline::Checkpoint,
                    peer: Some(WorkerId(0)),
                    epoch: None,
                    pending: 1,
                });
            }
            self.pause_if_idle(mark);
        }
        let header = Header {
            kind: Kind::Block,
            session: self.session,
            epoch: none_epoch(),
            id: self.blocks.next_seq,
            payload_len: len,
        };
        self.blocks.next_seq += 1;
        self.blocks.outstanding += len;
        self.link.send(self.me, WorkerId(0), header, payload)?;
        self.link.drive(self.me)
    }

    /// the coordinator's staged block, if one arrived: the sender, its sequence number, and
    /// the payload. the block stays staged, and no further frame is taken, until
    /// `release_block` returns the credit.
    pub fn staged_block(&self) -> Option<(WorkerId, u32, &[u8])> {
        self.blocks
            .staged
            .map(|(from, seq)| (from, seq, self.blocks.staged_payload.as_slice()))
    }

    /// the coordinator has written the staged block: return its credit to the sender.
    pub fn release_block(&mut self) -> Result<(), FabricError> {
        let Some((from, _)) = self.blocks.staged.take() else {
            return Err(self.local("release with no block staged"));
        };
        let len = self.blocks.staged_payload.len() as u32;
        self.blocks.granted[from.0 as usize] += len;
        let header = Header {
            kind: Kind::Credit,
            session: self.session,
            epoch: none_epoch(),
            id: len,
            payload_len: 0,
        };
        self.link.send(self.me, from, header, &[])
    }

    /// the coordinator's count of contributions received for the current operation, for a
    /// coordinator that contributes last.
    pub fn contributions_to_current(&self) -> usize {
        self.collective.gathers[0].count
    }

    /// whether every contribution received so far for the current operation is nonzero:
    /// the workers' verdict, read by a coordinator before it acts and votes last.
    pub fn current_contributions_all_nonzero(&self) -> bool {
        self.collective.gathers[0]
            .values
            .iter()
            .flatten()
            .all(|words| words[0] != 0)
    }

    /// wait until every worker's block traffic and this worker's own sends have drained,
    /// up to `deadline`: the coordinator calls this before verifying the coverage ledger.
    pub fn drain_blocks(&mut self, deadline: Duration) -> Result<(), FabricError> {
        let start = Instant::now();
        while self.blocks.outstanding > 0 || self.link.outbound_pending() {
            let mark = self.advance_mark();
            self.service()?;
            if start.elapsed() > deadline {
                return Err(FabricError::Deadline {
                    phase: Deadline::Checkpoint,
                    peer: None,
                    epoch: None,
                    pending: self.blocks.outstanding as usize,
                });
            }
            self.pause_if_idle(mark);
        }
        Ok(())
    }
}
