// =============================================================================
// lib.rs
//
// place a worker on a partition and prepare its exchanges with peers.
//
// usage:
//  let (placement, me, held) = launch.held_tiles(partition.n_tiles())?;
// =============================================================================

pub mod connection;
mod exchange;
mod fault;
mod level;
mod placement;

pub use exchange::ExchangeSequence;
pub use fault::LaunchFault;
pub use level::Level;
pub use placement::{Assignment, TileBox};

/// the launch parameters one worker of a `simbi launch` session receives.
pub struct WorkerLaunch {
    pub worker: usize,
    pub workers: usize,
    pub owner: Vec<usize>,
    pub rendezvous: String,
    /// source identity supplied by the executable starting the worker
    pub build_id: String,
    pub credential: u64,
    /// the address this worker listens on and the host its peers reach it at
    pub bind: String,
    pub advertise: String,
    pub staging_cells: usize,
    /// the digest of the effective execution configuration every worker must share
    pub config_digest: u64,
}

#[cfg(test)]
fn test_launch() -> WorkerLaunch {
    WorkerLaunch {
        worker: 1,
        workers: 2,
        owner: vec![1, 0],
        rendezvous: "workers.addr".into(),
        credential: 37,
        build_id: "fixture-37".into(),
        bind: "127.0.0.1".into(),
        advertise: "compute-1".into(),
        staging_cells: 0,
        config_digest: 53,
    }
}
