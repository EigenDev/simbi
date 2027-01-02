// =============================================================================
// symbi-sim/src/lib.rs
//
// the simulation-state core crate: the `FieldStore` /
// `SimState` SoA containers, the sim<->substrate seam (KernelSet / RegimeSubstrate
// traits + the Solver/RegimeKind classification enums), config, the free field
// helpers, checkpoint I/O, and example CLI parsing.
//
// this is the hub the whole orchestration revolves around, lifted below the
// substrate (`regimes`) and the integrator (`evolve`) so they depend down on it
// — `state.rs` carries no upward edge into `regimes`, which is what lets the
// hub be its own crate.
//
// dependency floor only: algebra / grid / ir / hydro / geometry / xpu / io. it
// names no concrete kernelset and no executor — those live above it.
//
// usage:
//  use symbi_sim::state::SimStateGeneric;
//  use symbi_sim::substrate_seam::{KernelSet, RegimeSubstrate, Solver};
// =============================================================================

pub mod accepted_tail;
pub mod atlas;
pub mod axis_ring;
pub mod projection_ledger;
pub mod conservation_ledger;
pub mod dual_energy_ledger;
pub mod guard_ledger;
pub mod halo_batch;
pub mod run_diagnostics;
pub mod census;
pub mod collective_stage;
pub mod cut_trace;
pub mod partition;
#[cfg(feature = "checkpoint")]
pub mod checkpoint;
pub mod decomp;
pub mod device_identity;
pub mod device_local;
#[cfg(feature = "checkpoint")]
pub mod distributed_checkpoint;
pub mod driver;
pub mod hydro_ops;
pub mod mass_transport;
pub mod phase_table;
pub mod placement;
pub mod plan_exchange;
pub mod retry_guard;
pub mod stage;
pub mod stage_readiness;
pub mod stage_tail;
pub mod step_transaction;
pub mod state;
pub mod substrate_seam;
pub mod tile_schedule;
pub mod timestep_record;
#[cfg(feature = "gpu")]
mod tracer_device;
pub mod tracers;
pub mod worker;
pub mod worker_tracers;
