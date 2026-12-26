// =============================================================================
// tests.rs
//
// check tracer state, transport, and boundary contracts.
//
// usage:
//   cargo test -p symbi-sim --lib tracers::tests
// =============================================================================

mod advection;
mod boundary;
#[cfg(feature = "gpu")]
mod device;
mod flux;
mod reservoirs;
mod storage;
