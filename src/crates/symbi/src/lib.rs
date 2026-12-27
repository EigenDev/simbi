// =============================================================================
// symbi — the user-facing crate.
//
// re-exports the core crates and provides the simulation framework.
// the user writes:
//   let mut sim = SimState::build(Newtonian, eos, Cartesian)
//       .cells([n]).spacing([dx]).boundaries(BoundaryType::Outflow)
//       .allocate()?.set_initial(|x| prim_at(x)).build();
//   let sub = sim.substrate();
//   evolve(&mut sim, &sub, t_final)?;
// =============================================================================

// simulation framework (state, evolution driver, GPU ops)
pub mod sim;

// one-import convenience surface for users: `use symbi::prelude::*;`
pub mod prelude;

// the rust scientific surface: a `Problem` stated in physics vocabulary,
// realized on the engine through the source admission door.
pub mod problem;

pub mod constrained_transport;
pub mod disk;
mod integration;
pub mod periodic;
pub mod poisson;
pub mod reaction;
pub mod self_gravity;
pub mod stencil;

// the substrate (KernelSets + regime->KernelSet map + dispatch) and the kernel
// support utilities live in the `symbi-substrate` crate; re-exported at the
// `crate::regimes` / `crate::kernels` paths, which is where evolve, refinement,
// the prelude, and downstream callers name them.
pub use symbi_discretize::{EosArm, Recon, WB_CF_CHAIN_MAX, finite_volume, reconstruction};
pub use symbi_substrate::{kernels, regimes};

// ---- re-exports ----
pub use symbi_algebra::*;
pub use symbi_exec;
pub use symbi_geometry;
pub use symbi_grid;
pub use symbi_hydro::{self, riemann};
pub use symbi_xpu;
