// =============================================================================
// gv/mod.rs
//
// the Gv kernel builders: each `*_gv` fn instantiates a carrier-generic
// symbi-hydro physics function (written over `S: Scalar`) at `S = Gv` and traces
// it into a stencil DAG — the dispatchable kernel (graph + ABI manifest). the
// `Gv` carrier + the trace itself live in `symbi-ir`; this module is the
// discretization layer that drives it: it picks coords/spacing/reconstruction
// (the numerical choices) and builds c2p / flux / godunov / wave-speed / CT /
// ghost-fill / geometry kernels. `S = f64`
// gives the host body; `S = Gv` gives the kernel graph — one physics source.
//
// raw index/stencil IR (integer coord arithmetic, lattice-map boundary source,
// multi-axis load_at) is built through `TraceCx::with_trace` on the scoped trace
// token; the f64 `Gv` carrier stays a floating-point carrier and leaves integer
// addressing there.
// =============================================================================

mod fields;
pub(crate) use fields::{gv_load_at, ct_field, ct_field_at, gv_field_at};

mod reconstruction;
pub(crate) use reconstruction::{
    iso_cs2_gv, plm_theta_from_stencil, ppm_cell_interfaces, ppm_from_stencil, gv_eos, recon_gv,
};
use fields::{gv_lattice_source, gv_register_field, guard_denominator};
use reconstruction::{minmod3, van_leer, plm_theta_gv};
#[cfg(test)]
use reconstruction::ppm_cell_interfaces_ep;

use symbi_algebra::Tensor;

use symbi_algebra::algebra::Numeric;

use symbi_carrier::Scalar;

use symbi_hydro::ShockwaveLimiter;

use symbi_hydro::eos::{IdealGas, Isothermal, TaubMathews};

use symbi_hydro::isothermal_mhd::{IsothermalMhd, imhd_recover};

use symbi_hydro::mhd_state::{IsoMhdCons, IsoMhdPrim, MhdCons, MhdPrim};

use symbi_hydro::newtonian::Newtonian;

use symbi_hydro::newtonian_mhd::{NewtonianMhd, nmhd_recover};

use symbi_hydro::regime::Regime;

use symbi_hydro::rhd::{Rhd, rhd_recover};

use symbi_hydro::riemann::{
    HlldStates, hllc, hllc_newtonian, hllc_rhd, hllc_rmhd, hlld_isothermal, hlld_isothermal_coeffs,
    hlld_newtonian, hlld_newtonian_coeffs, hlld_rmhd, hlld_rmhd_gr_ortho,
    hlld_rmhd_states_gr_ortho, hlle, hlle_state_with_speeds, hlle_with_speeds,
};

use symbi_hydro::rmhd::{
    Rmhd, RmhdGr, rmhd_magnetosonic_cfl_speeds, rmhd_recover, rmhd_source_quantities,
};

use symbi_hydro::spatial_metric::{Gamma, GammaInv, SpatialMetric};

use symbi_hydro::state::{Cons, ConsG, Prim, PrimG};

use symbi_ir::Symbol;

use symbi_ir::graph::{ConstValue, ElementWiseOp, NodeId};

use symbi_ir::{FieldBind, FieldRef};

// the carrier + trace live alongside Op + Graph in symbi-ir. the builders below
// instantiate carrier-generic symbi-hydro physics at S = Gv and trace it into the IR.
use symbi_ir::{Gv, MeshScalar, TileSpec, TraceCx, trace};

use super::coords::{Coords, EosArm, Recon, Spacetime, Spacing};

// submodule declarations: each category is its own file; the glob re-exports below preserve
// the byte-identical public path `gv::NAME` for every builder lib.rs + downstream crates reach
// (the split is purely organizational — no api change).
mod c2p;

pub mod census_map;

mod ct_emf;

mod flux;

pub(crate) mod geometry;

mod ghost;

mod godunov;

mod outward_wall;

mod sources;

mod wavespeed;

pub use c2p::*;

pub use ct_emf::*;

pub use flux::*;

pub use geometry::*;

pub use ghost::*;

pub use godunov::*;

pub use outward_wall::*;

pub use sources::*;

pub use wavespeed::*;

#[cfg(test)]
mod tests;
