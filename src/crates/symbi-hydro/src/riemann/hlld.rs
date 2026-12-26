// =============================================================================
// riemann/hlld.rs
//
// the HLLD five-wave solver for RMHD: resolves fast magnetoacoustic, alfven,
// and contact waves via a secant pressure iteration (mignone, ugliano & bodo
// 2009). carrier-generic: every comparison goes through `S::cmp_*` / `S::select` /
// `S::branch`, the secant loop runs through `Scalar::iterate_vec` (fixed-step body,
// freeze-on-converged), and the HLLE fallback is computed eagerly with the final
// flux choice selected by a success mask. one Riemann source, two backends
// (host f64 + traced Gv).
// =============================================================================

mod isothermal;
pub use isothermal::{hlld_isothermal_coeffs, hlld_isothermal};

mod newtonian;
pub use newtonian::{hlld_newtonian, hlld_newtonian_coeffs};

mod pressure;
use pressure::{VdiffOut, hlld_vdiff, starting_pressure};

mod relativistic;
pub use relativistic::{
    hlld_rmhd_gr_ortho, hlld_rmhd_states_gr_ortho, hlld_rmhd, RmhdFace, hlld_rmhd_face,
    HlldStates, hlld_rmhd_states,
};

use crate::energy::{IsoModel, Zero};

use crate::energy::Adiabatic;

use crate::eos::EosFor;

use crate::isothermal_mhd::IsothermalMhd;

use crate::mhd_state::{IsoMhdCons, IsoMhdPrim, MhdCons, MhdPrim};

use crate::newtonian_mhd::NewtonianMhd;

use crate::regime::Regime;

use crate::riemann::hlle;

use crate::rmhd::Rmhd;

use crate::spatial_metric::SpatialMetric;

use crate::state::{Cons, ConsG, Prim};

use symbi_algebra::{Normalized, Physical, Tensor};

use symbi_carrier::Scalar;

/// physical-consistency tolerance for the intermediate-state checks.
const CONSISTENCY_TOL: f64 = 1e-12;

/// secant convergence tolerance on the f-function.
const CONVERGENCE_TOL: f64 = 1e-12;

/// divergence guard: an f-value exceeding this is taken as an unphysical
/// state and triggers the HLLE fallback at the final select.
const DIVERGENCE_GUARD: f64 = 1e30;

/// initial secant perturbation off the pressure guess.
const SECANT_PERTURBATION: f64 = 1e-6;

/// low-B regime threshold: below `bn^2/p < this`, the low-B quadratic
/// pressure estimate replaces the HLL recovered pressure.
const LOW_B_PRESSURE_RATIO: f64 = 0.01;

/// secant iteration count (`max_iter = 15`).
const SECANT_STEPS: usize = 15;

/// relative degeneracy tolerance for the transverse-star denominator at the
/// alfven resonance, shared by the newtonian and isothermal hlld solvers. the
/// transverse star fields divide by a denominator that vanishes when the fast
/// wave coincides with an alfven wave. switch to the no-rotation limit when
/// the denominator is small relative to the magnitude of its two
/// cancelling constituents.
const ALFVEN_DEGENERACY_TOL: f64 = 1e-3;

/// relative tolerance on the alfven-wave separation `|sa_r - sa_l|` against the full fan
/// width, below which the anti-diffusive EMF coefficient `nustar` is zeroed: coincident
/// alfven waves leave the rotational discontinuity at zero amplitude, so the coefficient
/// has nothing to steepen. this measures wave coincidence, at parts-per-billion, where the
/// physical discontinuity itself vanishes; `ALFVEN_DEGENERACY_TOL` answers a separate
/// question at per-mille, guarding a catastrophic cancellation between near-equal
/// star-state constituents that costs meaningful digits. one constant serves both the
/// newtonian and isothermal coefficient siblings, so they measure coincidence at one scale.
const ALFVEN_SEPARATION_TOL: f64 = 1e-9;

/// the relative roundoff scale every guard in this file measures small denominators
/// against: a few ulps of headroom over machine epsilon.
const REL_EPS: f64 = 32.0 * f64::EPSILON;

#[cfg(test)]
mod tests;
