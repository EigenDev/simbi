// =============================================================================
// penalize.rs
//
// the composable immersed-boundary property algebra:
// properties contribute a relaxation rate and a target into a `PenalizationRelaxation`
// accumulator; the engine integrates the accumulated system once, as exact
// frozen-coefficient exponentials on three disjoint primitive channels —
//   rho:   den' = den * exp(-lambda_rho dt)          (the uniform drain)
//   u:     u'   = u_solid + du_n e^-l_n + du_t e^-l_t (normal/tangential wall)
//   e_int: e'   = e_wall + (e + Q - e_wall) e^-l_e    (thermal wall; Q = drag heat)
// — where Q is the frictional dissipation of the velocity channel, so an isothermal
// wall absorbs the drag heat and an adiabatic wall (l_e = 0) keeps it —
// unconditionally stable for any dt, and commuting exactly under property stack
// reordering: the energy reconstruction reads the velocity relaxation summed
// across all properties (for the wall-work / dissipation term below), so
// the accumulated PenalizationRelaxation is order-independent.
//
// the conserved reconstruction is spelled as a conserved scaling plus
// corrections that vanish exactly at zero rates:
//   den' = den f_rho
//   mom' = mom f_rho + den' (u' - u)
//   nrg' = nrg f_rho + den' [(e' - e) + (u' - u).u_solid]
// where the energy correction is the work done on the wall (the momentum transfer
// times the local wall velocity `u_solid`), so the gas total energy the wall
// exchanges equals the body's mechanical work and gas+body energy is conserved; the
// frictional dissipation (gas KE change minus that work) stays in the gas as
// internal energy (heat). the energy channel therefore reads the velocity channel's
// `u' - u` (it is the only cross-channel coupling; density + velocity stay disjoint).
// with u' - u = -(du_n g_n + du_t g_t), e' - e = (e_target - e) g_e, and
// g = 1 - exp(-lambda dt). when only the drain is active g_n = g_t = g_e = 0
// exactly, every correction is an exact zero, and the update reduces bit-for-
// bit to `drain_cell`'s uniform scaling (up to the sign of exactly-zero
// momentum components: x + 0.0 flips -0 to +0). that reduction is the p = 1
// anchor the whole algebra rests on.
//
// carrier-generic: f64 for the reference and unit laws, Gv for the traced
// penalization kernel, Dual for sensitivities. the isothermal regime's energy
// slot discards the e-channel corrections by construction (EnergySlot).
//
// usage:
//   let mut acc = PenalizationRelaxation::none();
//   for p in &stack { p.contribute(chi, &kin, &mut acc); }
//   let (u_new, delta) = penalize_cell(&cons, &acc, normal, dt, volume, idx);
// =============================================================================

use symbi_algebra::Tensor;

use symbi_carrier::Scalar;

use symbi_hydro::energy::{DyeModel, EnergyModel, EnergySlot};

use symbi_hydro::quantity::Density;

use symbi_hydro::state::ConsG;

use crate::body_delta::BodyDelta;

/// the body kinematics a property may target: the rigid-motion velocity field
/// and the wall internal-energy target (from the wall temperature through the
/// EOS; read once a thermal property is stacked). `u_solid` is the value at
/// the cell — for a spinning body, evaluate it per cell with `at()`.
#[derive(Clone, Copy, Debug)]
pub struct BodyKin<S: Scalar, const D: usize> {
    pub u_solid: Tensor<S, D>,
    /// rigid angular velocity about the body center. 2D: the z component acts;
    /// 1D: rotation requires a plane, so the field stays inert.
    pub omega: Tensor<S, 3>,
    pub e_wall: S,
}

/// `omega x r` restricted to the D in-plane components: the rigid-rotation
/// velocity at offset `r` from the rotation center. 1D: exactly zero (rotation
/// requires a plane); 2D: the z-spin acting in the plane,
/// `(-w_z r_1, w_z r_0)`; 3D: the full cross product.
pub fn omega_cross<S: Scalar, const D: usize>(
    omega: &Tensor<S, 3>,
    r: &Tensor<S, D>,
) -> Tensor<S, D> {
    let mut out = Tensor::<S, D>::zeros();
    if D == 2 {
        out[0] = -(omega[2] * r[1]);
        out[1] = omega[2] * r[0];
    } else if D == 3 {
        out[0] = omega[1] * r[2] - omega[2] * r[1];
        out[1] = omega[2] * r[0] - omega[0] * r[2];
        out[2] = omega[0] * r[1] - omega[1] * r[0];
    }
    out
}

/// the moment `r x f` of a D-dimensional vector about the origin, embedded in
/// 3-space: the torque booking of a force applied at offset `r`. 1D: zero;
/// 2D: only the z component, `r_0 f_1 - r_1 f_0`; 3D: the full cross product.
pub fn moment<S: Scalar, const D: usize>(r: &Tensor<S, D>, f: &Tensor<S, D>) -> Tensor<S, 3> {
    let mut out = Tensor::<S, 3>::zeros();
    if D == 2 {
        out[2] = r[0] * f[1] - r[1] * f[0];
    } else if D == 3 {
        out[0] = r[1] * f[2] - r[2] * f[1];
        out[1] = r[2] * f[0] - r[0] * f[2];
        out[2] = r[0] * f[1] - r[1] * f[0];
    }
    out
}

impl<S: Scalar, const D: usize> BodyKin<S, D> {
    /// the kinematics evaluated at a cell offset `x_rel` from the body center:
    /// the returned kin's `u_solid` is the local rigid-motion target
    /// `u_translation + omega x x_rel`, ready for `Property::contribute`. the
    /// added terms are exactly `+-0` at zero spin.
    pub fn at(&self, x_rel: &Tensor<S, D>) -> BodyKin<S, D> {
        BodyKin {
            u_solid: self.u_solid + omega_cross(&self.omega, x_rel),
            omega: self.omega,
            e_wall: self.e_wall,
        }
    }
}

/// the retention floor for the torque-free tangential channel. the retention is a
/// growing exponential (`lambda_t < 0`); left unbounded it boosts the retained
/// angular momentum of a vanishing remnant to an infinite velocity, and forms
/// `0 * inf = NaN` in the conserved momentum once the density underflows. the
/// retention floor caps the tangential growth factor at `1 / f_floor`: torque-
/// free is exact while a cell keeps a fraction `>= f_floor` of its mass over a
/// step, and degrades to a bounded standard drain below it (a cell drained past
/// `f_floor` in one step is being annihilated — far outside any physical steady
/// state, where drain balances inflow). analogous to a positivity floor.
pub const TORQUE_FREE_RETENTION_FLOOR: f64 = 1e-4;

/// the accumulated relaxation system: rates and targets per primitive channel.
/// rates add across properties; targets are assigned (single-body stack — the
/// multi-body nearest-wins policy composes above this).
#[derive(Clone, Copy, Debug)]
pub struct PenalizationRelaxation<S: Scalar, const D: usize> {
    pub lambda_rho: S,
    pub lambda_un: S,
    pub lambda_ut: S,
    pub u_solid: Tensor<S, D>,
    pub lambda_e: S,
    pub e_target: S,
    /// cap on the tangential velocity growth factor `exp(-lambda_ut dt)`.
    /// `INFINITY` (the default) is inert — every decaying wall has a factor
    /// `<= 1`. only the torque-free channel (`lambda_ut < 0`) grows; the cap
    /// bounds its retained-momentum velocity boost at the evacuation limit.
    pub ut_growth_cap: S,
}

impl<S: Scalar, const D: usize> PenalizationRelaxation<S, D> {
    /// no relaxation on any channel: `penalize_cell` on this is an exact no-op.
    pub fn none() -> Self {
        Self {
            lambda_rho: S::ZERO,
            lambda_un: S::ZERO,
            lambda_ut: S::ZERO,
            u_solid: Tensor::zeros(),
            lambda_e: S::ZERO,
            e_target: S::ZERO,
            ut_growth_cap: S::INFINITY,
        }
    }
}

/// one boundary property: what it contributes to the relaxation system.
/// coefficients are carrier values (f64 on the host, scalar params in a
/// trace) as inverse timescales — the stiff limit is a large `inv_*`, and
/// zero is an exact off switch.
#[derive(Clone, Copy, Debug)]
pub enum Property<S: Scalar> {
    /// the uniform-scaling drain (the validated accretor at p = 1): acts on
    /// the rho channel only.
    Drain { inv_tau: S },
    /// velocity relaxation toward the solid: no-slip with both rates finite,
    /// free-slip / no-penetration with `inv_eta_t = 0`.
    Wall { inv_eta_n: S, inv_eta_t: S },
    /// internal-energy relaxation toward the wall value (dirichlet
    /// temperature through the EOS). adiabatic wall = omit this property.
    IsothermalWall { inv_eta: S },
    /// the porosity dial: p = 1 pure drain, p = 0 pure wall. the wall channels
    /// carry independent rates — free-slip (no-penetration only) with
    /// `inv_eta_t = 0` (an exact off switch: the tangential velocity is
    /// bit-untouched), no-slip with both finite.
    PorousAccretor {
        p: S,
        inv_tau: S,
        inv_eta_n: S,
        inv_eta_t: S,
    },
    /// the torque-free accretor: the drain plus a tangential
    /// anti-relaxation locked to the drain rate, `lambda_t = -xi lambda_rho`.
    /// the radial-relative momentum drains with the mass (accreted, zero center
    /// torque on a spherical mask where the normal is radial); the tangential
    /// (angular) momentum is retained by the factor `f_rho^{1-xi}`, so the
    /// removed tangential momentum is `rho (1 - f_rho^{1-xi}) du_t`:
    /// `xi = 0` is the standard sink, `xi = 1` retains the angular momentum in full
    /// (torque-free). `xi in [0, 1]`. `lambda_t < 0` is a growing exponential —
    /// bounded in momentum, divergent in velocity as the mask evacuates (the
    /// well-posedness limit as the mask evacuates).
    TorqueFreeAccretor { inv_tau: S, xi: S },
}

impl<S: Scalar> Property<S> {
    pub fn contribute<const D: usize>(
        &self,
        chi: S,
        kin: &BodyKin<S, D>,
        acc: &mut PenalizationRelaxation<S, D>,
    ) {
        match *self {
            Property::Drain { inv_tau } => {
                acc.lambda_rho = acc.lambda_rho + chi * inv_tau;
            }
            Property::Wall {
                inv_eta_n,
                inv_eta_t,
            } => {
                acc.lambda_un = acc.lambda_un + chi * inv_eta_n;
                acc.lambda_ut = acc.lambda_ut + chi * inv_eta_t;
                acc.u_solid = kin.u_solid;
            }
            Property::IsothermalWall { inv_eta } => {
                acc.lambda_e = acc.lambda_e + chi * inv_eta;
                acc.e_target = kin.e_wall;
            }
            Property::PorousAccretor {
                p,
                inv_tau,
                inv_eta_n,
                inv_eta_t,
            } => {
                acc.lambda_rho = acc.lambda_rho + p * chi * inv_tau;
                let solidity = (S::ONE - p) * chi;
                acc.lambda_un = acc.lambda_un + solidity * inv_eta_n;
                acc.lambda_ut = acc.lambda_ut + solidity * inv_eta_t;
                acc.u_solid = kin.u_solid;
            }
            Property::TorqueFreeAccretor { inv_tau, xi } => {
                let lambda_rho = chi * inv_tau;
                acc.lambda_rho = acc.lambda_rho + lambda_rho;
                // negative tangential rate: the tangential (angular) momentum is
                // retained as mass drains, so the accreted material carries zero
                // net moment about the sink. lambda_un stays 0 — the radial
                // relative momentum drains with the mass (accreted, radial force
                // has zero moment on a spherical mask).
                acc.lambda_ut = acc.lambda_ut - xi * lambda_rho;
                // the retention floor: bound the growing tangential factor so a
                // fully draining cell holds the retained momentum at a finite
                // velocity.
                acc.ut_growth_cap = S::from_f64(1.0 / TORQUE_FREE_RETENTION_FLOOR);
                acc.u_solid = kin.u_solid;
            }
        }
    }
}

/// integrate the accumulated relaxation system on one cell over `dt`: the
/// three exact exponentials, reconstructed to conserved variables in the
/// scaling-plus-vanishing-corrections form (header). returns the updated
/// conserved state and the cell's exact contribution to the body
/// (`U_old - U_new` integrated over the cell) — the single rule that makes
/// gas+body conservation of mass, momentum, and energy machine-exact for
/// every property stack, including drag work landing on the body.
pub fn penalize_cell<S: Scalar, const D: usize, E: EnergyModel, X: DyeModel>(
    cons: &ConsG<S, D, E, X>,
    relax: &PenalizationRelaxation<S, D>,
    normal: Tensor<S, D>,
    dt: S,
    volume: S,
    idx: usize,
) -> (ConsG<S, D, E, X>, BodyDelta<S, D>) {
    let half = S::HALF;
    let f_rho = (-(relax.lambda_rho * dt)).exp();
    let g_n = S::ONE - (-(relax.lambda_un * dt)).exp();
    // tangential growth factor, capped. for a decaying wall (lambda_ut >= 0) the
    // factor is <= 1 and the cap (infinity by default) is inert; for the
    // torque-free channel (lambda_ut < 0) it grows, and the cap bounds the
    // retained-momentum velocity boost so a vanishing remnant stays finite
    // (the retention floor).
    let b_t = (-(relax.lambda_ut * dt)).exp().min(relax.ut_growth_cap);
    let g_t = S::ONE - b_t;
    let g_e = S::ONE - (-(relax.lambda_e * dt)).exp();

    let inv_den = S::ONE / cons.den();
    let u = cons.mom().scale(inv_den);
    let mom_sq = cons.mom().dot(&cons.mom());
    // the isothermal slot values to zero here; every consumer of e_int below
    // is scaled into the energy slot and discarded again, so the junk stays
    // confined to that dead slot (and the trace DCEs it).
    let e_int = (cons.nrg().value() - half * mom_sq * inv_den) * inv_den;

    // velocity channel: du split along the body normal; each component decays
    // at its own rate. u' - u = -(du_n g_n + du_t g_t) is exactly +-0 when
    // both walls are off.
    let du = u - relax.u_solid;
    let du_n = normal.scale(du.dot(&normal));
    let du_t = du - du_n;
    let u_delta = -(du_n.scale(g_n) + du_t.scale(g_t));

    let den_new = cons.den() * f_rho;
    let mom_new = cons.mom().scale(f_rho) + u_delta.scale(den_new);
    // energy conservation. the gas total energy the wall exchanges with the body is the work done on
    // the wall — the transferred momentum times the local wall velocity `u_solid` (= v_com + omega x
    // r, baked per cell) — so summed, `energy_delta` equals the body's mechanical work
    // `F.v_com + torque.omega` and gas+body mechanical energy conserves. the drag's frictional
    // dissipation is the gas kinetic-energy change minus that work, `Q = wall_work - ke_delta`
    // (>= 0): mechanical energy the relaxation turns to heat.
    let ke_delta = half * (u.scale(S::TWO) + u_delta).dot(&u_delta);
    let wall_work = u_delta.dot(&relax.u_solid);
    let friction_heat = wall_work - ke_delta;
    // thermal channel: the wall carries heat toward its temperature target, relaxing the
    // friction-heated internal energy `e_int + Q`. an isothermal wall (stiff g_e) absorbs the drag
    // dissipation — the gas stays at `e_target`, the heat flowing to the wall reservoir (booked in
    // energy_delta); an adiabatic wall (thermal property omitted, g_e = 0) keeps `Q` in the gas as
    // heat.
    // exactly +-0 when the thermal channel is off.
    let e_delta = (relax.e_target - (e_int + friction_heat)) * g_e;
    let nrg_new = cons
        .nrg()
        .scale(f_rho)
        .add(E::Slot::from_scalar(den_new * (e_delta + wall_work)));

    // the sink removes gas together with the dye dissolved in it, so the conserved dye takes
    // the same factor the density does and the concentration of the surviving gas is
    // unchanged. the wall channels move momentum and heat alone, leaving the dye to ride with
    // the mass, so `absorbed` books the accreted dye alongside the accreted mass.
    let updated = cons
        .with_den(Density(den_new))
        .with_mom(mom_new)
        .with_nrg(nrg_new)
        .with_chi(cons.chi().scale(f_rho));
    let absorbed = *cons - updated;
    let mut delta = BodyDelta::new(idx);
    delta.mass_delta = absorbed.den() * volume;
    delta.force_delta = absorbed.mom().scale(volume / dt);
    delta.energy_delta = absorbed.nrg().value() * volume;
    (updated, delta)
}

#[cfg(test)]
mod tests;
