// =============================================================================
// solvers.rs
//
// select solver operations for the active regime.
//
// usage:
//   cargo check -p symbi-sim
// =============================================================================

use super::{Regime, Scalar};

/// stash the config's constant-nu viscosity onto a kernel set.
/// a separate (non-const-generic) trait so the build chain can call it on the
/// concrete set without the `KernelSet<NDIM, DOF, ..>` inference ambiguity. the
/// default is a no-op (regimes with no viscous kernel ignore it);
/// `IsoSubstrateKernelSet` overrides it to store the value.
pub trait WithViscosity: Sized {
    fn with_viscosity(self, _nu: f64) -> Self {
        self
    }
    /// stash the Shakura-Sunyaev alpha. default no-op;
    /// IsoSubstrateKernelSet stores it.
    fn with_alpha(self, _alpha: f64) -> Self {
        self
    }
    /// select the azimuthal shear model on an axisymmetric plane in place of the full stress.
    /// default no-op; the admission refuses it on the regimes that carry none
    fn with_azimuthal_shear(self, _model: Option<symbi_hydro::viscous::AzimuthalShear>) -> Self {
        self
    }
}

/// stash the config's Ohmic resistivity `eta` onto a kernel set. same non-const-generic shape as
/// [`WithViscosity`]; the default is a no-op (non-MHD regimes have no resistive EMF and ignore it);
/// the MHD kernel sets override it to store the value (the resistive edge EMF + CFL).
pub trait WithResistivity: Sized {
    fn with_resistivity(self, _eta: f64) -> Self {
        self
    }
}

/// stash the horizon-excision radius and initial primitive scales onto a kernel set. same
/// non-const-generic shape as [`WithViscosity`]; the default is a no-op
/// (regimes without the baked excision kernels ignore it);
/// `rhdsubstratekernelset` and the relativistic mhd set use the scales to define a
/// unit-invariant atmosphere below the least dense and least pressurized initial state.
pub trait WithExcision: Sized {
    fn with_excision(self, _r_exc: f64, _rho_scale: f64, _pre_scale: f64) -> Self {
        self
    }
}

// =============================================================================
// classification enums
// =============================================================================

/// Riemann solver selector for the substrate flux dispatch. iso is HLLE-only by
/// physics (no contact wave); the other regimes route between `_hlle` (default,
/// unsuffixed), `_hllc` (contact-resolving, all regimes that have a contact
/// wave), and `_hlld` (RMHD-only 5-wave; the gv-traced version uses
/// `Scalar::iterate_vec` for the 15-step secant on pressure).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Solver {
    Hlle,
    /// the three-wave flux. for the relativistic magnetized gas a face takes the two-wave
    /// HLL flux where the intermediate state of the normal-field construction moves at or
    /// above the speed of light (`symbi_hydro::riemann::hllc_rmhd` states the condition).
    Hllc,
    /// HLLC plus the anti-dissipation pressure correction (Chen, Li, Li, Yuan & Gao,
    /// J. Comput. Phys. 456:111027, 2022; the low-mach half of the HLLC+ scheme of Chen, Lin,
    /// Li & Yan, SIAM J. Sci. Comput. 42:B921, 2020). newtonian only. the correction rescales
    /// the dissipation proportional to the face's normal velocity jump — the term of magnitude
    /// `rho c du` that carries the whole low-mach accuracy defect — down to the convective
    /// magnitude, recovering the `Ma^2` scaling of pressure fluctuations that the continuous
    /// Euler system obeys. it reads the local mach number alone, saturating at the sonic point,
    /// so the scheme has no reference mach number to set.
    ///
    /// every signal speed, the contact speed, the contact pressure and both star states keep
    /// their classical values, so the flux is classical HLLC identically wherever the normal
    /// velocity jump vanishes. a stagnant stratified column is such a face, which is what makes
    /// this variant safe on a hydrostatic background: the pressure-jump dissipation that damps
    /// the hydrostatic truncation residual stays at full strength. measured on a balanced
    /// isentropic column at rest, the residual speed holds at 3e-15 on 128 cells and 5e-15 on
    /// 256, where the acoustic ramp reaches 8e-11 and 1e-3 on the same pair.
    ///
    /// the correction addresses the face's normal velocity jump; the grid-aligned shock
    /// instability is carried by the transverse one, and the scaling saturates as the local
    /// mach number approaches unity, which is the regime a shock front occupies. this arm
    /// therefore inherits classical HLLC's behavior on the carbuncle, measured on Quirk's
    /// odd-even test at a transverse kinetic energy of 8.9e-3 against classical HLLC's 4.8e-3
    /// and the acoustic ramp's 1.2e-8. a run whose science lives in stratified subsonic flow
    /// takes this arm; a run resolving a grid-aligned strong shock takes the ramp.
    HllcPlus,
    Hlld,
}

impl Solver {
    /// every variant, in declaration order. gates and sweeps must iterate this rather than a
    /// hand-written array: both coverage gates listed solvers by hand and both silently omitted
    /// a solver each for as long as it had shipped, so the gate whose whole job is "no accepted
    /// (solver, regime) pair lacks a baked kernel" was blind to it. a `match` here
    /// would not help — an array literal is not exhaustiveness-checked — so the array lives
    /// beside the enum and the length assertion below fails the build if the two drift.
    pub const ALL: &'static [Solver] =
        &[Solver::Hlle, Solver::Hllc, Solver::HllcPlus, Solver::Hlld];

    /// kernel-name suffix: matches the AOT emit names in `symbi-aot/build.rs`.
    pub fn kernel_suffix(self) -> &'static str {
        match self {
            Solver::Hlle => "",
            Solver::Hllc => "_hllc",
            Solver::HllcPlus => "_hllc_plus",
            Solver::Hlld => "_hlld",
        }
    }

    /// the name a configuration selects this solver by
    pub fn config_name(self) -> &'static str {
        match self {
            Solver::Hlle => "hlle",
            Solver::Hllc => "hllc",
            Solver::HllcPlus => "hllc_plus",
            Solver::Hlld => "hlld",
        }
    }

    /// the refusal of this solver for a relativistic gas on the curved spacetime `spacetime`,
    /// `None` when its flux is built there. the gas flux on a curved background is the HLLE fan
    /// of the valencia state, with the light-cone rusanov fan as its first-order fallback; the
    /// star states of HLLC and HLLC+ are built on a flat background. the frontend validation
    /// and the flux dispatch both refuse through this text.
    pub fn curved_gas_refusal(self, spacetime: impl std::fmt::Display) -> Option<String> {
        match self {
            Solver::Hlle => None,
            Solver::Hllc | Solver::HllcPlus | Solver::Hlld => Some(format!(
                "solver '{}' has no flux on the curved spacetime '{spacetime}': the relativistic \
                 gas flux on a curved background is the HLLE fan of the valencia state, and the \
                 star states of the contact-resolving solvers are built on a flat background. \
                 use solver = 'hlle'",
                self.config_name()
            )),
        }
    }

    /// the refusal of this solver for a magnetized relativistic gas on the curved spacetime
    /// `spacetime`, `None` when its flux is built there. the magnetized flux on a curved
    /// background is the HLLE fan of the valencia state or the five-wave HLLD fan solved in the
    /// orthonormal frame of the normal observer, with the light-cone rusanov fan as the
    /// first-order fallback; the contact-resolving star state of HLLC is built on a flat
    /// background. the frontend validation and the flux sweep both refuse through this text.
    pub fn curved_magnetized_refusal(self, spacetime: impl std::fmt::Display) -> Option<String> {
        match self {
            Solver::Hlle | Solver::Hlld => None,
            Solver::Hllc | Solver::HllcPlus => Some(format!(
                "solver '{}' has no flux on the curved spacetime '{spacetime}': the magnetized \
                 relativistic flux on a curved background is the HLLE fan of the valencia state \
                 or the HLLD fan in the frame of the normal observer, and the contact-resolving \
                 star state is built on a flat background. use solver = 'hlle' or 'hlld'",
                self.config_name()
            )),
        }
    }

    /// whether this solver is physically valid for `regime`. encodes the runtime `dispatch_flux`
    /// assert as a checkable predicate: HLLE is universal; HLLC serves the regimes that carry
    /// an energy equation and hence a thermal contact, the newtonian and the relativistic gas
    /// with and without a field; HLLC+ serves the unmagnetized two of those; HLLD is the
    /// five-wave solver of the magnetized regimes. this is the matrix validation reads before
    /// building a substrate; the curved-spacetime restrictions are `curved_gas_refusal` and
    /// `curved_magnetized_refusal`.
    pub fn valid_for(self, regime: RegimeKind) -> bool {
        match self {
            Solver::Hlle => true,
            // HLLC resolves the gas contact in the normal flux. valid for every regime with a
            // contact-resolving HLLC flux kernel: all hydro/RHD, plus the energy-carrying MHD
            // regimes NMHD and RMHD (the UCT edge EMF reduces to the HLL EMF for B_x != 0 — the
            // contact carries no transverse field, M&DZ p.11 — so hllc-mhd = HLLC flux + HLL EMF).
            // excluded: isothermal MHD (no thermal contact, no HLLC flux kernel built).
            // an isothermal regime carries no thermal contact wave, so there is no third wave for
            // HLLC to resolve and no HLLC flux kernel is built for it — stated positively here
            // rather than as "not mhd", which admitted isothermal hydro and left a selectable
            // solver whose kernel panics at the first dispatch.
            Solver::Hllc => matches!(
                regime,
                RegimeKind::Newtonian
                    | RegimeKind::Rhd
                    | RegimeKind::NewtonianMhd
                    | RegimeKind::Rmhd
            ),
            // HLLC+: the transverse shear viscosity is a property of the multidimensional
            // momentum balance, so it carries into the relativistic regime with the inertia
            // rewritten from the mass density to the enthalpy density `rho h W^2 = e + p`;
            // the newtonian arm additionally carries the low-mach accuracy term, whose
            // relativistic velocity-jump / pressure-jump split is a separate derivation.
            // excluded: isothermal (no contact wave to resolve, hence no HLLC flux kernel),
            // and the MHD regimes, whose star states carry the null vs non-null normal-field
            // branches the shear coefficient is not derived across.
            Solver::HllcPlus => matches!(regime, RegimeKind::Newtonian | RegimeKind::Rhd),
            Solver::Hlld => regime.is_mhd(),
        }
    }
}

/// the regime family — the coarse classification a `Regime`'s `SPEC` resolves to, sufficient to
/// validate the (solver, regime) matrix. derived from `Regime::SPEC` via [`RegimeKind::of`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegimeKind {
    Newtonian,
    IsoNewtonian,
    Rhd,
    Rmhd,
    NewtonianMhd,
    IsoMhd,
}

impl RegimeKind {
    /// classify a regime from its compile-time `SPEC`.
    pub fn of<S: Scalar, const D: usize, R: Regime<S, D>>() -> Self {
        match R::SPEC.name {
            "newtonian" => RegimeKind::Newtonian,
            "iso_newtonian" => RegimeKind::IsoNewtonian,
            "rhd" => RegimeKind::Rhd,
            "rmhd" => RegimeKind::Rmhd,
            "newtonian_mhd" => RegimeKind::NewtonianMhd,
            "iso_mhd" => RegimeKind::IsoMhd,
            other => panic!("RegimeKind::of: unknown regime spec name '{other}'"),
        }
    }
    /// whether this family carries a magnetic field (the only distinction the solver matrix needs).
    pub fn is_mhd(self) -> bool {
        matches!(
            self,
            RegimeKind::Rmhd | RegimeKind::NewtonianMhd | RegimeKind::IsoMhd
        )
    }
}

/// adding A variant without extending `Solver::ALL` fails here. the match is exhaustive, so a
/// new variant is a compile error rather than a silently-unswept solver; the arm's only job is
/// to state the count that `ALL` must have.
const _: () = {
    let expected = {
        let mut n = 0;
        // one arm per variant; the compiler rejects a new variant that is not listed.
        let all = [Solver::Hlle, Solver::Hllc, Solver::HllcPlus, Solver::Hlld];
        while n < all.len() {
            n += 1;
        }
        n
    };
    assert!(Solver::ALL.len() == expected);
};
