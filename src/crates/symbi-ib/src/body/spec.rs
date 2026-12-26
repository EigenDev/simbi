// =============================================================================
// spec.rs
//
// describe body kinds and convert their parameters to scalar values.
//
// usage:
//   cargo check -p symbi-ib
// =============================================================================

use super::Scalar;

/// capability-specific data for a body.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BodyKind<S: Scalar> {
    Passive,
    Gravitational {
        softening: S,
    },
    BlackHole {
        softening: S,
        sink_rate: S,
        accretion_radius: S,
        total_accreted_mass: S,
        accretion_rate: S,
        // inert retired coordinate: no penalize kernel consumes it. the live
        // torque-free dial is `torque_free_xi` (xi = 0 standard drain, xi = 1
        // fully torque-free), carried on `SurfaceSpec::TorqueFree`.
        sink_delta: S,
    },
    /// the GR excision horizon as a first-class immersed boundary: a diagnostic-carrying
    /// absorbing surface whose gravity is the fixed metric and whose sink is the vacuum
    /// excision. its accretion ledger — `total_accreted_{mass,energy}` + the instantaneous
    /// `mdot`/`edot` — is fed by the shell-flux reduction through a coordinate sphere at
    /// `diagnostic_radius`, placed outside the horizon where the flux is well-posed. the
    /// covariant energy
    /// makes `edot` a conserved, `diagnostic_radius`-invariant rate at steady state.
    Horizon {
        excision_radius: S,
        diagnostic_radius: S,
        total_accreted_mass: S,
        total_accreted_energy: S,
        mdot: S,
        edot: S,
    },
    Planet {
        softening: S,
        inertia: S,
        no_slip: bool,
    },
    RigidSphere {
        inertia: S,
        no_slip: bool,
    },
}

impl<S: Scalar> BodyKind<S> {
    /// the name a checkpoint records for the kind
    pub fn name(&self) -> &'static str {
        match self {
            BodyKind::Passive => "passive",
            BodyKind::Gravitational { .. } => "gravitational",
            BodyKind::BlackHole { .. } => "black_hole",
            BodyKind::Horizon { .. } => "horizon",
            BodyKind::Planet { .. } => "planet",
            BodyKind::RigidSphere { .. } => "rigid_sphere",
        }
    }
}

/// the hydrodynamic penalization stack a body's surface runs (the property
/// algebra). config-static — a parameter set, restored from the config on restart.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum SurfaceSpec {
    /// the uniform-scaling drain: the validated accretor (p = 1).
    #[default]
    Drain,
    /// the porosity dial: `porosity` scales the drain channel, (1 - porosity)
    /// the wall channels; the wall rates are `k_eta_* c_s / dx`
    /// (multiplicative dials — zero is an exact off switch, so `k_eta_t = 0`
    /// is a free-slip surface).
    Porous {
        porosity: f64,
        k_eta_n: f64,
        k_eta_t: f64,
    },
    /// the torque-free accretor: the drain plus a tangential
    /// anti-relaxation `lambda_t = -xi lambda_rho`, so the accreted mass carries
    /// no net angular momentum to the body (the Dittmann sink). `xi in [0, 1]`:
    /// `xi = 0` is the standard drain, `xi = 1` fully torque-free. isothermal.
    TorqueFree { xi: f64 },
}

impl SurfaceSpec {
    /// whether the surface removes mass at a positive rate, supplying the drain timescale
    /// `tau_rho` a slip coupling closes on. the drain and torque-free accretors always do; a porous
    /// wall does only while its porosity keeps the drain channel open (`porosity = 0` is a sealed
    /// wall).
    pub fn provides_material_drain(&self) -> bool {
        match *self {
            SurfaceSpec::Drain | SurfaceSpec::TorqueFree { .. } => true,
            SurfaceSpec::Porous { porosity, .. } => porosity > 0.0,
        }
    }
}

/// the magnetic coupling a body's surface runs — the MHD analog of `SurfaceSpec`.
/// config-static — a parameter set, restored from the config on restart. `None` is
/// transparent to the magnetic field: a hydro run and an MHD run with a non-magnetic body
/// evolve identically, and a subgrid sink drains the plasma alone, leaving the flux to
/// constrained transport. the flux-anchor / resistive / beta-floor couplings land in
/// later work.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum MagneticSpec {
    /// the field passes through the body untouched.
    #[default]
    None,
    /// localized Ohmic resistivity: a diffusivity `eta` masked by the body indicator `chi` adds the
    /// resistive edge EMF `eta*chi*J` before constrained transport, dissipating the magnetic field
    /// threading the body while leaving the exterior flux untouched. div-B-clean (the shared curl
    /// consumes it) and unconditionally dissipative (`-C diag(eta*chi) C^T` is negative-definite for
    /// `eta >= 0`), so the body sheds field monotonically.
    Resistive { eta: f64 },
    /// force-selective ambipolar magnetic slip: the field is transported relative to the accreting
    /// matter by the Lorentz-driven slip velocity, through the tensor edge EMF
    /// `a_B chi_B (|B|^2 I - B B)(curl B)`, so a compressed field releases flux while a force-free
    /// field is left exactly untouched. div-B-clean (the shared curl consumes it) and passive
    /// (magnetic energy converts to gas heat at `a_B chi_B |J x B|^2 >= 0`). the coefficient closes
    /// on the body's own drain time through the magnetic Damkohler number `diffusivity_ratio` = D_B,
    /// so the model carries no free resistivity dial:
    ///   a_B = ell_B^2 / ((|B|^2 + field_regularization^2) D_B tau_rho),   ell_B = slip_length_ratio w.
    /// two widths play distinct roles: `shell_width` = w is the mollification width of the shell
    /// profile (the tanh ramp and the placement scale), while the transport length ell_B, set by the
    /// dimensionless `slip_length_ratio` = ell_B / w, is what enters the coefficient. the sharp-
    /// interface limit assumes ell_B ~ w; keeping the ratio free lets a convergence study test that
    /// scaling rather than bake it (default 1). `field_regularization` = B_0 bounds the slip speed at
    /// magnetic nulls; `placement` centers the shell mask, in units of w, inside (< 0), across (0),
    /// or outside (> 0) the mass surface.
    Slip {
        diffusivity_ratio: f64,
        shell_width: f64,
        slip_length_ratio: f64,
        field_regularization: f64,
        placement: f64,
    },
}

impl MagneticSpec {
    /// reject a magnetic coupling whose declared scales cannot define the operator: the slip closure
    /// needs a positive finite decoupling ratio, layer width, and null regularization, and a finite
    /// placement (unclamped, so the validation sweep keeps the signed value). fails loudly at the
    /// construction door.
    pub fn validate(&self) {
        match *self {
            MagneticSpec::None => {}
            MagneticSpec::Resistive { eta } => {
                assert!(
                    eta.is_finite() && eta >= 0.0,
                    "magnetic resistivity eta must be finite and nonnegative, got {eta}"
                );
            }
            MagneticSpec::Slip {
                diffusivity_ratio,
                shell_width,
                slip_length_ratio,
                field_regularization,
                placement,
            } => {
                assert!(
                    diffusivity_ratio.is_finite() && diffusivity_ratio > 0.0,
                    "magnetic-slip diffusivity_ratio D_B must be finite and positive, got \
                     {diffusivity_ratio}"
                );
                assert!(
                    shell_width.is_finite() && shell_width > 0.0,
                    "magnetic-slip shell_width w must be finite and positive, got {shell_width}"
                );
                assert!(
                    slip_length_ratio.is_finite() && slip_length_ratio > 0.0,
                    "magnetic-slip slip_length_ratio ell_B/w must be finite and positive, got \
                     {slip_length_ratio}"
                );
                assert!(
                    field_regularization.is_finite() && field_regularization > 0.0,
                    "magnetic-slip field_regularization B_0 must be finite and positive (it bounds \
                     the slip speed at magnetic nulls), got {field_regularization}"
                );
                assert!(
                    placement.is_finite(),
                    "magnetic-slip placement must be finite (shell widths, signed), got {placement}"
                );
            }
        }
    }

    /// whether the coupling closes its coefficient on a material-drain timescale, so the body it
    /// runs on must supply one. slip alone reads `tau_rho`; the others stand on their own.
    pub fn requires_material_drain(&self) -> bool {
        matches!(self, MagneticSpec::Slip { .. })
    }

    /// the magnetic transport length ell_B = slip_length_ratio * w that enters the slip coefficient,
    /// for a slip coupling. the mollification width w (`shell_width`) drives the shell profile and is
    /// a separate role. `None` for the couplings that carry no transport length.
    pub fn transport_length(&self) -> Option<f64> {
        match *self {
            MagneticSpec::Slip {
                shell_width,
                slip_length_ratio,
                ..
            } => Some(slip_length_ratio * shell_width),
            _ => None,
        }
    }
}

/// the full surface-coupling stack a body runs: the hydrodynamic surface physics and,
/// for MHD, the magnetic coupling — one per subsystem, each relaxing toward its own
/// declared target. config-static.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct BodySpec {
    /// the hydrodynamic surface: drain / porous wall / torque-free channels.
    pub surface: SurfaceSpec,
    /// the magnetic surface coupling (MHD); default `None` is transparent to B.
    pub magnetic: MagneticSpec,
}

/// which softened-gravity family a body's `softening` length parameterizes.
///
/// the two families differ in the support of the softening, and both are smooth. `Plummer` is a
/// real extended profile whose field `[1 + (h/r)^2]^{-3/2}` sits below Newtonian at every radius
/// — 0.354 at `r = h`, reaching 0.99 only past `r > 5h` — so a length chosen for regularity near
/// the body biases the field through the whole domain. `Compact` truncates the source at `h`:
/// outside it the field is the bare point mass to the last bit, so `h` may be set to the radius
/// below which the flow is left unresolved while the measurement outside it stays exact.
///
/// use `Plummer` for a genuinely extended mass. use `Compact` for a point accretor, where the
/// softening exists only to keep the field finite where the sink has thinned the gas.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum SofteningKind {
    #[default]
    Plummer,
    Compact,
}

impl SofteningKind {
    /// the wire encoding carried to the traced kernel as `body_{idx}_softkind`.
    pub fn as_scalar(self) -> f64 {
        match self {
            SofteningKind::Plummer => 0.0,
            SofteningKind::Compact => 1.0,
        }
    }
}
