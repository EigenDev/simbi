// =============================================================================
// body.rs
//
// core data structures for immersed boundary bodies. a body represents a
// discrete physical object (black hole, planet, rigid sphere) embedded in
// the fluid grid.
//
// uses a flat enum for capabilities. all state updates are immutable
// (copy-and-modify).
//
// usage:
//   let bh = Body::black_hole(0, pos, vel, 1.0, 0.1, 0.04, 10.0, 0.0, 0.2);
//   let moved = bh.at_position(new_pos);
// =============================================================================

use symbi_algebra::Tensor;
use symbi_carrier::Scalar;

/// the Rodrigues rotation matrix about unit axis `n` by `theta` (row-major):
/// `R = cos(theta) I + sin(theta) [n]_x + (1 - cos(theta)) n n^T`.
fn rodrigues_matrix<S: Scalar>(n: [S; 3], theta: S) -> [[S; 3]; 3] {
    let c = theta.cos();
    let s = theta.sin();
    let u = S::ONE - c;
    let (nx, ny, nz) = (n[0], n[1], n[2]);
    [
        [c + u * nx * nx, u * nx * ny - s * nz, u * nx * nz + s * ny],
        [u * ny * nx + s * nz, c + u * ny * ny, u * ny * nz - s * nx],
        [u * nz * nx - s * ny, u * nz * ny + s * nx, c + u * nz * nz],
    ]
}

/// the 3x3 matrix product `a * b` (row-major).
fn matmul3<S: Scalar>(a: [[S; 3]; 3], b: [[S; 3]; 3]) -> [[S; 3]; 3] {
    std::array::from_fn(|i| {
        std::array::from_fn(|j| a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j])
    })
}

/// the transpose of a 3x3 matrix (row-major).
fn transpose3<S: Scalar>(m: [[S; 3]; 3]) -> [[S; 3]; 3] {
    std::array::from_fn(|i| std::array::from_fn(|j| m[j][i]))
}

/// the 3x3 matrix-vector product `m * v`.
fn matvec3<S: Scalar>(m: [[S; 3]; 3], v: [S; 3]) -> [S; 3] {
    std::array::from_fn(|i| m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2])
}

/// the 3-vector cross product `a x b`.
pub(crate) fn cross3<S: Scalar>(a: [S; 3], b: [S; 3]) -> [S; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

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

/// a physical body embedded in the simulation grid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Body<S: Scalar, const D: usize> {
    pub idx: usize,
    pub position: Tensor<S, D>,
    pub velocity: Tensor<S, D>,
    pub force: Tensor<S, D>,
    pub torque: Tensor<S, 3>,
    pub mass: S,
    pub radius: S,
    pub two_way_coupling: bool,
    pub kind: BodyKind<S>,
    /// which family [`Body::softening`] parameterizes. defaults to `Plummer`, which keeps every
    /// body constructed before this existed bit-identical.
    pub softening_kind: SofteningKind,
    /// the surface-coupling stack: the hydrodynamic surface physics (`spec.surface`)
    /// and the magnetic coupling (`spec.magnetic`). kinematics stay on `kind`; this
    /// picks the baked kernel.
    pub spec: BodySpec,
    /// the body's orientation as a row-major rotation matrix `R` (init identity), advanced each step
    /// by the angular velocity. a shaped rigid wall's mask is `shape.rotated(R)` and its Dual-normal
    /// tracks it. a body at rest in rotation keeps the identity.
    pub orientation: [[S; 3]; 3],
    /// the angular velocity vector `omega` (world frame, radians/time). a shaped wall's surface drags
    /// the gas at `omega x r`; a two-way body's omega evolves from the reaction torque via Euler's
    /// equations, so an asymmetric body tumbles. a body at rest in rotation holds it at zero.
    pub omega: Tensor<S, 3>,
    /// the principal moments of inertia `(I1, I2, I3)` in the body frame (along the shape's local
    /// axes). anisotropic (unequal) moments make Euler's gyroscopic term nonzero -> torque-free
    /// precession/nutation (an asymmetric body wobbles). default isotropic (1, 1, 1).
    pub inertia_body: [S; 3],
    /// the magnetic-slip heat this body's shell has released, cumulative over the run: deposited in
    /// the gas on an adiabatic closure, exported to the cooling bath on an isothermal one.
    pub slip_heat_total: S,
    /// the slip heat release rate over the last step.
    pub slip_heat_rate: S,
}

// -- factory functions --

impl<S: Scalar, const D: usize> Body<S, D> {
    fn base(
        idx: usize,
        position: Tensor<S, D>,
        velocity: Tensor<S, D>,
        mass: S,
        radius: S,
        kind: BodyKind<S>,
    ) -> Self {
        Self {
            idx,
            position,
            velocity,
            force: Tensor::zeros(),
            torque: Tensor::zeros(),
            mass,
            radius,
            two_way_coupling: false,
            kind,
            softening_kind: SofteningKind::default(),
            spec: BodySpec::default(),
            orientation: [
                [S::ONE, S::ZERO, S::ZERO],
                [S::ZERO, S::ONE, S::ZERO],
                [S::ZERO, S::ZERO, S::ONE],
            ],
            omega: Tensor::zeros(),
            inertia_body: [S::ONE, S::ONE, S::ONE],
            slip_heat_total: S::ZERO,
            slip_heat_rate: S::ZERO,
        }
    }

    /// declare the hydrodynamic surface stack (fluent; the default is the drain).
    /// the penalize step keys on `mask_radius`, so a surface runs on a body kind
    /// that carries a mask. a passive / purely gravitational kind is rejected at
    /// declaration time, the last point where the missing wall is still visible;
    /// past it the run would evolve silently wall-free.
    pub fn with_surface(mut self, surface: SurfaceSpec) -> Self {
        assert!(
            self.mask_radius().is_some(),
            "this body kind carries no penalization mask, so the declared surface \
             stack would be silently ignored; use a black-hole or rigid-sphere body"
        );
        self.spec.surface = surface;
        self
    }

    /// declare the magnetic coupling (fluent; the default is `None`, transparent to B). the coupling's
    /// scales are validated here; the material-drain coupling a slip surface requires is checked when
    /// the body joins the collection, where its surface stack is final.
    pub fn with_magnetic(mut self, magnetic: MagneticSpec) -> Self {
        magnetic.validate();
        self.spec.magnetic = magnetic;
        self
    }

    /// set the angular-velocity vector `omega` (world frame; fluent). a nonzero spin makes a shaped
    /// rigid wall rotate its mask + drag the gas at its surface.
    pub fn with_angular_velocity(mut self, omega: Tensor<S, 3>) -> Self {
        self.omega = omega;
        self
    }

    /// convenience: a spin rate about `axis` (any nonzero vector, normalized here). fluent.
    pub fn with_spin_about(mut self, rate: S, axis: Tensor<S, 3>) -> Self {
        let n = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
        let s = rate / n;
        self.omega = Tensor::new([axis[0] * s, axis[1] * s, axis[2] * s]);
        self
    }

    /// convenience: a spin rate about z. fluent.
    pub fn with_spin(mut self, rate: S) -> Self {
        self.omega = Tensor::new([S::ZERO, S::ZERO, rate]);
        self
    }

    /// set the principal moments of inertia `(I1, I2, I3)` in the body frame (fluent). unequal
    /// moments make an asymmetric body precess/tumble under Euler's gyroscopic term.
    pub fn with_inertia_principal(mut self, moments: [S; 3]) -> Self {
        self.inertia_body = moments;
        self
    }

    /// advance the full rigid-body rotation over `dt` under the external torque `torque_world` (world
    /// frame): integrate Euler's equations with the diagonal body-frame inertia —
    /// `dL_body = (tau_body - omega_body x L_body) dt` — then roll the orientation by the updated
    /// angular velocity `R <- Rodrigues(omega_hat, |omega|*dt) R`. the gyroscopic term `omega x L`
    /// drives torque-free precession of an anisotropic body; isotropic inertia zeros it and this
    /// reduces to `omega += torque * dt / I`. `omega = 0`, `torque = 0` is a no-op.
    pub fn advance_rotation(&mut self, torque_world: Tensor<S, 3>, dt: S) {
        let r = self.orientation;
        let rt = transpose3(r);
        let i = self.inertia_body;
        // body-frame angular velocity + momentum, and the external torque increment in the body frame.
        let wb = matvec3(rt, [self.omega[0], self.omega[1], self.omega[2]]);
        let lb = [i[0] * wb[0], i[1] * wb[1], i[2] * wb[2]];
        let tb = matvec3(rt, [torque_world[0], torque_world[1], torque_world[2]]);
        // Euler over dt: L_body advances by the external torque minus the gyroscopic moment
        // omega_body x L_body, both integrated over the step: dL_body = (tau_body - omega x L) dt.
        let g = cross3(wb, lb);
        let lb_new = [
            lb[0] + (tb[0] - g[0]) * dt,
            lb[1] + (tb[1] - g[1]) * dt,
            lb[2] + (tb[2] - g[2]) * dt,
        ];
        let wb_new = [lb_new[0] / i[0], lb_new[1] / i[1], lb_new[2] / i[2]];
        self.omega = Tensor::new(matvec3(r, wb_new));
        // roll the orientation by the updated angular velocity.
        let w = [self.omega[0], self.omega[1], self.omega[2]];
        let wmag = (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt();
        let nonzero = wmag.cmp_gt(S::ZERO);
        let divisor = S::select(nonzero, wmag, S::ONE);
        let inv = S::select(nonzero, S::ONE / divisor, S::ZERO);
        let axis = [w[0] * inv, w[1] * inv, w[2] * inv];
        let dr = rodrigues_matrix(axis, wmag * dt);
        self.orientation = matmul3(dr, r);
    }

    /// the body's mechanical kinetic energy: translational `0.5 m |v|^2` plus rotational
    /// `0.5 omega . I . omega`, with the world-frame inertia `I = R diag(inertia_body) R^T` (so
    /// `omega . I . omega = sum_k inertia_body[k] (R^T omega)_k^2`). this is the energy the gas
    /// force/torque deposit in a two-way body; the gas total-energy loss (`BodyDelta::energy_delta`)
    /// equals this KE gain plus the (non-negative) dissipated heat that stays in the gas — the
    /// gas+body conservation ledger for a sealed rigid wall.
    pub fn mechanical_ke(&self) -> S {
        let half = S::HALF;
        let mut ke = S::ZERO;
        for a in 0..D {
            ke = ke + half * self.mass * self.velocity[a] * self.velocity[a];
        }
        // omega in the body frame, weighted by the principal moments.
        let wb = matvec3(
            transpose3(self.orientation),
            [self.omega[0], self.omega[1], self.omega[2]],
        );
        for k in 0..3 {
            ke = ke + half * self.inertia_body[k] * wb[k] * wb[k];
        }
        ke
    }

    /// the world-frame angular momentum `L = I omega = R (inertia_body .* (R^T omega))` — the rigid-
    /// body spin state a viz glyph draws, and the quantity a torque-free sink leaves invariant.
    pub fn angular_momentum(&self) -> Tensor<S, 3> {
        let wb = matvec3(
            transpose3(self.orientation),
            [self.omega[0], self.omega[1], self.omega[2]],
        );
        let lb = [
            self.inertia_body[0] * wb[0],
            self.inertia_body[1] * wb[1],
            self.inertia_body[2] * wb[2],
        ];
        Tensor::new(matvec3(self.orientation, lb))
    }

    /// the translational kinetic energy `0.5 m |v|^2` (the rigid drift).
    pub fn translational_ke(&self) -> S {
        let half = S::HALF;
        let mut ke = S::ZERO;
        for a in 0..D {
            ke = ke + half * self.mass * self.velocity[a] * self.velocity[a];
        }
        ke
    }

    /// the rotational kinetic energy `0.5 omega . I . omega = 0.5 sum_k inertia_body[k] (R^T omega)_k^2`.
    pub fn rotational_ke(&self) -> S {
        let half = S::HALF;
        let wb = matvec3(
            transpose3(self.orientation),
            [self.omega[0], self.omega[1], self.omega[2]],
        );
        let mut ke = S::ZERO;
        for k in 0..3 {
            ke = ke + half * self.inertia_body[k] * wb[k] * wb[k];
        }
        ke
    }

    pub fn passive(
        idx: usize,
        position: Tensor<S, D>,
        velocity: Tensor<S, D>,
        mass: S,
        radius: S,
    ) -> Self {
        Self::base(idx, position, velocity, mass, radius, BodyKind::Passive)
    }

    pub fn gravitational(
        idx: usize,
        position: Tensor<S, D>,
        velocity: Tensor<S, D>,
        mass: S,
        radius: S,
        softening: S,
    ) -> Self {
        Self::base(
            idx,
            position,
            velocity,
            mass,
            radius,
            BodyKind::Gravitational { softening },
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn black_hole(
        idx: usize,
        position: Tensor<S, D>,
        velocity: Tensor<S, D>,
        mass: S,
        radius: S,
        softening: S,
        sink_rate: S,
        sink_delta: S,
        accretion_radius: S,
    ) -> Self {
        Self::base(
            idx,
            position,
            velocity,
            mass,
            radius,
            BodyKind::BlackHole {
                softening,
                sink_rate,
                accretion_radius,
                total_accreted_mass: S::ZERO,
                accretion_rate: S::ZERO,
                sink_delta,
            },
        )
    }

    /// the GR excision horizon: a static, massless (metric-gravity), diagnostic-only immersed
    /// boundary at the chart origin. `radius` is set to `diagnostic_radius` (the measurement shell).
    pub fn horizon(idx: usize, excision_radius: S, diagnostic_radius: S) -> Self {
        Self::base(
            idx,
            Tensor::zeros(),
            Tensor::zeros(),
            S::ZERO,
            diagnostic_radius,
            BodyKind::Horizon {
                excision_radius,
                diagnostic_radius,
                total_accreted_mass: S::ZERO,
                total_accreted_energy: S::ZERO,
                mdot: S::ZERO,
                edot: S::ZERO,
            },
        )
    }

    pub fn planet(
        idx: usize,
        position: Tensor<S, D>,
        velocity: Tensor<S, D>,
        mass: S,
        radius: S,
        inertia: S,
        no_slip: bool,
    ) -> Self {
        Self::base(
            idx,
            position,
            velocity,
            mass,
            radius,
            BodyKind::Planet {
                softening: S::ZERO,
                inertia,
                no_slip,
            },
        )
    }

    pub fn rigid_sphere(
        idx: usize,
        position: Tensor<S, D>,
        velocity: Tensor<S, D>,
        mass: S,
        radius: S,
        inertia: S,
        no_slip: bool,
    ) -> Self {
        let mut b = Self::base(
            idx,
            position,
            velocity,
            mass,
            radius,
            BodyKind::RigidSphere { inertia, no_slip },
        );
        // isotropic by default: the scalar inertia on all three principal axes.
        b.inertia_body = [inertia, inertia, inertia];
        b
    }
}

// -- immutable updates --

impl<S: Scalar, const D: usize> Body<S, D> {
    pub fn at_position(mut self, pos: Tensor<S, D>) -> Self {
        self.position = pos;
        self
    }

    pub fn with_velocity(mut self, vel: Tensor<S, D>) -> Self {
        self.velocity = vel;
        self
    }

    pub fn with_force(mut self, f: Tensor<S, D>) -> Self {
        self.force = f;
        self
    }

    pub fn with_torque(mut self, t: Tensor<S, 3>) -> Self {
        self.torque = t;
        self
    }

    pub fn with_mass(mut self, m: S) -> Self {
        self.mass = m;
        self
    }

    pub fn with_radius(mut self, r: S) -> Self {
        self.radius = r;
        self
    }

    pub fn with_two_way_coupling(mut self, flag: bool) -> Self {
        self.two_way_coupling = flag;
        self
    }
}

// -- capability queries --

impl<S: Scalar, const D: usize> Body<S, D> {
    pub fn has_gravity(&self) -> bool {
        matches!(
            self.kind,
            BodyKind::Gravitational { .. } | BodyKind::BlackHole { .. } | BodyKind::Planet { .. }
        )
    }

    /// book one accepted diagnostic-shell receipt onto a horizon: `mdot` and `edot` are the fluxes of
    /// rest mass and covariant energy into the hole over the step `dt`. the totals grow by rate
    /// times step and the two rates hold this receipt until the next one replaces them, so a
    /// receipt of zero flux sets both rates to zero. every other body kind is left as it is.
    pub fn book_shell_receipt(&mut self, mdot: S, edot: S, dt: S) {
        if let BodyKind::Horizon {
            total_accreted_mass,
            total_accreted_energy,
            mdot: mass_rate,
            edot: energy_rate,
            ..
        } = &mut self.kind
        {
            *total_accreted_mass += mdot * dt;
            *total_accreted_energy += edot * dt;
            *mass_rate = mdot;
            *energy_rate = edot;
        }
    }

    pub fn has_accretion(&self) -> bool {
        matches!(
            self.kind,
            BodyKind::BlackHole { .. } | BodyKind::Horizon { .. }
        )
    }

    pub fn has_rigid(&self) -> bool {
        matches!(
            self.kind,
            BodyKind::RigidSphere { .. } | BodyKind::Planet { .. }
        )
    }

    /// softening length, or None if the body has no gravitational capability.
    pub fn softening(&self) -> Option<S> {
        match self.kind {
            BodyKind::Gravitational { softening, .. } => Some(softening),
            BodyKind::BlackHole { softening, .. } => Some(softening),
            BodyKind::Planet { softening, .. } => Some(softening),
            _ => None,
        }
    }

    /// the softening family as its wire scalar, or None for a body that exerts no gravity.
    pub fn softening_kind(&self) -> Option<f64> {
        self.softening().map(|_| self.softening_kind.as_scalar())
    }

    /// declare the softening family (fluent; the default is `Plummer`).
    pub fn with_softening_kind(mut self, kind: SofteningKind) -> Self {
        self.softening_kind = kind;
        self
    }

    /// accretion radius, or None if the body has no accretion capability.
    pub fn accretion_radius(&self) -> Option<S> {
        match self.kind {
            BodyKind::BlackHole {
                accretion_radius, ..
            } => Some(accretion_radius),
            _ => None,
        }
    }

    /// the penalization mask radius: the geometric scale the SDF mask and dispatch support
    /// use. an accretor masks to its accretion radius; a rigid sphere masks to its physical
    /// radius (the wall sits at the body surface). None if the body runs no surface
    /// penalization (passive / purely gravitational), which gates it out of the penalize step.
    pub fn mask_radius(&self) -> Option<S> {
        match self.kind {
            BodyKind::BlackHole {
                accretion_radius, ..
            } => Some(accretion_radius),
            BodyKind::RigidSphere { .. } => Some(self.radius),
            _ => None,
        }
    }

    /// sink rate, or None if the body has no accretion capability.
    pub fn sink_rate(&self) -> Option<S> {
        match self.kind {
            BodyKind::BlackHole { sink_rate, .. } => Some(sink_rate),
            _ => None,
        }
    }

    /// sink delta (torque control), or None if the body has no accretion capability.
    pub fn sink_delta(&self) -> Option<S> {
        match self.kind {
            BodyKind::BlackHole { sink_delta, .. } => Some(sink_delta),
            _ => None,
        }
    }

    /// moment of inertia, or None if the body has no rigid capability.
    pub fn inertia(&self) -> Option<S> {
        match self.kind {
            BodyKind::RigidSphere { inertia, .. } => Some(inertia),
            BodyKind::Planet { inertia, .. } => Some(inertia),
            _ => None,
        }
    }

    /// no-slip flag, or None if the body has no rigid capability.
    pub fn no_slip(&self) -> Option<bool> {
        match self.kind {
            BodyKind::RigidSphere { no_slip, .. } => Some(no_slip),
            BodyKind::Planet { no_slip, .. } => Some(no_slip),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type V2 = Tensor<f64, 2>;
    type V3 = Tensor<f64, 3>;

    #[test]
    fn passive_body() {
        let b = Body::passive(0, V2::new([1.0, 2.0]), V2::zeros(), 1.0, 0.1);
        assert!(!b.has_gravity());
        assert!(!b.has_accretion());
        assert!(!b.has_rigid());
    }

    #[test]
    fn gravitational_body() {
        let b = Body::gravitational(0, V2::new([0.0, 0.0]), V2::zeros(), 1.0, 0.1, 0.04);
        assert!(b.has_gravity());
        assert!(!b.has_accretion());
        assert_eq!(b.softening(), Some(0.04));
    }

    #[test]
    fn every_kind_has_the_name_a_checkpoint_records() {
        let (zero, one) = (V2::zeros(), 1.0);
        let names = [
            Body::<f64, 2>::passive(0, zero, zero, one, 0.1).kind.name(),
            Body::<f64, 2>::gravitational(0, zero, zero, one, 0.1, 0.04).kind.name(),
            Body::<f64, 2>::black_hole(0, zero, zero, one, 0.1, 0.04, 10.0, 0.0, 0.2).kind.name(),
            Body::<f64, 2>::horizon(0, 1.6, 3.0).kind.name(),
            Body::<f64, 2>::planet(0, zero, zero, one, 0.1, 1.0, true).kind.name(),
            Body::<f64, 2>::rigid_sphere(0, zero, zero, one, 0.1, 1.0, true).kind.name(),
        ];
        assert_eq!(names, ["passive", "gravitational", "black_hole", "horizon", "planet", "rigid_sphere"]);
    }

    #[test]
    fn black_hole() {
        let b = Body::black_hole(
            0,
            V3::new([1.0, 0.0, 0.0]),
            V3::zeros(),
            1.0,
            0.1,
            0.04,
            10.0,
            0.0,
            0.2,
        );
        assert!(b.has_gravity());
        assert!(b.has_accretion());
        assert_eq!(b.softening(), Some(0.04));
        assert_eq!(b.accretion_radius(), Some(0.2));
        assert_eq!(b.sink_rate(), Some(10.0));
        assert_eq!(b.sink_delta(), Some(0.0));
    }

    #[test]
    fn planet() {
        let b = Body::planet(0, V2::new([1.0, 0.0]), V2::zeros(), 0.001, 0.05, 0.1, true);
        assert!(b.has_gravity());
        assert!(b.has_rigid());
        assert!(!b.has_accretion());
        assert_eq!(b.inertia(), Some(0.1));
        assert_eq!(b.no_slip(), Some(true));
    }

    #[test]
    fn rigid_sphere() {
        let b = Body::rigid_sphere(0, V2::new([0.0, 0.0]), V2::zeros(), 1.0, 0.5, 0.3, false);
        assert!(!b.has_gravity());
        assert!(b.has_rigid());
        assert_eq!(b.inertia(), Some(0.3));
        assert_eq!(b.no_slip(), Some(false));
    }

    #[test]
    fn immutable_updates() {
        let b = Body::passive(0, V2::new([1.0, 2.0]), V2::zeros(), 1.0, 0.1);
        let moved = b.at_position(V2::new([3.0, 4.0]));
        assert_eq!(moved.position, V2::new([3.0, 4.0]));
        assert_eq!(b.position, V2::new([1.0, 2.0])); // original unchanged (copy)

        let fast = b.with_velocity(V2::new([1.0, 0.0]));
        assert_eq!(fast.velocity, V2::new([1.0, 0.0]));

        let heavy = b.with_mass(10.0);
        assert_eq!(heavy.mass, 10.0);
    }

    #[test]
    fn with_two_way_coupling() {
        let b = Body::passive(0, V2::zeros(), V2::zeros(), 1.0, 0.1).with_two_way_coupling(true);
        assert!(b.two_way_coupling);
    }

    #[test]
    fn body_spec_defaults_to_the_drain_and_no_magnetic_coupling() {
        // base() relies on the default being the drain (the accretor) with a magnetic
        // coupling of None -- transparent to B, so an MHD run with a non-magnetic body
        // is bit-identical to the hydro path.
        let b = Body::<f64, 2>::passive(0, V2::zeros(), V2::zeros(), 1.0, 0.1);
        assert_eq!(b.spec, BodySpec::default());
        assert_eq!(b.spec.surface, SurfaceSpec::Drain);
        assert_eq!(b.spec.magnetic, MagneticSpec::None);
        // the builders route through `spec`, and the surface stack is untouched by the
        // magnetic declaration. a rigid sphere carries the mask a declared surface needs.
        let wall = SurfaceSpec::Porous {
            porosity: 0.0,
            k_eta_n: 50.0,
            k_eta_t: 50.0,
        };
        let b = Body::<f64, 2>::rigid_sphere(0, V2::zeros(), V2::zeros(), 1.0, 0.1, 1.0, false)
            .with_surface(wall)
            .with_magnetic(MagneticSpec::None);
        assert_eq!(b.spec.surface, wall);
        assert_eq!(b.spec.magnetic, MagneticSpec::None);
    }

    #[test]
    #[should_panic(expected = "no penalization mask")]
    fn a_surface_on_a_maskless_body_is_refused() {
        // the penalize step keys on mask_radius, which a passive body lacks; a declared
        // surface stack there would be silently ignored, so the declaration itself refuses.
        let _ = Body::<f64, 2>::passive(0, V2::zeros(), V2::zeros(), 1.0, 0.1).with_surface(
            SurfaceSpec::Porous {
                porosity: 0.0,
                k_eta_n: 50.0,
                k_eta_t: 50.0,
            },
        );
    }

    fn valid_slip() -> MagneticSpec {
        MagneticSpec::Slip {
            diffusivity_ratio: 2.0,
            shell_width: 0.05,
            slip_length_ratio: 1.0,
            field_regularization: 0.1,
            placement: 0.0,
        }
    }

    #[test]
    fn a_valid_magnetic_slip_declares_cleanly() {
        let b = Body::<f64, 2>::rigid_sphere(0, V2::zeros(), V2::zeros(), 1.0, 0.1, 1.0, false)
            .with_magnetic(valid_slip());
        assert_eq!(b.spec.magnetic, valid_slip());
        assert!(b.spec.magnetic.requires_material_drain());
        assert!(!MagneticSpec::None.requires_material_drain());
        assert!(!MagneticSpec::Resistive { eta: 0.1 }.requires_material_drain());
    }

    // the transport length is ell_B = slip_length_ratio * w, distinct from the mollification width
    // w; the couplings that carry no transport length report None.
    #[test]
    fn transport_length_is_the_ratio_times_the_width() {
        let spec = MagneticSpec::Slip {
            diffusivity_ratio: 2.0,
            shell_width: 0.05,
            slip_length_ratio: 3.0,
            field_regularization: 0.1,
            placement: 0.0,
        };
        assert!((spec.transport_length().unwrap() - 0.15).abs() < 1e-15);
        assert_eq!(MagneticSpec::None.transport_length(), None);
        assert_eq!(MagneticSpec::Resistive { eta: 0.1 }.transport_length(), None);
    }

    #[test]
    #[should_panic(expected = "diffusivity_ratio D_B must be finite and positive")]
    fn a_nonpositive_diffusivity_ratio_is_refused() {
        MagneticSpec::Slip {
            diffusivity_ratio: 0.0,
            shell_width: 0.05,
            slip_length_ratio: 1.0,
            field_regularization: 0.1,
            placement: 0.0,
        }
        .validate();
    }

    #[test]
    #[should_panic(expected = "slip_length_ratio ell_B/w must be finite and positive")]
    fn a_nonpositive_slip_length_ratio_is_refused() {
        MagneticSpec::Slip {
            diffusivity_ratio: 2.0,
            shell_width: 0.05,
            slip_length_ratio: 0.0,
            field_regularization: 0.1,
            placement: 0.0,
        }
        .validate();
    }

    #[test]
    #[should_panic(expected = "field_regularization B_0 must be finite and positive")]
    fn a_zero_field_regularization_is_refused() {
        MagneticSpec::Slip {
            diffusivity_ratio: 2.0,
            shell_width: 0.05,
            slip_length_ratio: 1.0,
            field_regularization: 0.0,
            placement: 0.0,
        }
        .validate();
    }

    #[test]
    #[should_panic(expected = "placement must be finite")]
    fn a_nonfinite_placement_is_refused() {
        MagneticSpec::Slip {
            diffusivity_ratio: 2.0,
            shell_width: 0.05,
            slip_length_ratio: 1.0,
            field_regularization: 0.1,
            placement: f64::INFINITY,
        }
        .validate();
    }

    // the drain predicate: draining surfaces supply tau_rho; a sealed porous wall does not.
    #[test]
    fn only_draining_surfaces_provide_a_material_drain() {
        assert!(SurfaceSpec::Drain.provides_material_drain());
        assert!(SurfaceSpec::TorqueFree { xi: 1.0 }.provides_material_drain());
        assert!(
            SurfaceSpec::Porous { porosity: 0.5, k_eta_n: 1.0, k_eta_t: 1.0 }
                .provides_material_drain()
        );
        assert!(
            !SurfaceSpec::Porous { porosity: 0.0, k_eta_n: 1.0, k_eta_t: 1.0 }
                .provides_material_drain()
        );
    }

    #[test]
    fn softening_none_on_passive() {
        let b = Body::passive(0, V2::zeros(), V2::zeros(), 1.0, 0.1);
        assert_eq!(b.softening(), None);
    }

    #[test]
    fn accretion_radius_none_on_grav() {
        let b = Body::gravitational(0, V2::zeros(), V2::zeros(), 1.0, 0.1, 0.04);
        assert_eq!(b.accretion_radius(), None);
    }

    #[test]
    fn inertia_none_on_passive() {
        let b = Body::passive(0, V2::zeros(), V2::zeros(), 1.0, 0.1);
        assert_eq!(b.inertia(), None);
    }
}
