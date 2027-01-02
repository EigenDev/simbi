// =============================================================================
// state.rs
//
// per-cell primitive and conservative state types for compressible hydro.
// generic over scalar type S, spatial dimension D, and energy model E.
//
// ConsG<S, D, E> / PrimG<S, D, E> are the full generic types. the type aliases
// Cons<S, D> and Prim<S, D> default to Adiabatic for backward compatibility.
//
// for isothermal flows, use ConsG<S, D, IsoModel> — the energy/pressure slot
// is zero-sized (Zero<S>). accessing .nrg on isothermal cons returns Zero<S>, a
// zst; arithmetic with f64 on that slot does not compile.
//
// usage:
//   let prim = Prim::adiabatic(Density(1.0), Tensor::new([0.0]), Pressure(1.0));
//   let cons = prim.to_conserved(&eos);  // newtonian convenience
// =============================================================================

use crate::energy::{Adiabatic, DyeModel, EnergyModel, EnergySlot, IsoModel, Undyed};
use crate::eos::EosFor;
use crate::quantity::{Density, EnergyDensity, Pressure, StoredQuantity, VelocitySquared};
use std::ops::{Add, Mul, Neg, Sub};
use symbi_algebra::{FieldElement, Tensor};
use symbi_carrier::Scalar;

// ---- generic state types ----

/// conservative variables parameterized by energy model.
/// adiabatic: nrg is S (real energy). isothermal: nrg is `Zero<S>` (zst).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConsG<S: Scalar, const D: usize, E: EnergyModel = Adiabatic, X: DyeModel = Undyed> {
    pub(crate) den: S,
    /// momentum density. invariant: physical (orthonormal-frame) components, `rho*V_a` with
    /// `V_a = h_a v^a` — the frame the conservation form is written in. it is left
    /// a bare `Tensor` on purpose (no `symbi_algebra::Physical` wrapper): the interior physics is
    /// frame-consistent by construction (the Riemann solver / flux / wave-speeds are locally flat
    /// and never mix frames), so typing it would be a ~500-site tax that catches zero bugs. frames
    /// are crossed only at boundaries, through the typed `Metric` morphisms (`to_physical` /
    /// `vector_to_cartesian`); a `.raw()` there is the audited escape hatch.
    pub(crate) mom: Tensor<S, D>,
    pub(crate) nrg: E::Slot<S>,
    /// the conserved passive scalar `D_chi = rho chi`. zero-sized unless the run carries a dye, so
    /// an undyed state is byte-identical to one without the slot. it lives here, in the conserved
    /// vector, so that any operation rebuilding a conserved state has to say what happens to the
    /// dye — a mass drain that forgets it would otherwise raise the concentration of the gas it
    /// leaves behind, silently and only on whichever code path did the forgetting.
    pub(crate) chi: X::Slot<S>,
}

/// primitive variables parameterized by energy model.
/// adiabatic: pre is S (real pressure). isothermal: pre is `Zero<S>` (zst).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PrimG<S: Scalar, const D: usize, E: EnergyModel = Adiabatic> {
    pub(crate) rho: S,
    /// velocity. invariant: physical (orthonormal-frame) components `V_a` (= `Physical` in
    /// `symbi_algebra`); these orthonormal-frame values are distinct from the coordinate `v^i` — see `ConsG::mom` for why it stays a bare `Tensor`.
    pub(crate) vel: Tensor<S, D>,
    pub(crate) pre: E::Slot<S>,
}

/// the valencia-frame witness: the wrapped state carries coordinate-frame
/// components — a primitive's velocity is the contravariant `v^i`, a
/// conserved state's momentum the covariant densitized `S_i` — the frame the
/// GR regimes store, distinct from the orthonormal components the flat
/// regimes store in the same field layout. wrapping is the claim, made where
/// a state enters a GR conversion, recovery, or flux boundary, and both
/// directions of the category error are closed: a flat primitive cannot
/// enter a valencia conversion —
///
/// ```compile_fail
/// use symbi_hydro::eos::IdealGas;
/// use symbi_hydro::regime::Regime;
/// use symbi_hydro::rhd::RhdGr;
/// use symbi_hydro::state::Prim;
/// fn probe(gr: &RhdGr<f64, 3>, prim: &Prim<f64, 3>, eos: &IdealGas<f64>) {
///     let _ = gr.to_conserved(eos, prim); // expects &Valencia<Prim>
/// }
/// ```
///
/// a flat conserved state cannot enter valencia recovery —
///
/// ```compile_fail
/// use symbi_hydro::eos::IdealGas;
/// use symbi_hydro::regime::Regime;
/// use symbi_hydro::rhd::RhdGr;
/// use symbi_hydro::state::Cons;
/// fn probe(gr: &RhdGr<f64, 3>, cons: &Cons<f64, 3>, eos: &IdealGas<f64>) {
///     let _ = gr.to_primitive(eos, cons); // expects &Valencia<Cons>
/// }
/// ```
///
/// and a valencia conserved state cannot enter a flat recovery door —
///
/// ```compile_fail
/// use symbi_hydro::eos::IdealGas;
/// use symbi_hydro::regime::Regime;
/// use symbi_hydro::rhd::Rhd;
/// use symbi_hydro::state::{Cons, Valencia};
/// fn probe(cons: &Valencia<Cons<f64, 3>>, eos: &IdealGas<f64>) {
///     let _ = Rhd.to_primitive(eos, cons); // expects &Cons
/// }
/// ```
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Valencia<T>(pub T);

// the witnessed conserved state supports the same lawful structural
// operations the solver algebra needs — flux differencing, scaling, and
// component-wise selection — each forwarding to the wrapped state.
impl<T: std::ops::Add<Output = T>> std::ops::Add for Valencia<T> {
    type Output = Valencia<T>;
    fn add(self, rhs: Valencia<T>) -> Valencia<T> {
        Valencia(self.0 + rhs.0)
    }
}
impl<T: std::ops::Sub<Output = T>> std::ops::Sub for Valencia<T> {
    type Output = Valencia<T>;
    fn sub(self, rhs: Valencia<T>) -> Valencia<T> {
        Valencia(self.0 - rhs.0)
    }
}
impl<T: std::ops::Neg<Output = T>> std::ops::Neg for Valencia<T> {
    type Output = Valencia<T>;
    fn neg(self) -> Valencia<T> {
        Valencia(-self.0)
    }
}
impl<S, T: std::ops::Mul<S, Output = T>> std::ops::Mul<S> for Valencia<T> {
    type Output = Valencia<T>;
    fn mul(self, rhs: S) -> Valencia<T> {
        Valencia(self.0 * rhs)
    }
}
impl<S: Scalar, T: symbi_carrier::Selectable<S>> symbi_carrier::Selectable<S> for Valencia<T> {
    fn select(m: S::Mask, t: Self, f: Self) -> Self {
        Valencia(T::select(m, t.0, f.0))
    }
}

// ---- semantic construction and access ----
//
// construction states what each slot is: densities, pressures, and energy
// densities enter as their quantity types; the velocity/momentum tensor stays
// bare (its frame is witnessed at the regime boundary — orthonormal for the
// flat regimes, valencia coordinate components under the `Valencia` wrapper).
// the constructor names the closure family, so the adiabatic and isothermal
// arities are distinct methods rather than an overload. formula interiors
// inside this crate keep direct field access; external consumers read through
// the field-named accessors. the enforcement pins live as compile-fail
// doctests on the constructors.

impl<S: Scalar, const D: usize> PrimG<S, D, Adiabatic> {
    /// an adiabatic primitive state from its semantic parts.
    ///
    /// every scalar carries its quantity type; a bare pressure is rejected —
    ///
    /// ```compile_fail
    /// use symbi_algebra::Tensor;
    /// use symbi_hydro::quantity::Density;
    /// use symbi_hydro::state::Prim;
    /// let _ = Prim::adiabatic(Density(1.0), Tensor::new([0.5]), 1.0);
    /// ```
    ///
    /// fields are crate-private, so an external literal cannot mint a state —
    ///
    /// ```compile_fail
    /// use symbi_algebra::Tensor;
    /// use symbi_hydro::state::Prim;
    /// let _ = Prim {
    ///     rho: 1.0,
    ///     vel: Tensor::new([0.5]),
    ///     pre: 1.0,
    /// };
    /// ```
    ///
    /// and no model-generic public assembly door exists: generic code
    /// rebuilds a state from an existing one (`with_*`, `into_parts`) or
    /// crosses the untyped-wire door (`from_slots`) by name —
    ///
    /// ```compile_fail
    /// use symbi_algebra::Tensor;
    /// use symbi_hydro::quantity::Density;
    /// use symbi_hydro::state::Prim;
    /// let _ = Prim::<f64, 1>::from_parts(Density(1.0), Tensor::new([0.5]), 1.0);
    /// ```
    pub fn adiabatic(rho: Density<S>, vel: Tensor<S, D>, pre: Pressure<S>) -> Self {
        Self {
            rho: rho.0,
            vel,
            pre: pre.0,
        }
    }
}

impl<S: Scalar, const D: usize> PrimG<S, D, IsoModel> {
    /// an isothermal primitive state: density and velocity; the pressure
    /// slot is absent (p = cs^2 rho is the closure's business), so a
    /// fabricated pressure has nowhere to enter —
    ///
    /// ```compile_fail
    /// use symbi_algebra::Tensor;
    /// use symbi_hydro::energy::IsoModel;
    /// use symbi_hydro::quantity::{Density, Pressure};
    /// use symbi_hydro::state::PrimG;
    /// let _ = PrimG::<f64, 1, IsoModel>::isothermal(
    ///     Density(1.0),
    ///     Tensor::new([0.5]),
    ///     Pressure(1.0),
    /// );
    /// ```
    pub fn isothermal(rho: Density<S>, vel: Tensor<S, D>) -> Self {
        Self {
            rho: rho.0,
            vel,
            pre: Default::default(),
        }
    }
}

impl<S: Scalar, const D: usize, E: EnergyModel> PrimG<S, D, E> {
    pub fn into_parts(self) -> (Density<S>, Tensor<S, D>, E::Slot<S>) {
        (Density(self.rho), self.vel, self.pre)
    }
    /// functional update: the same state with the density replaced.
    pub fn with_rho(self, rho: Density<S>) -> Self {
        Self { rho: rho.0, ..self }
    }
    /// functional update: the same state with the velocity replaced.
    pub fn with_vel(self, vel: Tensor<S, D>) -> Self {
        Self { vel, ..self }
    }
    /// functional update: the same state with the pressure slot replaced by
    /// another state's slot value.
    pub fn with_pre(self, pre: E::Slot<S>) -> Self {
        Self { pre, ..self }
    }
    pub fn rho(&self) -> S {
        self.rho
    }
    pub fn vel(&self) -> &Tensor<S, D> {
        &self.vel
    }
    pub fn pre(&self) -> E::Slot<S> {
        self.pre
    }
    pub fn vel_mut(&mut self) -> &mut Tensor<S, D> {
        &mut self.vel
    }
}

impl<S: Scalar, const D: usize> ConsG<S, D, Adiabatic, Undyed> {
    /// an adiabatic conserved state from its semantic parts: the nrg slot
    /// stores the total energy density, and a bare energy is rejected —
    ///
    /// ```compile_fail
    /// use symbi_algebra::Tensor;
    /// use symbi_hydro::quantity::Density;
    /// use symbi_hydro::state::Cons;
    /// let _ = Cons::adiabatic(Density(1.0), Tensor::new([0.5]), 2.0);
    /// ```
    pub fn adiabatic(den: Density<S>, mom: Tensor<S, D>, nrg: EnergyDensity<S>) -> Self {
        Self {
            den: den.0,
            mom,
            nrg: nrg.0,
            chi: Default::default(),
        }
    }
}

impl<S: Scalar, const D: usize> ConsG<S, D, IsoModel, Undyed> {
    /// an isothermal conserved state: density and momentum; the energy slot
    /// is absent.
    pub fn isothermal(den: Density<S>, mom: Tensor<S, D>) -> Self {
        Self {
            den: den.0,
            mom,
            nrg: Default::default(),
            chi: Default::default(),
        }
    }
}

impl<S: Scalar, const D: usize, E: EnergyModel, X: DyeModel> ConsG<S, D, E, X> {
    pub fn into_parts(self) -> (Density<S>, Tensor<S, D>, E::Slot<S>, X::Slot<S>) {
        (Density(self.den), self.mom, self.nrg, self.chi)
    }
    /// functional update: the same state with the density replaced.
    pub fn with_den(self, den: Density<S>) -> Self {
        Self { den: den.0, ..self }
    }
    /// functional update: the same state with the momentum replaced.
    pub fn with_mom(self, mom: Tensor<S, D>) -> Self {
        Self { mom, ..self }
    }
    /// functional update: the same state with the energy slot replaced by
    /// another state's slot value.
    pub fn with_nrg(self, nrg: E::Slot<S>) -> Self {
        Self { nrg, ..self }
    }
    /// functional update: the same state with the dye slot replaced.
    pub fn with_chi(self, chi: X::Slot<S>) -> Self {
        Self { chi, ..self }
    }
    pub fn den(&self) -> S {
        self.den
    }
    pub fn mom(&self) -> &Tensor<S, D> {
        &self.mom
    }
    pub fn nrg(&self) -> E::Slot<S> {
        self.nrg
    }
    pub fn chi(&self) -> X::Slot<S> {
        self.chi
    }
    pub fn mom_mut(&mut self) -> &mut Tensor<S, D> {
        &mut self.mom
    }
}

// ---- uniform conserved-state decomposition for IC seeding ----

/// decompose a regime's conserved state into the hydro `ConsG` (mass / momentum /
/// energy, scattered to the cons FieldGroup) plus the optional magnetic 3-vector
/// (scattered to the MHD bcell). this is the one join that lets a single IC entry
/// point (`SimState::seed_cell`) seed every regime — energy-bearing or not (the
/// `EnergyModel` slot abstracts pressure/energy presence), MHD or pure hydro — via
/// `to_conserved` + `scatter_from`, with no per-regime hand-built `Cons { .. }`.
pub trait SeedableCons<S: Scalar, const D: usize> {
    type Energy: EnergyModel;
    fn hydro_part(&self) -> ConsG<S, D, Self::Energy>;
    fn mag_part(&self) -> Option<Tensor<S, D>>;
    /// reassemble from the hydro conserved state + the optional magnetic 3-vector — the inverse
    /// of `hydro_part`/`mag_part`, for cell read-back (`SimState::cons_at`). pure hydro ignores
    /// `mag`; MHD requires it (`Some`).
    fn from_parts(hydro: ConsG<S, D, Self::Energy>, mag: Option<Tensor<S, D>>) -> Self;
}

/// marker: a conserved state that carries no magnetic field (pure hydro). gates the typestate
/// `set_initial` that reaches `Ready` in one call (no staggered faces owed). disjoint from
/// [`Magnetic`] by concrete type (`ConsG` vs `MhdConsG`) — no coherence overlap.
pub trait NonMagnetic {}

/// marker: a conserved state that carries a magnetic field (MHD). gates the typestate that owes
/// staggered face seeding (`seed_faces`) before reaching `Ready`.
pub trait Magnetic {}

// every pure-hydro ConsG is NonMagnetic.
impl<S: Scalar, const D: usize, E: EnergyModel> NonMagnetic for ConsG<S, D, E> {}

// pure hydro: the conserved state is the hydro ConsG; no magnetic field.
impl<S: Scalar, const D: usize, E: EnergyModel> SeedableCons<S, D> for ConsG<S, D, E> {
    type Energy = E;
    #[inline]
    fn hydro_part(&self) -> ConsG<S, D, E> {
        *self
    }
    #[inline]
    fn mag_part(&self) -> Option<Tensor<S, D>> {
        None
    }
    #[inline]
    fn from_parts(hydro: ConsG<S, D, E>, _mag: Option<Tensor<S, D>>) -> Self {
        hydro
    }
}

/// build a primitive from its components laid out flat as `[rho, v_0 .. v_{D-1}, p]`, with the
/// pressure entry present exactly when the energy model carries one.
///
/// this is the shape a primitive state takes when it crosses a wire that has no types — a
/// configured stationary target arriving as a list of evaluated expressions, for instance — and
/// the trait is what lets one reader serve every energy-bearing and energy-free regime.
pub trait PrimFromSlots<S: Scalar, const D: usize> {
    fn from_slots(slots: &[S]) -> Self;
}

impl<S: Scalar, const D: usize, E: EnergyModel> PrimFromSlots<S, D> for PrimG<S, D, E> {
    #[inline]
    fn from_slots(slots: &[S]) -> Self {
        assert!(
            slots.len() >= 1 + D,
            "a {D}-dimensional primitive needs at least a density and {D} velocity component(s), \
             got {}",
            slots.len()
        );
        PrimG {
            rho: slots[0],
            vel: Tensor::new(std::array::from_fn(|k| slots[1 + k])),
            // an energy-free regime supplies no pressure and its slot discards whatever it is
            // handed, so the missing entry and a present one are the same state.
            pre: E::Slot::<S>::from_scalar(slots.get(1 + D).copied().unwrap_or(S::ZERO)),
        }
    }
}

impl<S: Scalar, const D: usize, E: EnergyModel, X: DyeModel> ConsG<S, D, E, X> {
    /// build a conserved state from its components laid out flat as
    /// `[den, mom_0 .. mom_{D-1}, nrg]`, with the energy entry present exactly
    /// when the energy model carries one.
    ///
    /// this is the untyped-wire door — SoA field storage gathered into a
    /// state, trace leaves assembled for a kernel — for code generic over the
    /// energy model. the named constructors are the front door for stating a
    /// physical state, and the dye slot starts at its default (`with_chi`
    /// carries a gathered concentration in).
    #[inline]
    pub fn from_slots(slots: &[S]) -> Self {
        assert!(
            slots.len() >= 1 + D,
            "a {D}-dimensional conserved state needs at least a density and {D} momentum \
             component(s), got {}",
            slots.len()
        );
        ConsG {
            den: slots[0],
            mom: Tensor::new(std::array::from_fn(|k| slots[1 + k])),
            // an energy-free regime supplies no energy and its slot discards whatever it is
            // handed, so the missing entry and a present one are the same state.
            nrg: E::Slot::<S>::from_scalar(slots.get(1 + D).copied().unwrap_or(S::ZERO)),
            chi: Default::default(),
        }
    }
}

// ---- backward-compatible type aliases ----

/// conservative variables (adiabatic). alias for ConsG<S, D, Adiabatic>.
pub type Cons<S, const D: usize> = ConsG<S, D, Adiabatic>;

/// primitive variables (adiabatic). alias for PrimG<S, D, Adiabatic>.
pub type Prim<S, const D: usize> = PrimG<S, D, Adiabatic>;

// ---- constructors ----

impl<S: Scalar, const D: usize, E: EnergyModel> PrimG<S, D, E> {
    pub fn zero() -> Self {
        PrimG {
            rho: S::ZERO,
            vel: Tensor::zeros(),
            pre: E::Slot::<S>::zero(),
        }
    }
}

impl<S: Scalar, const D: usize, E: EnergyModel> ConsG<S, D, E> {
    pub fn zero() -> Self {
        ConsG {
            chi: Default::default(),
            den: S::ZERO,
            mom: Tensor::zeros(),
            nrg: E::Slot::<S>::zero(),
        }
    }
}

// ---- conversions (adiabatic only — newtonian convenience methods) ----

impl<S: Scalar, const D: usize> Prim<S, D> {
    /// convert primitive to conservative variables.
    /// delegates the nrg slot to `eos.recovery_quantity()`, stripping the
    /// closure's quantity claim at the storage boundary. this door is bound
    /// to the energy-evolving pairing, so the slot always carries the total
    /// energy density here.
    pub fn to_conserved(&self, eos: &impl EosFor<S, Adiabatic>) -> Cons<S, D> {
        let rho = self.rho;
        let mom = self.vel.scale(rho);
        let v2 = self.vel.dot(&self.vel);
        // the storage boundary: the closure's stored quantity strips its
        // claim into the bare nrg slot.
        let nrg = eos
            .recovery_quantity(Density(rho), VelocitySquared(v2), Pressure(self.pre))
            .into_stored();
        Cons {
            chi: Default::default(),
            den: rho,
            mom,
            nrg,
        }
    }
}

impl<S: Scalar, const D: usize> Cons<S, D> {
    /// convert conservative to primitive variables.
    /// delegates pressure recovery to eos.recover_pressure().
    /// for ideal gas: inverts total energy to get e_int, then p.
    /// this adiabatic door accepts only energy-evolving closures; isothermal
    /// recovery instead consumes its separately prescribed cs^2 field.
    pub fn to_primitive<E: EosFor<S, Adiabatic>>(&self, eos: &E) -> Prim<S, D> {
        let rho = self.den;
        let vel = self.mom.map(|m| m / rho);
        let v2 = vel.dot(&vel);
        // the storage boundary: the bare nrg slot is interpreted under the
        // closure's own claim about what it stores.
        let stored = <E::RecoveryQuantity as StoredQuantity<S>>::from_stored(self.nrg);
        let pre = eos.recover_pressure(Density(rho), VelocitySquared(v2), stored);
        Prim { rho, vel, pre }
    }
}

// ---- Default ----

impl<S: Scalar, const D: usize, E: EnergyModel> Default for PrimG<S, D, E> {
    fn default() -> Self {
        Self::zero()
    }
}

impl<S: Scalar, const D: usize, E: EnergyModel> Default for ConsG<S, D, E> {
    fn default() -> Self {
        Self::zero()
    }
}

// ---- arithmetic on PrimG (for reconstruction, averaging, time integration) ----

impl<S: Scalar, const D: usize, E: EnergyModel> Add for PrimG<S, D, E> {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        PrimG {
            rho: self.rho + rhs.rho,
            vel: self.vel + rhs.vel,
            pre: self.pre.add(rhs.pre),
        }
    }
}

impl<S: Scalar, const D: usize, E: EnergyModel> Sub for PrimG<S, D, E> {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        PrimG {
            rho: self.rho - rhs.rho,
            vel: self.vel - rhs.vel,
            pre: self.pre.sub(rhs.pre),
        }
    }
}

impl<S: Scalar, const D: usize, E: EnergyModel> Neg for PrimG<S, D, E> {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        PrimG {
            rho: -self.rho,
            vel: -self.vel,
            pre: self.pre.neg(),
        }
    }
}

impl<S: Scalar, const D: usize, E: EnergyModel> Mul<S> for PrimG<S, D, E> {
    type Output = Self;
    #[inline]
    fn mul(self, s: S) -> Self {
        PrimG {
            rho: self.rho * s,
            vel: self.vel.scale(s),
            pre: self.pre.scale(s),
        }
    }
}

// ---- arithmetic on ConsG (for flux differencing) ----

impl<S: Scalar, const D: usize, E: EnergyModel, X: DyeModel> Add for ConsG<S, D, E, X> {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        ConsG {
            den: self.den + rhs.den,
            mom: self.mom + rhs.mom,
            nrg: self.nrg.add(rhs.nrg),
            chi: self.chi.add(rhs.chi),
        }
    }
}

impl<S: Scalar, const D: usize, E: EnergyModel, X: DyeModel> Sub for ConsG<S, D, E, X> {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        ConsG {
            den: self.den - rhs.den,
            mom: self.mom - rhs.mom,
            nrg: self.nrg.sub(rhs.nrg),
            chi: self.chi.sub(rhs.chi),
        }
    }
}

impl<S: Scalar, const D: usize, E: EnergyModel, X: DyeModel> Neg for ConsG<S, D, E, X> {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        ConsG {
            den: -self.den,
            mom: -self.mom,
            nrg: self.nrg.neg(),
            chi: self.chi.neg(),
        }
    }
}

impl<S: Scalar, const D: usize, E: EnergyModel, X: DyeModel> Mul<S> for ConsG<S, D, E, X> {
    type Output = Self;
    #[inline]
    fn mul(self, s: S) -> Self {
        ConsG {
            den: self.den * s,
            mom: self.mom.scale(s),
            nrg: self.nrg.scale(s),
            chi: self.chi.scale(s),
        }
    }
}

// ---- Selectable impls ----

impl<S: Scalar, const D: usize, E: EnergyModel> symbi_carrier::Selectable<S> for ConsG<S, D, E>
where
    S::Mask: Copy,
{
    #[inline]
    fn select(m: S::Mask, yes: Self, no: Self) -> Self {
        ConsG {
            chi: Default::default(),
            den: <S as Scalar>::select(m, yes.den, no.den),
            mom: <Tensor<S, D> as symbi_carrier::Selectable<S>>::select(m, yes.mom, no.mom),
            nrg: EnergySlot::select_mask(m, yes.nrg, no.nrg),
        }
    }
}

impl<S: Scalar, const D: usize, E: EnergyModel> symbi_carrier::Selectable<S> for PrimG<S, D, E>
where
    S::Mask: Copy,
{
    #[inline]
    fn select(m: S::Mask, yes: Self, no: Self) -> Self {
        PrimG {
            rho: <S as Scalar>::select(m, yes.rho, no.rho),
            vel: <Tensor<S, D> as symbi_carrier::Selectable<S>>::select(m, yes.vel, no.vel),
            pre: EnergySlot::select_mask(m, yes.pre, no.pre),
        }
    }
}

// ---- FieldElement impls ----

// safety: ConsG<f64, D, Adiabatic> is (f64, Tensor<f64, D>, f64) — contiguous, fixed-size,
// zero bytes produce valid values (0.0, zeros, 0.0).
unsafe impl<const D: usize> FieldElement for ConsG<f64, D, Adiabatic> {
    type Scalar = f64;
}
// safety: the concrete state stores fixed-size floating-point components and model slots with
// valid zero representations.
unsafe impl<const D: usize> FieldElement for ConsG<f32, D, Adiabatic> {
    type Scalar = f32;
}

// safety: PrimG<f64, D, Adiabatic> is (f64, Tensor<f64, D>, f64) — same layout guarantees.
unsafe impl<const D: usize> FieldElement for PrimG<f64, D, Adiabatic> {
    type Scalar = f64;
}
// safety: the concrete state stores fixed-size floating-point components and model slots with
// valid zero representations.
unsafe impl<const D: usize> FieldElement for PrimG<f32, D, Adiabatic> {
    type Scalar = f32;
}

// safety: ConsG<f64, D, IsoModel> is (f64, Tensor<f64, D>) — Zero<f64> is zst.
// zero bytes produce valid values.
unsafe impl<const D: usize> FieldElement for ConsG<f64, D, IsoModel> {
    type Scalar = f64;
}
// safety: the concrete state stores fixed-size floating-point components and model slots with
// valid zero representations.
unsafe impl<const D: usize> FieldElement for ConsG<f32, D, IsoModel> {
    type Scalar = f32;
}

// safety: PrimG<f64, D, IsoModel> is (f64, Tensor<f64, D>) — Zero<f64> is zst.
unsafe impl<const D: usize> FieldElement for PrimG<f64, D, IsoModel> {
    type Scalar = f64;
}
// safety: the concrete state stores fixed-size floating-point components and model slots with
// valid zero representations.
unsafe impl<const D: usize> FieldElement for PrimG<f32, D, IsoModel> {
    type Scalar = f32;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::energy::{EnergySlot, Zero};
    use crate::eos::Eos;
    use crate::eos::IdealGas;

    fn approx(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-13 * a.abs().max(b.abs()).max(1.0)
    }

    // ---- adiabatic tests (backward compat — unchanged behavior) ----

    #[test]
    fn prim_cons_roundtrip_1d() {
        let eos = IdealGas { gamma: 1.4 };
        let prim = Prim {
            rho: 1.0,
            vel: Tensor::new([0.5]),
            pre: 2.0,
        };
        let cons = prim.to_conserved(&eos);
        let prim2 = cons.to_primitive(&eos);
        assert!(approx(prim.rho, prim2.rho));
        assert!(approx(prim.vel[0], prim2.vel[0]));
        assert!(approx(prim.pre, prim2.pre));
    }

    #[test]
    fn prim_cons_roundtrip_3d() {
        let eos = IdealGas { gamma: 5.0 / 3.0 };
        let prim = Prim {
            rho: 0.5,
            vel: Tensor::new([1.0, -0.3, 0.7]),
            pre: 0.1,
        };
        let cons = prim.to_conserved(&eos);
        let prim2 = cons.to_primitive(&eos);
        assert!(approx(prim.rho, prim2.rho));
        for dd in 0..3 {
            assert!(approx(prim.vel[dd], prim2.vel[dd]));
        }
        assert!(approx(prim.pre, prim2.pre));
    }

    #[test]
    fn conserved_values_1d() {
        let eos = IdealGas { gamma: 1.4 };
        let prim = Prim {
            rho: 1.0,
            vel: Tensor::new([0.0]),
            pre: 1.0,
        };
        let cons = prim.to_conserved(&eos);
        assert!(approx(cons.den, 1.0));
        assert!(approx(cons.mom[0], 0.0));
        // nrg = 0.5*rho*v^2 + p/(gamma-1) = 0 + 1.0/0.4 = 2.5
        assert!(approx(cons.nrg, 2.5));
    }

    #[test]
    fn cons_arithmetic() {
        let a = Cons::<f64, 2> {
            chi: Default::default(),
            den: 1.0,
            mom: Tensor::new([2.0, 3.0]),
            nrg: 4.0,
        };
        let b = Cons::<f64, 2> {
            chi: Default::default(),
            den: 0.5,
            mom: Tensor::new([1.0, 0.5]),
            nrg: 2.0,
        };
        let sum = a + b;
        assert!(approx(sum.den, 1.5));
        assert!(approx(sum.mom[0], 3.0));
        assert!(approx(sum.mom[1], 3.5));
        assert!(approx(sum.nrg, 6.0));

        let diff = a - b;
        assert!(approx(diff.den, 0.5));
        assert!(approx(diff.mom[0], 1.0));

        let neg = -a;
        assert!(approx(neg.den, -1.0));

        let scaled = a * 2.0;
        assert!(approx(scaled.den, 2.0));
        assert!(approx(scaled.mom[1], 6.0));
    }

    // ---- isothermal recovery-quantity claims (on the closure itself) ----
    // the isothermal closure pairs with `IsoModel` states (the regime
    // round-trips live in isothermal.rs); an adiabatic Prim/Cons cannot
    // enter these doors (pinned by the compile_fail doctest on `EosFor`).
    // the numeric claims the old adiabatic-layout round-trips carried move
    // onto the closure's own recovery doors, value for value — the cs^2 is
    // an externally prescribed temperature, carried by no conserved slot.

    #[test]
    fn isothermal_recovery_consumes_cs_squared() {
        use crate::quantity::{Density, Pressure, SoundSpeedSquared, VelocitySquared};
        let eos = crate::eos::Isothermal { cs: 2.0 };
        let stored = eos.recovery_quantity(Density(3.0), VelocitySquared(1.0), Pressure(12.0));
        // the recovery quantity is cs^2 = 4.0; it carries no total energy.
        assert!(approx(stored.0, 4.0));
        assert_eq!(stored, SoundSpeedSquared(4.0));
    }

    #[test]
    fn isothermal_pressure_roundtrips_through_the_recovery_quantity() {
        use crate::quantity::{Density, Pressure, VelocitySquared};
        // p = cs^2 * rho on both sides of the recovery door.
        for (cs, rho, v2) in [(1.5, 2.0, 0.49), (0.5, 4.0, 1.34)] {
            let eos = crate::eos::Isothermal { cs };
            let pre = cs * cs * rho;
            let stored = eos.recovery_quantity(Density(rho), VelocitySquared(v2), Pressure(pre));
            let back = eos.recover_pressure(Density(rho), VelocitySquared(v2), stored);
            assert!(approx(back, pre));
        }
    }

    #[test]
    fn locally_isothermal_recover() {
        use crate::quantity::{Density, SoundSpeedSquared, VelocitySquared};
        // locally isothermal: recovery consumes the per-cell prescribed
        // cs^2; the global cs of the closure is irrelevant.
        let eos = crate::eos::Isothermal { cs: 0.0 };
        let local = SoundSpeedSquared(9.0);
        let pre = eos.recover_pressure(Density(2.0), VelocitySquared(0.25), local);
        // p = cs^2 * rho = 9.0 * 2.0 = 18.0
        assert!(approx(pre, 18.0));
    }

    #[test]
    fn prim_arithmetic() {
        let a = Prim::<f64, 2> {
            rho: 1.0,
            vel: Tensor::new([2.0, 3.0]),
            pre: 4.0,
        };
        let b = Prim::<f64, 2> {
            rho: 0.5,
            vel: Tensor::new([1.0, 0.5]),
            pre: 2.0,
        };

        let sum = a + b;
        assert!(approx(sum.rho, 1.5));
        assert!(approx(sum.vel[0], 3.0));
        assert!(approx(sum.vel[1], 3.5));
        assert!(approx(sum.pre, 6.0));

        let diff = a - b;
        assert!(approx(diff.rho, 0.5));
        assert!(approx(diff.vel[0], 1.0));
        assert!(approx(diff.pre, 2.0));

        let neg = -a;
        assert!(approx(neg.rho, -1.0));
        assert!(approx(neg.vel[1], -3.0));

        let scaled = a * 2.0;
        assert!(approx(scaled.rho, 2.0));
        assert!(approx(scaled.vel[0], 4.0));
        assert!(approx(scaled.pre, 8.0));
    }

    #[test]
    fn zero_constructors() {
        let p = Prim::<f64, 3>::zero();
        assert_eq!(p.rho, 0.0);
        assert_eq!(p.vel, Tensor::new([0.0, 0.0, 0.0]));
        assert_eq!(p.pre, 0.0);

        let c = Cons::<f64, 2>::zero();
        assert_eq!(c.den, 0.0);
        assert_eq!(c.mom, Tensor::new([0.0, 0.0]));
        assert_eq!(c.nrg, 0.0);
    }

    // ---- correctness layer: isothermal ConsG/PrimG ----

    #[test]
    fn iso_cons_is_smaller() {
        // adiabatic 1d: den(8) + mom(8) + nrg(8) = 24
        assert_eq!(std::mem::size_of::<Cons<f64, 1>>(), 24);
        // isothermal 1d: den(8) + mom(8) + Zero(0) = 16
        assert_eq!(std::mem::size_of::<ConsG<f64, 1, IsoModel>>(), 16);
    }

    #[test]
    fn iso_prim_is_smaller() {
        assert_eq!(std::mem::size_of::<Prim<f64, 1>>(), 24);
        assert_eq!(std::mem::size_of::<PrimG<f64, 1, IsoModel>>(), 16);
    }

    #[test]
    fn iso_consg_arithmetic() {
        let a = ConsG::<f64, 2, IsoModel> {
            chi: Default::default(),
            den: 1.0,
            mom: Tensor::new([2.0, 3.0]),
            nrg: Zero::default(),
        };
        let b = ConsG::<f64, 2, IsoModel> {
            chi: Default::default(),
            den: 0.5,
            mom: Tensor::new([1.0, 0.5]),
            nrg: Zero::default(),
        };

        let sum = a + b;
        assert!(approx(sum.den, 1.5));
        assert!(approx(sum.mom[0], 3.0));
        assert_eq!(sum.nrg.value(), 0.0); // always zero

        let diff = a - b;
        assert!(approx(diff.den, 0.5));
        assert_eq!(diff.nrg.value(), 0.0);

        let neg = -a;
        assert!(approx(neg.den, -1.0));
        assert_eq!(neg.nrg.value(), 0.0);

        let scaled = a * 2.0;
        assert!(approx(scaled.den, 2.0));
        assert_eq!(scaled.nrg.value(), 0.0);
    }

    #[test]
    fn iso_primg_arithmetic() {
        let a = PrimG::<f64, 2, IsoModel> {
            rho: 1.0,
            vel: Tensor::new([2.0, 3.0]),
            pre: Zero::default(),
        };
        let b = PrimG::<f64, 2, IsoModel> {
            rho: 0.5,
            vel: Tensor::new([1.0, 0.5]),
            pre: Zero::default(),
        };

        let sum = a + b;
        assert!(approx(sum.rho, 1.5));
        assert!(approx(sum.vel[0], 3.0));
        assert_eq!(sum.pre.value(), 0.0);

        let scaled = a * 2.0;
        assert!(approx(scaled.rho, 2.0));
        assert_eq!(scaled.pre.value(), 0.0);
    }

    #[test]
    fn iso_consg_zero() {
        let c = ConsG::<f64, 3, IsoModel>::zero();
        assert_eq!(c.den, 0.0);
        assert_eq!(c.mom, Tensor::new([0.0, 0.0, 0.0]));
        assert_eq!(c.nrg.value(), 0.0);
    }

    #[test]
    fn iso_consg_default_is_zero() {
        let c = ConsG::<f64, 2, IsoModel>::default();
        assert_eq!(c.den, 0.0);
        assert_eq!(c.nrg.value(), 0.0);
    }
}
