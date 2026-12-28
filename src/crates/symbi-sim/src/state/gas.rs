// =============================================================================
// gas.rs
//
// structure-of-arrays storage for conserved and primitive variables.
// gather and scatter convert between component fields and cell values.
//
// usage:
//   let state = fields.cons.gather(index);
//   fields.cons.scatter(index, state);
// =============================================================================

use symbi_algebra::{Domain, OrderedNumeric, Tensor};
use symbi_carrier::Scalar;
use symbi_grid::Field;
use symbi_hydro::energy::{EnergyModel, EnergySlot};
use symbi_hydro::quantity::{Density, EnergyDensity, Pressure};
use symbi_hydro::state::{Cons, ConsG, Prim, PrimFromSlots, PrimG};
use symbi_xpu::{DefaultMemory, MemorySpace, MemoryStorage};

/// the uniform surface of an energy/pressure field slot — a real `Field` (energy regimes) or the
/// zero-sized [`FieldZero`] (isothermal). generic code resolves a slot through this without knowing
/// which; regime-specific code names the concrete `Field` directly.
pub trait EnergyFieldSlot<Sc: Scalar + OrderedNumeric, const D: usize, Mem: MemoryStorage>:
    Sized
{
    /// allocate the slot (a zeroed `Field`, or the free `FieldZero`).
    fn alloc(domain: &Domain<D>) -> symbi_xpu::Result<Self>;
    /// the backing field, if present (`None` for `FieldZero`). the single place absence is handled.
    fn as_field(&self) -> Option<&Field<Sc, D, Mem>>;
    /// the device pointer for the kernel ABI manifest (`0` when absent — the null slot).
    fn ptr(&self) -> u64;
}

impl<Sc: Scalar + OrderedNumeric, const D: usize, Mem: MemoryStorage> EnergyFieldSlot<Sc, D, Mem>
    for Field<Sc, D, Mem>
{
    fn alloc(domain: &Domain<D>) -> symbi_xpu::Result<Self> {
        Field::zeros(domain)
    }
    fn as_field(&self) -> Option<&Field<Sc, D, Mem>> {
        Some(self)
    }
    fn ptr(&self) -> u64 {
        self.as_ptr() as u64
    }
}

/// zero-sized energy/pressure field slot for isothermal regimes — the field-layer `Zero<S>`.
#[derive(Clone, Copy, Debug, Default)]
pub struct FieldZero;

impl<Sc: Scalar + OrderedNumeric, const D: usize, Mem: MemoryStorage> EnergyFieldSlot<Sc, D, Mem>
    for FieldZero
{
    fn alloc(_domain: &Domain<D>) -> symbi_xpu::Result<Self> {
        Ok(FieldZero)
    }
    fn as_field(&self) -> Option<&Field<Sc, D, Mem>> {
        None
    }
    fn ptr(&self) -> u64 {
        0
    }
}

/// bridge from an energy marker (`Adiabatic` / `IsoModel`, foreign `symbi-hydro` types) to its
/// field slot. impl'd here (local trait + foreign type) so `SimStateGeneric<R, ..>` can pick the
/// field storage from `R::Energy` at the type level.
pub trait FieldEnergy {
    type Slot<Sc: Scalar + OrderedNumeric, const D: usize, Mem: MemoryStorage>: EnergyFieldSlot<Sc, D, Mem>;
}

impl FieldEnergy for symbi_hydro::energy::Adiabatic {
    type Slot<Sc: Scalar + OrderedNumeric, const D: usize, Mem: MemoryStorage> = Field<Sc, D, Mem>;
}

impl FieldEnergy for symbi_hydro::energy::IsoModel {
    type Slot<Sc: Scalar + OrderedNumeric, const D: usize, Mem: MemoryStorage> = FieldZero;
}

/// conserved state in SoA layout: separate field per component.
/// GPU-optimal: each kernel reads one contiguous array at a time. nrg is None for
/// isothermal regimes (no energy equation).
///
/// `NDIM` is the grid dimension (the field storage `Field<Sc, NDIM, M>`); `DOF` the vector
/// (momentum-component) dimension — decoupled, so axisymmetric (r,z) hydro carries `DOF=3`
/// momentum components (the v_phi swirl) on an `NDIM=2` grid. the `ConsFields<D>` alias fills
/// `DOF = NDIM = D` (the natural case), so every existing site is unchanged.
pub struct ConsFieldsGeneric<
    const NDIM: usize,
    const DOF: usize,
    M: MemoryStorage = DefaultMemory,
    Sc: Scalar + OrderedNumeric = f64,
> {
    pub den: Field<Sc, NDIM, M>,
    pub mom: [Field<Sc, NDIM, M>; DOF],
    pub nrg: Option<Field<Sc, NDIM, M>>,
    /// the conserved passive scalar `D_chi = rho * chi` (dye). `None` unless the
    /// run declares one; absent from the positional pointer ABI — chi kernels
    /// bind it by manifest name only.
    pub chi: Option<Field<Sc, NDIM, M>>,
}

/// the natural case: vector dimension == grid dimension.
pub type ConsFields<const D: usize, M = DefaultMemory, Sc = f64> = ConsFieldsGeneric<D, D, M, Sc>;

impl<const NDIM: usize, const DOF: usize, M: MemoryStorage, Sc: Scalar + OrderedNumeric>
    ConsFieldsGeneric<NDIM, DOF, M, Sc>
{
    /// fill a u64 pointer array with `[den, mom[0], ..., mom[DOF-1], nrg]`.
    /// the array requires `DOF + 2` entries. isothermal gas takes a null energy pointer.
    pub fn fill_ptr_array(&self, arr: *mut u64) {
        unsafe {
            *arr.add(0) = self.den.as_ptr() as u64;
            for dd in 0..DOF {
                *arr.add(1 + dd) = self.mom[dd].as_ptr() as u64;
            }
            *arr.add(DOF + 1) = self.nrg.as_ref().map_or(0u64, |f| f.as_ptr() as u64);
        }
    }

    /// pack all field pointers into kernel args (den, mom[0..DOF], nrg).
    /// for isothermal regimes (nrg = None), pushes a null pointer.
    /// the GPU kernel must check for null and skip energy operations.
    pub fn push_ptrs_to(&self, args: &mut symbi_xpu::KernelArgs) {
        args.push(&(self.den.as_ptr() as u64));
        for dd in 0..DOF {
            args.push(&(self.mom[dd].as_ptr() as u64));
        }
        let nrg_ptr = self.nrg.as_ref().map_or(0u64, |f| f.as_ptr() as u64);
        args.push(&nrg_ptr);
    }

    /// the cell-centered conserved fields carried by the decomposition halo exchange and
    /// the output gather, in a fixed order: den, mom[0..DOF], nrg (adiabatic only), chi
    /// (the passive scalar, run-level opt-in). the set is derived here, beside the fields,
    /// so every optional slot the store carries reaches the transport on its own; a `None`
    /// slot contributes nothing, so hydro/iso and dye-free runs are unchanged.
    /// `bcell`/`bface` live on the mhd side-car and are appended by the caller.
    pub fn exchange_fields(&self) -> Vec<&Field<Sc, NDIM, M>> {
        let mut fields: Vec<&Field<Sc, NDIM, M>> = Vec::with_capacity(DOF + 3);
        fields.push(&self.den);
        fields.extend(self.mom.iter());
        fields.extend(self.nrg.as_ref());
        fields.extend(self.chi.as_ref());
        fields
    }

    /// allocate all fields including energy. default for non-isothermal regimes.
    pub fn zeros(domain: &Domain<NDIM>) -> symbi_xpu::Result<Self> {
        Self::zeros_with_energy(domain, true)
    }

    /// allocate fields. `nrg` is allocated exactly when `has_energy` — isothermal regimes get
    /// `nrg = None`, matching a closure that carries no energy equation, and symmetric with
    /// `prim.pre`. this makes `has_energy()` truthful (the allocated buffer set matches the
    /// regime's energy semantics) and spares iso a per-cell field the kernels leave unbound.
    pub fn zeros_with_energy(domain: &Domain<NDIM>, has_energy: bool) -> symbi_xpu::Result<Self> {
        Ok(Self {
            den: Field::zeros(domain)?,
            mom: array_field_zeros(domain)?,
            nrg: if has_energy {
                Some(Field::zeros(domain)?)
            } else {
                None
            },
            chi: None,
        })
    }

    /// allocate the passive-scalar slot (a run-level opt-in, unlike the
    /// regime-static `nrg`).
    pub fn alloc_chi(&mut self, domain: &Domain<NDIM>) -> symbi_xpu::Result<()> {
        self.chi = Some(Field::zeros(domain)?);
        Ok(())
    }

    /// whether this field set includes energy.
    pub fn has_energy(&self) -> bool {
        self.nrg_field().is_some()
    }

    /// **the passive-scalar-slot accessor**: the single accessor for the `chi`
    /// field, mirroring `nrg_field`. `None` when the run carries no dye.
    #[inline]
    pub fn chi_field(&self) -> Option<&Field<Sc, NDIM, M>> {
        self.chi.as_ref()
    }

    /// **the energy-slot accessor**: the single
    /// accessor for the `nrg` field. every reader routes through this, so swapping the
    /// representation (`Option<Field>` -> a type-level `E::Slot`) is a one-place change behind this
    /// method; spread across the call sites it would be a 180-site sweep. returns the backing
    /// field, or `None` for isothermal regimes, which carry no energy.
    #[inline]
    pub fn nrg_field(&self) -> Option<&Field<Sc, NDIM, M>> {
        self.nrg.as_ref()
    }

    /// gather AoS from SoA at a coordinate.
    /// returns nrg=0.0 when energy field is absent (isothermal).
    #[inline]
    pub fn gather(&self, coord: [isize; NDIM]) -> Cons<Sc, DOF>
    where
        M: MemorySpace,
    {
        Cons::adiabatic(
            Density(*self.den.view().at(coord)),
            Tensor::new(std::array::from_fn(|dd| *self.mom[dd].view().at(coord))),
            EnergyDensity(self.nrg.as_ref().map_or(Sc::ZERO, |f| *f.view().at(coord))),
        )
    }

    /// scatter AoS to SoA at a coordinate.
    /// skips nrg write when energy field is absent (isothermal).
    #[inline]
    pub fn scatter(&self, coord: [isize; NDIM], val: Cons<Sc, DOF>)
    where
        M: MemorySpace,
    {
        self.den.view_mut().set(coord, val.den());
        for dd in 0..DOF {
            self.mom[dd].view_mut().set(coord, val.mom()[dd]);
        }
        if let Some(ref nrg) = self.nrg {
            nrg.view_mut().set(coord, val.nrg());
        }
    }

    /// gather AoS from SoA with a specific energy model.
    /// isothermal: nrg slot becomes `Zero<f64>` (zst). adiabatic: nrg slot is f64.
    #[inline]
    pub fn gather_as<E: EnergyModel>(&self, coord: [isize; NDIM]) -> ConsG<Sc, DOF, E>
    where
        M: MemorySpace,
    {
        let mut slots = Vec::with_capacity(2 + DOF);
        slots.push(*self.den.view().at(coord));
        for dd in 0..DOF {
            slots.push(*self.mom[dd].view().at(coord));
        }
        slots.push(self.nrg.as_ref().map_or(Sc::ZERO, |f| *f.view().at(coord)));
        ConsG::from_slots(&slots)
    }

    /// scatter AoS to SoA with a specific energy model.
    /// isothermal: writes 0.0 for nrg (via Zero::value()). adiabatic: writes real nrg.
    #[inline]
    pub fn scatter_from<E: EnergyModel>(&self, coord: [isize; NDIM], val: ConsG<Sc, DOF, E>)
    where
        M: MemorySpace,
    {
        self.den.view_mut().set(coord, val.den());
        for dd in 0..DOF {
            self.mom[dd].view_mut().set(coord, val.mom()[dd]);
        }
        if let Some(ref nrg) = self.nrg {
            nrg.view_mut().set(coord, val.nrg().value());
        }
    }
}

/// primitive state in SoA layout. pre is None for isothermal regimes, where the
/// pressure is derived from the eos at each use. `NDIM` = grid dim, `DOF` = velocity-component
/// dim (decoupled — the `PrimFields<D>` alias fills `DOF = NDIM = D`).
pub struct PrimFieldsGeneric<
    const NDIM: usize,
    const DOF: usize,
    M: MemoryStorage = DefaultMemory,
    Sc: Scalar + OrderedNumeric = f64,
> {
    pub rho: Field<Sc, NDIM, M>,
    pub vel: [Field<Sc, NDIM, M>; DOF],
    pub pre: Option<Field<Sc, NDIM, M>>,
    /// the primitive passive-scalar concentration `chi = D_chi / rho`. `None`
    /// unless the run declares one; outside the positional pointer ABI.
    pub chi: Option<Field<Sc, NDIM, M>>,
}

/// the natural case: velocity dimension == grid dimension.
pub type PrimFields<const D: usize, M = DefaultMemory, Sc = f64> = PrimFieldsGeneric<D, D, M, Sc>;

impl<const NDIM: usize, const DOF: usize, M: MemoryStorage, Sc: Scalar + OrderedNumeric>
    PrimFieldsGeneric<NDIM, DOF, M, Sc>
{
    /// fill a u64 pointer array with `[rho, vel[0], ..., vel[DOF-1], pre]`.
    /// the array requires `DOF + 2` entries. isothermal gas takes a null pressure pointer.
    pub fn fill_ptr_array(&self, arr: *mut u64) {
        unsafe {
            *arr.add(0) = self.rho.as_ptr() as u64;
            for dd in 0..DOF {
                *arr.add(1 + dd) = self.vel[dd].as_ptr() as u64;
            }
            *arr.add(DOF + 1) = self.pre.as_ref().map_or(0u64, |f| f.as_ptr() as u64);
        }
    }

    /// pack all field pointers into kernel args (rho, vel[0..DOF], pre).
    /// for isothermal regimes (pre = None), pushes a null pointer.
    pub fn push_ptrs_to(&self, args: &mut symbi_xpu::KernelArgs) {
        args.push(&(self.rho.as_ptr() as u64));
        for dd in 0..DOF {
            args.push(&(self.vel[dd].as_ptr() as u64));
        }
        let pre_ptr = self.pre.as_ref().map_or(0u64, |f| f.as_ptr() as u64);
        args.push(&pre_ptr);
    }

    /// allocate all fields including pressure. default for non-isothermal regimes.
    pub fn zeros(domain: &Domain<NDIM>) -> symbi_xpu::Result<Self> {
        Self::zeros_with_pressure(domain, true)
    }

    /// allocate fields. when has_pressure is false, pre is None (isothermal).
    pub fn zeros_with_pressure(
        domain: &Domain<NDIM>,
        has_pressure: bool,
    ) -> symbi_xpu::Result<Self> {
        Ok(Self {
            rho: Field::zeros(domain)?,
            vel: array_field_zeros(domain)?,
            pre: if has_pressure {
                Some(Field::zeros(domain)?)
            } else {
                None
            },
            chi: None,
        })
    }

    /// allocate the passive-scalar concentration slot (run-level opt-in).
    pub fn alloc_chi(&mut self, domain: &Domain<NDIM>) -> symbi_xpu::Result<()> {
        self.chi = Some(Field::zeros(domain)?);
        Ok(())
    }

    /// **the pressure-slot accessor**: the single
    /// accessor for the `pre` field. every reader routes through this so the representation is
    /// swappable in one place. `None` for isothermal, where the pressure comes from the EOS.
    #[inline]
    pub fn pre_field(&self) -> Option<&Field<Sc, NDIM, M>> {
        self.pre.as_ref()
    }

    /// **the passive-scalar-slot accessor**, mirroring `pre_field`.
    #[inline]
    pub fn chi_field(&self) -> Option<&Field<Sc, NDIM, M>> {
        self.chi.as_ref()
    }

    /// the primitive slots in exchange order. plans and live field lists
    /// project the same slots, including the optional pressure and dye.
    pub(crate) fn exchange_slots(
        &self,
    ) -> impl Iterator<Item = (symbi_ir::FieldRef, &Field<Sc, NDIM, M>)> {
        use symbi_ir::FieldRef::{PrimChi, PrimPre, PrimRho, PrimVel};
        std::iter::once((PrimRho, &self.rho))
            .chain(self.vel.iter().enumerate().map(|(ii, field)| (PrimVel(ii as u8), field)))
            .chain(self.pre.as_ref().map(|field| (PrimPre, field)))
            .chain(self.chi.as_ref().map(|field| (PrimChi, field)))
    }

    pub fn exchange_fields(&self) -> Vec<&Field<Sc, NDIM, M>> {
        let mut fields = Vec::with_capacity(DOF + 3);
        fields.extend(self.exchange_slots().map(|(_, field)| field));
        fields
    }

    #[inline]
    pub fn gather(&self, coord: [isize; NDIM]) -> Prim<Sc, DOF>
    where
        M: MemorySpace,
    {
        Prim::adiabatic(
            Density(*self.rho.view().at(coord)),
            Tensor::new(std::array::from_fn(|dd| *self.vel[dd].view().at(coord))),
            Pressure(self.pre.as_ref().map_or(Sc::ZERO, |f| *f.view().at(coord))),
        )
    }

    #[inline]
    pub fn scatter(&self, coord: [isize; NDIM], val: Prim<Sc, DOF>)
    where
        M: MemorySpace,
    {
        self.rho.view_mut().set(coord, val.rho());
        for dd in 0..DOF {
            self.vel[dd].view_mut().set(coord, val.vel()[dd]);
        }
        if let Some(ref pre) = self.pre {
            pre.view_mut().set(coord, val.pre());
        }
    }

    /// gather AoS from SoA with a specific energy model.
    /// isothermal: pre slot becomes `Zero<f64>` (zst). adiabatic: pre slot is f64.
    #[inline]
    pub fn gather_as<E: EnergyModel>(&self, coord: [isize; NDIM]) -> PrimG<Sc, DOF, E>
    where
        M: MemorySpace,
    {
        let mut slots = Vec::with_capacity(2 + DOF);
        slots.push(*self.rho.view().at(coord));
        for dd in 0..DOF {
            slots.push(*self.vel[dd].view().at(coord));
        }
        slots.push(self.pre.as_ref().map_or(Sc::ZERO, |f| *f.view().at(coord)));
        PrimG::from_slots(&slots)
    }

    /// scatter AoS to SoA with a specific energy model.
    /// isothermal: writes 0.0 for pre (via Zero::value()). adiabatic: writes real pre.
    #[inline]
    pub fn scatter_from<E: EnergyModel>(&self, coord: [isize; NDIM], val: PrimG<Sc, DOF, E>)
    where
        M: MemorySpace,
    {
        self.rho.view_mut().set(coord, val.rho());
        for dd in 0..DOF {
            self.vel[dd].view_mut().set(coord, val.vel()[dd]);
        }
        if let Some(ref pre) = self.pre {
            pre.view_mut().set(coord, val.pre().value());
        }
    }
}

/// allocate N component fields with the same centering on a D-dimensional grid.
pub fn array_field_zeros<
    const D: usize,
    const N: usize,
    M: MemoryStorage,
    C: symbi_grid::centering::Centering,
    Sc: Scalar + OrderedNumeric,
>(
    domain: &Domain<D>,
) -> symbi_xpu::Result<[Field<Sc, D, M, C>; N]> {
    let mut fields: Vec<Field<Sc, D, M, C>> = Vec::with_capacity(N);
    for _ in 0..N {
        fields.push(Field::<Sc, D, M, C>::zeros(domain)?);
    }
    Ok(fields.try_into().unwrap_or_else(|_| unreachable!()))
}

#[cfg(test)]
mod tests {
    use crate::state::{Boundaries, BoundaryType, ConsFields, PrimFields, SimState, Timestepping};
    use symbi_algebra::{Domain, Tensor};
    use symbi_geometry::Cartesian;
    use symbi_hydro::eos::IdealGas;
    use symbi_hydro::newtonian::Newtonian;
    use symbi_hydro::quantity::{Density, EnergyDensity, Pressure};
    use symbi_hydro::state::{Cons, Prim};
    use symbi_xpu::{CpuSpace, HostMemory};

    // the atlas invariant: the decomposition transport set is derived from the store's
    // populated slots. a passive scalar (dye), allocated as a run-level opt-in, appears in
    // the exchanged set exactly while it exists -- a hand-listed set is what silently
    // dropped it before.
    #[test]
    fn exchange_set_tracks_the_optional_passive_scalar_slot() {
        let domain = Domain::<2>::new([
            symbi_algebra::Space {
                name: "x",
                lo: 0,
                hi: 16,
            },
            symbi_algebra::Space {
                name: "y",
                lo: 0,
                hi: 16,
            },
        ]);

        // adiabatic hydro: den + 2 momenta + nrg = 4 conserved, rho + 2 vel + pre = 4 prim.
        let mut cons = ConsFields::<2, HostMemory>::zeros(&domain).unwrap();
        let mut prim = PrimFields::<2, HostMemory>::zeros(&domain).unwrap();
        assert_eq!(cons.exchange_fields().len(), 4, "den, mom[0], mom[1], nrg");
        assert_eq!(prim.exchange_fields().len(), 4, "rho, vel[0], vel[1], pre");

        // allocating the dye extends each set by exactly one, leaving the rest as it was.
        cons.alloc_chi(&domain).unwrap();
        prim.alloc_chi(&domain).unwrap();
        assert_eq!(cons.exchange_fields().len(), 5, "dye adds cons.chi");
        assert_eq!(prim.exchange_fields().len(), 5, "dye adds prim.chi");

        // the appended field is the chi slot (the gather/exchange zip relies on chi being
        // last so global and tile sets stay aligned when both carry it).
        let cons_last = *cons.exchange_fields().last().unwrap() as *const _;
        assert_eq!(cons_last, cons.chi_field().unwrap() as *const _);
        let prim_last = *prim.exchange_fields().last().unwrap() as *const _;
        assert_eq!(prim_last, prim.chi_field().unwrap() as *const _);
    }

    // isothermal drops the energy/pressure slot, so the derived set shrinks -- the
    // enumeration reads the slots the store holds and reports their count.
    #[test]
    fn exchange_set_omits_the_absent_isothermal_energy_slot() {
        let domain = Domain::<2>::new([
            symbi_algebra::Space {
                name: "x",
                lo: 0,
                hi: 16,
            },
            symbi_algebra::Space {
                name: "y",
                lo: 0,
                hi: 16,
            },
        ]);
        let cons = ConsFields::<2, HostMemory>::zeros_with_energy(&domain, false).unwrap();
        let prim = PrimFields::<2, HostMemory>::zeros_with_pressure(&domain, false).unwrap();
        assert_eq!(
            cons.exchange_fields().len(),
            3,
            "den, mom[0], mom[1]; no nrg"
        );
        assert_eq!(
            prim.exchange_fields().len(),
            3,
            "rho, vel[0], vel[1]; no pre"
        );
    }

    #[test]
    fn gather_scatter_roundtrip() {
        let sim = SimState::<Newtonian, 2, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>::new(
            Newtonian,
            IdealGas { gamma: 1.4 },
            Cartesian,
            [10, 10],
            [0.0, 0.0],
            [0.1, 0.1],
            2,
            Boundaries::uniform(BoundaryType::Outflow),
            0.4,
            Timestepping::Euler,
            0,
        )
        .unwrap();

        let val = Cons::adiabatic(Density(1.5), Tensor::new([0.3, -0.2]), EnergyDensity(2.5));

        sim.fields.cons.scatter([3, 4], val);
        let got = sim.fields.cons.gather([3, 4]);

        assert_eq!(got.den(), 1.5);
        assert_eq!(got.mom()[0], 0.3);
        assert_eq!(got.mom()[1], -0.2);
        assert_eq!(got.nrg(), 2.5);
    }

    #[test]
    fn prim_gather_scatter() {
        let sim = SimState::<Newtonian, 2, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>::new(
            Newtonian,
            IdealGas { gamma: 1.4 },
            Cartesian,
            [10, 10],
            [0.0, 0.0],
            [0.1, 0.1],
            2,
            Boundaries::uniform(BoundaryType::Outflow),
            0.4,
            Timestepping::Euler,
            0,
        )
        .unwrap();

        let val = Prim::adiabatic(Density(2.0), Tensor::new([0.5, -0.3]), Pressure(1.0));

        sim.fields.prim.scatter([5, 5], val);
        let got = sim.fields.prim.gather([5, 5]);

        assert_eq!(got.rho(), 2.0);
        assert_eq!(got.vel()[0], 0.5);
        assert_eq!(got.vel()[1], -0.3);
        assert_eq!(got.pre(), 1.0);
    }
}
