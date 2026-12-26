// =============================================================================
// fields.rs
//
// select fields and their wire order for each kind of halo exchange.
//
// usage:
//   let fields = prim_fields(store);
// =============================================================================

use super::TROUBLE_REACH;
use crate::state::FieldStore;
use symbi_algebra::OrderedNumeric;
use symbi_carrier::Scalar;
use symbi_grid::Field;
use symbi_xpu::MemorySpace;

/// the cell-centered components the flux stage reconstructs from, derived from the store's
/// populated primitive slots (`PrimFields::exchange_fields`): rho, each velocity, pressure, the
/// passive scalar when present, and -- for MHD -- the cell-centered magnetic field `bcell` (the
/// reconstruction reads it like any other primitive). hydro/iso stores have no `mhd`, so the bcell
/// tail is empty there and the exchange is unchanged. the staggered `bface` is exchanged separately
/// (`bface_strips`), since its faces live on a different domain than the cells.
/// which field set a cut exchange moves. the steady-state loop exchanges primitives (plus the
/// mhd cell/face fields): the flux stage reconstructs from prim, and its doc's invariant --
/// "cons ghosts are never read by the flux stage" -- is true for every stage of the evolve loop.
/// construction breaks it: seeding a fine level whose coverage touches a cut prolongs the
/// conserved components through the root's cut ghosts, so a decomposed seeding pass must first
/// move the conserved set. one strip computation serves both; only the field list differs.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ExchangeSet {
    Prim,
    Cons,
}

pub(super) fn exchange_set_fields<
    'a,
    const D: usize,
    const DOF: usize,
    M: MemorySpace,
    Sc: Scalar + OrderedNumeric,
>(
    store: &'a FieldStore<D, DOF, M, Sc>,
    set: ExchangeSet,
) -> Vec<&'a Field<Sc, D, M>> {
    match set {
        ExchangeSet::Prim => prim_fields(store),
        ExchangeSet::Cons => store.fields.cons.exchange_fields(),
    }
}

pub(super) fn prim_fields<
    const D: usize,
    const DOF: usize,
    M: MemorySpace,
    Sc: Scalar + OrderedNumeric,
>(
    store: &FieldStore<D, DOF, M, Sc>,
) -> Vec<&Field<Sc, D, M>> {
    let mut fields = store.fields.prim.exchange_fields();
    if let Some(mhd) = store.fields.mhd.as_ref() {
        fields.extend(mhd.bcell.b.iter());
    }
    fields
}

/// the fields a compiled exchange plan moves, in schema order: the primitive set as
/// `prim_fields` lists it, then the staggered face-normal fields for MHD, then the
/// troubled-cell flag.
pub fn plan_fields<
    const D: usize,
    const DOF: usize,
    M: MemorySpace,
    Sc: Scalar + OrderedNumeric,
>(
    store: &FieldStore<D, DOF, M, Sc>,
) -> Vec<&Field<Sc, D, M>> {
    let mut fields = prim_fields(store);
    if let Some(mhd) = store.fields.mhd.as_ref() {
        fields.extend(mhd.bface.b.iter());
    }
    fields.push(&store.workspace.fofc_flag);
    fields
}

/// the conserved cell fields a fine level's seed prolongs from: density, momentum, energy
/// when present, and the conserved dye when the run carries one. a plan over
/// `plan_cons_schema` moves them across the cuts at the prime, the one exchange of conserved
/// halos a run makes.
pub fn plan_cons_fields<const D: usize, const DOF: usize, M: MemorySpace>(
    store: &FieldStore<D, DOF, M>,
) -> Vec<&Field<f64, D, M>> {
    let cons = &store.fields.cons;
    let mut fields = vec![&cons.den];
    fields.extend(cons.mom.iter());
    if let Some(nrg) = cons.nrg_field() {
        fields.push(nrg);
    }
    if let Some(chi) = cons.chi_field() {
        fields.push(chi);
    }
    fields
}

/// the schema `plan_cons_fields` realizes
pub fn plan_cons_schema<const D: usize, const DOF: usize, M: MemorySpace>(
    store: &FieldStore<D, DOF, M>,
) -> crate::atlas::FieldSchema {
    let mut schema = crate::atlas::FieldSchema::new().cell("den");
    for i in 0..DOF {
        schema = schema.cell(&format!("mom{i}"));
    }
    if store.fields.cons.has_energy() {
        schema = schema.cell("nrg");
    }
    if store.fields.cons.chi.is_some() {
        schema = schema.cell("chi");
    }
    debug_assert_eq!(schema.len(), plan_cons_fields(store).len());
    schema
}

/// the schema `plan_fields` realizes: one entry per field, cells first, faces after, so a
/// plan compiled from it indexes `plan_fields` directly.
pub fn plan_schema<
    const D: usize,
    const DOF: usize,
    M: MemorySpace,
    Sc: Scalar + OrderedNumeric + symbi_fabric::HaloValue,
>(
    store: &FieldStore<D, DOF, M, Sc>,
) -> crate::atlas::FieldSchema {
    let mut schema = crate::atlas::FieldSchema::new().cell("rho");
    for i in 0..store.fields.prim.vel.len() {
        schema = schema.cell(&format!("v{i}"));
    }
    if store.fields.prim.pre.is_some() {
        schema = schema.cell("pre");
    }
    if store.fields.prim.chi.is_some() {
        schema = schema.cell("chi");
    }
    if let Some(mhd) = store.fields.mhd.as_ref() {
        for i in 0..mhd.bcell.b.len() {
            schema = schema.cell(&format!("b{i}"));
        }
        for d in 0..D {
            schema = schema.face(&format!("bface{d}"), d as u8);
        }
    }
    // the troubled-cell flag rides last, over the ghost layer next to the interior, and
    // moves at the `Troubled` points only.
    schema = schema.cell_band("fofc_flag", TROUBLE_REACH as u8);
    debug_assert_eq!(schema.len(), plan_fields(store).len());
    // every field of a store is held in the store's scalar
    schema.held_in(Sc::ELEMENT)
}

/// the schema of a level's band plan: the primitive density and the band equilibria over the
/// one ghost layer beside each cut, the cells a balanced band chain resumes from
pub fn plan_band_schema() -> crate::atlas::FieldSchema {
    crate::atlas::FieldSchema::new()
        .cell_band("rho", 1)
        .cell_band("band_anchor", 1)
}

/// the fields `plan_band_schema` realizes on a level's store, the band equilibria in `anchor`
pub fn plan_band_fields<'a, const D: usize, const DOF: usize, M: MemorySpace>(
    store: &'a FieldStore<D, DOF, M>,
    anchor: &'a Field<f64, D, M>,
) -> Vec<&'a Field<f64, D, M>> {
    vec![&store.fields.prim.rho, anchor]
}
